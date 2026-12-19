"""レポートの図・表をまとめて作る。

流れ: 一覧表から手法ごとに行を選ぶ → 同じデータを使う図・表ごとに 1 回だけ読み込む
      → 図・表ごとに prepare / draw（または make）→ 保存 → manifest.json と index.md を書く。

図どうしは独立しているので，jobs > 1 のときはプロセスで並列に描く（matplotlib はスレッドで安全に使えない）。
"""
import json
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis import ROOT_DIR
from analysis.loaders import loadScenarioValues, loadSeries
from analysis.methods import selectMethods
from analysis.registry import getPlot, getTable
from analysis.style import applyStyle, loadStyle


@dataclass
class Inputs:
    """図・表 1 つ分の読み込んだデータ。図の種類の requires によって values か series のどちらかが入る。"""
    values: pd.DataFrame = None          # requires: summary のとき。1 行 1 交差点の要約値（loaders.loadScenarioValues）
    record: pd.DataFrame = None          # 使った結果（手法・シナリオごとの simulator_id, config_id, 交差点の数）
    series: pd.DataFrame = None          # それ以外のとき。時系列などを縦に積んだもの（loaders.loadSeries）

    @property
    def empty(self) -> bool:
        data = self.values if self.values is not None else self.series
        return data is None or data.empty


@dataclass
class Selection:
    selected: pd.DataFrame
    record: pd.DataFrame
    warnings: list = field(default_factory=list)


def selectItem(catalog: pd.DataFrame, spec) -> Selection:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        selected, record = selectMethods(catalog, spec.methods, where=spec.selectionWhere(), where_for=spec.where_for)
    return Selection(selected, record, [str(w.message) for w in caught])


def loadInputs(catalog: pd.DataFrame, specs: list, jobs: int = 8, log=print) -> tuple:
    """図・表ごとの Inputs と Selection を返す。読み込むデータが同じものは 1 回だけ読む。"""
    selections = {spec.id: selectItem(catalog, spec) for spec in specs}
    groups = {}
    for spec in specs:
        groups.setdefault(spec.dataKey(), []).append(spec)

    inputs = {}
    for group in groups.values():
        first = group[0]
        selection = selections[first.id]
        names = ', '.join(spec.id for spec in group)
        if first.requires != 'summary':
            log(f"読み込み: {len(selection.selected)} 件の {first.requires}（{names}）")
            series = loadSeries(selection.selected, first.requires, layouts=first.layouts, inflows=first.inflows, jobs=jobs)
            values = None
            if getattr(getPlot(first.type) if first.kind == 'plot' else getTable(first.type), 'also_requires', None) == 'summary':
                metric_names = list(dict.fromkeys(name for spec in group for name in spec.metrics))
                values = loadScenarioValues(selection.selected, metric_names, first.params, jobs=jobs)
            for spec in group:
                inputs[spec.id] = Inputs(values=values, record=selection.record, series=series)
            continue
        metric_names = list(dict.fromkeys(name for spec in group for name in spec.metrics))
        log(f"読み込み: {len(selection.selected)} 交差点分 × {len(metric_names)} 指標（{names}）")
        values = loadScenarioValues(selection.selected, metric_names, first.params, jobs=jobs)
        for spec in group:
            columns = [c for c in values.columns if c not in metric_names or c in spec.metrics]
            inputs[spec.id] = Inputs(values=values[columns], record=selection.record)
    return inputs, selections


# --- 描画・保存 ---

def _initWorker(style: dict):
    applyStyle(style)


def drawPanel(spec, panel, item_dir: Path) -> list:
    """図 1 枚を描いて保存する（並列のときは別プロセスで動く）。保存したファイルのパスを返す。"""
    figure = getPlot(spec.type).draw(panel, spec)
    paths = []
    try:
        for fmt in spec.formats:
            path = Path(item_dir) / f"{panel.name}.{fmt}"
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, format=fmt)
            paths.append(path)
    finally:
        plt.close(figure)
    return paths


def preparePlot(spec, inputs: Inputs, item_dir: Path) -> tuple:
    """整然データを作って data.csv に保存し，図 1 枚ずつの Panel を返す。"""
    plot = getPlot(spec.type)
    df = plot.prepare(inputs, spec)
    item_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(item_dir / 'data.csv', index=False)
    return item_dir / 'data.csv', plot.panels(df, spec)


def renderTable(spec, inputs: Inputs, item_dir: Path) -> list:
    table = getTable(spec.type)
    df = table.make(inputs, spec)
    item_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in spec.formats:
        path = item_dir / f"{spec.id}.{fmt}"
        if fmt == 'csv':
            df.to_csv(path, index=False)
        elif fmt == 'tex':
            path.write_text(table.toTex(df, spec), encoding='utf-8')
        else:
            raise ValueError(f"表の形式 '{fmt}' には対応していません（csv, tex）")
        paths.append(path)
    return paths


def renderItems(specs: list, inputs: dict, output_dir: Path, style: dict, jobs: int = 1, log=print) -> dict:
    """図・表を作って保存し，{id: [output_dir からの相対パス]} を返す。

    整然データの作成（prepare）はこのプロセスで行い，図 1 枚ずつの描画と保存を jobs 個のプロセスに分ける。
    """
    files = {}
    tasks = []
    for spec in specs:
        item_dir = output_dir / spec.id
        if spec.kind == 'table':
            files[spec.id] = renderTable(spec, inputs[spec.id], item_dir)
            continue
        data_path, panels = preparePlot(spec, inputs[spec.id], item_dir)
        files[spec.id] = [data_path]
        tasks += [(spec, panel, item_dir) for panel in panels]

    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_initWorker, initargs=(style,)) as executor:
            futures = [(spec.id, executor.submit(drawPanel, spec, panel, item_dir)) for spec, panel, item_dir in tasks]
            for item_id, future in futures:
                files[item_id] += future.result()
    else:
        applyStyle(style)
        for spec, panel, item_dir in tasks:
            files[spec.id] += drawPanel(spec, panel, item_dir)

    relative = {item_id: [Path(p).relative_to(output_dir).as_posix() for p in paths] for item_id, paths in files.items()}
    for spec in specs:
        log(f"作成: {spec.id}（{len(relative[spec.id])} ファイル）")
    return relative


# --- レポート全体 ---

def filterItems(items: list, only: list = None) -> list:
    if not only:
        return list(items)
    picked = [item for item in items if item.id in only or item.type in only]
    unknown = set(only) - {item.id for item in items} - {item.type for item in items}
    if unknown:
        raise KeyError(f"{sorted(unknown)} はこのレポートにありません（{', '.join(item.id for item in items)}）")
    return picked


def runReport(report, catalog: pd.DataFrame, only: list = None, dry_run: bool = False, jobs: int = 1,
              output_dir: Path = None, log=print) -> dict:
    """レポートの図・表を作り，manifest（作ったものと使った結果の記録）を返す。"""
    output_dir = Path(output_dir or report.output_dir)
    items = filterItems(report.items, only)

    if dry_run:
        shown = set()
        for spec in items:
            selection = selectItem(catalog, spec)
            _logSelection(spec, selection, output_dir, log, shown)
        return {}

    inputs, selections = loadInputs(catalog, items, log=log)
    style = loadStyle(report.style)
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = [spec for spec in items if not inputs[spec.id].empty]
    shown = set()
    for spec in items:
        for message in selections[spec.id].warnings:
            if message not in shown:   # データを共有する図・表は同じ警告が出るので 1 回だけ表示する
                shown.add(message)
                log(f"警告（{spec.id} ほか）: {message}")
        if inputs[spec.id].empty:
            log(f"警告（{spec.id}）: 当てはまる結果がないので作りません")

    results = renderItems(targets, inputs, output_dir, style, jobs=jobs, log=log)

    manifest = buildManifest(report, items, inputs, selections, results)
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (output_dir / 'index.md').write_text(buildIndex(manifest), encoding='utf-8')
    log(f"出力先: {output_dir}")
    return manifest


def _logSelection(spec, selection: Selection, output_dir: Path, log, shown: set):
    record = selection.record
    log(f"[{spec.id}] {spec.kind}: {spec.type}，scale: {spec.scale}，出力先: {output_dir / spec.id}")
    for method in spec.methods:
        rows = record[record['method'] == method.name] if not record.empty else record
        configs = sorted({(int(s), int(c)) for s, c in zip(rows['simulator_id'], rows['config_id'])}) if len(rows) else []
        log(f"  {method.name:<16} シナリオ {len(rows):>4}，{_countLabel(spec)} {int(rows['num_intersections'].sum()) if len(rows) else 0:>5}，"
            f"(simulator, config): {_summarizeConfigs(configs)}")
    fresh = [message for message in selection.warnings if message not in shown]
    for message in fresh:
        log(f"  警告: {message}")
    if len(fresh) < len(selection.warnings):
        log(f"  （上と同じ警告 {len(selection.warnings) - len(fresh)} 件は省略）")
    shown.update(selection.warnings)


def _countLabel(spec) -> str:
    return '交差点' if spec.source == 'metrics' else '学習記録'


def _summarizeConfigs(configs: list, limit: int = 6) -> str:
    if not configs:
        return 'なし'
    text = ', '.join(f"({s}, {c})" for s, c in configs[:limit])
    return text + (f" ほか {len(configs) - limit} 件" if len(configs) > limit else '')


def gitCommit() -> dict:
    def run(*args):
        return subprocess.run(['git', *args], cwd=ROOT_DIR, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {'hash': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain'))}
    except (OSError, subprocess.CalledProcessError):
        return {'hash': None, 'dirty': None}


def buildManifest(report, items: list, inputs: dict, selections: dict, results: dict) -> dict:
    entries = []
    for spec in items:
        record = inputs[spec.id].record
        entries.append({
            'id': spec.id,
            'kind': spec.kind,
            'type': spec.type,
            'status': 'created' if spec.id in results else 'empty',
            'scale': spec.scale,
            'methods': [m.name for m in spec.methods],
            'metrics': spec.metrics,
            'options': spec.options,
            'files': results.get(spec.id, []),
            'warnings': selections[spec.id].warnings,
            'num_intersections': {
                m.name: int(record.loc[record['method'] == m.name, 'num_intersections'].sum()) if not record.empty else 0
                for m in spec.methods
            },
            'results': json.loads(record.to_json(orient='records')) if not record.empty else [],
        })
    return {
        'report': report.name,
        'source': str(report.source.relative_to(ROOT_DIR)) if report.source and report.source.is_relative_to(ROOT_DIR) else None,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'commit': gitCommit(),
        'items': entries,
    }


def buildIndex(manifest: dict) -> str:
    commit = manifest['commit']
    lines = [
        f"# {manifest['report']}",
        '',
        f"- 作成: {manifest['created_at']}",
        f"- コミット: {commit['hash']}{'（未コミットの変更あり）' if commit['dirty'] else ''}",
        f"- レポート: {manifest['source']}",
        '',
    ]
    for item in manifest['items']:
        lines += [f"## {item['id']}（{item['type']}）", '']
        counts = '，'.join(f"{name} {count}" for name, count in item['num_intersections'].items())
        lines += [f"交差点の数: {counts}", '']
        for message in item['warnings']:
            lines += [f"> 警告: {message}", '']
        if item['status'] == 'empty':
            lines += ['当てはまる結果がないので作っていません。', '']
            continue
        for path in item['files']:
            if path.endswith('.png'):
                lines += [f"![{path}]({path})", '']
            else:
                lines += [f"- [{path}]({path})"]
        lines.append('')
    return '\n'.join(lines)
