"""レポートの図・表を確かめるための偽の data/ を作る。

レポートの図・表ごとに，使う手法 × レイアウト × 流入の結果を作る。設定（config.yaml）は手法の where
（共通の where・where_for を重ねたもの）から逆に作るので，レポートを書き換えても偽のデータは直さなくてよい。
値はそれらしい形（流入が多いほど待ち行列が長い，学習で報酬が上がる，など）の乱数で，手法ごとに差を付けてある。
実験の結果とは関係ない。

    uv run python -m analysis mock                       # すべてのレポートを偽のデータで作る
    uv run python -m analysis mock single_7-4-1 drl_training

出力: data/analysis/mock/（data/ と reports/<レポート>/，すべての図を並べた index.md）
"""
import json
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis import DATA_DIR
from analysis.methods import matchWhere

MOCK_DIR = DATA_DIR / 'analysis' / 'mock'
DEFAULT_LAYOUTS = ['7-4-1']   # レポートでレイアウトを決めていないとき
DEFAULT_INFLOWS = ['balanced_500', 'balanced_600', 'balanced_700', 'balanced_800', 'main-minor', 'unbalanced']
DEFAULT_SIMULATOR = {'seed': 1, 'simulation_time': 500, 'time_step': 2, 'num_red_steps': 1}
SKIP_KEYS = {'source', 'layout', 'inflow', 'intersection', 'simulator_id', 'config_id', 'path'}
NUM_ROADS = 4

# 手法ごとの「悪さ」（待ち行列などに掛ける）。ないものは名前から決める
METHOD_FACTORS = {
    'scoot': 1.2, 'scoot_legacy': 1.25, 'scoot_old': 1.3, 'max_pressure': 1.1,
    'mpc_4': 1.05, 'mpc_8': 1.0, 'mpc_17': 0.95,
    'drl_macro': 1.0, 'drl_4phase': 0.95, 'drl_proposed': 0.85,
}


def _seed(*parts) -> int:
    return zlib.crc32('/'.join(str(p) for p in parts).encode())


def _methodFactor(name: str) -> float:
    if name in METHOD_FACTORS:
        return METHOD_FACTORS[name]
    return 0.85 + (_seed(name) % 40) / 100


def _inflowVolume(inflow: str) -> float:
    """流入名 → 1 方向あたりの流入量 [veh/h] の目安（balanced_800 → 800，名前に数字がなければ 700）。"""
    number = inflow.rsplit('_', 1)[-1]
    return float(number) if number.isdigit() and int(number) >= 100 else 700.0


def numIntersections(layout: str) -> int:
    """layout/ の intersections.csv の行数。レイアウトがなければ名前の先頭の数。"""
    from analysis.loaders import findLayoutDir
    try:
        return len(pd.read_csv(findLayoutDir(layout) / 'intersections.csv', encoding='utf-8-sig'))
    except FileNotFoundError:
        head = layout.split('-')[0]
        return int(head) if head.isdigit() else 1


# --- 条件 → 設定 ---

def _pick(value):
    """条件の値 → 設定に書く値（{in: [...]} なら最初，{exists: true} なら仮の値，{exists: false} なら書かない）。"""
    if isinstance(value, dict) and set(value) == {'in'}:
        return value['in'][0]
    if isinstance(value, dict) and set(value) == {'exists'}:
        return 'mock' if value['exists'] else _OMIT
    return value


_OMIT = object()


def configFromWhere(where: dict, prefix: str) -> dict:
    """where の `<prefix>.a.b: 値` を，入れ子の設定 {a: {b: 値}} にする。"""
    config = {}
    for key, value in where.items():
        if not key.startswith(prefix + '.'):
            continue
        value = _pick(value)
        if value is _OMIT:
            continue
        parts = key[len(prefix) + 1:].split('.')
        node = config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return config


def _flat(config: dict, prefix: str) -> dict:
    from analysis.catalog import flattenConfig
    return flattenConfig(config, prefix)


# --- 作る結果の一覧 ---

@dataclass
class Entry:
    """結果 1 件（交差点の結果なら 1 つの config_*，学習記録なら 1 回の学習）。"""
    source: str
    method: str                    # 最初に作ったときの手法の名前（値の差を付けるのに使う）
    control_method: str
    simulator: dict
    config: dict
    layout: str = None
    inflow: str = None
    roads: bool = False            # road_*/performance_metrics.csv を書くか
    session_layouts: list = field(default_factory=list)
    session_inflows: list = field(default_factory=list)

    def row(self) -> dict:
        """一覧表の 1 行と同じ形（条件と比べるため）。"""
        return {
            'source': self.source, 'layout': self.layout, 'inflow': self.inflow, 'control_method': self.control_method,
            **_flat(self.simulator, 'sim'), **_flat(self.config, 'cfg'),
        }


def _matches(entry: Entry, where: dict) -> bool:
    row = pd.DataFrame([entry.row()])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # 列がない = 当てはまらない
        return bool(matchWhere(row, {k: v for k, v in where.items() if k not in SKIP_KEYS}).iloc[0])


def _controlMethod(where: dict) -> str:
    value = _pick(where.get('control_method', 'unknown'))
    return 'unknown' if value is _OMIT else value


def planEntries(reports: list, limit: int = None) -> list:
    """レポートの図・表が使う結果の一覧を作る。

    limit: レイアウト・流入をそれぞれ先頭の limit 個だけにする（テストで速くするため）
    """
    requirements = []   # (条件, 手法の名前, spec, layout, inflow)
    for report in reports:
        for spec in report.items:
            layouts = list(spec.layouts or DEFAULT_LAYOUTS)[:limit]
            inflows = list(spec.inflows or DEFAULT_INFLOWS)[:limit]
            common = {k: v for k, v in spec.where.items() if k not in SKIP_KEYS}
            for method in spec.methods:
                control_method = _controlMethod({**common, **method.where})
                where = {**common, **spec.where_for.get(control_method, {}), **method.where}
                if spec.source == 'drl_session':
                    if control_method == 'drl':
                        requirements.append((where, method.name, spec, layouts, inflows))
                    continue
                for layout in layouts:
                    for inflow in inflows:
                        requirements.append((where, method.name, spec, [layout], [inflow]))

    # 条件の多いものから作り，少ないものは作ったものを使い回す（1 つのシナリオに複数の結果が当てはまらないように）
    requirements.sort(key=lambda item: -len(item[0]))
    entries = []
    for where, method_name, spec, layouts, inflows in requirements:
        source = spec.source
        layout, inflow = (layouts[0], inflows[0]) if source == 'metrics' else (None, None)
        found = next((
            e for e in entries
            if e.source == source and e.layout == layout and e.inflow == inflow and _matches(e, where)
        ), None)
        if found is None:
            simulator = {**DEFAULT_SIMULATOR, **configFromWhere(where, 'sim')}
            if source == 'drl_session':
                simulator = {k: v for k, v in simulator.items() if k in ('time_step', 'num_red_steps')} | configFromWhere(where, 'sim')
            found = Entry(source, method_name, _controlMethod(where), simulator, configFromWhere(where, 'cfg'), layout, inflow)
            entries.append(found)
        if spec.scale in ('road', 'lane'):
            found.roads = True
        if source == 'drl_session':
            found.session_layouts = list(dict.fromkeys(found.session_layouts + layouts))
            found.session_inflows = list(dict.fromkeys(found.session_inflows + inflows))
    return entries


# --- 値 ---

def _numPhases(entry: Entry) -> int:
    for value in (entry.config.get('num_phases'), (entry.config.get('phases') or {}).get('4-road')):
        if isinstance(value, int) and value > 0:
            return value
    return 4


def intersectionSeries(entry: Entry, intersection: int, num_intersections: int) -> pd.DataFrame:
    """交差点 1 つ分の時系列（performance_metrics.csv）。"""
    rng = np.random.default_rng(_seed(entry.layout, entry.inflow, entry.method, entry.control_method, intersection))
    time_step = entry.simulator.get('time_step', 2)
    num_rows = int(entry.simulator.get('simulation_time', 500) // time_step)
    time = np.arange(1, num_rows + 1) * time_step

    load = _inflowVolume(entry.inflow) / 800
    # 交差点ごとの難しさは手法によらず決め，手法ごとのばらつきを少し足す（悪化するシナリオもできるように）
    difficulty = 0.7 + 0.6 * np.random.default_rng(_seed(entry.layout, intersection)).random()
    level = 40 * load ** 1.5 * difficulty * _methodFactor(entry.method) * rng.uniform(0.85, 1.15)
    ramp = 1 - np.exp(-time / 120)
    wave = 1 + 0.15 * np.sin(time / 45 + rng.uniform(0, 6))
    queue = np.clip(level * ramp * wave + rng.normal(0, level * 0.08, num_rows), 0, None)

    num_phases = _numPhases(entry)
    weights = 1 / np.arange(1, num_phases + 1) ** 0.8
    durations = rng.integers(3, 8, size=num_rows)
    phases = np.repeat(rng.choice(np.arange(1, num_phases + 1), size=num_rows, p=weights / weights.sum()), durations)[:num_rows]
    phases[np.r_[False, phases[1:] != phases[:-1]]] = 0   # 切り替えの直後は全赤

    df = pd.DataFrame({
        'time': time,
        'queue_avg': queue,
        'queue_max': queue * rng.uniform(1.6, 2.2) + rng.normal(0, 2, num_rows).clip(0),
        'delay_avg_1': queue * 0.9 + rng.normal(0, 1, num_rows),
        'delay_avg_2': queue * 1.1 + rng.normal(0, 1, num_rows),
        'delay_max': queue * 2.5 + rng.normal(0, 3, num_rows).clip(0),
        'speed_avg': np.clip(45 - queue * 0.5 + rng.normal(0, 1.5, num_rows), 3, None),
        # 青の間に 1 秒あたり 0.6 台ほど（800 veh/h で約 2000 veh/h）
        'outflow': rng.poisson(load * 0.6 * time_step * (phases > 0) * rng.uniform(0.7, 1.3), num_rows),
        'phase': phases,
    })
    if entry.control_method == 'drl':
        reward = -queue / 10 + rng.normal(0, 0.3, num_rows)
        reward[0] = np.nan
        df['reward'] = reward
    return df


def roadSeries(intersection_df: pd.DataFrame, entry: Entry, intersection: int, road: int) -> pd.DataFrame:
    """道路 1 本分の時系列（road_<r>/performance_metrics.csv）。"""
    rng = np.random.default_rng(_seed(entry.layout, entry.inflow, entry.method, intersection, road))
    share = rng.uniform(0.6, 1.4)
    queue = intersection_df['queue_avg'].to_numpy() * share
    num_rows = len(queue)
    return pd.DataFrame({
        'time': intersection_df['time'],
        'queue_main': queue * 1.1 + rng.normal(0, 1, num_rows).clip(0),
        'queue_right': queue * 0.5 + rng.normal(0, 1, num_rows).clip(0),
        'queue_avg': queue,
        'queue_max': intersection_df['queue_max'].to_numpy() * share,
        'delay_avg_1': intersection_df['delay_avg_1'].to_numpy() * share,
        'delay_avg_2': intersection_df['delay_avg_2'].to_numpy() * share,
        'delay_max': intersection_df['delay_max'].to_numpy() * share,
        'speed': np.clip(intersection_df['speed_avg'].to_numpy() / share, 3, None),
    })


def calcTimeSeries(entry: Entry, intersection: int, num_rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(_seed('calc', entry.layout, entry.inflow, entry.method, intersection))
    scale = 0.02 * _numPhases(entry) if entry.control_method == 'mpc' else 0.005
    return pd.DataFrame({'time': np.arange(1, num_rows + 1) * 2, 'value': rng.lognormal(np.log(scale), 0.4, num_rows)})


def sessionRecord(entry: Entry, episodes_per_scenario: int) -> pd.DataFrame:
    """学習の記録（session.csv）。レイアウト × 流入を順に学習し，報酬は上がっていく。"""
    rng = np.random.default_rng(_seed('session', entry.method, json.dumps(entry.config, sort_keys=True, default=str)))
    rows = []
    for layout in entry.session_layouts:
        for inflow in entry.session_inflows:
            load = _inflowVolume(inflow) / 800
            final = -300 * load ** 1.5 * _methodFactor(entry.method)
            for relative in range(1, episodes_per_scenario + 1):
                episode = len(rows) + 1
                reward = final * (1 + 1.5 * np.exp(-relative / (episodes_per_scenario / 4))) + rng.normal(0, abs(final) * 0.05)
                rows.append({
                    'episode': episode, 'total_reward': reward,
                    'max_queue_length': -reward * 0.5, 'avg_queue_length': -reward * 0.2,
                    'layout': layout, 'inflow': inflow, 'simulation_time': 500, 'seed': episode,
                })
    return pd.DataFrame(rows)


# --- 書き出し ---

def _writeYaml(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def writeEntries(entries: list, data_dir: Path, episodes_per_scenario: int = 40) -> Path:
    """一覧の結果を data_dir（data/ と同じ構造）に書く。"""
    data_dir = Path(data_dir)
    simulator_ids = {}

    def simulatorId(simulator: dict) -> int:
        key = json.dumps(simulator, sort_keys=True, default=str)
        return simulator_ids.setdefault(key, len(simulator_ids) + 1)

    config_counts = {}
    for entry in entries:
        simulator_id = simulatorId(entry.simulator)
        if entry.source == 'drl_session':
            simulator_dir = data_dir / 'drl' / f"simulator_{simulator_id}"
            config_id = config_counts[simulator_dir] = config_counts.get(simulator_dir, 0) + 1
            _writeYaml(simulator_dir / 'config.yaml', entry.simulator)
            config_dir = simulator_dir / f"config_{config_id}"
            _writeYaml(config_dir / 'config.yaml', entry.config)
            (config_dir / 'session').mkdir(parents=True, exist_ok=True)
            sessionRecord(entry, episodes_per_scenario).to_csv(config_dir / 'session' / 'session.csv', index=False)
            continue

        simulator_dir = data_dir / 'performance_metrics' / entry.layout / entry.inflow / f"simulator_{simulator_id}"
        method_dir = simulator_dir / entry.control_method
        config_id = config_counts[method_dir] = config_counts.get(method_dir, 0) + 1
        _writeYaml(simulator_dir / 'config.yaml', entry.simulator)
        config_dir = method_dir / f"config_{config_id}"
        _writeYaml(config_dir / 'config.yaml', entry.config)
        num = numIntersections(entry.layout)
        for intersection in range(1, num + 1):
            intersection_dir = config_dir / f"intersection_{intersection}"
            intersection_dir.mkdir(parents=True, exist_ok=True)
            df = intersectionSeries(entry, intersection, num)
            df.to_csv(intersection_dir / 'performance_metrics.csv', index=False)
            if entry.control_method not in ('scoot', 'scoot_legacy'):   # SCOOT は計算時間を保存しない
                calcTimeSeries(entry, intersection, len(df)).to_csv(intersection_dir / 'calc_time.csv', index=False)
            if entry.roads:
                for road in range(1, NUM_ROADS + 1):
                    road_dir = intersection_dir / f"road_{road}"
                    road_dir.mkdir(exist_ok=True)
                    roadSeries(df, entry, intersection, road).to_csv(road_dir / 'performance_metrics.csv', index=False)
    return data_dir


def buildMockData(reports: list, data_dir: Path, limit: int = None, episodes_per_scenario: int = 40) -> Path:
    """レポートの図・表が使う偽の結果を data_dir に作る。"""
    return writeEntries(planEntries(reports, limit), data_dir, episodes_per_scenario)


def writeGallery(manifests: dict, output_dir: Path) -> Path:
    """レポートごとの図を 1 ページに並べた index.md（VS Code のプレビューで見る）。"""
    lines = ['# 偽のデータで作った図', '', '値は乱数で，実験の結果とは関係ありません（analysis/mock.py）。', '']
    for name, manifest in manifests.items():
        lines += [f"## {name}", '', f"[{name}/index.md]({name}/index.md)", '']
        for item in manifest['items']:
            lines += [f"### {item['id']}（{item['type']}）", '']
            for message in item['warnings']:
                lines += [f"> 警告: {message}", '']
            if item['status'] == 'empty':
                lines += ['当てはまる結果がないので作っていません。', '']
            for path in item['files']:
                if path.endswith('.png'):
                    lines += [f"![{path}]({name}/{path})", '']
                elif not path.endswith('data.csv'):
                    lines += [f"- [{path}]({name}/{path})"]
            lines.append('')
    path = Path(output_dir) / 'index.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path
