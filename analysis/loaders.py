"""一覧表の行から，結果のファイルを読み込む。

    loadScenarioValues  交差点ごとの要約値（requires: summary）
    loadSeries          時系列などをそのまま縦に積んだもの（requires: time_series / phase_series / road_series / calc_time / session）
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from analysis.metrics import summarizeTimeSeries

SCENARIO_COLUMNS = ['method', 'layout', 'inflow', 'simulator_id', 'config_id', 'intersection']
SESSION_COLUMNS = ['method', 'simulator_id', 'config_id']


def readTimeSeries(path) -> pd.DataFrame:
    """交差点 1 つ分の時系列（performance_metrics.csv）を読む。"""
    return pd.read_csv(Path(path) / 'performance_metrics.csv')


def loadScenarioValues(selected: pd.DataFrame, metric_names: list, params: dict = None, jobs: int = 8) -> pd.DataFrame:
    """選んだ行（交差点ごと）の要約値を，1 行 1 交差点の整然データにして返す。

    Args:
        selected: methods.selectMethods で選んだ行（`method` 列がある）
        metric_names: 指標の名前（analysis.metrics.METRICS のキー）
        params: 指標の計算に使う値（delay_type など）。time_step は行の sim.time_step を使う
        jobs: CSV を並列に読むスレッド数
    """
    params = params or {}

    def summarizeRow(row) -> dict:
        row_params = dict(params)
        if 'sim.time_step' in row and pd.notna(row['sim.time_step']):
            row_params.setdefault('time_step', row['sim.time_step'])
        values = summarizeTimeSeries(readTimeSeries(row['path']), metric_names, row_params)
        return {**{key: row[key] for key in SCENARIO_COLUMNS}, **values}

    rows = [row for _, row in selected.iterrows()]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        records = list(executor.map(summarizeRow, rows))

    values = pd.DataFrame(records, columns=SCENARIO_COLUMNS + list(metric_names))
    if 'method' in selected and isinstance(selected['method'].dtype, pd.CategoricalDtype):
        values['method'] = pd.Categorical(values['method'], dtype=selected['method'].dtype)
    return values


def _withMethodOrder(df: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    if 'method' in selected and isinstance(selected['method'].dtype, pd.CategoricalDtype):
        df['method'] = pd.Categorical(df['method'], dtype=selected['method'].dtype)
    return df


def _timeStep(row):
    value = row.get('sim.time_step') if hasattr(row, 'get') else None
    return value if value is not None and pd.notna(value) else None


def _readIntersection(row, requires: str) -> list:
    """交差点 1 つ分の結果から，requires のファイルを読んで DataFrame のリストを返す（ファイルがなければ空）。"""
    path = Path(row['path'])
    keys = {key: row[key] for key in SCENARIO_COLUMNS}
    keys['time_step'] = _timeStep(row)
    if requires == 'time_series':
        base = readTimeSeries(path)
        for road_dir in sorted(path.glob('road_*'), key=lambda p: int(p.name.split('_')[1])):
            csv = road_dir / 'performance_metrics.csv'
            if csv.exists():
                road = int(road_dir.name.split('_')[1])
                road_df = pd.read_csv(csv).drop(columns=['time'], errors='ignore').add_suffix(f'_road{road}')
                base = pd.concat([base.reset_index(drop=True), road_df.reset_index(drop=True)], axis=1)
        frames = [base]
    elif requires == 'phase_series':
        phases = pd.read_csv(path / 'performance_metrics.csv', usecols=lambda c: c in ('time', 'phase'))
        frames = [phases] if 'phase' in phases else []
    elif requires == 'road_series':
        frames = []
        for road_dir in sorted(path.glob('road_*'), key=lambda p: int(p.name.split('_')[1])):
            csv = road_dir / 'performance_metrics.csv'
            if csv.exists():
                frames.append(pd.read_csv(csv).assign(road=int(road_dir.name.split('_')[1])))
    elif requires == 'calc_time':
        csv = path / 'calc_time.csv'
        frames = [pd.read_csv(csv).rename(columns={'value': 'calc_time'})] if csv.exists() else []
    else:
        raise ValueError(f"読み込むデータの種類 '{requires}' には対応していません")
    result = []
    for df in frames:
        front = ['road'] if 'road' in df.columns else []
        df = df[front + [c for c in df.columns if c not in front]]
        result.append(pd.concat([pd.DataFrame({k: [v] * len(df) for k, v in keys.items()}), df.reset_index(drop=True)], axis=1))
    return result


def _readSession(row, layouts=None, inflows=None) -> list:
    df = pd.read_csv(Path(row['path']) / 'session' / 'session.csv')
    if layouts is not None:
        df = df[df['layout'].isin(layouts)]
    if inflows is not None:
        df = df[df['inflow'].isin(inflows)]
    keys = pd.DataFrame({key: [row[key]] * len(df) for key in SESSION_COLUMNS})
    return [pd.concat([keys, df.reset_index(drop=True)], axis=1)]


def loadSeries(selected: pd.DataFrame, requires: str, layouts: list = None, inflows: list = None,
               jobs: int = 8) -> pd.DataFrame:
    """選んだ行のファイルを読み，縦に積んで返す。

    requires:
        time_series   intersection_*/performance_metrics.csv（交差点ごとの時系列）
        phase_series  同じ CSV の time と phase だけ（phase のない結果は飛ばす）
        road_series   intersection_*/road_*/performance_metrics.csv（道路ごと。road 列を足す）
        calc_time     intersection_*/calc_time.csv（value 列を calc_time にする。ファイルがなければ飛ばす）
        session       drl/simulator_*/config_*/session/session.csv（学習の記録。layouts・inflows で絞る）

    交差点の結果には SCENARIO_COLUMNS と time_step（sim.time_step）を，学習記録には SESSION_COLUMNS を前に付ける。
    """
    rows = [row for _, row in selected.iterrows()]
    if requires == 'session':
        def read(row):
            return _readSession(row, layouts, inflows)
        key_columns = SESSION_COLUMNS
    else:
        def read(row):
            return _readIntersection(row, requires)
        key_columns = SCENARIO_COLUMNS + ['time_step']

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        frames = [df for result in executor.map(read, rows) for df in result]
    frames = [df for df in frames if not df.empty]
    if not frames:
        return pd.DataFrame(columns=key_columns)
    return _withMethodOrder(pd.concat(frames, ignore_index=True), selected)


def findLayoutDir(layout: str, layout_root: Path = None) -> Path:
    """layout/<グループ>/<layout>/ を名前で探す。"""
    from analysis import ROOT_DIR
    layout_root = Path(layout_root or ROOT_DIR / 'layout')
    found = [p for p in layout_root.glob(f"*/{layout}") if p.is_dir()]
    if not found:
        raise FileNotFoundError(f"レイアウト '{layout}' が {layout_root} にありません")
    return found[0]


def readIntersectionNames(layout: str, layout_root: Path = None) -> dict:
    """{交差点番号: 名前}（layout/<グループ>/<layout>/intersections.csv の name）。"""
    intersections = pd.read_csv(findLayoutDir(layout, layout_root) / 'intersections.csv', encoding='utf-8-sig')
    return dict(zip(intersections['id'].astype(int), intersections['name'].astype(str)))
