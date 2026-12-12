"""一覧表の行から，時系列を読み込んで要約値にする。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from analysis.metrics import summarizeTimeSeries

SCENARIO_COLUMNS = ['method', 'layout', 'inflow', 'simulator_id', 'config_id', 'intersection']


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
