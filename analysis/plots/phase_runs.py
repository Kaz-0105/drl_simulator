"""帯グラフと分布に共通のフェーズ区間の抽出。"""
import pandas as pd

from analysis.loaders import SCENARIO_COLUMNS


def phaseRuns(series: pd.DataFrame) -> pd.DataFrame:
    """各記録を [time, time + time_step) とみなす。欠測をまたぐ区間や切り替えは作らない。"""
    df = series.dropna(subset=['time', 'phase']).sort_values(SCENARIO_COLUMNS + ['time'])
    if df['time_step'].isna().any() or (df['time_step'] <= 0).any():
        raise ValueError('フェーズの継続時間には正の sim.time_step が必要です')
    previous = df.groupby(SCENARIO_COLUMNS, observed=True, sort=False)[['time', 'phase']].shift()
    adjacent = (df['time'] - previous['time']).eq(df['time_step'])
    different = df['phase'].ne(previous['phase'])
    run = (~adjacent | different).cumsum()
    df['changed'] = adjacent & different
    runs = df.groupby(run, sort=False).agg({
        **{key: 'first' for key in SCENARIO_COLUMNS},
        'phase': 'first', 'time': 'first', 'time_step': 'sum', 'changed': 'first',
    })
    runs['phase'] = runs['phase'].astype(int)
    return runs.rename(columns={'time': 'start', 'time_step': 'duration'}).reset_index(drop=True)
