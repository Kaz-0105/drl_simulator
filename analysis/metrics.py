"""指標の定義（列名・単位・良い向き・ラベル）と，時系列から要約値を出す計算。

「良い向き」（better）はここだけで決め，1 位の判定・改善率・順位・外れ値で共通に使う。

要約値の計算に使う params:
    delay_type           delay_avg に使う列（delay_avg_<delay_type>）。既定 1
    time_step            1 行あたりの秒数（spillback_events）。loaders が sim.time_step から渡す
    spillback_threshold  spillback とみなす queue_max [m]（spillback_events）
"""
from dataclasses import dataclass
from typing import Callable

import pandas as pd

DEFAULT_PARAMS = {'delay_type': 1}


def _mean(column: str):
    def summarize(ts: pd.DataFrame, params: dict) -> float:
        return ts[column].dropna().mean()
    return summarize


def _delayAvg(ts: pd.DataFrame, params: dict) -> float:
    return ts[f"delay_avg_{params['delay_type']}"].dropna().mean()


def _phaseChanges(ts: pd.DataFrame, params: dict) -> float:
    return ts['phase'].diff().fillna(0).ne(0).sum()


def _reward(ts: pd.DataFrame, params: dict) -> float:
    if 'reward' not in ts.columns:
        return float('nan')
    return ts['reward'].fillna(0).sum()


def _spillbackEvents(ts: pd.DataFrame, params: dict) -> float:
    if 'spillback_threshold' not in params:
        raise KeyError("spillback_events には params['spillback_threshold'] が必要です")
    return (ts['queue_max'] > params['spillback_threshold']).sum() * params['time_step']


@dataclass(frozen=True)
class Metric:
    name: str
    label: str
    unit: str
    better: str                                       # 'lower' / 'higher'
    summarize: Callable[[pd.DataFrame, dict], float]  # 交差点 1 つ分の時系列 → 要約値
    short: str = None                                 # 凡例などに使う短い名前（なければ label）

    @property
    def shortLabel(self) -> str:
        return self.short or self.label

    @property
    def axisLabel(self) -> str:
        """軸の名前（単位付き）。"""
        return f"{self.label} [{self.unit}]" if self.unit else self.label


METRICS = {
    metric.name: metric
    for metric in [
        Metric('queue_avg', 'Average Queue Length', 'm', 'lower', _mean('queue_avg'), 'Queue Length'),
        Metric('queue_max', 'Maximum Queue Length', 'm', 'lower', _mean('queue_max'), 'Max. Queue Length'),
        Metric('delay_avg', 'Average Delay', 's', 'lower', _delayAvg, 'Delay'),
        Metric('delay_max', 'Maximum Delay', 's', 'lower', _mean('delay_max'), 'Max. Delay'),
        Metric('speed_avg', 'Average Speed', 'km/h', 'higher', _mean('speed_avg'), 'Speed'),
        Metric('phase_changes', 'Number of Phase Changes', '', 'lower', _phaseChanges, 'Phase Changes'),
        Metric('reward', 'Cumulative Reward', '', 'higher', _reward, 'Reward'),
        Metric('spillback_events', 'Spillback Duration', 's', 'lower', _spillbackEvents, 'Spillback'),
    ]
}


def getMetric(name: str) -> Metric:
    if name not in METRICS:
        raise KeyError(f"指標 '{name}' は定義されていません（{', '.join(METRICS)}）")
    return METRICS[name]


def summarizeTimeSeries(ts: pd.DataFrame, metric_names: list, params: dict = None) -> dict:
    """交差点 1 つ分の時系列から，指標ごとの要約値を返す。"""
    params = {**DEFAULT_PARAMS, **(params or {})}
    return {name: getMetric(name).summarize(ts, params) for name in metric_names}
