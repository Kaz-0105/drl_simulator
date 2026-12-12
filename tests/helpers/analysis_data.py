"""分析（analysis/）のテスト用に，小さな偽の data/ ディレクトリを作る。

実際の data/performance_metrics と同じ構造:

    performance_metrics/<layout>/<inflow>/simulator_<n>/config.yaml
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/config.yaml
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/intersection_<i>/performance_metrics.csv
"""
from pathlib import Path

import pandas as pd
import yaml

SIMULATOR_CONFIG = {'num_red_steps': 1, 'seed': 1, 'simulation_time': 500, 'time_step': 2}

DRL_COMMON = {
    'duration_steps': 5,
    'reward': {'type': 'waiting_vehicles', 'common': {'gamma': 0.8}},
}


def drlConfig(micro: bool, num_phases: int, **extra) -> dict:
    config = {
        **DRL_COMMON,
        'num_phases': num_phases,
        'state': {'vehicle': {'position': micro, 'speed': micro, 'route': micro, 'max_num': 10}},
    }
    config.update(extra)
    return config


def mpcConfig(num_phases: int, weight: float) -> dict:
    return {
        'horizon': 5,
        'phases': {'4-road': num_phases},
        'objective_function': {'type': 'waiting_vehicles', 'signal_change': {'type': 'global', 'weight': weight}},
    }


def scootConfig() -> dict:
    return {'stages': [1, 2], 'limits': {'cycle': {'max': 60, 'min': 20}}}


def timeSeries(base: float, num_rows: int = 10, phases=None, reward: bool = False) -> pd.DataFrame:
    """値が base を中心に動く，交差点 1 つ分の時系列。"""
    times = list(range(1, 2 * num_rows, 2))
    df = pd.DataFrame({
        'time': times,
        'queue_avg': [base + i for i in range(num_rows)],
        'queue_max': [2 * base + i for i in range(num_rows)],
        'delay_avg_1': [base / 2 + i for i in range(num_rows)],
        'delay_max': [3 * base + i for i in range(num_rows)],
        'speed_avg': [50 - base - i for i in range(num_rows)],
        'outflow': [1.0] * num_rows,
        'phase': phases if phases is not None else [0] * num_rows,
    })
    if reward:
        rewards = [float(i) for i in range(num_rows)]
        rewards[0] = None
        df['reward'] = rewards
    return df


def writeYaml(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f)


def writeResult(data_dir: Path, layout: str, inflow: str, simulator_id: int, method: str, config_id: int,
                method_config: dict, series: dict, simulator_config: dict = None):
    """1 つの config_* に，交差点ごとの時系列（series: {交差点番号: DataFrame}）を書く。"""
    simulator_dir = data_dir / 'performance_metrics' / layout / inflow / f"simulator_{simulator_id}"
    writeYaml(simulator_dir / 'config.yaml', simulator_config or SIMULATOR_CONFIG)
    config_dir = simulator_dir / method / f"config_{config_id}"
    writeYaml(config_dir / 'config.yaml', method_config)
    for intersection_id, df in series.items():
        intersection_dir = config_dir / f"intersection_{intersection_id}"
        intersection_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(intersection_dir / 'performance_metrics.csv', index=False)
    return config_dir


def buildFakeData(data_dir: Path) -> Path:
    """2 レイアウト × 2 流入 × 4 手法（scoot, mpc_4, drl_proposed, drl_macro）× 2 交差点。

    値は「手法・レイアウト・流入・交差点」から決まり，手で計算できるようにしてある:
      base = 手法の値 + 流入の値 + レイアウトの値 + 交差点番号
    """
    method_base = {'scoot': 10, 'mpc': 8, 'drl_proposed': 4, 'drl_macro': 6}
    inflow_base = {'balanced_500': 0, 'balanced_800': 20}
    layout_base = {'7-4-1': 0, '7-4-1-sb': 1}
    for layout, layout_value in layout_base.items():
        for inflow, inflow_value in inflow_base.items():
            def series(method, reward=False):
                return {
                    i: timeSeries(method_base[method] + inflow_value + layout_value + i,
                                  phases=[0, 0, 1, 1, 2, 2, 2, 0, 0, 1], reward=reward)
                    for i in (1, 2)
                }
            writeResult(data_dir, layout, inflow, 1, 'scoot', 1, scootConfig(), series('scoot'))
            writeResult(data_dir, layout, inflow, 1, 'mpc', 1, mpcConfig(4, 12), series('mpc'))
            writeResult(data_dir, layout, inflow, 1, 'drl', 1, drlConfig(True, 17), series('drl_proposed', reward=True))
            writeResult(data_dir, layout, inflow, 1, 'drl', 2, drlConfig(False, 17), series('drl_macro', reward=True))
    return data_dir
