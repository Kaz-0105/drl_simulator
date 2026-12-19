"""分析（analysis/）のテスト用に，小さな偽の data/ ディレクトリを作る。

実際の data/performance_metrics と同じ構造:

    performance_metrics/<layout>/<inflow>/simulator_<n>/config.yaml
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/config.yaml
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/intersection_<i>/performance_metrics.csv
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/intersection_<i>/calc_time.csv
    performance_metrics/<layout>/<inflow>/simulator_<n>/<method>/config_<k>/intersection_<i>/road_<r>/performance_metrics.csv

DRL の学習記録（data/drl）は writeSession で別に作る（buildFakeData には入れない）:

    drl/simulator_<n>/config.yaml
    drl/simulator_<n>/config_<k>/config.yaml
    drl/simulator_<n>/config_<k>/session/session.csv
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


def roadSeries(base: float, road: int, num_rows: int = 10) -> pd.DataFrame:
    """道路 1 本分の時系列（road_<r>/performance_metrics.csv）。車線ごとの待ち行列は queue_main と queue_right。"""
    times = list(range(1, 2 * num_rows, 2))
    return pd.DataFrame({
        'time': times,
        'queue_main': [base + road + i for i in range(num_rows)],
        'queue_right': [base / 2 + i for i in range(num_rows)],
        'queue_avg': [base + road / 2 + i for i in range(num_rows)],
        'queue_max': [2 * base + road + i for i in range(num_rows)],
        'delay_avg_1': [base / 2 + road + i for i in range(num_rows)],
        'delay_max': [3 * base + road + i for i in range(num_rows)],
        'speed': [50 - base - road - i for i in range(num_rows)],
    })


def calcTime(base: float, num_rows: int = 10) -> pd.DataFrame:
    """制御 1 回ごとの計算時間（calc_time.csv）。"""
    return pd.DataFrame({'time': list(range(1, 2 * num_rows, 2)), 'value': [base / 100 + i / 100 for i in range(num_rows)]})


def writeYaml(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f)


def writeResult(data_dir: Path, layout: str, inflow: str, simulator_id: int, method: str, config_id: int,
                method_config: dict, series: dict, simulator_config: dict = None,
                roads: dict = None, calc_times: dict = None):
    """1 つの config_* に，交差点ごとの時系列（series: {交差点番号: DataFrame}）を書く。

    roads: {交差点番号: {道路番号: DataFrame}}，calc_times: {交差点番号: DataFrame}（どちらも任意）
    """
    simulator_dir = data_dir / 'performance_metrics' / layout / inflow / f"simulator_{simulator_id}"
    writeYaml(simulator_dir / 'config.yaml', simulator_config or SIMULATOR_CONFIG)
    config_dir = simulator_dir / method / f"config_{config_id}"
    writeYaml(config_dir / 'config.yaml', method_config)
    for intersection_id, df in series.items():
        intersection_dir = config_dir / f"intersection_{intersection_id}"
        intersection_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(intersection_dir / 'performance_metrics.csv', index=False)
        for road_id, road_df in ((roads or {}).get(intersection_id) or {}).items():
            road_dir = intersection_dir / f"road_{road_id}"
            road_dir.mkdir(parents=True, exist_ok=True)
            road_df.to_csv(road_dir / 'performance_metrics.csv', index=False)
        if calc_times and intersection_id in calc_times:
            calc_times[intersection_id].to_csv(intersection_dir / 'calc_time.csv', index=False)
    return config_dir


SESSION_SIMULATOR_CONFIG = {'num_red_steps': 1, 'time_step': 2}


def sessionRecord(base: float, layouts: list, inflows: list, episodes_per_scenario: int = 3) -> pd.DataFrame:
    """学習の記録（session.csv）。レイアウト × 流入を順に episodes_per_scenario 回ずつ学習した形。

    total_reward は base + エピソード番号（1 始まり）。
    """
    rows = []
    for layout in layouts:
        for inflow in inflows:
            for _ in range(episodes_per_scenario):
                episode = len(rows) + 1
                rows.append({
                    'episode': episode, 'total_reward': base + episode, 'max_queue_length': 100.0,
                    'avg_queue_length': 50.0, 'layout': layout, 'inflow': inflow, 'simulation_time': 500, 'seed': episode,
                })
    return pd.DataFrame(rows)


def writeSession(data_dir: Path, simulator_id: int, config_id: int, method_config: dict, session: pd.DataFrame,
                 simulator_config: dict = None):
    """data/drl/simulator_<n>/config_<k>/session/session.csv を書く。"""
    simulator_dir = Path(data_dir) / 'drl' / f"simulator_{simulator_id}"
    writeYaml(simulator_dir / 'config.yaml', simulator_config or SESSION_SIMULATOR_CONFIG)
    config_dir = simulator_dir / f"config_{config_id}"
    writeYaml(config_dir / 'config.yaml', method_config)
    (config_dir / 'session').mkdir(parents=True, exist_ok=True)
    session.to_csv(config_dir / 'session' / 'session.csv', index=False)
    return config_dir


def buildFakeSessions(data_dir: Path) -> Path:
    """drl_proposed（config_1，base 10）と drl_macro（config_2，base 0）の学習記録。

    どちらも 2 レイアウト × 2 流入 × 3 エピソード = 12 エピソード。
    """
    layouts, inflows = ['7-4-1', '7-4-1-sb'], ['balanced_500', 'balanced_800']
    writeSession(data_dir, 1, 1, drlConfig(True, 17), sessionRecord(10, layouts, inflows))
    writeSession(data_dir, 1, 2, drlConfig(False, 17), sessionRecord(0, layouts, inflows))
    return data_dir


def buildFakeData(data_dir: Path) -> Path:
    """2 レイアウト × 2 流入 × 4 手法（scoot, mpc_4, drl_proposed, drl_macro）× 2 交差点（各 2 道路）。

    値は「手法・レイアウト・流入・交差点」から決まり，手で計算できるようにしてある:
      base = 手法の値 + 流入の値 + レイアウトの値 + 交差点番号
    """
    method_base = {'scoot': 10, 'mpc': 8, 'drl_proposed': 4, 'drl_macro': 6}
    inflow_base = {'balanced_500': 0, 'balanced_800': 20}
    layout_base = {'7-4-1': 0, '7-4-1-sb': 1}
    for layout, layout_value in layout_base.items():
        for inflow, inflow_value in inflow_base.items():
            def base(method, i):
                return method_base[method] + inflow_value + layout_value + i

            def write(control_method, config_id, method_config, method, reward=False, calc_time=True):
                writeResult(
                    data_dir, layout, inflow, 1, control_method, config_id, method_config,
                    series={i: timeSeries(base(method, i), phases=[0, 0, 1, 1, 2, 2, 2, 0, 0, 1], reward=reward)
                            for i in (1, 2)},
                    roads={i: {r: roadSeries(base(method, i), r) for r in (1, 2)} for i in (1, 2)},
                    calc_times={i: calcTime(base(method, i)) for i in (1, 2)} if calc_time else None,
                )
            write('scoot', 1, scootConfig(), 'scoot', calc_time=False)   # SCOOT は計算時間を保存しない
            write('mpc', 1, mpcConfig(4, 12), 'mpc')
            write('drl', 1, drlConfig(True, 17), 'drl_proposed', reward=True)
            write('drl', 2, drlConfig(False, 17), 'drl_macro', reward=True)
    return data_dir
