"""Max-Pressure 制御の計算（MaxPressureController・Vissim に依存しない関数）。

Varaiya (2013) の Max-Pressure:
    移動 (i, j) の圧力   w_ij = x_ij - sum_k r_jk * x_jk
    フェーズ p の圧力    P_p  = sum_{(i, j) in p} w_ij
    各判断時点で P_p が最大のフェーズを選ぶ。

x は進路ごとの車両数，r は流出先の道路の右左折率。飽和交通流率はすべての移動で等しいとみなす。
MaxPressureController は道路から車両データを集めてここに渡すだけにする。
テストは tests/unit/controllers/test_max_pressure.py。
"""
from collections.abc import Iterable


def count_route_vehicles(route_ids: Iterable[int], turn_ratios: dict[int, float]) -> dict[int, float]:
    """道路上の車両を進路（route_id）ごとに数える。

    route_id が 0（まだ経路決定点を通っていない）の車両は，右左折率で各進路に按分する。
    """
    route_counts = {route_id: 0.0 for route_id in turn_ratios}
    num_undecided = 0
    for route_id in route_ids:
        route_id = int(route_id)
        if route_id == 0:
            num_undecided += 1
        else:
            route_counts[route_id] += 1.0

    if num_undecided > 0:
        total_ratio = sum(turn_ratios.values())
        for route_id, ratio in turn_ratios.items():
            route_counts[route_id] += num_undecided * ratio / total_ratio
    return route_counts


def downstream_load(route_counts: dict[int, float], turn_ratios: dict[int, float]) -> float:
    """流出先の道路の混み具合 sum_k r_jk * x_jk（r は右左折率を合計 1 に正規化したもの）。"""
    total_ratio = sum(turn_ratios.values())
    return sum(ratio / total_ratio * route_counts[route_id] for route_id, ratio in turn_ratios.items())


def movement_of_signal_group(signal_group_id: int, num_roads: int) -> tuple[int, int]:
    """信号グループ ID を（流入道路の order, 進路 ID）に直す。"""
    road_order_id = (signal_group_id - 1) // (num_roads - 1) + 1
    route_id = (signal_group_id - 1) % (num_roads - 1) + 1
    return road_order_id, route_id


def output_road_order(input_order_id: int, route_id: int, num_roads: int) -> int:
    """流入道路の order と進路 ID から，流出道路の order を求める。

    VehicleRoutes の定義 route_id = (流出側 order - 流入側 order) % 道路数 の逆。
    """
    return (input_order_id - 1 + route_id) % num_roads + 1


def phase_pressures(phase_map: dict[int, list[int]], movement_pressure_map: dict[tuple[int, int], float],
                    num_roads: int) -> dict[int, float]:
    """フェーズごとに，青になる移動の圧力を足す。phase_map は {phase_id: [signal_group_id, ...]}。"""
    pressures = {}
    for phase_id, signal_group_ids in phase_map.items():
        movements = {movement_of_signal_group(signal_group_id, num_roads) for signal_group_id in signal_group_ids}
        pressures[phase_id] = sum(movement_pressure_map[movement] for movement in sorted(movements))
    return pressures


def select_phase(phase_pressure_map: dict[int, float], current_phase_id: int) -> int:
    """圧力が最大のフェーズを選ぶ。同点なら今のフェーズを続け，それ以外は ID が小さいものを選ぶ。"""
    max_pressure = max(phase_pressure_map.values())
    candidates = [phase_id for phase_id, pressure in phase_pressure_map.items() if pressure == max_pressure]
    if current_phase_id in candidates:
        return current_phase_id
    return min(candidates)
