"""Max-Pressure 制御の計算（objects/max_pressure.py）の仕様テスト。

十字路の進路 ID は 1: 左折，2: 直進，3: 右折。0 はまだ経路が決まっていない車両。
信号グループ ID は (道路の order - 1) * (道路数 - 1) + 進路 ID。
"""
import pytest

from objects.max_pressure import (
    count_route_vehicles,
    downstream_load,
    movement_of_signal_group,
    output_road_order,
    phase_pressures,
    select_phase,
)
from tests.fakes.intersection import load_phase_map

NUM_ROADS = 4
EQUAL_RATIOS = {1: 1, 2: 1, 3: 1}


# --- count_route_vehicles ---

def test_count_route_vehicles_counts_each_route():
    assert count_route_vehicles([1, 2, 2, 3, 3, 3], EQUAL_RATIOS) == {1: 1.0, 2: 2.0, 3: 3.0}


def test_count_route_vehicles_splits_undecided_vehicles_by_turn_ratio():
    # 経路未定の 5 台を 1:3:1 で按分する
    counts = count_route_vehicles([0, 0, 0, 0, 0, 2], {1: 1, 2: 3, 3: 1})
    assert counts == pytest.approx({1: 1.0, 2: 4.0, 3: 1.0})


def test_count_route_vehicles_returns_zero_for_every_route_when_empty():
    assert count_route_vehicles([], EQUAL_RATIOS) == {1: 0.0, 2: 0.0, 3: 0.0}


# --- downstream_load ---

def test_downstream_load_is_turn_ratio_weighted_sum():
    # r = (0.2, 0.6, 0.2)
    load = downstream_load({1: 10.0, 2: 5.0, 3: 0.0}, {1: 1, 2: 3, 3: 1})
    assert load == pytest.approx(0.2 * 10 + 0.6 * 5)


# --- signal group / road order ---

@pytest.mark.parametrize('signal_group_id, expected', [
    (1, (1, 1)), (2, (1, 2)), (3, (1, 3)),
    (4, (2, 1)), (9, (3, 3)), (12, (4, 3)),
])
def test_movement_of_signal_group(signal_group_id, expected):
    assert movement_of_signal_group(signal_group_id, NUM_ROADS) == expected


@pytest.mark.parametrize('input_order, route_id, expected', [
    (1, 1, 2), (1, 2, 3), (1, 3, 4),
    (4, 1, 1), (4, 2, 2), (3, 3, 2),
])
def test_output_road_order_inverts_route_id_definition(input_order, route_id, expected):
    assert output_road_order(input_order, route_id, NUM_ROADS) == expected
    # VehicleRoutes の定義: route_id = (流出側 order - 流入側 order) % 道路数
    assert (expected - input_order) % NUM_ROADS == route_id


# --- phase_pressures ---

def test_phase_pressures_sums_movements_of_each_phase():
    phase_map = {1: [1, 2, 7, 8], 2: [4, 5, 10, 11]}
    movement_pressure_map = {(road, route): 0.0 for road in range(1, 5) for route in range(1, 4)}
    movement_pressure_map[(1, 2)] = 5.0   # 信号グループ 2
    movement_pressure_map[(3, 2)] = -2.0  # 信号グループ 8
    movement_pressure_map[(2, 2)] = 1.5   # 信号グループ 5

    assert phase_pressures(phase_map, movement_pressure_map, NUM_ROADS) == {1: 3.0, 2: 1.5}


def test_phase_pressures_counts_a_movement_once_per_phase():
    # 同じ信号グループが重複して並んでも 2 回足さない
    pressures = phase_pressures({1: [2, 2]}, {(1, 2): 4.0}, NUM_ROADS)
    assert pressures == {1: 4.0}


def test_phase_pressures_with_real_phase_definition():
    phase_map = {phase_id: groups for phase_id, groups in load_phase_map(NUM_ROADS).items() if phase_id <= 4}
    movement_pressure_map = {(road, route): 0.0 for road in range(1, 5) for route in range(1, 4)}
    movement_pressure_map[(1, 3)] = 7.0  # 道路 1 の右折 = 信号グループ 3（フェーズ 3 だけが青）

    pressures = phase_pressures(phase_map, movement_pressure_map, NUM_ROADS)
    assert max(pressures, key=pressures.get) == 3


# --- select_phase ---

def test_select_phase_picks_max_pressure():
    assert select_phase({1: 1.0, 2: 5.0, 3: -1.0}, current_phase_id=1) == 2


def test_select_phase_keeps_current_phase_on_tie():
    assert select_phase({1: 2.0, 2: 5.0, 3: 5.0}, current_phase_id=3) == 3


def test_select_phase_picks_smallest_id_on_tie_without_current():
    # 現在のフェーズがない（シミュレーション開始直後は 0）
    assert select_phase({1: 0.0, 2: 0.0, 3: 0.0}, current_phase_id=0) == 1
