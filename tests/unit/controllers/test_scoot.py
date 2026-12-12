"""SCOOT の計算（objects/scoot.py）の仕様テスト。

時間の単位はすべてステップ（time_step 秒），交通量は台/ステップ。
"""
import math

import numpy as np
import pytest

from objects.scoot import (
    choose_cycle,
    choose_offset_change,
    choose_split_change,
    cycle_change_steps,
    degree_of_saturation,
    find_regions,
    green_vector,
    max_degree_of_saturation,
    movement_saturation_flows,
    performance_index,
    predict_stop_line_arrivals,
    resample_profile,
    scale_stage_steps,
    smoothing_weight,
    step_phases,
)

# 十字路のフェーズ 1〜4（config/meta/phases/phases_4.csv と同じ）
PHASE_MAP = {
    1: [1, 2, 7, 8],
    2: [4, 5, 10, 11],
    3: [3, 4, 9, 10],
    4: [1, 6, 7, 12],
}
STAGES = [1, 3, 2, 4]


# --- 信号の時間割 ---

def test_step_phases_expands_stage_lengths():
    assert step_phases([1, 3], [3, 2]) == [1, 1, 1, 3, 3]


def test_green_vector_inserts_red_step_when_signal_turns_green():
    # 信号グループ 2（道路 1 の直進）はフェーズ 1 だけ青。最初の 1 ステップは赤が入る
    phases = step_phases(STAGES, [4, 2, 4, 2])
    green = green_vector(phases, signal_group_id=2, phase_map=PHASE_MAP, red_steps=1)
    assert green.tolist() == [False, True, True, True] + [False] * 8


def test_green_vector_keeps_green_across_stages():
    # 信号グループ 1（道路 1 の左折）はフェーズ 4 → 1 で続けて青なので，サイクルの頭に赤は入らない
    phases = step_phases(STAGES, [4, 2, 4, 2])
    green = green_vector(phases, signal_group_id=1, phase_map=PHASE_MAP, red_steps=1)
    assert green.tolist() == [True] * 4 + [False] * 6 + [False, True]


def test_green_vector_red_steps_zero():
    phases = step_phases([1, 2], [2, 2])
    green = green_vector(phases, signal_group_id=2, phase_map=PHASE_MAP, red_steps=0)
    assert green.tolist() == [True, True, False, False]


# --- 計測と予測 ---

def test_smoothing_weight_averages_until_enough_samples():
    # 最初は単純平均（1, 1/2, 1/3, ...），十分たまったら指数平滑の重みにする
    assert [smoothing_weight(0.2, n) for n in range(7)] == pytest.approx([1.0, 0.5, 1 / 3, 0.25, 0.2, 0.2, 0.2])


def test_predict_without_dispersion_only_shifts_profile():
    profile = np.array([1.0, 0.0, 0.0, 0.0, 2.0])
    arrivals = predict_stop_line_arrivals(profile, travel_steps=2, dispersion_alpha=0.0, dispersion_beta=1.0)
    assert arrivals.tolist() == pytest.approx([0.0, 2.0, 1.0, 0.0, 0.0])


def test_predict_with_dispersion_spreads_platoon_and_keeps_volume():
    profile = np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    arrivals = predict_stop_line_arrivals(profile, travel_steps=4, dispersion_alpha=0.35, dispersion_beta=0.8)
    assert arrivals.sum() == pytest.approx(3.0)
    # かたまりの先頭は β * 走行時間（≒ 3 ステップ）後に着き，その後ろに尾を引く
    assert int(np.argmax(arrivals)) == 3
    assert np.count_nonzero(arrivals > 1e-6) > 1


# --- 飽和度 ---

def test_movement_saturation_flows_share_lane_by_turn_ratio():
    lane_groups = [{'routes': [1, 2], 'lanes': 1}, {'routes': [3], 'lanes': 1}]
    flows = movement_saturation_flows(lane_groups, {1: 0.2, 2: 0.6, 3: 0.2}, saturation_flow_per_lane=0.5)
    # 左折・直進は 1 車線を右左折率で分け合う
    assert flows == pytest.approx({1: 0.125, 2: 0.375, 3: 0.5})


def test_movement_saturation_flows_requires_every_route():
    with pytest.raises(ValueError):
        movement_saturation_flows([{'routes': [1, 2], 'lanes': 1}], {1: 0.2, 2: 0.6, 3: 0.2}, 0.5)


def test_degree_of_saturation():
    assert degree_of_saturation(demand=6.0, saturation_flow=1.0, green_steps=8) == pytest.approx(0.75)
    assert degree_of_saturation(demand=0.0, saturation_flow=1.0, green_steps=0) == 0.0
    assert math.isinf(degree_of_saturation(demand=1.0, saturation_flow=1.0, green_steps=0))


def make_movements(demands):
    """信号グループ 1〜12 の需要（台/サイクル）と飽和交通流率 1 台/ステップ。"""
    return [{'signal_group_id': sg, 'demand': demands.get(sg, 0.0), 'saturation_flow': 1.0} for sg in range(1, 13)]


def test_max_degree_of_saturation_takes_worst_movement():
    movements = make_movements({2: 3.0, 5: 3.0})
    # 青の実時間: 信号グループ 2 は 10 - 1 = 9，信号グループ 5 は 4 - 1 = 3（フェーズ 2 の頭に赤が 1 ステップ入る）
    dos = max_degree_of_saturation(STAGES, [10, 5, 4, 5], PHASE_MAP, movements, red_steps=1)
    assert dos == pytest.approx(1.0)


# --- Split 最適化 ---

def test_split_retards_stage_change_when_current_stage_is_saturated():
    movements = make_movements({2: 9.0, 8: 9.0, 3: 1.0, 9: 1.0, 5: 1.0, 11: 1.0, 6: 1.0, 12: 1.0})
    delta = choose_split_change(STAGES, [10, 6, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=1, phase_map=PHASE_MAP, movements=movements, red_steps=1)
    assert delta == 2


def test_split_advances_stage_change_when_next_stage_is_saturated():
    movements = make_movements({2: 1.0, 8: 1.0, 3: 6.0, 9: 6.0, 5: 1.0, 11: 1.0, 6: 1.0, 12: 1.0})
    delta = choose_split_change(STAGES, [10, 6, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=1, phase_map=PHASE_MAP, movements=movements, red_steps=1)
    assert delta == -2


def test_split_keeps_timing_when_balanced_or_empty():
    delta = choose_split_change(STAGES, [10, 6, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=1, phase_map=PHASE_MAP, movements=make_movements({}), red_steps=1)
    assert delta == 0


def test_split_looks_only_at_movements_affected_by_the_stage_change():
    # 最も混んでいるのはフェーズ 2 の直進（信号グループ 5, 11）だが，フェーズ 1 → 3 の切り替えでは青の長さが変わらない。
    # 切り替えで変わる移動（フェーズ 3 の右折 3, 9）だけを見て，そちらに青を回す
    movements = make_movements({5: 20.0, 11: 20.0, 2: 1.0, 8: 1.0, 3: 4.0, 9: 4.0})
    delta = choose_split_change(STAGES, [10, 6, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=1, phase_map=PHASE_MAP, movements=movements, red_steps=1)
    assert delta == -2


def test_split_respects_minimum_stage_lengths():
    movements = make_movements({2: 1.0, 8: 1.0, 3: 6.0, 9: 6.0})
    # 今のステージはもう 5 ステップ使っていて，残りを 2 減らすと min_current_steps を下回る
    delta = choose_split_change(STAGES, [6, 6, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=6, phase_map=PHASE_MAP, movements=movements, red_steps=1)
    assert delta == 0
    # 次のステージが最小なので延ばせない
    movements = make_movements({2: 9.0, 8: 9.0})
    delta = choose_split_change(STAGES, [10, 4, 8, 6], stage_index=0, change_steps=2, min_steps=4,
                                min_current_steps=1, phase_map=PHASE_MAP, movements=movements, red_steps=1)
    assert delta == 0


# --- Offset 最適化 ---

def test_performance_index_no_delay_when_arrivals_come_in_green():
    green = np.array([True, True, True, False, False, False])
    arrivals = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    assert performance_index(arrivals, green, saturation_flow=1.0, stop_weight_steps=5.0) == pytest.approx(0.0)


def test_performance_index_counts_queue_steps_and_stops():
    green = np.array([True, True, False, False])
    arrivals = np.array([0.0, 0.0, 1.0, 0.0])
    # 3 ステップ目に着いた 1 台は 3, 4 ステップ目に待ち（遅れ 2 ステップ），1 回止まる
    assert performance_index(arrivals, green, saturation_flow=1.0, stop_weight_steps=5.0) == pytest.approx(2.0 + 5.0)


def test_offset_change_follows_platoon():
    # 交差点 B の流入: 到着のかたまりが赤の終わりに来る。B を 2 ステップ早めると青で通れる
    green = np.array([False, False, False, False, True, True, True, True])
    arrivals = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    own_links = [{'arrivals': arrivals, 'green': green, 'saturation_flow': 1.0}]
    delta = choose_offset_change([-2, 0, 2], own_links, downstream_links=[], stop_weight_steps=5.0)
    assert delta == -2


def test_offset_change_considers_downstream_links():
    # 下流の交差点 C の流入: B が 2 ステップ遅れると，かたまりが C の青に入る
    green = np.array([False, False, False, False, True, True, True, True])
    arrivals = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    downstream_links = [{'arrivals': arrivals, 'green': green, 'saturation_flow': 1.0}]
    delta = choose_offset_change([-2, 0, 2], own_links=[], downstream_links=downstream_links, stop_weight_steps=5.0)
    assert delta == 2


def test_offset_change_prefers_no_change_on_tie():
    flat = {'arrivals': np.full(4, 0.1), 'green': np.array([True, True, False, False]), 'saturation_flow': 1.0}
    assert choose_offset_change([-1, 0, 1], [flat], [], stop_weight_steps=0.0) == 0


# --- Cycle 最適化 ---

def test_cycle_change_steps_by_cycle_length():
    table = [{'max_cycle': 32, 'steps': 2}, {'max_cycle': 64, 'steps': 4}, {'max_cycle': None, 'steps': 8}]
    assert [cycle_change_steps(cycle, table) for cycle in (20, 32, 33, 64, 90)] == [2, 2, 4, 4, 8]


def test_choose_cycle_picks_shortest_cycle_meeting_target():
    # 飽和度はサイクル長とともに下がるとする
    dos_map = {28: 0.95, 30: 0.88, 32: 0.85}
    assert choose_cycle([28, 30, 32], lambda cycle: dos_map[cycle], target_saturation=0.9) == 30
    dos_map = {28: 0.7, 30: 0.65, 32: 0.6}
    assert choose_cycle([28, 30, 32], lambda cycle: dos_map[cycle], target_saturation=0.9) == 28


def test_choose_cycle_takes_longest_when_target_is_not_met():
    dos_map = {28: 1.2, 30: 1.1, 32: 1.0}
    assert choose_cycle([28, 30, 32], lambda cycle: dos_map[cycle], target_saturation=0.9) == 32


def test_scale_stage_steps_keeps_ratio_and_minimum():
    assert scale_stage_steps([10, 5, 10, 5], 36, min_steps=4) == [12, 6, 12, 6]
    scaled = scale_stage_steps([10, 4, 10, 6], 26, min_steps=4)
    assert sum(scaled) == 26 and min(scaled) >= 4
    with pytest.raises(ValueError):
        scale_stage_steps([10, 5, 10, 5], 15, min_steps=4)


def test_resample_profile_stretches_pattern_and_keeps_rate():
    profile = np.array([1.0, 0.0, 2.0, 0.0])
    assert resample_profile(profile, 8).tolist() == [1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0]
    assert resample_profile(profile, 2).tolist() == [1.0, 2.0]


# --- 地域 ---

def test_find_regions_groups_connected_intersections():
    adjacency = {1: {2}, 2: {1}, 3: set(), 4: {5}, 5: set()}
    assert find_regions(adjacency) == [[1, 2], [3], [4, 5]]
