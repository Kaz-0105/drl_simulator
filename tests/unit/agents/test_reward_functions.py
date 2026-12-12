"""objects/rewards.py の報酬関数の仕様テスト。

LocalAgent を通した今の出力は test_reward.py（特性テスト）で固定している。
ここでは関数の性質（「全車両が待っていれば -1」など）を書く。新しい報酬はここにテストから書く。
"""
import numpy as np
import pandas as pd
import pytest

from objects import rewards


def vehicles(route_id, wait_flg, position_2=None, speed=None):
    num_vehs = len(route_id)
    return pd.DataFrame({
        'route_id': route_id,
        'position_2': position_2 if position_2 is not None else [0.0] * num_vehs,
        'wait_flg': wait_flg,
        'speed': speed if speed is not None else [0.0] * num_vehs,
    })


# --- ボーナス ---

def test_movement_bonus_applies_only_to_moving_vehicles_on_bonus_routes():
    vehicles_df = vehicles(route_id=[1, 1, 2, 3], wait_flg=[False, True, False, False])

    bonus_array = rewards.movement_bonus_array(vehicles_df, bonus_route_list=[1, 2], movement_bonus=0.3)

    np.testing.assert_allclose(bonus_array, [1.3, 1.0, 1.3, 1.0])


def test_spillback_bonus_applies_to_all_vehicles_on_spillback_road():
    np.testing.assert_allclose(rewards.spillback_bonus_array(2, spillback_flg=False, spillback_bonus=0.2), [1.0, 1.0])
    np.testing.assert_allclose(rewards.spillback_bonus_array(2, spillback_flg=True, spillback_bonus=0.2), [1.2, 1.2])


# --- 直前のフェーズで青になる進路 ---

def test_bonus_route_list_map_is_empty_without_previous_action():
    assert rewards.get_bonus_route_list_map({1: [1, 5]}, previous_action=None, num_roads=4) == {1: [], 2: [], 3: [], 4: []}


def test_bonus_route_list_map_splits_signal_group_into_road_and_route():
    # 十字路: 信号グループ 1〜3 が道路 1 の進路 1〜3，4〜6 が道路 2 の進路 1〜3，...
    phase_map = {1: [1, 5, 12]}

    assert rewards.get_bonus_route_list_map(phase_map, previous_action=1, num_roads=4) == {1: [1], 2: [2], 3: [], 4: [3]}


def test_bonus_route_list_map_of_three_way_intersection():
    # 三差路: 信号グループ 1〜2 が道路 1，3〜4 が道路 2，5〜6 が道路 3
    assert rewards.get_bonus_route_list_map({2: [2, 3, 6]}, previous_action=2, num_roads=3) == {1: [2], 2: [1], 3: [2]}


# --- 重み ---

def test_exponential_weight_halves_at_half_life():
    np.testing.assert_allclose(rewards.exponential_weight_array(np.array([0.0, 50.0, 100.0]), half_life=50.0),
                               [1.0, 0.5, 0.25])


# --- waiting_vehicles ---

NO_BONUS = rewards.WaitingVehiclesParams(pass_bonus=0.0, movement_bonus=0.0, spillback_bonus=0.0)


def waiting_reward(vehicles_df_map, pass_counts=(), bonus_route_list_map=None, spillback_flg_map=None,
                   params=NO_BONUS, half_life_map=None, num_roads=4):
    road_ids = range(1, num_roads + 1)
    return rewards.waiting_vehicles_reward(
        vehicles_df_map=vehicles_df_map,
        pass_counts=list(pass_counts),
        bonus_route_list_map=bonus_route_list_map or {road_id: [] for road_id in road_ids},
        spillback_flg_map=spillback_flg_map or {road_id: False for road_id in road_ids},
        params=params,
        half_life_map=half_life_map,
    )


def test_waiting_vehicles_reward_is_zero_without_vehicles_and_passes():
    assert waiting_reward({(1, 1): vehicles(route_id=[], wait_flg=[])}) == 0


def test_waiting_vehicles_reward_is_minus_one_when_all_vehicles_wait():
    vehicles_df_map = {(1, 1): vehicles([1, 2], [True, True]), (3, 2): vehicles([3], [True])}
    assert waiting_reward(vehicles_df_map) == -1.0


def test_waiting_vehicles_reward_is_one_when_no_vehicle_waits():
    vehicles_df_map = {(1, 1): vehicles([1, 2], [False, False]), (3, 2): vehicles([3], [False])}
    assert waiting_reward(vehicles_df_map) == 1.0


def test_waiting_vehicles_reward_is_zero_when_half_of_vehicles_wait():
    assert waiting_reward({(1, 1): vehicles([1, 1], [True, False])}) == 0.0


def test_passing_vehicles_count_as_not_waiting():
    pass_counts = [rewards.PassCount(road_id=2, route_id=1, num_vehs=3)]
    vehicles_df_map = {(1, 1): vehicles([1], [True])}

    assert waiting_reward(vehicles_df_map, pass_counts) == pytest.approx((-1 + 3) / (1 + 3))


def test_pass_bonus_weights_passing_vehicles():
    params = rewards.WaitingVehiclesParams(pass_bonus=0.5, movement_bonus=0.0, spillback_bonus=0.0)
    pass_counts = [rewards.PassCount(road_id=2, route_id=1, num_vehs=1)]

    assert waiting_reward({(1, 1): vehicles([1], [True])}, pass_counts, params=params) == pytest.approx((-1 + 1.5) / (1 + 1.5))


def test_movement_bonus_weights_moving_vehicles_and_passes_on_previous_green_routes():
    params = rewards.WaitingVehiclesParams(pass_bonus=0.0, movement_bonus=0.3, spillback_bonus=0.0)
    bonus_route_list_map = {1: [1], 2: [], 3: [], 4: []}
    vehicles_df_map = {(1, 1): vehicles([1, 2], [False, True])}   # 進路 1 の動いている車両だけ対象
    pass_counts = [
        rewards.PassCount(road_id=1, route_id=1, num_vehs=1),     # 対象
        rewards.PassCount(road_id=2, route_id=1, num_vehs=1),     # 道路が違うので対象外
    ]

    expected = (1.3 - 1 + 1.3 + 1) / (1.3 + 1 + 1.3 + 1)
    assert waiting_reward(vehicles_df_map, pass_counts, bonus_route_list_map, params=params) == pytest.approx(expected)


def test_spillback_bonus_weights_vehicles_and_passes_on_spillback_road():
    params = rewards.WaitingVehiclesParams(pass_bonus=0.0, movement_bonus=0.0, spillback_bonus=0.2)
    spillback_flg_map = {1: True, 2: False, 3: False, 4: False}
    vehicles_df_map = {(1, 1): vehicles([1], [True]), (2, 1): vehicles([1], [False])}
    pass_counts = [rewards.PassCount(road_id=1, route_id=2, num_vehs=1)]

    expected = (-1.2 + 1 + 1.2) / (1.2 + 1 + 1.2)
    assert waiting_reward(vehicles_df_map, pass_counts, spillback_flg_map=spillback_flg_map,
                          params=params) == pytest.approx(expected)


def test_exponential_weight_makes_vehicles_near_signal_count_more():
    half_life_map = {road_id: 50.0 for road_id in range(1, 5)}
    vehicles_df_map = {(1, 1): vehicles([1, 1], [True, False], position_2=[0.0, 50.0])}

    assert waiting_reward(vehicles_df_map, half_life_map=half_life_map) == pytest.approx((-1 + 0.5) / (1 + 0.5))


def test_waiting_vehicles_reward_is_within_minus_one_and_one():
    rng = np.random.default_rng(0)
    params = rewards.WaitingVehiclesParams(pass_bonus=0.5, movement_bonus=0.3, spillback_bonus=0.2)
    for _ in range(50):
        vehicles_df_map = {}
        for road_id in range(1, 5):
            num_vehs = int(rng.integers(0, 6))
            vehicles_df_map[road_id, 1] = vehicles(
                route_id=rng.integers(1, 4, num_vehs).tolist(),
                wait_flg=rng.random(num_vehs) < 0.5,
                position_2=rng.uniform(0, 200, num_vehs),
            )
        pass_counts = [rewards.PassCount(road_id, route_id, int(rng.integers(0, 3)))
                       for road_id in range(1, 5) for route_id in range(1, 4)]

        reward = waiting_reward(
            vehicles_df_map, pass_counts,
            bonus_route_list_map={road_id: [1] for road_id in range(1, 5)},
            spillback_flg_map={road_id: road_id == 2 for road_id in range(1, 5)},
            params=params,
            half_life_map={road_id: 50.0 for road_id in range(1, 5)},
        )
        assert -1.0 <= reward <= 1.0


# --- スケーラ ---

def test_reward_center():
    assert rewards.waiting_vehicles_reward_center(4) == pytest.approx(-1 / 3)
    assert rewards.waiting_vehicles_reward_center(3) == 0.0


def test_tanh_scale_is_zero_at_center_and_bounded():
    center = rewards.waiting_vehicles_reward_center(4)

    assert rewards.tanh_scale(center, alpha=2.0, center=center) == 0.0
    values = [rewards.tanh_scale(reward, alpha=2.0, center=center) for reward in np.linspace(-1, 1, 21)]
    assert all(-1.0 < value < 1.0 for value in values)
    assert values == sorted(values)


def test_tanh_linear_scale_is_tanh_below_center_and_linear_above():
    center = rewards.waiting_vehicles_reward_center(4)

    assert rewards.tanh_linear_scale(-0.8, alpha=2.0, center=center) == rewards.tanh_scale(-0.8, alpha=2.0, center=center)
    assert rewards.tanh_linear_scale(1.0, alpha=2.0, center=center) == np.float32(2.0 * (1.0 - center))
    assert rewards.tanh_linear_scale(center, alpha=2.0, center=center) == 0.0


# --- speedy_vehicles ---

def test_speedy_vehicles_reward_counts_vehicles_at_threshold_as_slow():
    # 最高速度 50，しきい値 0.5 → 25 以下が遅い
    vehicles_df_map = {(1, 1): vehicles([1, 1, 1], [False] * 3, speed=[25.0, 25.1, 40.0])}

    reward = rewards.speedy_vehicles_reward(vehicles_df_map, {1: 50}, pass_counts=[], speed_threshold=0.5)

    assert reward == (-1 + 1 + 1) / 3


def test_speedy_vehicles_reward_counts_passing_vehicles_as_speedy():
    vehicles_df_map = {(1, 1): vehicles([1], [False], speed=[0.0])}
    pass_counts = [rewards.PassCount(road_id=1, route_id=1, num_vehs=3)]

    reward = rewards.speedy_vehicles_reward(vehicles_df_map, {1: 50}, pass_counts, speed_threshold=0.5)

    assert reward == pytest.approx((-1 + 3) / (1 + 3))


def test_speedy_vehicles_reward_is_zero_without_vehicles_and_passes():
    assert rewards.speedy_vehicles_reward({(1, 1): vehicles([], [])}, {1: 50}, [], speed_threshold=0.5) == 0


# --- space ---

def test_space_reward_is_plus_five_per_empty_road_and_minus_five_per_full_road():
    length_map = {1: 200.0, 2: 100.0}

    assert rewards.space_reward(length_map, {1: 0.0, 2: 0.0}, num_roads=2) == 10.0
    assert rewards.space_reward(length_map, {1: 200.0, 2: 100.0}, num_roads=2) == -10.0
    assert rewards.space_reward(length_map, {1: 100.0, 2: 50.0}, num_roads=2) == 0.0


# --- throughput ---

def test_throughput_reward_is_passing_vehicles_per_step():
    pass_counts = [rewards.PassCount(1, 1, 4), rewards.PassCount(2, 3, 2)]
    assert rewards.throughput_reward(pass_counts, duration_steps=3) == 2.0


def test_throughput_reward_is_zero_without_passes():
    assert rewards.throughput_reward([], duration_steps=3) == 0.0
