"""LocalAgent の報酬計算の特性テスト。

今の計算結果をそのまま期待値にしている（正しいかどうかは問わない）。
報酬の計算を直すときは，ここの期待値も一緒に書き換える。
"""
import numpy as np
import pandas as pd
import pytest

from objects.local_agents import WaitingVehiclesRewardScaler
from tests.fakes.intersection import load_phase_map, make_container
from tests.fakes.local_agent import (
    make_data_collection_point,
    make_local_agent,
    make_measurement,
    make_reward_road,
)
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4
DURATION_STEPS = 2
REWARD_COLUMNS = ['route_id', 'position_2', 'wait_flg', 'speed']


def vehicles(route_id, position_2, wait_flg, speed=None):
    speed = speed if speed is not None else [0.0] * len(route_id)
    return pd.DataFrame({'route_id': route_id, 'position_2': position_2, 'wait_flg': wait_flg, 'speed': speed})


def empty_vehicles():
    return pd.DataFrame(columns=REWARD_COLUMNS)


def make_roads():
    """4 本の流入道路。道路 2 は延伸（spillback）中。"""
    return make_container(
        make_reward_road(1, spillback_flg=False, close_threshold=60.0, max_speed=50, points=[
            make_data_collection_point(1, route_id=1, measurements=[make_measurement(1, [0, 1, 2])]),
            make_data_collection_point(2, route_id=2, measurements=[make_measurement(1, [1, 0, 1])]),
            make_data_collection_point(3, route_id=3, measurements=[
                make_measurement(1, [0, 0, 1]),
                make_measurement(2, [5, 5, 5], measurement_type='multiple'),
            ]),
        ]),
        make_reward_road(2, spillback_flg=True, close_threshold=40.0, max_speed=50, points=[
            make_data_collection_point(1, route_id=2, measurements=[make_measurement(1, [2, 1, 0])]),
            make_data_collection_point(2, route_id=None, point_type='input',
                                       measurements=[make_measurement(1, [9, 9, 9])]),
        ]),
        make_reward_road(3, spillback_flg=False, close_threshold=80.0, max_speed=50),
        make_reward_road(4, spillback_flg=False, close_threshold=30.0, max_speed=50, points=[
            make_data_collection_point(1, route_id=1, measurements=[make_measurement(1, [0, 0, 0])]),
        ]),
    )


def make_vehicles_df_map():
    return {
        (1, 1): vehicles(route_id=[3, 3, 1], position_2=[5.0, 12.0, 30.0], wait_flg=[True, True, False],
                         speed=[0.0, 2.0, 40.0]),
        (1, 2): vehicles(route_id=[2, 2], position_2=[3.0, 70.0], wait_flg=[False, False], speed=[30.0, 45.0]),
        (2, 1): vehicles(route_id=[2], position_2=[10.0], wait_flg=[True], speed=[1.0]),
        (3, 1): empty_vehicles(),
        (4, 1): vehicles(route_id=[1, 2], position_2=[20.0, 25.0], wait_flg=[False, True], speed=[20.0, 26.0]),
    }


def make_waiting_vehicles_agent(previous_action=None, weight_type=None, scaler_type=None,
                                vehicles_df_map=None, roads=None):
    scaler_info = {'type': scaler_type, 'tanh': {'alpha': 2.0}, 'tanh_linear': {'alpha': 2.0}}
    config = StubConfig(drl_info={'reward': {'waiting_vehicles': {'scaler': scaler_info}}})

    agent = make_local_agent(
        config=config,
        num_roads=NUM_ROADS,
        duration_steps=DURATION_STEPS,
        phase_map=load_phase_map(NUM_ROADS),
        previous_action=previous_action,
        roads=roads if roads is not None else make_roads(),
        vehicles_df_map=vehicles_df_map if vehicles_df_map is not None else make_vehicles_df_map(),
        pass_bonus=0.5,
        movement_bonus=0.3,
        spillback_bonus=0.2,
        weight_flg=weight_type is not None,
        reward_scaling_flg=scaler_type is not None,
    )
    if weight_type is not None:
        agent.weight_type = weight_type
        agent.half_life_map = {road_id: 50.0 for road_id in range(1, NUM_ROADS + 1)}
    if scaler_type is not None:
        agent.reward_scaling_function = WaitingVehiclesRewardScaler(agent)
    return agent


# --- waiting_vehicles ---

WAITING_VEHICLES_CASES = {
    'plain': {},
    'movement_bonus': {'previous_action': 1},
    'exponential_weight': {'weight_type': 'exponential'},
    'queue_exponential_weight': {'weight_type': 'queue_exponential'},
    'queue_all_exponential_weight': {'weight_type': 'queue_all_exponential'},
    'tanh_scaler': {'previous_action': 1, 'scaler_type': 'tanh'},
    'tanh_linear_scaler': {'previous_action': 1, 'scaler_type': 'tanh_linear'},
}


@pytest.mark.parametrize('case', WAITING_VEHICLES_CASES)
def test_waiting_vehicles_reward_snapshot(snapshot, case):
    agent = make_waiting_vehicles_agent(**WAITING_VEHICLES_CASES[case])
    snapshot.assert_match(f"waiting_vehicles_{case}", agent._getWaitingVehiclesReward())


def test_waiting_vehicles_reward_is_zero_without_vehicles():
    roads = make_container(*[make_reward_road(road_id, spillback_flg=False) for road_id in range(1, NUM_ROADS + 1)])
    vehicles_df_map = {(road_id, 1): empty_vehicles() for road_id in range(1, NUM_ROADS + 1)}
    agent = make_waiting_vehicles_agent(roads=roads, vehicles_df_map=vehicles_df_map)

    assert agent._getWaitingVehiclesReward() == 0


@pytest.mark.parametrize('wait_flg, expected', [(True, -1.0), (False, 1.0)])
def test_waiting_vehicles_reward_is_plus_minus_one_when_all_vehicles_are_same(wait_flg, expected):
    roads = make_container(*[make_reward_road(road_id, spillback_flg=False) for road_id in range(1, NUM_ROADS + 1)])
    vehicles_df_map = {(1, 1): vehicles(route_id=[1, 2, 3], position_2=[1.0, 2.0, 3.0], wait_flg=[wait_flg] * 3)}
    agent = make_waiting_vehicles_agent(roads=roads, vehicles_df_map=vehicles_df_map)

    assert agent._getWaitingVehiclesReward() == pytest.approx(expected)


def test_queue_exponential_weight_updates_half_life_from_close_threshold():
    agent = make_waiting_vehicles_agent(weight_type='queue_exponential')
    agent._getWaitingVehiclesReward()

    assert agent.half_life_map == {1: 60.0, 2: 40.0, 3: 80.0, 4: 30.0}


def test_queue_all_exponential_weight_uses_max_close_threshold():
    agent = make_waiting_vehicles_agent(weight_type='queue_all_exponential')
    agent._getWaitingVehiclesReward()

    assert agent.half_life_map == {1: 80.0, 2: 80.0, 3: 80.0, 4: 80.0}


def test_movement_bonus_applies_only_to_moving_vehicles_on_bonus_routes():
    agent = make_waiting_vehicles_agent()
    vehicles_df = vehicles(route_id=[1, 1, 2, 3], position_2=[0.0] * 4, wait_flg=[False, True, False, False])

    bonus_array = agent._getMovementBonusArray(vehicles_df, bonus_route_list=[1, 2])

    np.testing.assert_allclose(bonus_array, [1.3, 1.0, 1.3, 1.0])


def test_spillback_bonus_applies_to_all_vehicles_on_spillback_road():
    agent = make_waiting_vehicles_agent()
    vehicles_df = vehicles(route_id=[1, 2], position_2=[0.0, 0.0], wait_flg=[False, True])

    np.testing.assert_allclose(agent._getSpillbackBonusArray(vehicles_df, road_id=1), [1.0, 1.0])
    np.testing.assert_allclose(agent._getSpillbackBonusArray(vehicles_df, road_id=2), [1.2, 1.2])


# --- speedy_vehicles ---

def make_speedy_vehicles_agent(**attributes):
    return make_local_agent(
        num_roads=NUM_ROADS,
        duration_steps=DURATION_STEPS,
        speed_threshold=0.5,
        roads=make_roads(),
        vehicles_df_map=make_vehicles_df_map(),
        **attributes,
    )


def test_speedy_vehicles_reward_snapshot(snapshot):
    snapshot.assert_match('speedy_vehicles', make_speedy_vehicles_agent()._getSpeedyVehiclesReward())


def test_speedy_vehicles_reward_counts_only_last_measurement_of_each_point():
    """今の挙動: 通過台数は各計測点の「最後の」計測器だけから数え，'multiple' も除外されない。

    `num_vehs_record` を読む行が計測器のループの外にあるため。
    （waiting_vehicles と throughput は全計測器を見て 'multiple' を除外している）
    """
    roads = make_container(make_reward_road(1, max_speed=50, points=[
        make_data_collection_point(1, route_id=2, measurements=[
            make_measurement(1, [1, 1, 1]),
            make_measurement(2, [4, 4, 4], measurement_type='multiple'),
        ]),
    ]))
    # 速い車両 1 台（+1）と遅い車両 1 台（-1）
    vehicles_df_map = {(1, 1): vehicles(route_id=[2, 2], position_2=[0.0, 0.0], wait_flg=[False, False],
                                        speed=[10.0, 30.0])}
    agent = make_speedy_vehicles_agent()
    agent.roads = roads
    agent.vehicles_df_map = vehicles_df_map

    # 'multiple' の計測器の直近 2 ステップ = 8 台を数えている: (0 + 8) / (2 + 8)
    assert agent._getSpeedyVehiclesReward() == pytest.approx(0.8)


# --- space ---

def test_space_reward_snapshot(snapshot):
    """今の挙動: `road_max_queue_map` は LocalAgent のどこでも設定されず，
    `_initProps` も reward_type='space' を受け付けないので，実際には使われていない。"""
    roads = make_container(*[StubObject(id=road_id, length=200.0) for road_id in range(1, NUM_ROADS + 1)])
    agent = make_local_agent(num_roads=NUM_ROADS, roads=roads,
                             road_max_queue_map={1: 50.0, 2: 0.0, 3: 100.0, 4: 200.0})

    snapshot.assert_match('space', agent._getSpaceReward())


# --- throughput ---

def test_throughput_reward_snapshot(snapshot):
    agent = make_local_agent(duration_steps=DURATION_STEPS, roads=make_roads())
    snapshot.assert_match('throughput', agent._getThroughputReward())


def test_throughput_reward_is_passing_vehicles_per_step_excluding_multiple():
    # 直近 2 ステップ: 道路 1 = 3 + 1 + 1, 道路 2 = 1, 道路 4 = 0（'multiple' と 'input' は数えない）
    agent = make_local_agent(duration_steps=DURATION_STEPS, roads=make_roads())
    assert agent._getThroughputReward() == pytest.approx(6 / DURATION_STEPS)


# --- _getReward ---

def test_get_reward_records_reward():
    network = StubObject(simulation=StubObject(current_time=120))
    agent = make_local_agent(
        reward_type='throughput', duration_steps=DURATION_STEPS, roads=make_roads(), network=network,
        reward_record=[], reward_record_list=[], total_reward=1.0,
    )

    agent._getReward()

    assert agent.reward_record == [pytest.approx(3.0)]
    assert agent.total_reward == pytest.approx(4.0)
    assert agent.reward_record_list == [{'time': 120, 'value': pytest.approx(3.0)}]
