"""NewMpcController（waiting_vehicles の definition 4・5 で使う MPC）の特性テスト。

十字路 1 つ分の道路・リンクのスタブと車両データから，交通流モデルの行列（A〜E）と
最適化問題を組み立て，今の出力をスナップショットと比べる。
"""
import copy

import numpy as np
import pytest

from objects.new_mpc_controllers import NewMpcController
from tests.fakes.intersection import (
    LEFT,
    OUT_LINK_ID,
    RIGHT,
    STRAIGHT,
    load_phase_map,
    make_container,
    make_road,
    make_vehicles_df,
)
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4
NUM_SIGNALS = NUM_ROADS * (NUM_ROADS - 1)

# config.yaml の mpc の値を写したもの（config.yaml を変えてもスナップショットが変わらないように固定する）
MPC_INFO = {
    'horizon': 5,
    'utilize_steps': 2,
    'remained_steps': 2,
    'min_successive_steps': 4,
    'num_max_changes': 1,
    'branch_gap': -3,
    'bc_buffer': {'flg': False},
    'phases': {'3-road': 4, '4-road': 4, '5-road': 10},
    'objective_function': {
        'type': 'waiting_vehicles',
        'waiting_vehicles': {
            'definition': 4,
            'range_type': 'separate',
            'queue_measurement': {'type': 'ema', 'ema': {'alpha': 0.3}},
            'leader_detection': {'type': 'multiple'},
        },
        'signal_change': {'type': 'global', 'weight': 12},
    },
}
TIME_STEP = 2

# 本線 200 m（2 車線），150 m 地点から右折車線（コネクタ 5 m + 右折車線 45 m）が分岐する
MAIN, CONNECTOR, RIGHT_LINK = 1, 2, 3


def link_id(road_id, link):
    return 100 * road_id + link


def vehicle(road_id, link, position, route_id, lane_id=1, next_link=None):
    return {
        'position': position,
        'lane_id': lane_id,
        'link_id': link_id(road_id, link),
        'next_link_id': link_id(road_id, next_link) if next_link is not None else OUT_LINK_ID,
        'road_id': road_id,
        'route_id': route_id,
    }


def default_vehicles_map():
    """道路ごとの車両。道路 1 は右折車線と本線 1 車線目が混ざる組み合わせを含む。道路 2 は車両なし。"""
    return {
        1: [
            vehicle(1, RIGHT_LINK, 40.0, RIGHT),
            vehicle(1, RIGHT_LINK, 30.0, RIGHT),
            vehicle(1, CONNECTOR, 2.0, RIGHT, next_link=RIGHT_LINK),
            vehicle(1, MAIN, 140.0, RIGHT, next_link=CONNECTOR),
            vehicle(1, MAIN, 190.0, STRAIGHT),
            vehicle(1, MAIN, 170.0, LEFT),
            vehicle(1, MAIN, 120.0, STRAIGHT),
            vehicle(1, MAIN, 195.0, LEFT, lane_id=2),
            vehicle(1, MAIN, 180.0, LEFT, lane_id=2),
            vehicle(1, MAIN, 160.0, STRAIGHT, lane_id=2),
        ],
        2: [],
        3: [
            vehicle(3, MAIN, 185.0, STRAIGHT, lane_id=2),
            vehicle(3, MAIN, 150.0, LEFT, lane_id=2),
            vehicle(3, MAIN, 110.0, STRAIGHT, lane_id=2),
        ],
        4: [
            vehicle(4, MAIN, 175.0, STRAIGHT),
            vehicle(4, MAIN, 130.0, STRAIGHT),
            vehicle(4, RIGHT_LINK, 20.0, RIGHT),
        ],
    }


MAX_QUEUE_LENGTH_MAP = {1: 80.0, 2: 0.0, 3: 30.0, 4: 10.0}
# 右折車線（道路 1）だけが分岐点まで詰まっている
QUEUE_LENGTH_MAP = {link_id(1, RIGHT_LINK): 60.0, link_id(1, MAIN): 20.0}


def build_controller(vehicles_map=None, num_main_lanes=2, branch=True, future_phase_ids=()):
    vehicles_map = default_vehicles_map() if vehicles_map is None else vehicles_map

    roads = make_container(*[
        make_road(road_id, num_main_lanes=num_main_lanes, branch=branch,
                  vehicles_df=make_vehicles_df(vehicles_map.get(road_id, [])),
                  max_queue_length=MAX_QUEUE_LENGTH_MAP[road_id])
        for road_id in range(1, NUM_ROADS + 1)
    ])
    network_links = make_container(*[link for road in roads.getAll() for link in road.links.getAll()])
    for link in network_links.getAll():
        link.queue_length = QUEUE_LENGTH_MAP.get(link.get('id'), 0.0)

    signal_controller = StubObject(
        signal_groups=make_container(*[StubObject(id=signal_id) for signal_id in range(1, NUM_SIGNALS + 1)]),
        phase_map=load_phase_map(NUM_ROADS),
        future_phase_ids=list(future_phase_ids),
    )
    intersection = StubObject(id=1, input_roads=roads, signal_controller=signal_controller)
    config = StubConfig(
        mpc_info=copy.deepcopy(MPC_INFO),
        simulator_info={'time_step': TIME_STEP},
        save_info={'common': {'performance_metrics': {'calc_time': False}}},
    )
    mpc_controllers = StubObject(config=config, executor=None, network=StubObject(links=network_links))
    return NewMpcController(mpc_controllers, intersection)


def update_traffic_flow_model(controller):
    """`optimize` の前半（最適化を解く前まで）と同じ順に呼ぶ。"""
    controller._updateVehicleData()
    controller._updateRoadMaxQueueMap()
    controller._updateFullFlgs()
    controller._updateDt()
    controller._updateTrafficFlowModel()


# --- 初期化 ---

def test_init_road_parameters_snapshot(snapshot):
    controller = build_controller()
    snapshot.assert_match('init', {
        'road_length_info_map': controller.road_length_info_map,
        'road_combinations_map': controller.road_combinations_map,
        'road_combination_params_map': controller.road_combination_params_map,
        'phases': controller.phases,
    })


def test_road_combinations_pair_right_branch_with_first_main_lane():
    controller = build_controller()
    assert controller.road_combinations_map[1] == {1: ['103-1', '101-1'], 2: ['101-2']}


# --- 交通流モデル ---

def test_traffic_flow_model_snapshot(snapshot):
    controller = build_controller()
    update_traffic_flow_model(controller)

    assert controller.vehicle_exist_flg
    snapshot.assert_match('traffic_flow_model', controller.traffic_flow_model)


def test_variable_list_map_snapshot(snapshot):
    controller = build_controller()
    update_traffic_flow_model(controller)

    snapshot.assert_match('variables', {
        'variable_list_map': controller.variable_list_map,
        'variable_length_map': controller.variable_length_map,
        'road_combination_full_flg_map': controller.road_combination_full_flg_map,
        'road_max_queue_map': controller.road_max_queue_map,
    })


def test_traffic_flow_model_shapes_are_consistent():
    controller = build_controller()
    update_traffic_flow_model(controller)
    model = controller.traffic_flow_model
    num_vehicles = sum(len(rows) for rows in default_vehicles_map().values())

    assert model['A'].shape == (num_vehicles, num_vehicles)
    assert model['pos_vehs'].shape == (num_vehicles, 1)
    assert model['B1'].shape == (num_vehicles, NUM_SIGNALS)
    assert model['B2'].shape[0] == model['B3'].shape[0] == num_vehicles
    num_rows = model['C'].shape[0]
    assert model['C'].shape[1] == num_vehicles
    assert model['D1'].shape == (num_rows, NUM_SIGNALS)
    assert model['D2'].shape[0] == model['D3'].shape[0] == model['E'].shape[0] == num_rows
    assert model['E'].shape[1] == 1


def test_no_vehicles_skips_traffic_flow_model():
    controller = build_controller(vehicles_map={})
    update_traffic_flow_model(controller)

    assert not controller.vehicle_exist_flg
    assert controller.traffic_flow_model == {}


def test_d1_of_single_lane_combination_uses_previous_vehicle_signal():
    """今の挙動: 単一車線の組み合わせの D1 は，ループ内で `vehicle_row` を更新しないため，
    直前に処理した組み合わせの最後の車両の信号 ID を使う。

    道路 1 の組み合わせ 2（本線 2 車線目）の車両は左折・左折・直進だが，
    D1 の列は直前の組み合わせ 1 の最後の車両（直進 → 信号 2）のものになる。
    """
    controller = build_controller()
    update_traffic_flow_model(controller)
    D1 = controller.traffic_flow_model['D1']

    # 組み合わせ 1 の 7 台分の行: 先頭車 18 行 + 車線の先頭車 32 行 + その他 5 台 × 44 行
    start = 18 + 32 + 44 * 5
    end = start + 16 + 28 * 2  # 組み合わせ 2 の 3 台分
    _, columns = np.nonzero(D1[start:end])

    assert set(columns.tolist()) == {STRAIGHT - 1}


def test_single_lane_road_without_preceding_branch_vehicles_raises():
    """今の挙動: 最初に車両がいる組み合わせが単一車線だと，D1 の計算で UnboundLocalError になる。

    右折分岐のない道路（-nb のレイアウト）ではすべての組み合わせが単一車線なので，車両がいると落ちる。
    """
    controller = build_controller(
        vehicles_map={1: [vehicle(1, MAIN, 150.0, STRAIGHT)]},
        num_main_lanes=1,
        branch=False,
    )

    with pytest.raises(UnboundLocalError):
        update_traffic_flow_model(controller)


# --- 最適化問題 ---

def test_optimization_problem_snapshot(snapshot):
    controller = build_controller(vehicles_map={
        1: [vehicle(1, RIGHT_LINK, 40.0, RIGHT), vehicle(1, MAIN, 190.0, STRAIGHT)],
        3: [vehicle(3, MAIN, 185.0, STRAIGHT, lane_id=2)],
    })
    update_traffic_flow_model(controller)
    controller._updateOptimizationProblem()

    problem = controller.optimization_problem
    snapshot.assert_match('optimization_problem', {
        key: np.asarray(value, dtype=float) for key, value in problem.items() if isinstance(value, np.ndarray)
    })
