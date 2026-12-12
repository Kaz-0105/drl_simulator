"""ScootLegacyController（旧 SCOOT）のスプリット・サイクル長の計算の特性テスト。

十字路 1 つ分（全道路が type 1: 本線 1 車線 + 右折車線）のスタブで ScootLegacyController を作り，
待ち行列・飽和度・スプリット・サイクル長の更新を今の出力と比べる。
"""
import copy

import pytest

from objects.scoot_legacy_controllers import ScootLegacyController
from tests.fakes.intersection import (
    load_phases_df,
    make_container,
    make_road,
    make_vehicles_df,
)
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4

# config.yaml の scoot の値を写したもの（config.yaml を変えてもスナップショットが変わらないように固定する）
SCOOT_INFO = {
    'initial': {'split': [10, 5, 10, 5]},
    'limits': {'cycle': {'max': 60, 'min': 20}, 'split': {'min': 4}},
    'adjustment': {
        'split': {
            'normal': {'saturation': {'threshold': {'up': 0.8, 'down': 0.7}, 'max': 1}},
            'emergency': {
                'priority': ['queue', 'blocked', 'pass'],
                'queue': {'flg': True, 'threshold': {'up': 0.5, 'down': 0.2}, 'max': 3},
                'pass': {'flg': True, 'threshold': 2, 'max': 3},
                'blocked': {'flg': True, 'max': 3},
            },
        },
        'cycle': {
            'normal': {'saturation': {'threshold': {'up': 0.8, 'down': 0.7}, 'max': 1}},
            'emergency': {'queue': {'flg': True, 'threshold': {'up': 0.5, 'down': 0.2}, 'max': 2}},
        },
    },
    'constants': {'spillback_length': 0.8, 'flow_rate': 0.2},
}
TIME_STEP = 2


class FakeSignalController(StubObject):
    """setPhases / deletePhases の呼び出しを記録する。"""

    def __init__(self):
        super().__init__()
        self.calls = []

    def setPhases(self, phases):
        self.calls.append(['set', list(phases)])

    def deletePhases(self, type, steps):
        self.calls.append(['delete', type, steps])


class FakeDataCollectionPoint(StubObject):
    def getFlowRate(self, duration_step):
        return self.flow_rate


def make_points(road_id, inflow_rate, num_pass_vehs=1):
    """流入の計測点 1 つと，交差点の進行方向（左折・直進・右折）ごとの計測点。"""
    points = [FakeDataCollectionPoint(id=1, type='input', route_id=None, flow_rate=inflow_rate, current_num_vehs=0)]
    for route_id in (1, 2, 3):
        points.append(FakeDataCollectionPoint(
            id=1 + route_id, type='intersection', route_id=route_id,
            flow_rate=0.1 * route_id + 0.01 * road_id, current_num_vehs=num_pass_vehs,
        ))
    return make_container(*points)


# 本線 200 m，150 m 地点で右折車線（コネクタ 5 m + 45 m）が分岐。分岐後の長さは直進・右折とも 50 m。
# id: 本線 = 100 * road_id + 1，コネクタ = + 2，右折車線 = + 3
ROAD_SETTINGS = {
    # 道路 1: 待ち行列は分岐後に収まっている
    1: {'main_queue': 30.0, 'right_queue': 20.0, 'inflow_rate': 0.30, 'vehicles': []},
    # 道路 2: 直進・右折とも分岐点まで延伸
    2: {'main_queue': 80.0, 'right_queue': 60.0, 'inflow_rate': 0.45, 'vehicles': [
        {'link_id': 201, 'position': 190.0}, {'link_id': 201, 'position': 170.0}, {'link_id': 201, 'position': 160.0},
        {'link_id': 202, 'position': 2.0},
    ]},
    # 道路 3: Vissim の待ち行列は長いが，分岐後の最後尾は信号の近く
    3: {'main_queue': 70.0, 'right_queue': 0.0, 'inflow_rate': 0.20, 'vehicles': [
        {'link_id': 301, 'position': 195.0},
    ]},
    # 道路 4: 右折車線が詰まって直進をふさいでいる
    4: {'main_queue': 10.0, 'right_queue': 55.0, 'inflow_rate': 0.10, 'vehicles': [
        {'link_id': 402, 'position': 1.0},
    ]},
}


def build_controller(road_settings=None):
    road_settings = ROAD_SETTINGS if road_settings is None else road_settings
    roads = []
    for road_id in range(1, NUM_ROADS + 1):
        settings = road_settings[road_id]
        road = make_road(
            road_id, num_main_lanes=1, road_type=1,
            vehicles_df=make_vehicles_df(settings['vehicles']),
            turn_ratios={1: 0.2, 2: 0.6, 3: 0.2},
            data_collection_points=make_points(road_id, settings['inflow_rate']),
        )
        road.main_link.current_queue_length = settings['main_queue']
        road.right_link.current_queue_length = settings['right_queue']
        roads.append(road)

    network = StubObject(simulation=StubObject(time_step=TIME_STEP), current_time=0)
    scoot_controllers = StubObject(
        config=StubConfig(scoot_legacy_info=copy.deepcopy(SCOOT_INFO), phases_df_map={NUM_ROADS: load_phases_df(NUM_ROADS)}),
        executor=None,
        shared_resources=None,
        network=network,
    )
    intersection = StubObject(signal_controller=FakeSignalController(), input_roads=make_container(*roads))
    controller = ScootLegacyController(scoot_controllers, intersection, id=1)

    # ScootLegacyControllers._initElements と同じく，全交差点で共有する max_outflow_rate_map を設定する
    controller.max_outflow_rate_map = {
        (NUM_ROADS, 1, route_id, road.get('max_speed')): {}
        for road in roads for route_id in range(1, NUM_ROADS)
    }
    return controller


def summarize(controller):
    """スナップショットに保存する状態（deque は list に直す）。"""
    return {
        'params': copy.deepcopy(controller.params),
        'remain_steps_info': {
            'cycle': controller.remain_steps_info['cycle'],
            'split': [copy.deepcopy(partition) for partition in controller.remain_steps_info['split']],
        },
        'current_split_changes_map': dict(controller.current_split_changes_map),
        'signal_calls': controller.signal_controller.calls,
    }


# --- 初期化 ---

def test_init_snapshot(snapshot):
    controller = build_controller()
    snapshot.assert_match('init', {
        **summarize(controller),
        'phases_map': controller.phases_map,
        'branch_info_map': controller.branch_info_map,
        'from_pos_map': controller.from_pos_map,
        'sig_pos_map': controller.sig_pos_map,
    })


def test_init_sets_first_phase_for_its_split():
    controller = build_controller()
    assert controller.signal_controller.calls == [['set', [1] * 10]]
    # 初期スプリットはフェーズ ID 順（1, 2, 3, 4），表示順は PHASE_ORDER_LIST（1 → 3 → 2 → 4）
    assert controller.params == {'split': {1: 10, 2: 5, 3: 10, 4: 5}, 'cycle': 30}


# --- 交通状況の更新 ---

def test_queue_and_blocked_info_snapshot(snapshot):
    controller = build_controller()
    controller._updateQueueInfo()
    controller._updateBlockedInfo()

    snapshot.assert_match('queue_and_blocked', {
        'current_queue_map': controller.current_queue_map,
        'current_max_queue_map': controller.current_max_queue_map,
        'max_queue_map': controller.max_queue_map,
        'blocked_map': controller.blocked_map,
    })


def test_queue_info_uses_tail_vehicle_when_vissim_queue_passes_branch():
    controller = build_controller()
    controller._updateQueueInfo()

    # 道路 3: Vissim の待ち行列 70 m は分岐後の長さ 50 m を超えるが，最後尾の車両は信号の 5 m 手前
    assert controller.current_queue_map[3]['straight'] == pytest.approx(5.0)
    # 道路 2: 最後尾が分岐後の長さの 8 割以上まで来ているので Vissim の値を使う
    assert controller.current_queue_map[2]['straight'] == pytest.approx(80.0)


def test_flow_rate_and_saturation_info_snapshot(snapshot):
    controller = build_controller()
    controller._updateFlowRateInfo()
    controller._updateSaturationInfo()

    snapshot.assert_match('saturation', {
        'saturation_map': controller.saturation_map,
        'phase_max_saturation_map': controller.phase_max_saturation_map,
        'phase_avg_saturation_map': controller.phase_avg_saturation_map,
        'max_outflow_rate_map': {str(key): value for key, value in controller.max_outflow_rate_map.items()},
    })


# --- スプリット・サイクル長の調整 ---

CYCLE_CASES = {
    # 現在のフェーズ 1 の待ち行列が長い → サイクルを延ばす
    'long_queue': {
        'current_max_queue_map': {1: 0.1, 2: 0.6, 3: 0.1, 4: 0.1},
        'max_queue_map': {1: 0.7, 2: 0.6, 3: 0.1, 4: 0.1},
        'phase_max_saturation_map': {1: 0.75, 2: 0.75, 3: 0.75, 4: 0.75},
    },
    # どのフェーズも空いている → サイクルを縮める
    'short_queue': {
        'current_max_queue_map': {1: 0.05, 2: 0.1, 3: 0.0, 4: 0.15},
        'max_queue_map': {1: 0.1, 2: 0.1, 3: 0.0, 4: 0.15},
        'phase_max_saturation_map': {1: 0.3, 2: 0.9, 3: 0.2, 4: 0.75},
    },
    # 待ち行列は中くらいで，飽和度だけで決まる
    'saturation_only': {
        'current_max_queue_map': {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.3},
        'max_queue_map': {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.3},
        'phase_max_saturation_map': {1: 0.9, 2: 0.85, 3: 0.5, 4: 0.75},
    },
}


@pytest.mark.parametrize('case', CYCLE_CASES)
def test_update_cycle_snapshot(snapshot, case):
    controller = build_controller()
    for name, value in CYCLE_CASES[case].items():
        setattr(controller, name, dict(value))

    phase_change_map = controller._getPhaseChangeMap()
    controller._updateCycle()

    snapshot.assert_match(f"cycle_{case}", {'phase_change_map': phase_change_map, **summarize(controller)})


SPLIT_CASES = {
    # 現在のフェーズ（1）の飽和度が次のフェーズより高い → 延ばす。待ち行列はどれも中くらいなので，
    # 飽和度が最も低いフェーズ（3）から 1 ステップもらう
    'increment_by_saturation': {
        'current_max_queue_map': {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.3},
        'phase_avg_saturation_map': {1: 0.9, 2: 0.5, 3: 0.4, 4: 0.5},
        'phase_max_saturation_map': {1: 0.9, 2: 0.5, 3: 0.4, 4: 0.6},
    },
    # 飽和度が最も低いのはフェーズ 3 だが，待ち行列の短いフェーズ（4）を優先して 1 ステップもらう
    'increment_from_short_queue': {
        'current_max_queue_map': {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.1},
        'phase_avg_saturation_map': {1: 0.9, 2: 0.5, 3: 0.4, 4: 0.5},
        'phase_max_saturation_map': {1: 0.9, 2: 0.5, 3: 0.4, 4: 0.6},
    },
    # 現在のフェーズの飽和度が低い → 縮めて，待ち行列の長いフェーズ（2）に回す
    'decrement_to_long_queue': {
        'current_max_queue_map': {1: 0.3, 2: 0.7, 3: 0.6, 4: 0.3},
        'phase_avg_saturation_map': {1: 0.2, 2: 0.5, 3: 0.4, 4: 0.5},
        'phase_max_saturation_map': {1: 0.2, 2: 0.5, 3: 0.4, 4: 0.6},
    },
}


@pytest.mark.parametrize('case', SPLIT_CASES)
def test_update_split_snapshot(snapshot, case):
    controller = build_controller()
    for name, value in SPLIT_CASES[case].items():
        setattr(controller, name, dict(value))
    # 現在のフェーズの残りを 1 ステップにして，スプリットを変えられる状態にする
    for _ in range(9):
        controller._proceedOneStep()
    assert controller.split_change_flg

    controller._updateSplit()

    snapshot.assert_match(f"split_{case}", summarize(controller))


# --- 一連の更新 ---

def test_update_sequence_snapshot(snapshot):
    """同じ交通状況のまま 3 サイクル分ほど update を繰り返したときの，スプリット・サイクル長の推移。"""
    controller = build_controller()
    history = []
    for step in range(100):
        controller.network.current_time = step * TIME_STEP
        controller.update()
        history.append({
            'step': step,
            'phase': controller.current_phase,
            'split': dict(controller.params['split']),
            'cycle': controller.params['cycle'],
            'remain_cycle': controller.remain_steps_info['cycle'],
        })

    snapshot.assert_match('update_sequence', {
        'history': history,
        'signal_calls': controller.signal_controller.calls,
    })
