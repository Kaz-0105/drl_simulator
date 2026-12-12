"""ScootControllers / ScootController（objects/scoot_controllers.py）のテスト。

道路・感知器・信号はスタブにし，感知器の台数を与えて，信号の進行と最適化器の動きを確かめる。
"""
import copy

import numpy as np
import pytest

from libs.container import Container
from objects.scoot_controllers import ScootControllers, find_upstream_intersection
from tests.fakes.intersection import load_phase_map, make_container
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4
TIME_STEP = 2

SCOOT_INFO = {
    'stages': {'4-road': [1, 3, 2, 4]},
    'initial': {'stage_steps': {'4-road': [10, 5, 10, 5]}},
    'limits': {'cycle': {'min': 20, 'max': 60}, 'stage': {'min': 4}},
    'detector': {'smoothing': 0.2},
    'dispersion': {'alpha': 0.0, 'beta': 1.0},
    'saturation_flow': {
        'per_lane': 0.5,
        'lane_groups': {'4-road': {1: [{'routes': [1, 2], 'lanes': 1}, {'routes': [3], 'lanes': 1}]}},
    },
    'split': {'change_steps': 2, 'permanent_change_steps': 1},
    'offset': {'flg': True, 'change_steps': 2, 'stop_weight': 10},
    'cycle': {
        'interval': 120,
        'target_saturation': 0.9,
        'change_steps': [{'max_cycle': 32, 'steps': 2}, {'max_cycle': None, 'steps': 4}],
    },
}


class FakeSignalController(StubObject):
    def __init__(self):
        super().__init__(phase_map=load_phase_map(NUM_ROADS))
        self.phases = []

    def setPhases(self, phase_ids):
        self.phases.extend(phase_ids)


def make_link(link_id, road=None):
    return StubObject(id=link_id, road=road, from_links=Container())


def connect(from_link, to_link):
    """from_link → コネクタ → to_link"""
    connector = StubObject(id=1000 + from_link.get('id'), from_link=from_link, to_link=to_link, from_links=Container())
    to_link.from_links.add(connector)


def make_input_road(road_id, counts, length=100.0, detector_position=10.0, max_speed=36):
    """流入道路。counts は感知器の台数を返す関数（呼ぶたびに 1 ステップ分）。"""
    road = StubObject(id=road_id, type=1, length=length, max_speed=max_speed,
                      turn_ratios={1: 0.2, 2: 0.6, 3: 0.2}, input_intersection=None)
    road.main_link = make_link(10 * road_id, road)
    detector = DetectorStub(counts, type='input', link=road.main_link, position=detector_position)
    road.data_collection_points = make_container(detector)
    return road


class DetectorStub(StubObject):
    def __init__(self, counts, **attributes):
        super().__init__(id=1, **attributes)
        self.counts = counts

    @property
    def current_num_vehs(self):
        return self.counts()


def make_intersection(intersection_id, counts_map):
    roads = {order_id: make_input_road(100 * intersection_id + order_id, counts_map[order_id]) for order_id in range(1, NUM_ROADS + 1)}
    input_roads = Container()
    for order_id, road in roads.items():
        input_roads.add(road, order_id)
    return StubObject(id=intersection_id, num_roads=NUM_ROADS, signal_controller=FakeSignalController(), input_roads=input_roads)


def build(intersections, scoot_info=None):
    simulation = StubObject(time_step=TIME_STEP, current_time=0)
    network = StubObject(
        simulation=simulation,
        intersections=make_container(*intersections),
    )
    config = StubConfig(scoot_info=copy.deepcopy(scoot_info or SCOOT_INFO), simulator_info={'num_red_steps': 1})
    network.config = config
    network.executor = None
    return ScootControllers(network)


def run(controllers, num_steps):
    simulation = controllers.network.simulation
    for _ in range(num_steps):
        controllers.update()
        simulation.current_time += TIME_STEP


def constant(value):
    return lambda: value


# --- 上流の交差点の探索 ---

def test_find_upstream_intersection_follows_connectors():
    upstream_intersection = StubObject(id=1)
    output_road = StubObject(id=9, input_intersection=upstream_intersection)
    output_link = make_link(90, output_road)
    middle_link = make_link(95, None)  # 交差点の間の中間リンク
    input_link = make_link(10, StubObject(id=1, input_intersection=None))
    connect(output_link, middle_link)
    connect(middle_link, input_link)

    assert find_upstream_intersection(input_link) is upstream_intersection


def test_find_upstream_intersection_returns_none_at_network_boundary():
    input_link = make_link(10, StubObject(id=1, input_intersection=None))
    assert find_upstream_intersection(input_link) is None


# --- 1 交差点 ---

def test_single_intersection_runs_initial_plan_and_forms_own_region():
    controllers = build([make_intersection(1, {order_id: constant(0) for order_id in range(1, 5)})])
    controller = controllers[1]

    assert controllers.regions == [[1]]
    assert not controller.has_neighbors
    # 感知器は停止線の 90 m 手前，10 m/s → 9 秒 → 4〜5 ステップ（round(4.5) = 4）
    assert controller.travel_steps_map[1] == 4

    run(controllers, 60)
    phases = controller.signal_controller.phases
    one_cycle = [1] * 10 + [3] * 5 + [2] * 10 + [4] * 5
    assert phases == one_cycle * 2
    # 車が来なければ計画は変わらない
    assert controller.stage_steps == [10, 5, 10, 5]


def test_profile_records_detector_counts_by_cycle_position():
    step = {'count': 0}

    def counts():
        # update の k 回目に読む台数は，直前（k - 1 回目）に出したステップの分。
        # サイクルの 3 ステップ目（位置 2）だけ 2 台にする
        return 2 if (step['count'] - 1) % 30 == 2 else 0

    counts_map = {order_id: constant(0) for order_id in range(1, 5)}
    counts_map[1] = counts
    controllers = build([make_intersection(1, counts_map)])
    controller = controllers[1]

    for _ in range(61):
        controllers.update()
        step['count'] += 1

    profile = controller.profile_map[1]
    assert profile[2] == pytest.approx(2.0)
    assert profile.sum() == pytest.approx(2.0)
    assert controller.profile_ready


def test_split_gives_more_green_to_busy_approach():
    # 道路 1・3（フェーズ 1 で直進が青）に多く，ほかは少なく来る
    counts_map = {1: constant(0.6), 2: constant(0.1), 3: constant(0.6), 4: constant(0.1)}
    scoot_info = copy.deepcopy(SCOOT_INFO)
    scoot_info['cycle']['interval'] = 10 ** 6  # Cycle 最適化は動かさない
    controllers = build([make_intersection(1, counts_map)], scoot_info)
    controller = controllers[1]

    run(controllers, 30 * 6)
    # フェーズ 1 のステージが延び，サイクル長は変わらない
    assert controller.stage_steps[0] > 10
    assert controller.cycle == 30


# --- 2 交差点 ---

def make_pair(counts_1=None, counts_2=None):
    """交差点 1 の流出道路 → 交差点 2 の流入道路（order 4）でつながった 2 交差点。"""
    counts_1 = counts_1 or {order_id: constant(0.2) for order_id in range(1, 5)}
    counts_2 = counts_2 or {order_id: constant(0.2) for order_id in range(1, 5)}
    intersection_1 = make_intersection(1, counts_1)
    intersection_2 = make_intersection(2, counts_2)

    output_road = StubObject(id=50, input_intersection=intersection_1)
    connect(make_link(500, output_road), intersection_2.input_roads[4].main_link)
    return intersection_1, intersection_2


def test_connected_intersections_share_region_and_links():
    controllers = build(list(make_pair()))
    assert controllers.regions == [[1, 2]]
    assert controllers[2].upstream_map == {1: None, 2: None, 3: None, 4: 1}
    assert [(controller.get('id'), order_id) for controller, order_id in controllers[1].downstream_links] == [(2, 4)]


def test_connected_intersections_need_same_initial_cycle():
    scoot_info = copy.deepcopy(SCOOT_INFO)
    intersection_1, intersection_2 = make_pair()
    controllers = build([intersection_1, intersection_2], scoot_info)
    # 交差点 2 だけ初期のサイクル長を変えると，組み立てで止まる
    scoot_info['initial']['stage_steps']['4-road'] = [12, 5, 10, 5]
    with pytest.raises(ValueError):
        controllers[2].set('stage_steps', [12, 5, 10, 5])
        controllers._connectControllers()


def test_offset_moves_upstream_signal_toward_platoon():
    controllers = build(list(make_pair()))
    upstream, downstream = controllers[1], controllers[2]

    # 交差点 2 の流入道路 4 のかたまりが，交差点 2 の直進の青（16〜24 ステップ目）の少し前に停止線に着いている
    # （感知器の位置 9〜12 → 走行時間 4 ステップ → 停止線 13〜16）。交差点 1 を遅らせると青に入る
    profile = np.zeros(30)
    profile[9:13] = 1.0
    downstream.profile_map[4] = profile
    for controller in (upstream, downstream):
        for order_id in controller.num_samples_map:
            controller.num_samples_map[order_id][:] = 10
            if controller is upstream or order_id != 4:
                controller.profile_map[order_id][:] = 0.0

    # 交差点 1 の最後のステージの終わり近くまで進めて，Offset 最適化を動かす
    upstream.started_flg = True
    upstream.stage_index = 3
    upstream.elapsed_steps = 2
    upstream.cycle_position = 27
    upstream._optimizeOffset()

    assert upstream.pending_offset == 2
    assert upstream.cycle_steps[3] == 5 + 2

    # 次のサイクルの始まりで，下流の到着パターンもずれる
    delta = upstream.pending_offset
    upstream._startCycle()
    assert downstream.profile_map[4].tolist() == np.roll(profile, delta).tolist()


def test_isolated_intersection_skips_offset():
    controllers = build([make_intersection(1, {order_id: constant(0.3) for order_id in range(1, 5)})])
    controller = controllers[1]
    for _ in range(30 * 4):
        run(controllers, 1)
        assert controller.pending_offset == 0
    # 最後のステージは Offset で延び縮みしない
    assert controller.signal_controller.phases[25:30] == [4] * 5


# --- Cycle ---

def test_cycle_grows_when_saturated_and_shrinks_when_light():
    heavy = {order_id: constant(0.8) for order_id in range(1, 5)}
    controllers = build([make_intersection(1, heavy)])
    run(controllers, 60 * 6)
    assert controllers[1].cycle > 30

    light = {order_id: constant(0.02) for order_id in range(1, 5)}
    controllers = build([make_intersection(1, light)])
    run(controllers, 60 * 6)
    assert controllers[1].cycle < 30
    assert controllers[1].cycle >= SCOOT_INFO['limits']['cycle']['min']


def test_cycle_change_applies_to_whole_region():
    heavy = {order_id: constant(0.8) for order_id in range(1, 5)}
    controllers = build(list(make_pair(heavy, {order_id: constant(0.05) for order_id in range(1, 5)})))
    run(controllers, 60 * 6)
    assert controllers[1].cycle == controllers[2].cycle
    assert controllers[1].cycle > 30
