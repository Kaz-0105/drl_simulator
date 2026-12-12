"""MaxPressureController の仕様テスト。

十字路 1 つ分のスタブで MaxPressureController を作り，道路の車両データから
移動の圧力を求めて，信号制御器にフェーズを渡すところまでを確かめる。

道路の order: 流入・流出とも 1〜4。進路 1: 左折，2: 直進，3: 右折。
流出道路 order 3 だけが次の交差点につながっていて（下流の車両を数える），ほかは網の外に出る。
"""
import pytest

from libs.container import Container
from objects.max_pressure_controllers import MaxPressureController
from tests.fakes.intersection import LEFT, RIGHT, STRAIGHT, load_phase_map, make_vehicles_df
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4
DECISION_STEPS = 3
EQUAL_RATIOS = {LEFT: 1, STRAIGHT: 1, RIGHT: 1}


class FakeSignalController(StubObject):
    """setPhases の呼び出しを記録する。remaining_steps と current_phase_id はテストで書き換える。"""

    def __init__(self):
        super().__init__(phase_map=load_phase_map(NUM_ROADS), remaining_steps=0, current_phase_id=0)
        self.calls = []

    def setPhases(self, phase_ids):
        self.calls.append(list(phase_ids))


def vehicles(routes, in_queue=None):
    in_queue = in_queue if in_queue is not None else [1] * len(routes)
    return make_vehicles_df([
        {'position': 10.0 * index, 'link_id': 1, 'road_id': 1, 'route_id': route_id, 'in_queue': queued}
        for index, (route_id, queued) in enumerate(zip(routes, in_queue))
    ])


def make_road(road_id, routes=(), in_queue=None, next_intersection=None):
    return StubObject(
        id=road_id, vehicles_df=vehicles(list(routes), in_queue),
        turn_ratios=dict(EQUAL_RATIOS), output_intersection=next_intersection,
    )


def make_controller(input_routes, downstream_routes=(), count_type='all', downstream_in_queue=None):
    """input_routes: {流入道路の order: [route_id, ...]}，downstream_routes: 流出道路 order 3 の先の車両。"""
    input_roads, output_roads = Container(), Container()
    for order_id in range(1, NUM_ROADS + 1):
        input_roads.add(make_road(order_id, input_routes.get(order_id, ())), order_id)

        next_intersection = StubObject(id=2) if order_id == 3 else None
        routes = downstream_routes if order_id == 3 else ()
        in_queue = downstream_in_queue if order_id == 3 else None
        output_roads.add(make_road(10 + order_id, routes, in_queue, next_intersection), order_id)

    signal_controller = FakeSignalController()
    intersection = StubObject(
        id=1, num_roads=NUM_ROADS, input_roads=input_roads, output_roads=output_roads,
        signal_controller=signal_controller,
    )
    config = StubConfig(max_pressure_info={
        'decision_steps': DECISION_STEPS,
        'count_type': count_type,
        'phases': {'3-road': 4, '4-road': 4},
    })
    controllers = StubObject(config=config, executor=None, network=StubObject())
    return MaxPressureController(controllers, intersection, id=1), signal_controller


def test_uses_only_configured_number_of_phases():
    controller, _ = make_controller({})
    assert sorted(controller.get('phase_map')) == [1, 2, 3, 4]


def test_does_nothing_while_phases_remain():
    controller, signal_controller = make_controller({1: [RIGHT] * 6})
    signal_controller.remaining_steps = 2

    controller.update()

    assert signal_controller.calls == []


def test_sets_max_pressure_phase_for_decision_steps():
    # 道路 1 の右折 6 台（フェーズ 3），道路 2 の直進 2 台（フェーズ 2）
    controller, signal_controller = make_controller({1: [RIGHT] * 6, 2: [STRAIGHT] * 2})

    controller.update()

    assert signal_controller.calls == [[3] * DECISION_STEPS]
    assert controller.get('phase_pressure_map') == pytest.approx({1: 0.0, 2: 2.0, 3: 6.0, 4: 0.0})


def test_subtracts_downstream_load():
    # 道路 1 の直進（流出道路 order 3 へ）は 3 台だが，下流に 10 台いる → 3 - 10/3
    controller, signal_controller = make_controller(
        {1: [STRAIGHT] * 3, 2: [STRAIGHT]},
        downstream_routes=[STRAIGHT] * 10,
    )

    controller.update()

    load = 10 / 3
    movement_pressure_map = controller.get('movement_pressure_map')
    assert movement_pressure_map[(1, STRAIGHT)] == pytest.approx(3 - load)
    assert movement_pressure_map[(2, STRAIGHT)] == pytest.approx(1.0)
    # 流出道路 order 3 へは道路 2 の左折・道路 4 の右折も流れるので，それらにも下流の車両が効く
    assert movement_pressure_map[(2, LEFT)] == pytest.approx(-load)
    assert movement_pressure_map[(4, RIGHT)] == pytest.approx(-load)

    # フェーズ 1: 道路 1 左・直，道路 3 左・直 / 2: 道路 2 左・直，道路 4 左・直
    # フェーズ 3: 道路 1 右，道路 2 左，道路 3 右，道路 4 左 / 4: 道路 1 左，道路 2 右，道路 3 左，道路 4 右
    assert controller.get('phase_pressure_map') == pytest.approx({
        1: 3 - load, 2: 1 - load, 3: -load, 4: -load,
    })
    assert signal_controller.calls == [[1] * DECISION_STEPS]


def test_keeps_current_phase_on_tie():
    controller, signal_controller = make_controller({})
    signal_controller.current_phase_id = 4

    controller.update()

    assert signal_controller.calls == [[4] * DECISION_STEPS]


def test_count_type_queue_counts_only_queued_vehicles():
    controller, _ = make_controller(
        {},
        downstream_routes=[STRAIGHT] * 6,
        downstream_in_queue=[1, 1, 1, 0, 0, 0],
        count_type='queue',
    )
    controller.update()

    # 下流で待っている 3 台だけを数える → 道路 1 の直進の圧力は -3/3
    assert controller.get('movement_pressure_map')[(1, STRAIGHT)] == pytest.approx(-1.0)


def test_rejects_unknown_count_type():
    with pytest.raises(NotImplementedError):
        make_controller({}, count_type='unknown')
