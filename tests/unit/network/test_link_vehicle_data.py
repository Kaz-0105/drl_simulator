"""`Link.update`（COM から車両データを取り，`vehicles_df` に整形する）の特性テスト。

`vehicles_df` は MPC / DRL が列・dtype・並び順まで前提にして読むので，今の出力をそのまま期待値にする。
"""
from libs.object import Object
from objects.links import Link
from tests.fakes.intersection import make_container
from tests.fakes.stubs import StubObject
from tests.fakes.vissim_com import FakeCom, FakeComCollection, InlineExecutor
from objects.simulator_port import FakeAdapter
from tests.helpers.frames import frame_to_snapshot

LINK_ID = 12


def vehicle(no, pos, lane, route=None, next_link=None, length=4.5, in_queue=False, speed=50.0):
    return {
        'No': no, 'Pos': pos, 'Length': length, 'InQueue': in_queue, 'Speed': speed,
        'Lane': f"{LINK_ID}-{lane}", 'VehRoutSta': route, 'NextLink': next_link,
    }


def make_routing_decisions():
    """経路決定 3（経路 1〜3）と 4（経路 1）。route_id は経路ごとに決めておく。"""
    return make_container(
        StubObject(id=3, vehicle_routes=make_container(
            StubObject(id=1, route_id=1), StubObject(id=2, route_id=2), StubObject(id=3, route_id=3),
        )),
        StubObject(id=4, vehicle_routes=make_container(StubObject(id=1, route_id=2))),
    )


def make_link(rows, road_id=5):
    network = StubObject(
        vehicle_routing_decisions=make_routing_decisions(),
        vissim=StubObject(simulator_port=FakeAdapter()),
    )
    link = Link.__new__(Link)
    Object.__init__(link)
    link.id = LINK_ID
    link.executor = InlineExecutor()
    link.network = network
    link.links = StubObject(network=network)
    link.com = FakeCom(Vehs=FakeComCollection(rows))
    if road_id is not None:
        link.road = StubObject(id=road_id)
    return link


ROWS = [
    vehicle(7, 120.5, lane=1, route='3-2', next_link=20.0, speed=0.0, in_queue=True),
    vehicle(3, 80.25, lane=2, route='4-1', next_link=None, length=10.0),
    vehicle(9, 150.0, lane=1, route=None, next_link=31),
    vehicle(11, 80.25, lane=1, route='3-3', next_link=20, speed=12.5),  # 位置が 3 番と同じ
    vehicle(15, 0.0, lane=2, route='3-1', next_link=None),
]


def test_vehicles_df(snapshot):
    link = make_link(ROWS)
    link.update()
    snapshot.assert_match('vehicles_df', frame_to_snapshot(link.vehicles_df))


def test_vehicles_df_without_road(snapshot):
    link = make_link(ROWS[:2], road_id=None)
    link.update()
    snapshot.assert_match('vehicles_df_without_road', frame_to_snapshot(link.vehicles_df))


def test_vehicles_df_when_all_next_links_are_none(snapshot):
    rows = [vehicle(1, 10.0, lane=1, route='3-1'), vehicle(2, 30.0, lane=1, route='3-2')]
    link = make_link(rows)
    link.update()
    snapshot.assert_match('vehicles_df_next_link_none', frame_to_snapshot(link.vehicles_df))


def test_vehicle_data_is_fetched_in_one_com_call():
    link = make_link(ROWS)
    link.update()
    assert link.com.Vehs.calls == [(
        'GetMultipleAttributes',
        ('No', 'Pos', 'Length', 'InQueue', 'Speed', 'Lane', 'VehRoutSta', 'NextLink'),
    )]


def test_vehicles_df_without_vehicles(snapshot):
    link = make_link([])
    link.update()
    snapshot.assert_match('vehicles_df_empty', frame_to_snapshot(link.vehicles_df))
