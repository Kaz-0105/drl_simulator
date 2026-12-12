"""道路どうしのつながり（交差点 A の流出道路 → 交差点 B の流入道路）の仕様テスト。"""
import pytest

from objects.road_connections import connect_roads, downstream_intersection
from tests.fakes.stubs import StubObject


def make_road(road_id, input_intersection=None, output_intersection=None):
    return StubObject(
        id=road_id, input_intersection=input_intersection, output_intersection=output_intersection,
        upstream_road=None, downstream_road=None,
    )


def test_connect_roads_sets_both_directions():
    from_road, to_road = make_road(67), make_road(60)

    connect_roads(from_road, to_road)

    assert from_road.get('downstream_road') is to_road
    assert to_road.get('upstream_road') is from_road


def test_connect_roads_accepts_same_pair_twice():
    # 車線ごとに connector があると，同じ道路の組が何度も来る
    from_road, to_road = make_road(67), make_road(60)

    connect_roads(from_road, to_road)
    connect_roads(from_road, to_road)

    assert from_road.get('downstream_road') is to_road
    assert to_road.get('upstream_road') is from_road


def test_connect_roads_rejects_second_downstream_road():
    from_road = make_road(67)
    connect_roads(from_road, make_road(60))

    with pytest.raises(ValueError):
        connect_roads(from_road, make_road(61))


def test_connect_roads_rejects_second_upstream_road():
    to_road = make_road(60)
    connect_roads(make_road(67), to_road)

    with pytest.raises(ValueError):
        connect_roads(make_road(68), to_road)


def test_downstream_intersection_is_where_downstream_road_flows_into():
    next_intersection = StubObject(id=8)
    from_road = make_road(67, input_intersection=StubObject(id=9))
    connect_roads(from_road, make_road(60, output_intersection=next_intersection))

    assert downstream_intersection(from_road) is next_intersection


def test_downstream_intersection_is_none_for_road_leaving_network():
    assert downstream_intersection(make_road(2, input_intersection=StubObject(id=1))) is None
