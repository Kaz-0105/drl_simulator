"""`Road.summarizeData`（リンクごとの `vehicles_df` を道路にまとめ，記録を足す）の特性テスト。"""
import pandas as pd
import pytest

from libs.object import Object
from objects.roads import Road
from tests.fakes.intersection import make_container
from tests.fakes.stubs import StubObject
from tests.helpers.frames import frame_to_snapshot

COLUMNS = ['id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'next_link_id', 'link_id', 'road_id', 'route_id']
EMPTY_COLUMNS = ['id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'link_id', 'next_link_id', 'road_id', 'route_id']


def link_vehicles(link_id, rows):
    """Link が作るのと同じ列の並びの vehicles_df。rows は (id, position, speed, in_queue, next_link_id, route_id)。"""
    data = {column: [] for column in COLUMNS}
    for vehicle_id, position, speed, in_queue, next_link_id, route_id in rows:
        data['id'].append(vehicle_id)
        data['position'].append(position)
        data['length'].append(4.5)
        data['in_queue'].append(in_queue)
        data['speed'].append(speed)
        data['lane_id'].append(1)
        data['next_link_id'].append(next_link_id)
        data['link_id'].append(link_id)
        data['road_id'].append(5)
        data['route_id'].append(route_id)
    df = pd.DataFrame(data)
    return df.sort_values(by='position', ascending=False).reset_index(drop=True)


def empty_link_vehicles():
    return pd.DataFrame(columns=EMPTY_COLUMNS)


def make_road(link_dfs, num_roads=4, current_time=11.0):
    road = Road.__new__(Road)
    Object.__init__(road)
    road.id = 5
    road.max_speed = 50
    road.speed_record_list = []
    road.num_vehs_record_list = []
    road.links = make_container(*[StubObject(id=index, vehicles_df=df) for index, df in enumerate(link_dfs, start=1)])
    road.output_intersection = StubObject(num_roads=num_roads) if num_roads is not None else None
    road.network = StubObject(current_time=current_time)
    return road


def summarize(road):
    road.summarizeData()
    result = {'vehicles_df': frame_to_snapshot(road.vehicles_df)}
    if road.has('route_num_vehs_map'):
        result['route_num_vehs_map'] = road.route_num_vehs_map
        result['route_num_vehs_types'] = [type(value).__name__ for value in road.route_num_vehs_map.values()]
    result['speed_record_list'] = road.speed_record_list
    result['num_vehs_record_list'] = road.num_vehs_record_list
    result['record_value_types'] = [
        type(record['value']).__name__ for record in road.speed_record_list + road.num_vehs_record_list
    ]
    return result


def three_links():
    return [
        link_vehicles(101, [(1, 180.0, 40.0, False, 102.0, 2), (2, 60.0, 0.0, True, None, 2)]),
        empty_link_vehicles(),
        link_vehicles(102, [(3, 5.0, 10.0, False, None, 3)]),  # next_link_id がすべて None（object 列）
        link_vehicles(103, [(4, 30.0, 0.0, True, 900.0, 3), (5, 60.0, 5.0, True, 900.0, 1), (6, 12.0, 8.0, False, None, 0)]),
    ]


def test_summarize_input_road(snapshot):
    snapshot.assert_match('input_road', summarize(make_road(three_links())))


def test_summarize_appends_records_each_step(snapshot):
    road = make_road(three_links())
    road.summarizeData()
    road.network.current_time = 13.0
    road.links = make_container(StubObject(id=1, vehicles_df=link_vehicles(101, [(1, 190.0, 30.0, False, 102.0, 2)])))
    snapshot.assert_match('two_steps', summarize(road))


def test_summarize_without_vehicles(snapshot):
    snapshot.assert_match('no_vehicles', summarize(make_road([empty_link_vehicles(), empty_link_vehicles()])))


def test_summarize_road_without_output_intersection(snapshot):
    snapshot.assert_match('not_input_road', summarize(make_road(three_links(), num_roads=None)))


def test_summarize_three_way_intersection(snapshot):
    links = [link_vehicles(101, [(1, 10.0, 0.0, True, None, 1), (2, 20.0, 0.0, True, None, 2), (3, 30.0, 0.0, True, None, 0)])]
    snapshot.assert_match('three_way', summarize(make_road(links, num_roads=3)))


def test_route_id_outside_of_intersection_raises():
    links = [link_vehicles(101, [(1, 10.0, 0.0, True, None, 3)])]
    with pytest.raises(KeyError):
        make_road(links, num_roads=3).summarizeData()
