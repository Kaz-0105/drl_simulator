"""道路網の初期化（オブジェクトの作成と紐づけ）の特性テスト。

Vissim から記録した道路網（tests/fixtures/vissim_net/）で Network.buildTopology を実行し，
できあがったオブジェクトどうしの紐づけ（属性ごとの参照先と，Container の要素の順番）を期待値と比べる。
"""
import pytest

from objects.network_builder import parseNumbers
from tests.fakes.vissim_net import make_network
from tests.helpers.record_vissim_net import NET_COLLECTION_CHILD_MAP
from tests.helpers.object_graph import describe_network

# 7-4-1: 交差点 7 つ（道路どうしのつながりあり），7-4-1-nb: 右折分岐なし（道路 type 3），1-4-1: 交差点 1 つ
LAYOUT_NAMES = ['7-4-1', '7-4-1-nb', '1-4-1']


@pytest.mark.parametrize('layout_name', LAYOUT_NAMES)
def test_topology(layout_name, snapshot):
    network = make_network(layout_name, control_method='mpc')
    network.buildTopology()
    snapshot.assert_match(f"topology_{layout_name}", describe_network(network))


# 制御手法で変わるのは，交差点・信号の制御器の置き場と，信号の予定を入れる deque の長さだけ
@pytest.mark.parametrize('control_method', ['drl', 'scoot', 'scoot_legacy', 'max_pressure'])
def test_topology_by_control_method(control_method, snapshot):
    network = make_network('7-4-1', control_method=control_method)
    network.buildTopology()
    description = describe_network(network, class_names={'Intersection', 'SignalController', 'SignalGroup'})
    del description['ledgers']
    snapshot.assert_match(f"topology_7-4-1_{control_method}", description)


def test_topology_reads_attributes_per_collection():
    """初期化の COM の値は，コレクションごとに GetMultipleAttributes の 1 回でまとめて読む（要素ごとに AttValue を呼ばない）。"""
    network = make_network('7-4-1', control_method='mpc')
    network.buildTopology()

    port = network.vissim.simulator_port
    read_calls = [call for call in port.calls if call[0] == 'read_attributes']
    num_nested_collections = (
        network.links.count()                          # 各リンクの Lanes
        + network.vehicle_routing_decisions.count()    # 各経路決定の VehRoutSta
        + network.signal_controllers.count()           # 各信号制御器の SGs
    )
    assert len(read_calls) == len(NET_COLLECTION_CHILD_MAP) + num_nested_collections
    assert {call[0] for call in port.calls} <= {'read_attributes', 'get_all', 'get_child'}


@pytest.mark.parametrize('value, expected', [
    ('1', [1]),
    ('3,12', [3, 12]),
    (5, [5]),
    ('', []),
    (None, []),
])
def test_parse_numbers(value, expected):
    # 複数の要素を指す属性（DelayMeasurement の VehTravTmMeas など）は '3,12' のようなカンマ区切りで返る
    assert parseNumbers(value) == expected


@pytest.mark.parametrize('layout_name', LAYOUT_NAMES)
def test_next_episode_reuses_topology_and_clears_state(layout_name, monkeypatch):
    network = make_network(layout_name, control_method='drl')
    network.buildTopology()
    port = network.vissim.simulator_port
    port.calls.clear()
    road = network.roads.getAll()[0]
    link = road.main_link
    lane = link.lanes.getAll()[0]
    road.vehicles_df = link.vehicles_df = lane.vehicles_df = object()
    road.route_num_vehs_map = {1: 3}
    road.speed_record_list.append(1)
    road.num_vehs_record_list.append(1)
    road.speed_record_df = road.num_vehs_record_df = object()
    controller = network.signal_controllers.getAll()[0]
    group = controller.signal_groups.getAll()[0]
    intersection = controller.intersection
    intersection.master_agent = object()
    intersection.local_agent = controller.local_agent = object()
    controller.future_phase_ids.append(1)
    group.future_signal_colors.append(3)
    group.last_requested_signal_color = 3
    counter = network.queue_counters.getAll()[0]
    delay = network.delay_measurements.getAll()[0]
    for element in (controller, group, counter, delay):
        element.record_list.append(1)
        element.record_df = object()
    measurement = network.data_collection_measurements.getAll()[0]
    measurement.update(9)
    measurement.num_vehs_record_df = object()
    monkeypatch.setattr(network, '_initProps', lambda: None)
    monkeypatch.setattr(network, '_initControllers', lambda: None)
    monkeypatch.setattr(network, '_setParametersToVissim', lambda: None)

    network.activate(reuse_topology=True)

    assert not port.calls
    assert network.roads.getAll()[0] is road
    assert road.main_link is link and link.lanes.getAll()[0] is lane
    assert all(not element.has('vehicles_df') for element in (road, link, lane))
    assert not road.has('route_num_vehs_map')
    assert not road.speed_record_list and not road.num_vehs_record_list
    assert road.speed_record_df is road.num_vehs_record_df is None
    assert not controller.future_phase_ids and not group.future_signal_colors
    assert group.last_requested_signal_color is None
    assert intersection.master_agent is None
    assert intersection.local_agent is controller.local_agent is None
    for element in (controller, group, counter, delay):
        assert element.record_list == []
        assert element.record_df is None
    assert measurement.current_num_vehs == 0
    assert measurement.num_vehs_record_list == []
    assert measurement.num_vehs_record_df is None
