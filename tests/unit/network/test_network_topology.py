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
