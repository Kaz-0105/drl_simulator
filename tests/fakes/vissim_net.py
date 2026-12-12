"""記録した Vissim の道路網（tests/fixtures/vissim_net/<レイアウト名>.json）から，偽の `Net` と Network を作る。

JSON は tests/helpers/record_vissim_net.py で Vissim から書き出したもの。
初期化（オブジェクトの作成と紐づけ）で読む COM の値だけを持つので，毎ステップの更新には使えない。
"""
import json
import re
from pathlib import Path

import pandas as pd

from libs.layout import findLayoutDirPath
from objects.network import Network
from objects.simulator_port import FakeAdapter
from tests.fakes.stubs import StubConfig, StubObject
from tests.fakes.vissim_com import FakeCom, InlineExecutor

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
VISSIM_NET_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'vissim_net'


class FakeComList:
    """`GetAll()` と `Count` を持つ COM のコレクション。"""

    def __init__(self, elements):
        self.elements = list(elements)

    def GetAll(self):
        return tuple(self.elements)

    @property
    def Count(self):
        return len(self.elements)


def _com(info):
    """{属性名: 値, 子の名前: dict か list} から FakeCom を作る。"""
    attributes = {}
    children = {}
    for name, value in info.items():
        if isinstance(value, (FakeCom, FakeComList)):
            children[name] = value
        elif isinstance(value, dict):
            children[name] = _com(value)
        elif isinstance(value, list):
            children[name] = FakeComList(_com(element) for element in value)
        else:
            attributes[name] = value
    return FakeCom(attributes, **children)


def _numbers_com(numbers):
    return FakeComList(FakeCom({'No': number}) for number in numbers)


def load_fake_net(layout_name):
    """記録した JSON から，`vissim.com.Net` の代わりになる FakeCom を作る。"""
    with open(VISSIM_NET_DIR_PATH / f"{layout_name}.json", 'r', encoding='utf-8') as f:
        net_info = json.load(f)

    # 番号の一覧として記録した子は，`No` だけを持つ要素のコレクションにする
    for delay_measurement in net_info['DelayMeasurements']:
        delay_measurement['VehTravTmMeas'] = _numbers_com(delay_measurement['VehTravTmMeas'])
    for signal_controller in net_info['SignalControllers']:
        for signal_group in signal_controller['SGs']:
            signal_group['SigHeads'] = _numbers_com(signal_group['SigHeads'])
    for data_collection_measurement in net_info['DataCollectionMeasurements']:
        data_collection_measurement['DataCollectionPoints'] = _numbers_com(data_collection_measurement['DataCollectionPoints'])

    return FakeCom(**{
        name: FakeComList(_com(element) for element in elements)
        for name, elements in net_info.items()
    })


# 制御手法ごとの設定（SignalController / SignalGroup の deque の長さを決める値だけ）
CONTROL_METHOD_INFO_MAP = {
    'drl': ('drl_info', {'duration_steps': 9, 'framework': {'type': 'apex'}}),
    'mpc': ('mpc_info', {'remained_steps': 3, 'utilize_steps': 5}),
    'scoot': ('scoot_info', {}),
    'scoot_legacy': ('scoot_legacy_info', {'limits': {'cycle': {'max': 120}, 'split': {'min': 7}}}),
    'max_pressure': ('max_pressure_info', {'decision_steps': 4}),
}


def _read_csv(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return pd.read_csv(f, index_col=False)


def make_topology_config(layout_name, control_method):
    """道路網の初期化で読む設定だけを持つ StubConfig。CSV は `Config` と同じ場所から読む。"""
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name)
    meta_dir_path = ROOT_DIR_PATH / 'config' / 'meta'

    def num_roads_map(dir_path, prefix):
        return {
            int(re.match(rf"{prefix}_(\d+).csv", path.name)[1]): _read_csv(path)
            for path in dir_path.glob(f"{prefix}_*.csv")
        }

    info_name, info = CONTROL_METHOD_INFO_MAP[control_method]
    return StubConfig(**{
        'simulator_info': {'control_method': control_method, 'num_red_steps': 2},
        info_name: info,
        'roads_df': _read_csv(layout_dir_path / 'roads.csv'),
        'road_link_tags_df': _read_csv(layout_dir_path / 'road_link_tags.csv'),
        'intersections_df': _read_csv(layout_dir_path / 'intersections.csv'),
        'intersection_road_tags_df': _read_csv(layout_dir_path / 'intersection_road_tags.csv'),
        'intersection_turn_ratio_tags_df': _read_csv(layout_dir_path / 'intersection_turn_ratio_tags.csv'),
        'link_input_tags_df_map': {
            path.stem: _read_csv(path) for path in (layout_dir_path / 'link_input_tags').glob('*.csv')
        },
        'turn_ratio_df_map': num_roads_map(meta_dir_path / 'turn_ratio', 'turn_ratio'),
        'phases_df_map': num_roads_map(meta_dir_path / 'phases', 'phases'),
    })


def make_network(layout_name, control_method='mpc'):
    """道路網を作る前の Network（Vissim なし）。`network.buildTopology()` で道路網を作る。"""
    config = make_topology_config(layout_name, control_method)
    inflow_name = sorted(config.get('link_input_tags_df_map'))[0]

    network = Network.__new__(Network)
    network.config = config
    network.executor = InlineExecutor()
    network.com = load_fake_net(layout_name)
    network.vissim = StubObject(simulator_port=FakeAdapter(network=network.com))
    network.simulation = StubObject(inflow_name=inflow_name, time_step=1, current_time=0)
    network.control_method = control_method
    if control_method == 'drl':
        network.drl_framework = 'apex'
    return network
