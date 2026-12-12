"""交差点 1 つ分の道路・リンク・車線のスタブと，フェーズ定義の読み込み。

`Network` を組み立てずに，制御器（MPC・SCOOT・DRL エージェント）が読む属性だけを持つ
オブジェクトを作る。リンク ID は道路ごとに `100 * road_id + n` とする。

    main:      100 * road_id + 1（流入道路の本線）
    connector: 100 * road_id + 2（本線 → 右折車線）
    right:     100 * road_id + 3（右折車線）
    OUT_LINK_ID: 交差点の先（道路の外）のリンク
"""
from pathlib import Path

import pandas as pd

from libs.container import Container
from tests.fakes.stubs import StubObject

PHASES_DIR = Path(__file__).resolve().parents[2] / 'config' / 'meta' / 'phases'
OUT_LINK_ID = 999

LEFT, STRAIGHT, RIGHT = 1, 2, 3  # route_id


def make_container(*elements):
    container = Container()
    for element in elements:
        container.add(element)
    return container


def make_link(link_id, link_type, length, num_lanes, **attributes):
    link = StubObject(id=link_id, type=link_type, length=length, **attributes)
    link.lanes = make_container(*[StubObject(id=lane_id, link=link) for lane_id in range(1, num_lanes + 1)])
    link.from_links = Container()
    return link


def make_road(road_id, num_main_lanes=1, branch=True, road_type=1, main_length=200.0,
              branch_from_pos=150.0, connector_length=5.0, right_length=45.0, max_speed=50, **attributes):
    """流入道路 1 本。branch=True なら本線の途中（branch_from_pos）から右折車線が分岐する。"""
    base_id = 100 * road_id
    main = make_link(base_id + 1, 'main', main_length, num_main_lanes)
    links = [main]

    road = StubObject(
        id=road_id, type=road_type, length=main_length, max_speed=max_speed,
        main_link=main, right_connector=None, right_link=None, **attributes,
    )

    if branch:
        right = make_link(base_id + 3, 'right', right_length, 1)
        connector = make_link(base_id + 2, 'connector', connector_length, 1, from_pos=branch_from_pos, to_pos=0.0)
        connector.to_link = right
        connector.to_lane = right.lanes[1]
        right.lanes[1].from_connector = connector
        right.from_links.add(connector)
        links += [connector, right]
        road.right_connector = connector
        road.right_link = right

    road.links = make_container(*links)
    return road


def make_vehicles_df(rows):
    """Vissim から取った車両データと同じ列を持つ DataFrame。rows は dict のリスト。"""
    columns = ['id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'link_id', 'next_link_id', 'road_id', 'route_id']
    defaults = {'length': 4.5, 'in_queue': 0, 'speed': 0.0, 'lane_id': 1, 'next_link_id': OUT_LINK_ID}
    records = [{**defaults, 'id': index + 1, **row} for index, row in enumerate(rows)]
    return pd.DataFrame(records, columns=columns)


def load_phases_df(num_roads=4):
    return pd.read_csv(PHASES_DIR / f"phases_{num_roads}.csv", index_col=False)


def load_phase_map(num_roads=4):
    """`SignalController.phase_map` と同じ形: {phase_id: [signal_group_id, ...]}"""
    phase_map = {}
    for _, row in load_phases_df(num_roads).iterrows():
        phase_map[int(row['id'])] = [int(row[f"signal_group{order}"]) for order in range(1, num_roads + 1)]
    return phase_map


def load_symmetry_phase_map(num_roads=4):
    """`MasterAgent.symmetry_phase_map` と同じ形: {phase_id: {symmetry_type: symmetry_phase_id}}"""
    symmetry_df = pd.read_csv(PHASES_DIR / f"symmetry_phases_{num_roads}.csv", index_col=False)
    symmetry_phase_map = {}
    for _, row in symmetry_df.iterrows():
        symmetry_phase_map.setdefault(row['phase_id'], {})[row['type']] = row['symmetry_phase_id']
    return symmetry_phase_map
