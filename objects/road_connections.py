"""道路どうしのつながり（Vissim に依存しない関数）。

道路は 1 つの交差点にしか属さないので，交差点 A の流出道路と交差点 B の流入道路は別の道路になり，
Vissim の connector でつながっている。NetworkBuilder._connectLinks がその connector を見つけて connect_roads を呼ぶ。

    road.downstream_road: 流出道路の先にある，次の交差点の流入道路（網の外へ出るなら None）
    road.upstream_road  : 流入道路の手前にある，前の交差点の流出道路（網の外から入るなら None）

テストは tests/unit/test_road_connections.py。
"""


def connect_roads(from_road, to_road):
    """from_road（流出道路）の先が to_road（流入道路）であることを記録する。

    車線ごとに connector があるので同じ組は何度来てもよいが，別の道路とつながるのは想定しない。
    """
    current_downstream_road = from_road.get('downstream_road')
    if current_downstream_road is not None and current_downstream_road is not to_road:
        raise ValueError(
            f"Road {from_road.get('id')} is already connected to road {current_downstream_road.get('id')}, "
            f"but also to road {to_road.get('id')}."
        )

    current_upstream_road = to_road.get('upstream_road')
    if current_upstream_road is not None and current_upstream_road is not from_road:
        raise ValueError(
            f"Road {to_road.get('id')} is already connected from road {current_upstream_road.get('id')}, "
            f"but also from road {from_road.get('id')}."
        )

    from_road.set('downstream_road', to_road)
    to_road.set('upstream_road', from_road)
    return


def downstream_intersection(road):
    """流出道路の先にある交差点。網の外へ出る道路なら None。"""
    downstream_road = road.get('downstream_road')
    if downstream_road is None:
        return None
    return downstream_road.get('output_intersection')
