"""`LocalAgent` をコンストラクタを通さずに作り，テストする計算が読む属性だけを持たせる。

`LocalAgent.__init__` は Network・交差点・MasterAgent・モデルを必要とするので，
報酬や状態の回転のように一部の属性しか読まない計算は，`__new__` で作って属性を直接入れる。
入れていない属性を読むと AttributeError になるので，計算が何に依存しているかがわかる。
"""
import pandas as pd

from libs.object import Object
from objects.local_agents import LocalAgent
from tests.fakes.intersection import make_container
from tests.fakes.stubs import StubObject


def make_local_agent(**attributes) -> LocalAgent:
    agent = LocalAgent.__new__(LocalAgent)
    Object.__init__(agent)
    for name, value in attributes.items():
        agent.set(name, value)
    return agent


def make_measurement(measurement_id, num_vehs, measurement_type='single'):
    """計測器の 1 計測。num_vehs はステップごとの通過台数のリスト（新しいものが後ろ）。"""
    return StubObject(
        id=measurement_id,
        type=measurement_type,
        num_vehs_record=pd.DataFrame({'num_vehs': num_vehs}),
    )


def make_data_collection_point(point_id, route_id, measurements, point_type='intersection'):
    return StubObject(
        id=point_id,
        type=point_type,
        route_id=route_id,
        data_collection_measurements=make_container(*measurements),
    )


def make_reward_road(road_id, points=(), **attributes):
    """報酬計算が読む属性だけを持つ道路。"""
    return StubObject(id=road_id, data_collection_points=make_container(*points), **attributes)
