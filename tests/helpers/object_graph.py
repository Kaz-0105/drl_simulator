"""道路網のオブジェクトどうしの紐づけを，比べられる形（JSON にできる dict）に書き出す。

Network の台帳（roads, links など）からたどれるすべての要素（`Object`）について，
属性ごとの値を書き出す。値が別の要素なら「クラス名 + id」，Container と dict は「key: 値」を入れた順に並べる。
Container の要素の順番は，制御器や集計の処理順（ひいては結果）に効くので，順番まで比べる。
同じ「クラス名 + id」でも別のオブジェクト（複製）なら，2 つ目以降に '#2' などを付けて区別する。

書き出さないもの: config / executor / com（どこにでもある共通の参照），DataFrame，Container 自身の属性。
"""
import json
from collections import deque

import numpy as np
import pandas as pd

from libs.container import Container
from libs.object import Object

SKIPPED_ATTRIBUTE_NAMES = {'config', 'executor', 'com', 'shared_resources'}

# Network の台帳（この順に要素をたどる）
LEDGER_NAMES = [
    'roads', 'intersections', 'links', 'vehicle_inputs', 'vehicle_routing_decisions', 'signal_heads',
    'signal_controllers', 'queue_counters', 'travel_time_measurements', 'delay_measurements',
    'data_collection_points', 'data_collection_measurements',
]


def ref(element):
    """要素を指す文字列。id が種類の中で一意でないものは，持ち主の id を前に付ける。"""
    class_name = element.__class__.__name__
    if class_name == 'Lane':
        return f"Lane {element.link.id}-{element.id}"
    if class_name == 'VehicleRoute':
        return f"VehicleRoute {element.vehicle_routing_decision.id}-{element.id}"
    if class_name == 'SignalGroup':
        return f"SignalGroup {element.signal_controller.id}-{element.id}"
    return f"{class_name} {element.id}"


def describe_network(network, class_names=None):
    """{'ledgers': 台帳ごとの属性名と要素, 'elements': [[参照, {属性名: 値}], ...]}"""
    ledgers = {}
    keys = {}    # id(要素) -> 参照
    found = {}   # 参照 -> 要素
    queue = deque()

    def visit(element):
        if id(element) in keys:
            return keys[id(element)]

        # 同じ参照になる別のオブジェクト（複製）は '#2', '#3', ... を付けて区別する
        key = ref(element)
        count = 1
        while key in found:
            count += 1
            key = f"{ref(element)}#{count}"

        keys[id(element)] = key
        found[key] = element
        queue.append(element)
        return key

    def describe(value):
        if isinstance(value, Object):
            return visit(value)
        if value is network:
            return '<Network>'
        if any(value is network.get(name) for name in LEDGER_NAMES if network.has(name)):
            return f"<{value.__class__.__name__} ledger>"
        if isinstance(value, Container):
            return {value.__class__.__name__: _items(value.elements)}
        if isinstance(value, deque):
            return {'deque': [describe(item) for item in value], 'maxlen': value.maxlen}
        if isinstance(value, dict):
            return _items(value)
        if isinstance(value, (list, tuple)):
            return [describe(item) for item in value]
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return f"<{value.__class__.__name__}>"
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return f"<{value.__class__.__name__}>"

    def _items(mapping):
        # 順番を残したまま短く書く: ["<key>: <value>", ...]（value が要素なら参照，それ以外は JSON）
        return [f"{key!r}: {_compact(describe(item))}" for key, item in mapping.items()]

    for name in LEDGER_NAMES:
        ledger = network.get(name)
        ledgers[name] = {
            'container': ledger.__class__.__name__,
            'attributes': sorted(key for key in vars(ledger) if key != 'elements'),
            'items': _items(ledger.elements),
        }

    elements = {}
    while queue:
        element = queue.popleft()
        elements[keys[id(element)]] = {
            name: describe(value)
            for name, value in sorted(vars(element).items())
            if name not in SKIPPED_ATTRIBUTE_NAMES
        }

    if class_names is not None:
        elements = {key: value for key, value in elements.items() if key.split(' ')[0] in class_names}

    return {
        'ledgers': ledgers,
        'elements': [[key, elements[key]] for key in sorted(elements, key=_sort_key)],
    }


def _compact(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _sort_key(key):
    class_name, _, element_id = key.partition(' ')
    element_id, _, copy_number = element_id.partition('#')
    return class_name, [int(part) for part in element_id.split('-')], int(copy_number or 1)
