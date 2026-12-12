"""手法の定義（名前 → 一覧表の絞り込み条件）。

定義は config/analysis/methods.yaml に書く。条件は「指定したキーだけ」を比べるので，
設定項目が増えても昔の結果を読める。

条件の書き方（where）:
    キー: 値            値が等しい（リストはタプルとして比べる）
    キー: {in: [...]}   値がどれかに等しい
    キー: {exists: true / false}   キーがある（値が欠損でない）／ない
"""
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from analysis import CONFIG_DIR

DEFAULT_METHODS_PATH = CONFIG_DIR / 'methods.yaml'

RECORD_COLUMNS = ['method', 'layout', 'inflow', 'simulator_id', 'config_id']


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    where: dict = field(hash=False)
    color: str = None
    order: int = 0


def loadMethods(path: Path = DEFAULT_METHODS_PATH) -> dict:
    """methods.yaml を読み，{名前: Method} を書かれた順で返す。"""
    with open(path, 'r', encoding='utf-8') as f:
        definitions = (yaml.safe_load(f) or {}).get('methods', {})
    return {
        name: Method(
            name=name,
            label=definition.get('label', name),
            where=definition.get('where', {}),
            color=definition.get('color'),
            order=order,
        )
        for order, (name, definition) in enumerate(definitions.items())
    }


def _toComparable(value):
    if isinstance(value, list):
        return tuple(_toComparable(v) for v in value)
    return value


def _isMissing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def _equals(actual, expected) -> bool:
    if _isMissing(actual):
        return False
    # True == 1 にならないよう，bool は bool とだけ比べる
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and actual == expected
    return actual == expected


def matchWhere(catalog: pd.DataFrame, where: dict) -> pd.Series:
    """条件に合う行を True にした Series を返す。一覧表にないキーは警告して，どの行にも合わないとする。"""
    mask = pd.Series(True, index=catalog.index)
    for key, expected in (where or {}).items():
        is_exists = isinstance(expected, dict) and set(expected) == {'exists'}
        if key not in catalog.columns:
            if is_exists and not expected['exists']:
                continue
            warnings.warn(f"一覧表に列 '{key}' がありません（条件 {key}: {expected!r}）", UserWarning, stacklevel=2)
            return pd.Series(False, index=catalog.index)
        if is_exists:
            present = catalog[key].map(lambda actual: not _isMissing(actual))
            column_mask = present if expected['exists'] else ~present.astype(bool)
        elif isinstance(expected, dict) and set(expected) == {'in'}:
            candidates = [_toComparable(v) for v in expected['in']]
            column_mask = catalog[key].map(lambda actual: any(_equals(actual, c) for c in candidates))
        else:
            target = _toComparable(expected)
            column_mask = catalog[key].map(lambda actual: _equals(actual, target))
        mask &= column_mask.astype(bool)
    return mask


def selectMethods(catalog: pd.DataFrame, methods: list, where: dict = None):
    """手法ごとに行を選び，`method` 列（並び順付きのカテゴリ）を付けて返す。

    where は全手法に共通で掛ける条件（レイアウト・流入・学習率など）。

    Returns:
        (selected, record)
        selected: 一覧表の行に `method` 列を足したもの
        record: 手法・シナリオごとに使った (simulator_id, config_id) と交差点の数（出力の記録用）
    """
    methods = sorted(methods, key=lambda m: m.order)
    common_mask = matchWhere(catalog, where) if where else pd.Series(True, index=catalog.index)
    frames = []
    for method in methods:
        rows = catalog[common_mask & matchWhere(catalog, method.where)].copy()
        rows.insert(0, 'method', method.name)
        frames.append(rows)
    selected = pd.concat(frames, ignore_index=True) if frames else catalog.head(0).assign(method=[])
    selected['method'] = pd.Categorical(selected['method'], categories=[m.name for m in methods], ordered=True)

    record = (
        selected.groupby(RECORD_COLUMNS, observed=True).size().rename('num_intersections').reset_index()
        if not selected.empty else pd.DataFrame(columns=RECORD_COLUMNS + ['num_intersections'])
    )
    _warnSeveralConfigs(record)
    return selected, record


def _warnSeveralConfigs(record: pd.DataFrame):
    if record.empty:
        return
    counts = record.groupby(['method', 'layout', 'inflow'], observed=True).size()
    for (method, layout, inflow), count in counts[counts > 1].items():
        configs = record[(record['method'] == method) & (record['layout'] == layout) & (record['inflow'] == inflow)]
        pairs = ', '.join(f"simulator_{s}/config_{c}" for s, c in zip(configs['simulator_id'], configs['config_id']))
        warnings.warn(
            f"手法 {method} に，{layout}/{inflow} の結果が {count} 件当てはまります（{pairs}）。"
            "条件を足して 1 件に絞ってください",
            UserWarning,
            stacklevel=3,
        )
