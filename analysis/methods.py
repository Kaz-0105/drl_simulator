"""手法の定義（名前 → 一覧表の絞り込み条件）。

定義は config/analysis/methods.yaml に書く。条件は「指定したキーだけ」を比べるので，
設定項目が増えても昔の結果を読める。

条件の書き方（where）:
    キー: 値            値が等しい（リストはタプルとして比べる）
    キー: {in: [...]}   値がどれかに等しい
    キー: {exists: true / false}   キーがある（値が欠損でない）／ない
"""
import dataclasses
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


def mergeMethods(base: dict, definitions: dict) -> dict:
    """base（{名前: Method}）に，レポートで書いた手法の定義を重ねる。

    既にある手法は書いたフィールド（label / color / where）だけを置き換える。
    新しい手法は where が必要で，既存の手法の後ろに並ぶ。
    """
    merged = dict(base)
    next_order = max((m.order for m in base.values()), default=-1) + 1
    for name, definition in (definitions or {}).items():
        definition = definition or {}
        unknown = set(definition) - {'label', 'color', 'where'}
        if unknown:
            raise ValueError(f"手法 '{name}' の定義に知らない項目があります: {sorted(unknown)}")
        if name in merged:
            merged[name] = dataclasses.replace(merged[name], **definition)
            continue
        if 'where' not in definition:
            raise ValueError(f"新しい手法 '{name}' には where が必要です")
        merged[name] = Method(
            name=name,
            label=definition.get('label', name),
            where=definition['where'],
            color=definition.get('color'),
            order=next_order,
        )
        next_order += 1
    return merged


def orderMethods(methods: dict, names: list) -> list:
    """names の順に手法を選び，その順を order にして返す（図の並び順になる）。"""
    unknown = [name for name in names if name not in methods]
    if unknown:
        raise KeyError(f"手法 {unknown} は定義されていません（{', '.join(methods)}）")
    return [dataclasses.replace(methods[name], order=order) for order, name in enumerate(names)]


def _toComparable(value):
    if isinstance(value, list):
        return tuple(_toComparable(v) for v in value)
    return value


def _isMissing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def _equals(actual, expected) -> bool:
    if pd.isna(actual):
        return False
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


def selectMethods(catalog: pd.DataFrame, methods: list, where: dict = None, where_for: dict = None):
    """手法ごとに行を選び，`method` 列（並び順付きのカテゴリ）を付けて返す。

    where は全手法に共通で掛ける条件（レイアウト・流入・シードなど）。
    where_for は {control_method: 条件} で，その control_method の行にだけ掛ける条件
    （DRL の報酬のように，他の手法の設定にはないキー）。

    Returns:
        (selected, record)
        selected: 一覧表の行に `method` 列を足したもの
        record: 手法・シナリオごとに使った (simulator_id, config_id) と交差点の数（出力の記録用）
    """
    methods = sorted(methods, key=lambda m: m.order)
    common_mask = matchWhere(catalog, where) if where else pd.Series(True, index=catalog.index)
    for control_method, condition in (where_for or {}).items():
        is_target = catalog['control_method'] == control_method if 'control_method' in catalog else False
        if not is_target.any():
            continue
        common_mask &= ~is_target | matchWhere(catalog[is_target], condition).reindex(catalog.index, fill_value=False)
    frames = []
    for method in methods:
        rows = catalog[common_mask & matchWhere(catalog, method.where)].copy()
        rows.insert(0, 'method', method.name)
        frames.append(rows)
    selected = pd.concat(frames, ignore_index=True) if frames else catalog.head(0).assign(method=[])
    selected['method'] = pd.Categorical(selected['method'], categories=[m.name for m in methods], ordered=True)

    record = (
        # 学習記録の行は layout・inflow が欠損なので，欠損もまとめる（dropna=False）
        selected.groupby(RECORD_COLUMNS, observed=True, dropna=False).size().rename('num_intersections').reset_index()
        if not selected.empty else pd.DataFrame(columns=RECORD_COLUMNS + ['num_intersections'])
    )
    _warnSeveralConfigs(record)
    return selected, record


def _sameValue(column: pd.Series, value) -> pd.Series:
    return column.isna() if _isMissing(value) else column == value


def _warnSeveralConfigs(record: pd.DataFrame):
    if record.empty:
        return
    counts = record.groupby(['method', 'layout', 'inflow'], observed=True, dropna=False).size()
    for (method, layout, inflow), count in counts[counts > 1].items():
        configs = record[(record['method'] == method) & _sameValue(record['layout'], layout) & _sameValue(record['inflow'], inflow)]
        pairs = ', '.join(f"simulator_{s}/config_{c}" for s, c in zip(configs['simulator_id'], configs['config_id']))
        scenario = f"{layout}/{inflow} の結果" if not _isMissing(layout) else '学習記録'
        warnings.warn(
            f"手法 {method} に，{scenario}が {count} 件当てはまります（{pairs}）。"
            "条件を足して 1 件に絞ってください",
            UserWarning,
            stacklevel=3,
        )
