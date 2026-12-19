"""図の種類で共通に使う処理。"""
from fnmatch import fnmatchcase

import pandas as pd

from analysis.summaries import aggregateNetwork

ID_COLUMNS = {
    'intersection': ['method', 'layout', 'inflow', 'intersection'],
    'network': ['method', 'layout', 'inflow'],
}


def scenarioValues(values: pd.DataFrame, metric_names: list, scale: str) -> pd.DataFrame:
    """scale が network なら交差点を平均して，1 行 1 道路網にする。"""
    if scale == 'network':
        return aggregateNetwork(values, metric_names)
    return values


def longValues(values: pd.DataFrame, metric_names: list, scale: str) -> pd.DataFrame:
    """1 行 1 シナリオ × 指標の縦長の表（method, layout, inflow, [intersection], metric, value）。欠損の値は除く。"""
    wide = scenarioValues(values, metric_names, scale)
    id_columns = ID_COLUMNS[scale]
    long = wide.melt(id_vars=id_columns, value_vars=list(metric_names), var_name='metric', value_name='value')
    long = long.dropna(subset=['value']).reset_index(drop=True)
    if isinstance(values['method'].dtype, pd.CategoricalDtype):
        long['method'] = pd.Categorical(long['method'], dtype=values['method'].dtype)
    return long


def layoutGroups(layouts: pd.Series, groups: dict) -> pd.Series:
    """レイアウトを，groups（{表示名: [パターン]}）の最初に当てはまった表示名にする。fnmatch のパターンを使える。"""
    def find(layout):
        for label, patterns in groups.items():
            if any(fnmatchcase(layout, pattern) for pattern in patterns):
                return label
        return None
    return layouts.map(find)


def presentMethods(df: pd.DataFrame, spec) -> list:
    """データのある手法を並び順で返す。"""
    present = set(df['method'].astype(str))
    return [m.name for m in spec.methods if m.name in present]


def pairedValues(values: pd.DataFrame, spec) -> pd.DataFrame:
    """同じ交差点で基準と比較手法の両方に値がある組だけを残す。重複設定は先に平均する。"""
    methods = presentMethods(values, spec)
    baseline = spec.options['baseline'] or methods[0]
    if baseline not in methods:
        raise ValueError(f"baseline にデータのある手法を指定してください: {baseline}")
    keys = ['layout', 'inflow', 'intersection', 'metric']
    long = longValues(values, spec.metrics, 'intersection')
    means = long.groupby(['method'] + keys, observed=True, as_index=False)['value'].mean()
    reference = means[means['method'] == baseline][keys + ['value']].rename(columns={'value': 'reference'})
    pairs = means[means['method'] != baseline].merge(reference, on=keys, how='inner')
    if spec.scale == 'network':
        pairs = pairs.groupby(ID_COLUMNS['network'] + ['metric'], observed=True, as_index=False)[['reference', 'value']].mean()
    return pairs.assign(baseline=baseline)


def valueLimits(values: pd.Series, top_margin: float) -> tuple:
    """値がすべて 0 以上なら下端を 0 にし，上端に余白をとる。負の値があれば matplotlib に任せる。"""
    low, high = values.min(), values.max()
    if low < 0 or high <= 0:
        return None, None
    return 0, high * top_margin
