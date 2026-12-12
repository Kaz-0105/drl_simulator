"""要約値（1 行 1 交差点）から，統計量・改善率・1 位の回数・外れ値・順位を出す。

入力の values は loaders.loadScenarioValues の出力（method, layout, inflow, intersection, <指標>...）。
指標の「良い向き」は analysis.metrics の better を使う。
"""
import pandas as pd

from analysis.metrics import getMetric

SCENARIO_KEYS = ['layout', 'inflow', 'intersection']
STAT_COLUMNS = ['metric', 'method', 'mean', 'worst', 'std', 'q1', 'q2', 'q3', 'iqr', 'num_outliers']


def _isLowerBetter(metric_name: str) -> bool:
    return getMetric(metric_name).better == 'lower'


def _methods(values: pd.DataFrame) -> list:
    """並び順のある method 列ならその順で，なければ出てきた順で手法を返す。"""
    if isinstance(values['method'].dtype, pd.CategoricalDtype):
        present = set(values['method'].dropna())
        return [m for m in values['method'].cat.categories if m in present]
    return list(dict.fromkeys(values['method']))


def _outlierMask(series: pd.Series, metric_name: str) -> pd.Series:
    """悪い向きに 1.5 IQR より外れた値。"""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if _isLowerBetter(metric_name):
        return series > q3 + 1.5 * iqr
    return series < q1 - 1.5 * iqr


def aggregateNetwork(values: pd.DataFrame, metric_names: list) -> pd.DataFrame:
    """交差点をまとめ，手法 × レイアウト × 流入ごとの平均（<指標>）と標準偏差（<指標>_std）を返す。"""
    grouped = values.groupby(['method', 'layout', 'inflow'], observed=True, sort=True)
    network = grouped.size().rename('count').to_frame()
    for name in metric_names:
        network[name] = grouped[name].mean()
    for name in metric_names:
        network[f"{name}_std"] = grouped[name].std()
    return network.reset_index()


def describeMethods(values: pd.DataFrame, metric_names: list) -> pd.DataFrame:
    """指標 × 手法ごとの統計量。worst は良い向きの逆の端，num_outliers は悪い向きの外れ値の数。"""
    rows = []
    for name in metric_names:
        for method in _methods(values):
            series = values.loc[values['method'] == method, name].dropna()
            if series.empty:
                continue
            q1, q2, q3 = series.quantile([0.25, 0.5, 0.75])
            rows.append({
                'metric': name,
                'method': method,
                'mean': series.mean(),
                'worst': series.max() if _isLowerBetter(name) else series.min(),
                'std': series.std(),
                'q1': q1,
                'q2': q2,
                'q3': q3,
                'iqr': q3 - q1,
                'num_outliers': int(_outlierMask(series, name).sum()),
            })
    return pd.DataFrame(rows, columns=STAT_COLUMNS)


def improvementRate(stats: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """基準手法の平均に対する変化率 [%] を `improve_rate` 列に足す（(手法 - 基準) / 基準 × 100）。

    符号は指標の向きによらない（queue_avg なら負が改善，speed_avg なら正が改善）。基準手法の行は欠損。
    """
    if baseline not in set(stats['method']):
        raise ValueError(f"基準の手法 '{baseline}' が統計量にありません")
    reference = stats[stats['method'] == baseline].set_index('metric')['mean']
    stats = stats.copy()
    rate = (stats['mean'] - stats['metric'].map(reference)) / stats['metric'].map(reference) * 100
    stats['improve_rate'] = rate.where(stats['method'] != baseline)
    return stats


def countBest(values: pd.DataFrame, metric_names: list, scenario_keys: list = SCENARIO_KEYS) -> pd.DataFrame:
    """シナリオごとに最も良かった手法を数える。同点のときは並び順が先の手法を 1 位とする。"""
    methods = _methods(values)
    ordered = values.assign(_order=values['method'].map({m: i for i, m in enumerate(methods)}).astype(int))
    ordered = ordered.sort_values('_order', kind='stable')
    rows = []
    for name in metric_names:
        valid = ordered.dropna(subset=[name])
        index = valid.groupby(scenario_keys, sort=False)[name]
        best_index = index.idxmin() if _isLowerBetter(name) else index.idxmax()
        winners = valid.loc[best_index.values, 'method'].value_counts()
        for method in methods:
            rows.append({'metric': name, 'method': method, 'num_best': int(winners.get(method, 0))})
    return pd.DataFrame(rows, columns=['metric', 'method', 'num_best'])


def findOutliers(values: pd.DataFrame, metric_names: list) -> pd.DataFrame:
    """手法ごとに，悪い向きの外れ値（1.5 IQR）になったシナリオを返す。"""
    key_columns = [c for c in ['layout', 'inflow', 'simulator_id', 'config_id', 'intersection'] if c in values]
    frames = []
    for name in metric_names:
        for method in _methods(values):
            rows = values[values['method'] == method].dropna(subset=[name])
            outliers = rows[_outlierMask(rows[name], name)]
            frames.append(pd.DataFrame({
                'metric': name, 'method': method, **{c: outliers[c].values for c in key_columns},
                'value': outliers[name].values,
            }))
    columns = ['metric', 'method', *key_columns, 'value']
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)


def rankScenarios(values: pd.DataFrame, metric_name: str) -> pd.DataFrame:
    """手法ごとに，シナリオを良い順に並べて `rank`（1 始まり）を付ける。"""
    frames = []
    for method in _methods(values):
        rows = values[values['method'] == method].sort_values(
            metric_name, ascending=_isLowerBetter(metric_name), kind='stable',
        ).reset_index(drop=True)
        rows.insert(0, 'rank', range(1, len(rows) + 1))
        frames.append(rows)
    return pd.concat(frames, ignore_index=True) if frames else values.head(0).assign(rank=[])
