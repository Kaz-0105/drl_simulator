import pandas as pd
import pytest

from analysis.summaries import (
    aggregateNetwork,
    countBest,
    describeMethods,
    findOutliers,
    improvementRate,
    rankScenarios,
)


def makeValues():
    """2 手法 × 2 シナリオ × 2 交差点。手で計算しやすい値にする。"""
    rows = []
    data = {
        # (method, inflow, intersection): (queue_avg, speed_avg)
        ('a', 'in_1', 1): (10.0, 30.0),
        ('a', 'in_1', 2): (20.0, 20.0),
        ('a', 'in_2', 1): (30.0, 10.0),
        ('a', 'in_2', 2): (40.0, 50.0),
        ('b', 'in_1', 1): (5.0, 35.0),
        ('b', 'in_1', 2): (25.0, 15.0),
        ('b', 'in_2', 1): (15.0, 5.0),
        ('b', 'in_2', 2): (35.0, 45.0),
    }
    for (method, inflow, intersection), (queue, speed) in data.items():
        rows.append({
            'method': method, 'layout': 'L', 'inflow': inflow, 'simulator_id': 1, 'config_id': 1,
            'intersection': intersection, 'queue_avg': queue, 'speed_avg': speed,
        })
    values = pd.DataFrame(rows)
    values['method'] = pd.Categorical(values['method'], categories=['a', 'b'], ordered=True)
    return values


METRICS = ['queue_avg', 'speed_avg']


def test_aggregateNetwork_averages_over_intersections():
    network = aggregateNetwork(makeValues(), METRICS)

    row = network[(network['method'] == 'a') & (network['inflow'] == 'in_2')].iloc[0]
    assert row['count'] == 2
    assert row['queue_avg'] == pytest.approx(35.0)
    assert row['queue_avg_std'] == pytest.approx(pd.Series([30.0, 40.0]).std())
    assert len(network) == 4
    assert 'intersection' not in network.columns


def test_describeMethods_computes_stats_per_metric_and_method():
    stats = describeMethods(makeValues(), METRICS)

    assert list(stats[['metric', 'method']].itertuples(index=False, name=None)) == [
        ('queue_avg', 'a'), ('queue_avg', 'b'), ('speed_avg', 'a'), ('speed_avg', 'b'),
    ]
    row = stats.iloc[0]
    queue_a = pd.Series([10.0, 20.0, 30.0, 40.0])
    assert row['mean'] == pytest.approx(25.0)
    assert row['std'] == pytest.approx(queue_a.std())
    assert row['q1'] == pytest.approx(queue_a.quantile(0.25))
    assert row['q2'] == pytest.approx(25.0)
    assert row['iqr'] == pytest.approx(queue_a.quantile(0.75) - queue_a.quantile(0.25))


def test_describeMethods_worst_follows_better_direction():
    stats = describeMethods(makeValues(), METRICS).set_index(['metric', 'method'])

    assert stats.loc[('queue_avg', 'a'), 'worst'] == 40.0   # 小さいほうが良い → 最大が最悪
    assert stats.loc[('speed_avg', 'a'), 'worst'] == 10.0   # 大きいほうが良い → 最小が最悪


def test_improvementRate_is_relative_change_from_baseline():
    stats = improvementRate(describeMethods(makeValues(), METRICS), baseline='a').set_index(['metric', 'method'])

    # queue_avg: a の平均 25，b の平均 20 → (20 - 25) / 25 * 100 = -20
    assert stats.loc[('queue_avg', 'b'), 'improve_rate'] == pytest.approx(-20.0)
    # speed_avg: a の平均 27.5，b の平均 25 → (25 - 27.5) / 27.5 * 100
    assert stats.loc[('speed_avg', 'b'), 'improve_rate'] == pytest.approx((25 - 27.5) / 27.5 * 100)
    assert pd.isna(stats.loc[('queue_avg', 'a'), 'improve_rate'])


def test_improvementRate_raises_for_unknown_baseline():
    with pytest.raises(ValueError, match='zzz'):
        improvementRate(describeMethods(makeValues(), METRICS), baseline='zzz')


def test_countBest_counts_scenarios_won():
    best = countBest(makeValues(), METRICS).set_index(['metric', 'method'])['num_best']

    # queue_avg（小さいほうが良い）: b が 3 勝（5<10, 15<30, 35<40），a が 1 勝（20<25）
    assert best[('queue_avg', 'a')] == 1
    assert best[('queue_avg', 'b')] == 3
    # speed_avg（大きいほうが良い）: a が 3 勝（20>15, 10>5, 50>45），b が 1 勝（35>30）
    assert best[('speed_avg', 'a')] == 3
    assert best[('speed_avg', 'b')] == 1


def test_countBest_includes_methods_that_never_win():
    values = makeValues()
    values.loc[values['method'] == 'a', 'queue_avg'] = 1000.0

    best = countBest(values, ['queue_avg']).set_index('method')['num_best']

    assert best['a'] == 0
    assert best['b'] == 4


def test_findOutliers_uses_iqr_in_bad_direction():
    values = makeValues()
    values.loc[0, 'queue_avg'] = 1000.0   # a の悪い外れ値
    values.loc[4, 'speed_avg'] = 1000.0   # b の良い側の外れ値（数えない）

    outliers = findOutliers(values, METRICS)

    assert list(outliers[['metric', 'method', 'value']].itertuples(index=False, name=None)) == [
        ('queue_avg', 'a', 1000.0),
    ]


def test_describeMethods_counts_outliers():
    values = makeValues()
    values.loc[0, 'queue_avg'] = 1000.0

    stats = describeMethods(values, METRICS).set_index(['metric', 'method'])

    assert stats.loc[('queue_avg', 'a'), 'num_outliers'] == 1
    assert stats.loc[('queue_avg', 'b'), 'num_outliers'] == 0


def test_rankScenarios_sorts_best_first_per_method():
    ranking = rankScenarios(makeValues(), 'speed_avg')

    a = ranking[ranking['method'] == 'a']
    assert list(a['speed_avg']) == [50.0, 30.0, 20.0, 10.0]
    assert list(a['rank']) == [1, 2, 3, 4]
