"""同じシナリオどうしの比較と流入量別の集計。"""
import pandas as pd
import pytest

from analysis.registry import getPlot
from analysis.runner import Inputs
from tests.unit.analysis.test_plots import makeSpec


def compare(name, **options):
    spec = makeSpec(plot=name, methods=['scoot', 'drl_proposed'], metrics=['queue_avg', 'speed_avg'], **options)
    # 交差点 1 の DRL は 2 設定。交差点 3 は DRL だけ。
    values = pd.DataFrame([
        ('scoot', 1, 10, 20), ('scoot', 2, 30, 20),
        ('drl_proposed', 1, 4, 21), ('drl_proposed', 1, 6, 23),
        ('drl_proposed', 2, 25, 22), ('drl_proposed', 3, 99, 99),
    ], columns=['method', 'intersection', 'queue_avg', 'speed_avg'])
    plot = getPlot(name)
    df = plot.prepare(Inputs(values=values.assign(layout='L', inflow='balanced_500')), spec)
    return plot, spec, df


def test_improvement_compares_paired_means_and_positive_is_better():
    plot, spec, df = compare('a_improvement', baseline='scoot')
    assert df.set_index('metric')['value'].to_dict() == pytest.approx({'queue_avg': 25, 'speed_avg': 10})
    assert list(df['count']) == [2, 2]
    assert len(plot.panels(df, spec)) == 1


def test_scatter_matches_by_intersection_and_collapses_repeats():
    plot, spec, df = compare('a_scatter')
    queue = df[df['metric'] == 'queue_avg'].sort_values('intersection')
    assert queue[['reference', 'value']].values.tolist() == [[10, 5], [30, 25]]
    assert [p.name for p in plot.panels(df, spec)] == ['queue_avg', 'speed_avg']


def test_zero_reference_and_missing_metric_do_not_create_infinite_rates():
    spec = makeSpec(plot='a_improvement', methods=['scoot', 'drl_proposed'], metrics=['queue_avg', 'reward'])
    values = pd.DataFrame({'method': ['scoot', 'drl_proposed'], 'queue_avg': [0, 2], 'reward': [None, -1]})
    inputs = Inputs(values=values.assign(layout='L', inflow='I', intersection=1))
    assert getPlot(spec.type).prepare(inputs, spec).empty


def test_unknown_baseline_is_an_error():
    with pytest.raises(ValueError, match='baseline'):
        compare('a_scatter', baseline='mpc_4')


def test_inflow_sweep_orders_numeric_volumes_and_keeps_layout_groups_separate():
    spec = makeSpec(plot='b_sweep', methods=['scoot'], metrics=['queue_avg'],
                    layout_groups={'long': ['L'], 'short': ['*-sb']})
    values = pd.DataFrame([
        ('L', 'balanced_1000', 1, 7), ('L', 'balanced_500', 1, 2), ('L', 'balanced_500', 2, 4),
        ('L-sb', 'balanced_500', 1, 8), ('L', 'unbalanced_1', 1, 99), ('L', 'main-minor', 1, 90),
    ], columns=['layout', 'inflow', 'intersection', 'queue_avg'])
    df = getPlot(spec.type).prepare(Inputs(values=values.assign(method='scoot')), spec)
    assert df[['group', 'volume', 'value', 'count']].values.tolist() == [
        ['long', 500, 3, 2], ['long', 1000, 7, 1], ['short', 500, 8, 1],
    ]


def test_network_uses_common_intersections_before_taking_the_mean():
    _, _, df = compare('a_scatter', scale='network')
    assert 'intersection' not in df.columns
    assert df.set_index('metric')[['reference', 'value']].to_dict('index') == {
        'queue_avg': {'reference': 20, 'value': 15},
        'speed_avg': {'reference': 20, 'value': 22},
    }
