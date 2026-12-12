import matplotlib
import pandas as pd
import pytest

matplotlib.use('Agg')

from analysis.loaders import loadScenarioValues  # noqa: E402
from analysis.methods import selectMethods  # noqa: E402
from analysis.registry import getPlot, getTable  # noqa: E402
from analysis.report import buildReport  # noqa: E402
from analysis.runner import Inputs  # noqa: E402
from tests.unit.analysis.test_report import METHODS  # noqa: E402

METRIC_NAMES = ['queue_avg', 'delay_avg', 'speed_avg']
GROUPS = {'title': 'Branch Length', 'groups': {'50 m': ['7-4-1'], '30 m': ['*-sb']}}


def makeSpec(kind='plot', **entry):
    key = 'plot' if kind == 'plot' else 'table'
    entry.setdefault('metrics', METRIC_NAMES)
    return buildReport({'name': 'test', f"{'figures' if kind == 'plot' else 'tables'}": [entry]}, METHODS).items[0]


@pytest.fixture
def inputsFor(catalog):
    def make(spec):
        selected, record = selectMethods(catalog, spec.methods, where=spec.selectionWhere())
        return Inputs(values=loadScenarioValues(selected, spec.metrics, spec.params), record=record)
    return make


def test_a_box_prepare_has_one_row_per_intersection_and_metric(inputsFor):
    spec = makeSpec(plot='a_box', methods=['scoot', 'drl_proposed'])
    df = getPlot('a_box').prepare(inputsFor(spec), spec)

    assert len(df) == 2 * (2 * 2 * 2) * 3
    assert set(df.columns) >= {'method', 'layout', 'inflow', 'intersection', 'metric', 'value'}
    # buildFakeData: base = scoot 10 + balanced_800 20 + -sb 1 + 交差点 2 = 33，queue_avg は base + 4.5
    row = df[(df['method'] == 'scoot') & (df['layout'] == '7-4-1-sb') & (df['inflow'] == 'balanced_800')
             & (df['intersection'] == 2) & (df['metric'] == 'queue_avg')]
    assert row['value'].item() == pytest.approx(33 + 4.5)


def test_a_box_prepare_network_averages_intersections(inputsFor):
    spec = makeSpec(plot='a_box', methods=['scoot'], scale='network')
    df = getPlot('a_box').prepare(inputsFor(spec), spec)

    assert 'intersection' not in df.columns
    row = df[(df['layout'] == '7-4-1') & (df['inflow'] == 'balanced_500') & (df['metric'] == 'queue_avg')]
    # 交差点 1, 2 の base は 11, 12 → 平均 11.5 + 4.5
    assert row['value'].item() == pytest.approx(16.0)


def test_a_box_prepare_assigns_point_groups(inputsFor):
    spec = makeSpec(plot='a_box', methods=['scoot'], point_groups=GROUPS)
    df = getPlot('a_box').prepare(inputsFor(spec), spec)

    assert set(df.loc[df['layout'] == '7-4-1', 'group']) == {'50 m'}
    assert set(df.loc[df['layout'] == '7-4-1-sb', 'group']) == {'30 m'}


def test_a_box_draws_one_figure_per_metric_with_methods_in_order(inputsFor):
    spec = makeSpec(plot='a_box', methods=['drl_proposed', 'scoot'], point_groups=GROUPS)
    plot = getPlot('a_box')
    panels = plot.panels(plot.prepare(inputsFor(spec), spec), spec)

    assert [p.name for p in panels] == METRIC_NAMES
    figure = plot.draw(panels[0], spec)
    ax = figure.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['DRL (proposed)', 'SCOOT']
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['50 m', '30 m']
    assert ax.get_title() == 'Average Queue Length'
    assert ax.get_ylabel() == 'Average Queue Length [m]'


def test_a_box_skips_methods_without_values(inputsFor):
    spec = makeSpec(plot='a_box', methods=['scoot', 'drl_proposed'], metrics=['reward'])
    plot = getPlot('a_box')
    panels = plot.panels(plot.prepare(inputsFor(spec), spec), spec)
    ax = plot.draw(panels[0], spec).axes[0]

    assert [t.get_text() for t in ax.get_xticklabels()] == ['DRL (proposed)']


def test_a_bar_makes_one_panel_per_layout_inflow_and_metric(inputsFor):
    spec = makeSpec(plot='a_bar', methods=['scoot', 'drl_proposed'], metrics=['queue_avg'])
    plot = getPlot('a_bar')
    panels = plot.panels(plot.prepare(inputsFor(spec), spec), spec)

    assert [p.name for p in panels] == [
        '7-4-1/balanced_500/queue_avg', '7-4-1/balanced_800/queue_avg',
        '7-4-1-sb/balanced_500/queue_avg', '7-4-1-sb/balanced_800/queue_avg',
    ]
    ax = plot.draw(panels[0], spec).axes[0]
    assert len(ax.patches) >= 2 * 2
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['SCOOT', 'DRL (proposed)']


def test_a_bar_uses_given_tick_labels(inputsFor):
    spec = makeSpec(plot='a_bar', methods=['scoot'], metrics=['queue_avg'], xticklabels=['left', 'right'])
    plot = getPlot('a_bar')
    panel = plot.panels(plot.prepare(inputsFor(spec), spec), spec)[0]
    ax = plot.draw(panel, spec).axes[0]

    assert [t.get_text() for t in ax.get_xticklabels()] == ['left', 'right']


def test_a_bar_rejects_network_scale(inputsFor):
    spec = makeSpec(plot='a_bar', scale='network')

    with pytest.raises(ValueError, match='intersection'):
        getPlot('a_bar').prepare(inputsFor(spec), spec)


@pytest.mark.parametrize('scale, scenarios', [('intersection', 8), ('network', 4)])
def test_a_num_best_counts_scenarios(inputsFor, scale, scenarios):
    spec = makeSpec(plot='a_num_best', methods=['scoot', 'mpc_4', 'drl_proposed', 'drl_macro'], scale=scale)
    df = getPlot('a_num_best').prepare(inputsFor(spec), spec)

    # drl_proposed の base がいちばん小さいので，どの指標でも全シナリオで 1 位
    best = df.set_index(['metric', 'method'])['num_best']
    for metric in METRIC_NAMES:
        assert best[(metric, 'drl_proposed')] == scenarios
        assert best[(metric, 'scoot')] == 0


def test_a_num_best_draws_one_figure_with_metric_legend(inputsFor):
    spec = makeSpec(plot='a_num_best', methods=['scoot', 'drl_proposed'])
    plot = getPlot('a_num_best')
    panels = plot.panels(plot.prepare(inputsFor(spec), spec), spec)

    assert [p.name for p in panels] == ['num_best']
    ax = plot.draw(panels[0], spec).axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Queue Length', 'Delay', 'Speed']
    assert [t.get_text() for t in ax.get_xticklabels()] == ['SCOOT', 'DRL (proposed)']


def test_stats_table_has_improvement_rate_and_num_best(inputsFor):
    spec = makeSpec(kind='table', table='stats', methods=['scoot', 'drl_proposed'], baseline='scoot', scale='network')
    table = getTable('stats')
    stats = table.make(inputsFor(spec), spec).set_index(['metric', 'method'])

    # queue_avg の道路網の平均: scoot は (16 + 17 + 36 + 37) / 4 = 26.5，drl_proposed は 20.5
    assert stats.loc[('queue_avg', 'scoot'), 'mean'] == pytest.approx(26.5)
    assert stats.loc[('queue_avg', 'drl_proposed'), 'improve_rate'] == pytest.approx(round((20.5 - 26.5) / 26.5 * 100, 2))
    assert pd.isna(stats.loc[('queue_avg', 'scoot'), 'improve_rate'])
    assert stats.loc[('queue_avg', 'drl_proposed'), 'num_best'] == 4


def test_stats_table_tex_has_one_row_per_method(inputsFor):
    spec = makeSpec(kind='table', table='stats', methods=['scoot', 'drl_proposed'], baseline='scoot')
    table = getTable('stats')
    tex = table.toTex(table.make(inputsFor(spec), spec), spec)

    assert r'\begin{tabular}{lccc}' in tex
    assert 'SCOOT & ' in tex
    assert r'\%)' in tex
    assert 'Average Queue Length [m]' in tex


@pytest.fixture(autouse=True)
def closeFigures():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def test_a_box_points_are_reproducible(inputsFor):
    import numpy as np
    spec = makeSpec(plot='a_box', methods=['scoot'], metrics=['queue_avg'])
    plot = getPlot('a_box')
    panel = plot.panels(plot.prepare(inputsFor(spec), spec), spec)[0]

    first, second = (plot.draw(panel, spec).axes[0].collections[-1].get_offsets() for _ in range(2))

    assert np.array_equal(first, second)
