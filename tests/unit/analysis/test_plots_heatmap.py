"""D. 空間の違い: d_heatmap（交差点 × 手法のヒートマップ）。"""
import matplotlib
import pytest

matplotlib.use('Agg')

from analysis.registry import getPlot  # noqa: E402
from tests.unit.analysis.test_plots import inputsFor, makeSpec  # noqa: E402,F401


@pytest.fixture(autouse=True)
def closeFigures():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _prepare(inputsFor, **entry):  # noqa: F811
    spec = makeSpec(plot='d_heatmap', **entry)
    plot = getPlot('d_heatmap')
    return plot, spec, plot.prepare(inputsFor(spec), spec)


def test_prepare_raw_keeps_one_value_per_intersection(inputsFor):  # noqa: F811
    _, _, df = _prepare(inputsFor, methods=['scoot', 'drl_proposed'], metrics=['queue_avg'])

    assert len(df) == 2 * (2 * 2 * 2)
    # buildFakeData: scoot 10 + balanced_500 0 + 7-4-1 0 + 交差点 1 = 11，queue_avg は base + 4.5
    row = df[(df['method'] == 'scoot') & (df['layout'] == '7-4-1') & (df['inflow'] == 'balanced_500')
             & (df['intersection'] == 1)]
    assert row['value'].item() == pytest.approx(15.5)


def test_prepare_change_is_rate_against_baseline_and_drops_baseline(inputsFor):  # noqa: F811
    _, _, df = _prepare(
        inputsFor, methods=['scoot', 'drl_proposed'], metrics=['queue_avg'], value='change', baseline='scoot',
    )

    assert set(df['method']) == {'drl_proposed'}
    row = df[(df['layout'] == '7-4-1') & (df['inflow'] == 'balanced_500') & (df['intersection'] == 1)]
    # drl_proposed: 4 + 1 + 4.5 = 9.5，scoot: 15.5
    assert row['value'].item() == pytest.approx((9.5 - 15.5) / 15.5 * 100)
    assert row['raw'].item() == pytest.approx(9.5)


def test_prepare_change_requires_baseline_in_methods(inputsFor):  # noqa: F811
    with pytest.raises(ValueError, match='baseline'):
        _prepare(inputsFor, methods=['drl_proposed'], value='change', baseline='scoot')


def test_intersection_panels_are_per_layout_inflow_and_metric(inputsFor):  # noqa: F811
    plot, spec, df = _prepare(inputsFor, methods=['scoot', 'drl_proposed'], metrics=['queue_avg', 'speed_avg'])
    panels = plot.panels(df, spec)

    assert [p.name for p in panels][:2] == ['7-4-1/balanced_500/queue_avg', '7-4-1/balanced_500/speed_avg']
    assert len(panels) == 2 * 2 * 2


def test_intersection_draw_has_intersections_as_rows_and_methods_as_columns(inputsFor):  # noqa: F811
    plot, spec, df = _prepare(inputsFor, methods=['drl_proposed', 'scoot'], metrics=['queue_avg'])
    panel = plot.panels(df, spec)[0]
    figure = plot.draw(panel, spec)
    ax = figure.axes[0]

    assert [t.get_text() for t in ax.get_xticklabels()] == ['DRL (proposed)', 'SCOOT']
    assert [t.get_text() for t in ax.get_yticklabels()] == ['1', '2']
    assert ax.get_ylabel() == 'Intersection'
    assert ax.get_title() == 'Average Queue Length: 7-4-1, balanced_500'
    assert figure.axes[1].get_ylabel() == 'Average Queue Length [m]'   # カラーバー
    assert [t.get_text() for t in ax.texts] == ['9.5', '15.5', '10.5', '16.5']
    assert not any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines())


def test_row_labels_can_be_given(inputsFor):  # noqa: F811
    plot, spec, df = _prepare(inputsFor, methods=['scoot'], metrics=['queue_avg'], rowlabels=['left', 'right'])
    ax = plot.draw(plot.panels(df, spec)[0], spec).axes[0]

    assert [t.get_text() for t in ax.get_yticklabels()] == ['left', 'right']


def test_network_has_scenarios_as_rows_in_one_panel_per_metric(inputsFor):  # noqa: F811
    plot, spec, df = _prepare(
        inputsFor, methods=['scoot', 'drl_proposed'], metrics=['queue_avg'], scale='network',
        value='change', baseline='scoot',
    )
    panels = plot.panels(df, spec)

    assert [p.name for p in panels] == ['queue_avg']
    figure = plot.draw(panels[0], spec)
    ax = figure.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        '7-4-1, balanced_500', '7-4-1, balanced_800', '7-4-1-sb, balanced_500', '7-4-1-sb, balanced_800',
    ]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['DRL (proposed)']
    assert figure.axes[1].get_ylabel() == 'Change from SCOOT [%]'


def test_many_rows_show_every_label_and_stretch_the_figure(inputsFor):  # noqa: F811
    import matplotlib.pyplot as plt
    plot, spec, df = _prepare(inputsFor, methods=['scoot'], metrics=['queue_avg'], scale='network', row_height=2.0)
    figure = plot.draw(plot.panels(df, spec)[0], spec)

    assert len(figure.axes[0].get_yticklabels()) == 4
    assert figure.get_size_inches()[1] == pytest.approx(4 * 2.0 + 1.5)
    assert figure.get_size_inches()[0] == pytest.approx(plt.rcParams['figure.figsize'][0])


@pytest.mark.parametrize('metric, reversed_', [('queue_avg', False), ('speed_avg', True)])
def test_change_colors_improvement_the_same_way_for_any_direction(inputsFor, metric, reversed_):  # noqa: F811
    plot, spec, df = _prepare(
        inputsFor, methods=['scoot', 'drl_proposed'], metrics=[metric], value='change', baseline='scoot',
    )
    figure = plot.draw(plot.panels(df, spec)[0], spec)
    cmap = figure.axes[0].collections[0].get_cmap()

    # 良くなった（queue_avg は負，speed_avg は正）ほうを青にする
    assert cmap.name == ('RdBu' if reversed_ else 'RdBu_r')
    assert figure.axes[0].collections[0].norm.vcenter == 0
