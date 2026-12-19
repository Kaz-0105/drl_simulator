"""時系列・フェーズ・学習記録・計算時間を読む図（C・E・F・G）と，表（ranking, reward_stats）のテスト。"""
import matplotlib
import pandas as pd
import pytest

matplotlib.use('Agg')

from analysis.loaders import loadScenarioValues, loadSeries  # noqa: E402
from analysis.methods import selectMethods  # noqa: E402
from analysis.registry import getPlot, getTable  # noqa: E402
from analysis.runner import Inputs  # noqa: E402
from tests.unit.analysis.test_plots import makeSpec  # noqa: E402


@pytest.fixture(autouse=True)
def closeFigures():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


@pytest.fixture
def inputsFor(full_catalog):
    """spec の requires に合わせて，偽の data/ から Inputs を作る。"""
    def make(spec):
        selected, record = selectMethods(full_catalog, spec.methods, where=spec.selectionWhere())
        if spec.requires == 'summary':
            return Inputs(values=loadScenarioValues(selected, spec.metrics, spec.params), record=record)
        series = loadSeries(selected, spec.requires, layouts=spec.layouts, inflows=spec.inflows)
        return Inputs(record=record, series=series)
    return make


def seriesInputs(rows: list) -> Inputs:
    """手で書いた時系列（1 行 1 時刻）から Inputs を作る。"""
    return Inputs(series=pd.DataFrame(rows))


def panelsOf(name, spec, inputs):
    plot = getPlot(name)
    df = plot.prepare(inputs, spec)
    return df, plot.panels(df, spec)


# --- C. 時系列 ---

def test_c_time_series_network_averages_intersections_and_smooths(inputsFor):
    spec = makeSpec(plot='c_time_series', methods=['scoot', 'drl_proposed'], metrics=['queue_avg', 'queue_max'],
                    layouts=['7-4-1'], inflows=['balanced_500'], window=2)
    df, panels = panelsOf('c_time_series', spec, inputsFor(spec))

    assert [p.name for p in panels] == ['7-4-1/balanced_500/queue_avg', '7-4-1/balanced_500/queue_max']
    scoot = df[(df['method'] == 'scoot') & (df['metric'] == 'queue_avg')]
    # 交差点 1, 2 の base は 11, 12 → 時刻 i 番目の平均は 11.5 + i。2 点の移動平均で最初の点は消える
    assert scoot['time'].tolist() == [3, 5, 7, 9, 11, 13, 15, 17, 19]
    assert scoot['value'].iloc[0] == pytest.approx(12.0)
    # queue_max は交差点の最大（2 * 12 + i）
    queue_max = df[(df['method'] == 'scoot') & (df['metric'] == 'queue_max')]
    assert queue_max['value'].iloc[0] == pytest.approx(24.5)


def test_c_time_series_network_drops_times_missing_at_any_intersection():
    spec = makeSpec(plot='c_time_series', methods=['scoot'], metrics=['queue_avg'])
    rows = [
        {'method': 'scoot', 'layout': 'L', 'inflow': 'I', 'intersection': i, 'time': t, 'queue_avg': value}
        for i, values in ((1, [1.0, None, 3.0]), (2, [2.0, 4.0, 5.0]))
        for t, value in zip((1, 3, 5), values)
    ]
    df = getPlot('c_time_series').prepare(seriesInputs(rows), spec)

    assert df['time'].tolist() == [1, 5]
    assert df['value'].tolist() == [1.5, 4.0]


def test_c_time_series_cuts_methods_to_the_common_time_range():
    spec = makeSpec(plot='c_time_series', methods=['scoot', 'drl_proposed'], metrics=['queue_avg'])
    rows = [
        {'method': method, 'layout': 'L', 'inflow': 'I', 'intersection': 1, 'time': t, 'queue_avg': 1.0}
        for method, times in (('scoot', (1, 3, 5)), ('drl_proposed', (1, 3)))
        for t in times
    ]
    df = getPlot('c_time_series').prepare(seriesInputs(rows), spec)

    assert df['time'].max() == 3


def test_c_time_series_intersection_scale_has_one_panel_per_intersection(inputsFor):
    spec = makeSpec(plot='c_time_series', methods=['scoot', 'drl_proposed'], metrics=['delay_avg'],
                    scale='intersection', layouts=['7-4-1'], inflows=['balanced_500'], intersections=[2])
    df, panels = panelsOf('c_time_series', spec, inputsFor(spec))

    assert [p.name for p in panels] == ['7-4-1/balanced_500/intersection_2/delay_avg']
    # drl_proposed / 交差点 2: base 6，delay_avg_1 は base / 2 + i
    drl = df[df['method'] == 'drl_proposed']
    assert drl['value'].iloc[0] == pytest.approx(3.0)
    ax = getPlot('c_time_series').draw(panels[0], spec).axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['SCOOT', 'DRL (proposed)']
    assert ax.get_ylabel() == 'Average Delay [s]'


def test_c_time_series_road_scale_reads_road_columns(inputsFor):
    spec = makeSpec(plot='c_time_series', methods=['scoot', 'drl_proposed'], metrics=['speed_avg'], scale='road',
                    layouts=['7-4-1'], inflows=['balanced_500'], intersections=[1], road_labels={1: 'North', 2: 'East'})
    df, panels = panelsOf('c_time_series', spec, inputsFor(spec))

    assert [p.name for p in panels] == ['7-4-1/balanced_500/intersection_1/speed_avg']
    # scoot / 交差点 1: base 11，道路 2 の speed は 50 - base - 2 - i
    row = df[(df['method'] == 'scoot') & (df['road'] == 2) & (df['time'] == 1)]
    assert row['value'].item() == 37
    figure = getPlot('c_time_series').draw(panels[0], spec)
    assert [ax.get_title() for ax in figure.axes] == ['SCOOT', 'DRL (proposed)']
    assert [t.get_text() for t in figure.axes[-1].get_legend().get_texts()] == ['North', 'East']


def test_c_time_series_lane_scale_draws_queue_of_each_lane(inputsFor):
    spec = makeSpec(plot='c_time_series', methods=['scoot'], metrics=['queue_avg', 'speed_avg'], scale='lane',
                    layouts=['7-4-1'], inflows=['balanced_500'], intersections=[1], road_labels={1: 'North', 2: 'East'})
    df, panels = panelsOf('c_time_series', spec, inputsFor(spec))

    # 車線ごとの値は待ち行列長だけなので，ほかの指標は描かない
    assert [p.name for p in panels] == ['7-4-1/balanced_500/intersection_1/queue_avg']
    assert set(zip(df['road'], df['lane'])) == {(1, 'main'), (1, 'right'), (2, 'main'), (2, 'right')}
    row = df[(df['road'] == 1) & (df['lane'] == 'right') & (df['time'] == 1)]
    assert row['value'].item() == 11 / 2
    ax = getPlot('c_time_series').draw(panels[0], spec).axes[-1]
    assert 'North - Right-Turn Lane' in [t.get_text() for t in ax.get_legend().get_texts()]


def test_c_time_series_rejects_metrics_without_series():
    spec = makeSpec(plot='c_time_series', methods=['scoot'], metrics=['phase_changes'])

    with pytest.raises(ValueError, match='時系列'):
        getPlot('c_time_series').prepare(seriesInputs([{'method': 'scoot', 'layout': 'L', 'inflow': 'I',
                                                        'intersection': 1, 'time': 1, 'phase': 1}]), spec)


def test_c_trajectory_pairs_two_metrics_after_start_time(inputsFor):
    spec = makeSpec(plot='c_trajectory', methods=['scoot', 'drl_proposed'], layouts=['7-4-1'], inflows=['balanced_500'],
                    x='queue_avg', y='speed_avg', start_time=5, down_sampling=2, window=1)
    df, panels = panelsOf('c_trajectory', spec, inputsFor(spec))

    assert [p.name for p in panels] == ['7-4-1/balanced_500/trajectory']
    scoot = df[df['method'] == 'scoot']
    # 時刻 5, 7, ..., 19（8 点）を 2 つおきに 4 点。交差点の平均: queue_avg = 11.5 + i，speed_avg = 50 - 11.5 - i
    assert scoot['time'].tolist() == [5, 9, 13, 17]
    assert scoot['x'].tolist() == [13.5, 15.5, 17.5, 19.5]
    assert scoot['y'].tolist() == [36.5, 34.5, 32.5, 30.5]
    ax = getPlot('c_trajectory').draw(panels[0], spec).axes[0]
    assert ax.get_xlabel() == 'Average Queue Length [m]'
    assert ax.get_ylabel() == 'Average Speed [km/h]'


# --- E. 制御の振る舞い ---

PHASE_ROWS = [
    {'method': method, 'layout': 'L', 'inflow': 'I', 'intersection': 1, 'time': t, 'phase': phase}
    for method, phases in (('scoot', [1, 1, 3, 9]), ('drl_proposed', [2, 5, 5, 0]))
    for t, phase in zip((1, 3, 5, 7), phases)
]


def test_e_phase_share_counts_phase_types():
    spec = makeSpec(plot='e_phase_share', methods=['scoot', 'drl_proposed'])
    df, panels = panelsOf('e_phase_share', spec, seriesInputs(PHASE_ROWS))

    share = df.set_index(['method', 'phase_type'])['ratio']
    assert share[('scoot', 'Type 1')] == pytest.approx(0.5)
    assert share[('scoot', 'Type 2')] == pytest.approx(0.25)
    assert share[('scoot', 'Others')] == pytest.approx(0.25)
    # フェーズ 0（全赤）はどの種類にも入らない
    assert share[('drl_proposed', 'Type 1')] == pytest.approx(1 / 3)
    assert share[('drl_proposed', 'Type 3')] == pytest.approx(2 / 3)
    assert [p.name for p in panels] == ['phase_share']
    ax = getPlot('e_phase_share').draw(panels[0], spec).axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['SCOOT', 'DRL (proposed)']
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Type 1', 'Type 2', 'Type 3', 'Others']


def outflowRows(method, intersection, queue, phases, outflows, rewards=None):
    rewards = rewards or [None] * len(phases)
    return [
        {'method': method, 'layout': 'L', 'inflow': 'I', 'intersection': intersection, 'time_step': 2, 'time': t,
         'queue_avg': queue, 'phase': phase, 'outflow': outflow, 'reward': reward}
        for t, phase, outflow, reward in zip((1, 3, 5, 7), phases, outflows, rewards)
    ]


@pytest.fixture
def outflowInputs():
    # 交差点 1 は drl_proposed が drl_4phase より 50 % 悪い。交差点 2 は良い
    rows = (
        outflowRows('drl_4phase', 1, 10.0, [1, 1, 3, 3], [1, 1, 2, 2], [0.0, 0.5, 0.5, 1.0])
        + outflowRows('drl_proposed', 1, 15.0, [1, 5, 5, 5], [1, 1, 1, 4], [0.0, 1.0, 1.0, 1.0])
        + outflowRows('drl_4phase', 2, 10.0, [1, 1, 1, 1], [1, 1, 1, 1])
        + outflowRows('drl_proposed', 2, 5.0, [3, 3, 3, 3], [1, 1, 1, 1])
    )
    return seriesInputs(rows)


def outflowSpec(**options):
    from tests.unit.analysis.test_methods import DRL_PROPOSED
    from analysis.report import buildReport
    from tests.unit.analysis.test_report import METHODS
    import dataclasses
    methods = {**METHODS, 'drl_4phase': dataclasses.replace(DRL_PROPOSED, name='drl_4phase', label='DRL (4-phase)')}
    entry = {'plot': 'e_phase_outflow', 'methods': ['drl_4phase', 'drl_proposed'], 'start_time': 2, **options}
    return buildReport({'name': 'test', 'figures': [entry]}, methods).items[0]


def test_e_phase_outflow_worse_scenarios(outflowInputs):
    spec = outflowSpec(worse={'rate': 10})
    df = getPlot('e_phase_outflow').prepare(outflowInputs, spec)

    worse = df[df['group'] == 'worse']
    assert set(worse['num_scenarios']) == {1}
    value = worse.set_index(['value_type', 'method', 'phase_type'])['value']
    # 交差点 1 で時刻 > 2 の 3 行（各 2 秒）。drl_4phase は Type 1 が 1 行，Type 2 が 2 行
    assert value[('phase', 'drl_4phase', 'Type 1')] == pytest.approx(1 / 3)
    assert value[('phase', 'drl_4phase', 'Type 2')] == pytest.approx(2 / 3)
    assert value[('phase', 'drl_proposed', 'Type 3')] == pytest.approx(1.0)
    # 流出率 [veh/h] = 流出台数 / 時間。drl_proposed の Type 3 は 6 台 / 6 秒
    assert value[('outflow_rate', 'drl_proposed', 'Type 3')] == pytest.approx(6 / (6 / 3600))
    assert value[('outflow_rate', 'drl_4phase', 'Total')] == pytest.approx(5 / (6 / 3600))
    assert value[('reward', 'drl_4phase', 'Type 2')] == pytest.approx(0.75)


def test_e_phase_outflow_absolute_threshold_skips_small_values(outflowInputs):
    spec = outflowSpec(worse={'rate': 10, 'absolute': 20})
    df = getPlot('e_phase_outflow').prepare(outflowInputs, spec)

    # drl_proposed の値（15）がしきい値（20）より良いので，悪化とみなさない
    assert set(df.loc[df['group'] == 'worse', 'num_scenarios']) == {0}


def test_e_phase_outflow_groups(outflowInputs):
    spec = outflowSpec(rows=[
        {'value': 'phase', 'group': 'not_worse'},
        {'value': 'phase', 'group': 'all'},
        {'value': 'phase', 'group': 'specific'},
    ], specific={'layout': 'L', 'inflow': 'I', 'intersection': 2})
    df = getPlot('e_phase_outflow').prepare(outflowInputs, spec)

    assert df.groupby('row')['num_scenarios'].first().tolist() == [1, 2, 1]
    specific = df[(df['row'] == 2) & (df['method'] == 'drl_proposed')].set_index('phase_type')['value']
    assert specific['Type 2'] == pytest.approx(1.0)


def test_e_phase_outflow_draws_one_row_per_setting(outflowInputs):
    spec = outflowSpec()
    plot = getPlot('e_phase_outflow')
    panels = plot.panels(plot.prepare(outflowInputs, spec), spec)

    assert [p.name for p in panels] == ['phase_outflow']
    figure = plot.draw(panels[0], spec)
    assert [ax.get_title() for ax in figure.axes] == [
        'Phase Selection Ratio', 'Phase-Specific Outflow Rate', 'Phase-Specific Average Reward',
    ]
    assert [t.get_text() for t in figure.axes[-1].get_xticklabels()] == ['DRL (4-phase)', 'DRL (proposed)']


def test_e_phase_outflow_through_fake_data(inputsFor):
    spec = makeSpec(plot='e_phase_outflow', methods=['drl_macro', 'drl_proposed'], start_time=0,
                    rows=[{'value': 'outflow_rate', 'group': 'all'}])
    df = getPlot('e_phase_outflow').prepare(inputsFor(spec), spec)

    # 偽の時系列は 1 行（2 秒）ごとに 1 台流出するので，どの種類も 1800 veh/h
    assert set(df['value'].dropna().round(6)) == {1800.0}
    assert set(df['num_scenarios']) == {8}


# --- F. 学習過程 ---

def test_f_reward_by_method_has_difference(inputsFor):
    spec = makeSpec(plot='f_reward', methods=['drl_macro', 'drl_proposed'])
    df, panels = panelsOf('f_reward', spec, inputsFor(spec))

    assert len(df) == 2 * 12
    assert [p.name for p in panels] == ['reward']
    figure = getPlot('f_reward').draw(panels[0], spec)
    assert len(figure.axes) == 2
    # 差は 2 つ目 − 1 つ目（drl_proposed の base 10 − drl_macro の base 0）
    assert set(figure.axes[1].lines[0].get_ydata()) == {10}
    assert [t.get_text() for t in figure.axes[0].get_legend().get_texts()] == ['DRL (macro state)', 'DRL (proposed)']


def test_f_reward_by_inflow_uses_relative_episode(inputsFor):
    spec = makeSpec(plot='f_reward', methods=['drl_proposed'], hue='inflow', inflows=['balanced_800'])
    df, panels = panelsOf('f_reward', spec, inputsFor(spec))

    assert [p.name for p in panels] == ['drl_proposed/7-4-1', 'drl_proposed/7-4-1-sb']
    assert df.groupby('layout')['relative_episode'].apply(list).tolist() == [[1, 2, 3], [1, 2, 3]]
    ax = getPlot('f_reward').draw(panels[0], spec).axes[0]
    assert ax.get_xlabel() == 'Relative Episode'
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['balanced_800']


# --- G. 計算コスト ---

def test_g_calc_time_one_panel_per_hue(inputsFor):
    spec = makeSpec(plot='g_calc_time', methods=['mpc_4', 'drl_proposed'], layouts=['7-4-1'])
    df, panels = panelsOf('g_calc_time', spec, inputsFor(spec))

    assert len(df) == 2 * 2 * 2 * 10
    assert [p.name for p in panels] == ['by_inflow', 'by_method']
    ax = getPlot('g_calc_time').draw(panels[1], spec).axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['MPC (4-phase)', 'DRL (proposed)']
    assert ax.get_xlabel() == 'Calculation Time [s]'


# --- 表 ---

def test_ranking_table_sorts_scenarios_by_metric(inputsFor):
    spec = makeSpec(kind='table', table='ranking', methods=['scoot', 'drl_proposed'], metrics=['queue_avg', 'speed_avg'],
                    sort_by='speed_avg')
    ranking = getTable('ranking').make(inputsFor(spec), spec)

    scoot = ranking[ranking['method'] == 'scoot']
    assert scoot['rank'].tolist() == list(range(1, 9))
    assert scoot['speed_avg'].is_monotonic_decreasing
    assert 'queue_avg' not in ranking.columns


def test_ranking_table_needs_metric_in_metrics():
    with pytest.raises(ValueError, match='metrics'):
        makeSpec(kind='table', table='ranking', metrics=['queue_avg'], sort_by='speed_avg')


def test_reward_stats_table(inputsFor):
    spec = makeSpec(kind='table', table='reward_stats', methods=['drl_proposed'])
    stats = getTable('reward_stats').make(inputsFor(spec), spec)

    row = stats[(stats['layout'] == '7-4-1') & (stats['inflow'] == 'balanced_500')].iloc[0]
    # drl_proposed の 7-4-1 / balanced_500 はエピソード 1〜3（total_reward 11, 12, 13）
    assert row['mean'] == pytest.approx(12)
    assert row['std'] == pytest.approx(1)
    assert list(stats.columns) == ['method', 'layout', 'inflow', 'mean', 'std']
