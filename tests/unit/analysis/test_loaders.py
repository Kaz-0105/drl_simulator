import pytest

from analysis.loaders import loadScenarioValues
from analysis.methods import selectMethods
from tests.unit.analysis.test_methods import DRL_MACRO, DRL_PROPOSED, SCOOT

METRIC_NAMES = ['queue_avg', 'delay_avg', 'speed_avg', 'phase_changes', 'reward']


@pytest.fixture
def values(catalog):
    selected, _ = selectMethods(catalog, [SCOOT, DRL_PROPOSED, DRL_MACRO])
    return loadScenarioValues(selected, METRIC_NAMES, {'delay_type': 1})


def test_has_one_row_per_method_and_intersection(values):
    assert len(values) == 3 * 2 * 2 * 2
    assert list(values.columns) == [
        'method', 'layout', 'inflow', 'simulator_id', 'config_id', 'intersection', *METRIC_NAMES,
    ]


def test_values_match_hand_calculation(values):
    # buildFakeData: base = 手法 4（drl_proposed）+ 流入 20（balanced_800）+ レイアウト 1（-sb）+ 交差点 2 = 27
    # queue_avg は base, base+1, ..., base+9 の平均
    row = values[
        (values['method'] == 'drl_proposed') & (values['layout'] == '7-4-1-sb')
        & (values['inflow'] == 'balanced_800') & (values['intersection'] == 2)
    ].iloc[0]

    assert row['queue_avg'] == pytest.approx(27 + 4.5)
    assert row['delay_avg'] == pytest.approx(27 / 2 + 4.5)
    assert row['speed_avg'] == pytest.approx(50 - 27 - 4.5)
    assert row['phase_changes'] == 4
    assert row['reward'] == pytest.approx(sum(range(1, 10)))


def test_reward_is_missing_for_methods_without_reward(values):
    assert values.loc[values['method'] == 'scoot', 'reward'].isna().all()


def test_keeps_method_order(values):
    assert list(values['method'].cat.categories) == ['scoot', 'drl_proposed', 'drl_macro']


def test_time_step_comes_from_simulator_config(catalog):
    selected, _ = selectMethods(catalog, [SCOOT])
    values = loadScenarioValues(selected, ['spillback_events'], {'spillback_threshold': 0})

    # queue_max は 2*base + i > 0 なので全 10 行が超える。time_step = 2
    assert (values['spillback_events'] == 20).all()


def test_empty_selection_gives_empty_frame(catalog):
    selected, _ = selectMethods(catalog.head(0), [SCOOT])
    values = loadScenarioValues(selected, ['queue_avg'])

    assert values.empty
    assert 'queue_avg' in values.columns


def test_readIntersectionNames_finds_layout_by_name(tmp_path):
    from analysis.loaders import readIntersectionNames
    layout_dir = tmp_path / '7-intersections' / '7-4-1'
    layout_dir.mkdir(parents=True)
    (layout_dir / 'intersections.csv').write_text('﻿id,name,num_roads\n1,"(1, 1, 1)",4\n2,"(3, 1, 1)",4\n', encoding='utf-8')

    assert readIntersectionNames('7-4-1', layout_root=tmp_path) == {1: '(1, 1, 1)', 2: '(3, 1, 1)'}


def test_loadSeries_has_one_row_per_time_with_scenario_columns(catalog):
    from analysis.loaders import loadSeries
    selected, _ = selectMethods(catalog, [SCOOT, DRL_PROPOSED])

    series = loadSeries(selected, 'time_series')

    assert len(series) == 2 * (2 * 2 * 2) * 10
    assert list(series.columns[:8]) == [
        'method', 'layout', 'inflow', 'simulator_id', 'config_id', 'intersection', 'time_step', 'time',
    ]
    row = series[(series['method'] == 'drl_proposed') & (series['layout'] == '7-4-1-sb')
                 & (series['inflow'] == 'balanced_800') & (series['intersection'] == 2) & (series['time'] == 3)]
    assert row['queue_avg'].item() == 27 + 1
    assert row['reward'].item() == 1
    assert (series['time_step'] == 2).all()
    assert list(series['method'].cat.categories) == ['scoot', 'drl_proposed']


def test_loadSeries_road_series_adds_road_column(catalog):
    from analysis.loaders import loadSeries
    selected, _ = selectMethods(catalog, [SCOOT])

    series = loadSeries(selected, 'road_series')

    assert len(series) == (2 * 2 * 2) * 2 * 10
    assert set(series['road']) == {1, 2}
    # scoot / 7-4-1 / balanced_500 / 交差点 1: base 11，道路 2 の queue_main は base + 2 + i
    row = series[(series['layout'] == '7-4-1') & (series['inflow'] == 'balanced_500')
                 & (series['intersection'] == 1) & (series['road'] == 2) & (series['time'] == 1)]
    assert row['queue_main'].item() == 13


def test_loadSeries_calc_time_skips_results_without_file(catalog):
    from analysis.loaders import loadSeries
    selected, _ = selectMethods(catalog, [SCOOT, DRL_PROPOSED])

    series = loadSeries(selected, 'calc_time')

    assert set(series['method']) == {'drl_proposed'}
    assert len(series) == (2 * 2 * 2) * 10
    assert 'calc_time' in series.columns and 'value' not in series.columns


def test_loadSeries_session_filters_layouts_and_inflows(full_catalog):
    from analysis.loaders import loadSeries
    sessions = full_catalog[full_catalog['source'] == 'drl_session']
    selected, _ = selectMethods(sessions, [DRL_PROPOSED, DRL_MACRO])

    series = loadSeries(selected, 'session', layouts=['7-4-1'], inflows=None)

    assert len(series) == 2 * 6
    assert set(series['layout']) == {'7-4-1'}
    assert list(series.columns[:3]) == ['method', 'simulator_id', 'config_id']
    first = series[series['method'] == 'drl_proposed'].iloc[0]
    assert (first['episode'], first['total_reward']) == (1, 11)


def test_loadSeries_empty_selection(catalog):
    from analysis.loaders import loadSeries
    selected, _ = selectMethods(catalog.head(0), [SCOOT])

    assert loadSeries(selected, 'time_series').empty
