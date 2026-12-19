import pytest

from analysis.report import REPORTS_DIR, buildReport, loadReport
from tests.unit.analysis.test_methods import DRL_MACRO, DRL_PROPOSED, MPC_4, SCOOT

METHODS = {m.name: m for m in [SCOOT, MPC_4, DRL_PROPOSED, DRL_MACRO]}


def build(**definition):
    return buildReport({'name': 'test', **definition}, METHODS)


def test_figure_settings_override_defaults():
    report = build(
        defaults={'metrics': ['queue_avg'], 'layouts': ['7-4-1'], 'scale': 'intersection'},
        figures=[{'plot': 'a_box', 'scale': 'network'}],
    )

    spec = report.items[0]
    assert spec.id == 'a_box'
    assert spec.scale == 'network'
    assert spec.metrics == ['queue_avg']
    assert spec.layouts == ['7-4-1']
    assert spec.formats == ['png']


def test_plot_options_get_defaults_and_overrides():
    spec = build(figures=[{'plot': 'a_box', 'points': False}]).items[0]

    assert spec.options['points'] is False
    assert spec.options['top_margin'] == 1.2


def test_unknown_option_is_an_error():
    with pytest.raises(ValueError, match='pointz'):
        build(figures=[{'plot': 'a_box', 'pointz': False}])


def test_unknown_report_key_is_an_error():
    with pytest.raises(ValueError, match='figure'):
        build(figure=[{'plot': 'a_box'}])


def test_unknown_plot_is_an_error():
    with pytest.raises(KeyError, match='no_such_plot'):
        build(figures=[{'plot': 'no_such_plot'}])


def test_unknown_metric_is_an_error():
    with pytest.raises(KeyError, match='no_such_metric'):
        build(figures=[{'plot': 'a_box', 'metrics': ['no_such_metric']}])


def test_same_plot_twice_needs_a_name():
    with pytest.raises(ValueError, match='name'):
        build(figures=[{'plot': 'a_box'}, {'plot': 'a_box', 'scale': 'network'}])

    report = build(figures=[{'plot': 'a_box'}, {'plot': 'a_box', 'name': 'a_box_network', 'scale': 'network'}])
    assert [spec.id for spec in report.items] == ['a_box', 'a_box_network']


def test_methods_follow_the_order_in_the_report():
    spec = build(figures=[{'plot': 'a_box', 'methods': ['drl_macro', 'scoot']}]).items[0]

    assert [m.name for m in spec.methods] == ['drl_macro', 'scoot']


def test_all_methods_are_used_when_not_given():
    spec = build(figures=[{'plot': 'a_box'}]).items[0]

    assert [m.name for m in spec.methods] == list(METHODS)


def test_method_definitions_change_labels_and_add_methods():
    report = build(
        method_definitions={
            'drl_proposed': {'label': 'Proposed DRL'},
            'scoot_old': {'label': 'SCOOT', 'where': {'control_method': 'scoot'}},
        },
        figures=[{'plot': 'a_box', 'methods': ['scoot_old', 'drl_proposed']}],
    )

    spec = report.items[0]
    assert spec.methodLabel('drl_proposed') == 'Proposed DRL'
    assert spec.method('drl_proposed').where == DRL_PROPOSED.where
    assert spec.methodLabel('scoot_old') == 'SCOOT'


def test_metric_labels_can_be_overridden():
    spec = build(
        labels={'metrics': {'delay_avg': {'label': 'Average Delay Time', 'short': 'Delay Time'}}},
        figures=[{'plot': 'a_box', 'metrics': ['delay_avg']}],
    ).items[0]

    assert spec.metric('delay_avg').label == 'Average Delay Time'
    assert spec.metric('delay_avg').shortLabel == 'Delay Time'
    assert spec.metric('delay_avg').axisLabel == 'Average Delay Time [s]'
    assert spec.metric('queue_avg').label == 'Average Queue Length'


def test_selectionWhere_adds_layouts_and_inflows():
    spec = build(defaults={'where': {'sim.seed': 1}, 'layouts': ['L'], 'inflows': ['I']}, figures=[{'plot': 'a_box'}]).items[0]

    assert spec.selectionWhere() == {
        'sim.seed': 1, 'source': 'metrics', 'layout': {'in': ['L']}, 'inflow': {'in': ['I']},
    }


def test_selectionWhere_adds_intersections():
    spec = build(figures=[{'plot': 'c_time_series', 'scale': 'road', 'intersections': [5]}]).items[0]

    assert spec.selectionWhere()['intersection'] == {'in': [5]}


def test_selectionWhere_for_sessions_does_not_filter_layouts():
    spec = build(defaults={'layouts': ['L'], 'inflows': ['I'], 'intersections': [1]}, figures=[{'plot': 'f_reward'}]).items[0]

    # 学習記録の行にはレイアウト・流入がない（session.csv の行で絞る）
    assert spec.requires == 'session'
    assert spec.selectionWhere() == {'source': 'drl_session'}
    assert (spec.layouts, spec.inflows) == (['L'], ['I'])


def test_scale_defaults_to_the_first_scale_of_the_plot():
    report = build(figures=[{'plot': 'a_box'}, {'plot': 'c_time_series'}, {'plot': 'e_phase_share'}])

    assert [spec.scale for spec in report.items] == ['intersection', 'network', None]


def test_scale_not_supported_by_the_plot_is_an_error():
    with pytest.raises(ValueError, match='scale'):
        build(figures=[{'plot': 'a_bar', 'scale': 'network'}])
    with pytest.raises(ValueError, match='scale'):
        build(defaults={'scale': 'road'}, figures=[{'plot': 'a_box'}])


def test_scale_is_ignored_for_plots_without_scale():
    spec = build(defaults={'scale': 'network'}, figures=[{'plot': 'f_reward'}]).items[0]

    assert spec.scale is None


def test_dataKey_is_shared_between_figures_with_same_data():
    report = build(
        figures=[{'plot': 'a_box', 'metrics': ['queue_avg']}, {'plot': 'a_num_best'}, {'plot': 'a_bar', 'delay_type': 2}],
    )
    box, num_best, bar = report.items

    assert box.dataKey() == num_best.dataKey()
    assert box.dataKey() != bar.dataKey()


def test_dataKey_differs_by_what_is_read():
    report = build(figures=[{'plot': 'a_box'}, {'plot': 'c_time_series'}, {'plot': 'e_phase_share'}])
    box, series, share = report.items

    assert box.dataKey() != series.dataKey()
    assert series.dataKey() == share.dataKey()


def test_figures_all_expands_to_every_registered_plot():
    report = build(figures='all', tables='all')

    assert {
        'a_box', 'a_bar', 'a_num_best', 'c_time_series', 'c_trajectory', 'e_phase_share', 'e_phase_outflow',
        'f_reward', 'g_calc_time', 'stats', 'ranking', 'reward_stats',
    } <= {spec.id for spec in report.items}
    assert {spec.kind for spec in report.items} == {'plot', 'table'}


def test_tables_default_to_csv():
    spec = build(tables=[{'table': 'stats', 'baseline': 'scoot'}]).items[0]

    assert spec.kind == 'table'
    assert spec.formats == ['csv']
    assert spec.options['baseline'] == 'scoot'


def test_output_dir_defaults_to_data_analysis_reports():
    report = build(figures=[])

    assert report.output_dir.parts[-3:] == ('analysis', 'reports', 'test')


@pytest.mark.parametrize('path', sorted(REPORTS_DIR.glob('*.yaml')), ids=lambda p: p.stem)
def test_report_files_are_valid(path):
    report = loadReport(str(path))

    assert report.items


def test_default_formats_apply_only_to_figures():
    report = build(defaults={'formats': ['png', 'pdf']}, figures=[{'plot': 'a_box'}], tables=[{'table': 'stats'}])
    box, stats = report.items

    assert box.formats == ['png', 'pdf']
    assert stats.formats == ['csv']
