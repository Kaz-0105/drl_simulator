from analysis.catalog import scanCatalog
from analysis.methods import selectMethods
from analysis.mock import buildMockData, configFromWhere, planEntries
from analysis.report import buildReport
from tests.unit.analysis.test_methods import DRL_MACRO, DRL_PROPOSED, MPC_4, SCOOT

METHODS = {m.name: m for m in [SCOOT, MPC_4, DRL_PROPOSED, DRL_MACRO]}


def test_configFromWhere_nests_keys_and_picks_values():
    where = {
        'control_method': {'in': ['scoot', 'scoot_legacy']},
        'cfg.limits.cycle.min': 20,
        'cfg.initial.split': [10, 5, 10, 5],
        'cfg.phases.4-road': {'in': [4, 8]},
        'cfg.stages': {'exists': False},
        'cfg.name': {'exists': True},
        'sim.seed': 1,
    }

    assert configFromWhere(where, 'cfg') == {
        'limits': {'cycle': {'min': 20}},
        'initial': {'split': [10, 5, 10, 5]},
        'phases': {'4-road': 4},
        'name': 'mock',
    }
    assert configFromWhere(where, 'sim') == {'seed': 1}


def build(**definition):
    return buildReport({'name': 'test', **definition}, METHODS)


def test_mock_data_matches_the_methods_of_the_report(tmp_path):
    report = build(
        defaults={'layouts': ['7-4-1'], 'inflows': ['balanced_500', 'balanced_800'], 'where': {'sim.seed': 3},
                  'where_for': {'drl': {'cfg.reward.common.gamma': 0.8}}},
        figures=[{'plot': 'a_box'}],
    )
    data_dir = buildMockData([report], tmp_path / 'data')
    spec = report.items[0]

    selected, record = selectMethods(scanCatalog(data_dir), spec.methods, where=spec.selectionWhere(), where_for=spec.where_for)

    # 4 手法 × 2 流入，7-4-1 は 7 交差点
    assert len(record) == 8
    assert set(record['num_intersections']) == {7}


def test_less_specific_figures_reuse_results():
    report = build(
        defaults={'layouts': ['7-4-1'], 'inflows': ['balanced_500'], 'methods': ['drl_proposed']},
        figures=[
            {'plot': 'a_box', 'where_for': {'drl': {'cfg.reward.common.gamma': 0.8}}},
            {'plot': 'a_num_best'},   # 条件が少ない → 上の結果を使う
        ],
    )

    entries = planEntries([report])

    assert len(entries) == 1
    assert entries[0].config['reward'] == {'common': {'gamma': 0.8}}


def test_sessions_cover_the_layouts_and_inflows_of_every_figure(tmp_path):
    report = build(
        defaults={'methods': ['drl_proposed']},
        figures=[
            {'plot': 'f_reward', 'layouts': ['7-4-1'], 'inflows': ['balanced_500']},
            {'plot': 'f_reward', 'name': 'f_reward_2', 'layouts': ['7-4-1-sb'], 'inflows': ['balanced_800']},
        ],
    )

    entries = planEntries([report])

    assert len(entries) == 1
    assert entries[0].session_layouts == ['7-4-1', '7-4-1-sb']
    assert entries[0].session_inflows == ['balanced_500', 'balanced_800']
