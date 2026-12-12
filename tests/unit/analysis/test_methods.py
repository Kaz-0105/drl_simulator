import pytest

from analysis.methods import DEFAULT_METHODS_PATH, Method, loadMethods, matchWhere, selectMethods
from tests.helpers.analysis_data import drlConfig, timeSeries, writeResult
from analysis.catalog import scanCatalog

SCOOT = Method(name='scoot', label='SCOOT', where={'control_method': 'scoot'}, color='#000000', order=0)
MPC_4 = Method(name='mpc_4', label='MPC (4-phase)', where={'control_method': 'mpc', 'cfg.phases.4-road': 4}, order=1)
DRL_PROPOSED = Method(
    name='drl_proposed', label='DRL (proposed)', order=2,
    where={'control_method': 'drl', 'cfg.state.vehicle.position': True, 'cfg.num_phases': 17},
)
DRL_MACRO = Method(
    name='drl_macro', label='DRL (macro state)', order=3,
    where={'control_method': 'drl', 'cfg.state.vehicle.position': False},
)


def test_matchWhere_compares_only_given_keys(catalog):
    mask = matchWhere(catalog, {'control_method': 'drl', 'cfg.state.vehicle.position': False})

    assert mask.sum() == 2 * 2 * 2
    assert (catalog.loc[mask, 'config_id'] == 2).all()


def test_matchWhere_with_empty_condition_selects_all(catalog):
    assert matchWhere(catalog, {}).all()


def test_matchWhere_supports_in(catalog):
    mask = matchWhere(catalog, {'control_method': {'in': ['scoot', 'mpc']}})

    assert set(catalog.loc[mask, 'control_method']) == {'scoot', 'mpc'}


def test_matchWhere_supports_exists(catalog):
    """新しい scoot は cfg.stages を持つ。キーがあるかどうかで選べる。"""
    with_stages = matchWhere(catalog, {'cfg.stages': {'exists': True}})
    without_stages = matchWhere(catalog, {'cfg.stages': {'exists': False}})

    assert set(catalog.loc[with_stages, 'control_method']) == {'scoot'}
    assert (with_stages ^ without_stages).all()


def test_matchWhere_exists_false_matches_unknown_key(catalog):
    assert matchWhere(catalog, {'cfg.no_such_key': {'exists': False}}).all()


def test_matchWhere_compares_lists_with_tuples(catalog):
    assert matchWhere(catalog, {'cfg.stages': [1, 2]}).sum() == 2 * 2 * 2


def test_matchWhere_warns_on_unknown_key(catalog):
    with pytest.warns(UserWarning, match='cfg.no_such_key'):
        mask = matchWhere(catalog, {'cfg.no_such_key': 1})

    assert not mask.any()


def test_matchWhere_does_not_match_missing_values(catalog):
    """mpc の行には cfg.num_phases がない（欠損）。欠損は条件に合わない。"""
    mask = matchWhere(catalog, {'cfg.num_phases': 17})

    assert set(catalog.loc[mask, 'control_method']) == {'drl'}


def test_selectMethods_labels_rows_with_method_name(catalog):
    selected, _ = selectMethods(catalog, [SCOOT, DRL_PROPOSED, DRL_MACRO])

    assert selected.groupby('method', observed=True).size().to_dict() == {'scoot': 8, 'drl_proposed': 8, 'drl_macro': 8}


def test_selectMethods_orders_methods_by_order(catalog):
    selected, _ = selectMethods(catalog, [DRL_MACRO, SCOOT, MPC_4])

    assert list(selected['method'].cat.categories) == ['scoot', 'mpc_4', 'drl_macro']
    assert list(selected['method'].unique()) == ['scoot', 'mpc_4', 'drl_macro']


def test_selectMethods_applies_common_where(catalog):
    selected, _ = selectMethods(catalog, [SCOOT, MPC_4], where={'layout': '7-4-1'})

    assert set(selected['layout']) == {'7-4-1'}


def test_selectMethods_records_used_configs(catalog):
    _, record = selectMethods(catalog, [DRL_MACRO])

    assert len(record) == 2 * 2
    assert set(record.columns) >= {'method', 'layout', 'inflow', 'simulator_id', 'config_id', 'num_intersections'}
    assert (record['config_id'] == 2).all()
    assert (record['num_intersections'] == 2).all()


def test_selectMethods_warns_when_several_configs_match(data_dir):
    writeResult(data_dir, '7-4-1', 'balanced_500', 1, 'drl', 3, drlConfig(True, 17, duration_steps=3), {1: timeSeries(1)})
    catalog = scanCatalog(data_dir)

    with pytest.warns(UserWarning, match='drl_proposed'):
        _, record = selectMethods(catalog, [DRL_PROPOSED])

    assert set(record['config_id']) == {1, 3}


def test_loadMethods_reads_definitions(tmp_path):
    path = tmp_path / 'methods.yaml'
    path.write_text(
        'methods:\n'
        '  scoot:\n'
        '    label: SCOOT\n'
        '    color: "#111111"\n'
        '    where:\n'
        '      control_method: scoot\n'
        '  mpc_4:\n'
        '    label: MPC (4-phase)\n'
        '    where:\n'
        '      control_method: mpc\n',
        encoding='utf-8',
    )

    methods = loadMethods(path)

    assert list(methods) == ['scoot', 'mpc_4']
    assert methods['scoot'] == Method(name='scoot', label='SCOOT', where={'control_method': 'scoot'}, color='#111111', order=0)
    assert methods['mpc_4'].order == 1
    assert methods['mpc_4'].color is None


def test_default_methods_file_is_valid():
    methods = loadMethods(DEFAULT_METHODS_PATH)

    assert {'scoot', 'mpc_4', 'drl_proposed', 'drl_macro', 'drl_4phase', 'max_pressure'} <= set(methods)
    for method in methods.values():
        assert 'control_method' in method.where
