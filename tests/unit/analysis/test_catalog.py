import os

import pandas as pd

from analysis.catalog import flattenConfig, loadCatalog, scanCatalog
from tests.helpers.analysis_data import drlConfig, timeSeries, writeResult


def test_flattenConfig_joins_nested_keys_with_dots():
    config = {'a': 1, 'b': {'c': True, 'd': {'e': 'x'}}}

    assert flattenConfig(config, 'cfg') == {'cfg.a': 1, 'cfg.b.c': True, 'cfg.b.d.e': 'x'}


def test_flattenConfig_turns_lists_into_tuples():
    """リストは比較・ハッシュできるようにタプルにする。"""
    assert flattenConfig({'split': [10, 5]}, 'cfg') == {'cfg.split': (10, 5)}


def test_flattenConfig_keeps_empty_dict_as_none():
    assert flattenConfig({'a': {}}, 'cfg') == {'cfg.a': None}


def test_scanCatalog_has_one_row_per_intersection(catalog):
    # 2 レイアウト × 2 流入 × 4 config × 2 交差点
    assert len(catalog) == 2 * 2 * 4 * 2
    assert set(catalog['control_method']) == {'scoot', 'mpc', 'drl'}
    assert set(catalog['layout']) == {'7-4-1', '7-4-1-sb'}
    assert set(catalog['inflow']) == {'balanced_500', 'balanced_800'}
    assert set(catalog['intersection']) == {1, 2}


def test_scanCatalog_reads_ids_from_directory_names(catalog):
    row = catalog[(catalog['control_method'] == 'drl') & (catalog['config_id'] == 2)].iloc[0]

    assert row['source'] == 'metrics'
    assert row['simulator_id'] == 1
    assert row['path'].endswith(os.path.join('drl', 'config_2', f"intersection_{row['intersection']}"))


def test_scanCatalog_flattens_simulator_and_method_configs(catalog):
    drl = catalog[catalog['control_method'] == 'drl']
    mpc = catalog[catalog['control_method'] == 'mpc']

    assert (catalog['sim.time_step'] == 2).all()
    assert set(drl['cfg.state.vehicle.position']) == {True, False}
    assert (drl['cfg.num_phases'] == 17).all()
    assert (mpc['cfg.phases.4-road'] == 4).all()
    # ほかの手法にしかないキーは欠損になる
    assert mpc['cfg.num_phases'].isna().all()


def test_scanCatalog_sorts_rows(catalog):
    keys = ['layout', 'inflow', 'simulator_id', 'control_method', 'config_id', 'intersection']
    assert catalog[keys].equals(catalog[keys].sort_values(keys).reset_index(drop=True))


def test_scanCatalog_returns_empty_frame_without_results(tmp_path):
    catalog = scanCatalog(tmp_path / 'data')

    assert catalog.empty
    assert 'control_method' in catalog.columns


def test_loadCatalog_reuses_cache_until_results_change(data_dir, tmp_path):
    cache_path = tmp_path / 'cache' / 'catalog.pkl'

    first = loadCatalog(data_dir, cache_path)
    assert cache_path.exists()

    # キャッシュを書き換えて，読み直しでキャッシュが使われることを確かめる
    cached = pd.read_pickle(cache_path)
    cached['catalog'] = cached['catalog'].head(1)
    pd.to_pickle(cached, cache_path)
    assert len(loadCatalog(data_dir, cache_path)) == 1

    # 結果が増えたら作り直す
    writeResult(data_dir, '7-4-1', 'balanced_500', 1, 'drl', 3, drlConfig(True, 4), {1: timeSeries(1)})
    refreshed = loadCatalog(data_dir, cache_path)
    assert len(refreshed) == len(first) + 1


def test_loadCatalog_refresh_ignores_cache(data_dir, tmp_path):
    cache_path = tmp_path / 'catalog.pkl'
    full = loadCatalog(data_dir, cache_path)
    cached = pd.read_pickle(cache_path)
    cached['catalog'] = cached['catalog'].head(1)
    pd.to_pickle(cached, cache_path)

    assert len(loadCatalog(data_dir, cache_path, refresh=True)) == len(full)
