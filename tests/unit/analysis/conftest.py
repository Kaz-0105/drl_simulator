import pytest

from analysis.catalog import scanCatalog
from tests.helpers.analysis_data import buildFakeData


@pytest.fixture(scope='session')
def shared_data_dir(tmp_path_factory):
    """読むだけのテストで共有する偽の data/（書き換えないこと）。"""
    return buildFakeData(tmp_path_factory.mktemp('analysis') / 'data')


@pytest.fixture
def data_dir(tmp_path):
    """2 レイアウト × 2 流入 × 4 手法 × 2 交差点の偽の data/。テストごとに作るので書き換えてよい。"""
    return buildFakeData(tmp_path / 'data')


@pytest.fixture(scope='session')
def _shared_catalog(shared_data_dir):
    return scanCatalog(shared_data_dir)


@pytest.fixture
def catalog(_shared_catalog):
    return _shared_catalog.copy()


@pytest.fixture(scope='session')
def _shared_full_catalog(tmp_path_factory):
    from tests.helpers.analysis_data import buildFakeSessions
    data_dir = buildFakeSessions(buildFakeData(tmp_path_factory.mktemp('analysis_full') / 'data'))
    return scanCatalog(data_dir)


@pytest.fixture
def full_catalog(_shared_full_catalog):
    """偽の data/ に DRL の学習記録（data/drl）も足した一覧表。"""
    return _shared_full_catalog.copy()
