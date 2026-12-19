"""config/analysis/reports/ のレポートを，偽のデータ（analysis/mock.py）で作れるか。

レポートを書き換えたときに，図・表が作れなくなっていないか（手法の条件が満たせない，1 つのシナリオに
複数の結果が当てはまる，図の設定が合わない，描画で落ちる）をここで見つける。

- 結果の選び方は普段のテストで確かめる（速い）
- 図・表を最後まで作るのは slow（30 秒ほど）: uv run pytest -m slow tests/integration/test_analysis_reports.py

図の見た目は `uv run python -m analysis mock` で作って目で確かめる。
"""
import pytest

from analysis.catalog import scanCatalog
from analysis.mock import buildMockData
from analysis.report import REPORTS_DIR, loadReport
from analysis.runner import runReport, selectItem
from analysis.style import deepMerge

REPORT_NAMES = sorted(path.stem for path in REPORTS_DIR.glob('*.yaml'))


@pytest.fixture(scope='module', params=REPORT_NAMES)
def report_data(request, tmp_path_factory):
    """(レポート, 偽のデータの一覧表, 作業ディレクトリ)"""
    report = loadReport(request.param)
    root = tmp_path_factory.mktemp(report.name)
    # レイアウト・流入は先頭の 1 個ずつ，学習記録は 1 シナリオ 5 エピソードにして速くする
    data_dir = buildMockData([report], root / 'data', limit=1, episodes_per_scenario=5)
    return report, scanCatalog(data_dir), root


@pytest.fixture(scope='module')
def report_run(report_data):
    report, catalog, root = report_data
    report.style = deepMerge(report.style, {'dpi': {'save': 30}})   # 保存に時間がかかるので粗くする
    manifest = runReport(report, catalog, output_dir=root / 'reports', log=lambda *args: None)
    return manifest, root / 'reports'


def test_every_method_has_results(report_data):
    report, catalog, _ = report_data

    missing = []
    for spec in report.items:
        record = selectItem(catalog, spec).record
        for method in spec.methods:
            if spec.source == 'drl_session' and method.where.get('control_method') != 'drl':
                continue   # 学習記録は DRL にしかない
            if record.empty or not (record['method'] == method.name).any():
                missing.append(f"{spec.id}: {method.name}")
    assert not missing, f"結果のない手法（条件が満たせない）: {missing}"


def test_each_scenario_has_one_result_per_method(report_data):
    report, catalog, _ = report_data

    messages = {message for spec in report.items for message in selectItem(catalog, spec).warnings}
    assert not messages


@pytest.mark.slow
def test_every_item_is_created(report_run):
    manifest, _ = report_run

    empty = [item['id'] for item in manifest['items'] if item['status'] != 'created']
    assert not empty, f"作られなかった図・表: {empty}"


@pytest.mark.slow
def test_figures_are_saved(report_run):
    manifest, output_dir = report_run

    for item in manifest['items']:
        expected = '.png' if item['kind'] == 'plot' else '.csv'
        files = [path for path in item['files'] if path.endswith(expected) and not path.endswith('data.csv')]
        assert files, f"{item['id']} のファイルがない"
        assert all((output_dir / path).stat().st_size > 0 for path in files)
