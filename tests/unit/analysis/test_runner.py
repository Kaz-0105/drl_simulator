import json

import pytest

import analysis.runner as runner
from analysis.report import buildReport
from analysis.runner import runReport
from tests.unit.analysis.test_report import METHODS

STYLE = {'size': [4, 3], 'dpi': {'save': 20, 'display': 20}}   # テストでは小さく描く


def makeReport(tmp_path, **definition):
    definition = {
        'name': 'test',
        'output_dir': str(tmp_path / 'out'),
        'style': STYLE,
        'defaults': {'methods': ['scoot', 'drl_proposed', 'drl_macro'], 'metrics': ['queue_avg', 'speed_avg']},
        **definition,
    }
    return buildReport(definition, METHODS)


def quiet(*args):
    pass


def test_runReport_writes_figures_tables_manifest_and_index(tmp_path, catalog):
    report = makeReport(
        tmp_path,
        figures=[{'plot': 'a_box', 'scale': 'network'}, {'plot': 'a_num_best'}],
        tables=[{'table': 'stats', 'baseline': 'scoot', 'formats': ['csv', 'tex']}],
    )

    manifest = runReport(report, catalog, log=quiet)

    out = tmp_path / 'out'
    for path in ['a_box/queue_avg.png', 'a_box/speed_avg.png', 'a_box/data.csv',
                 'a_num_best/num_best.png', 'stats/stats.csv', 'stats/stats.tex', 'manifest.json', 'index.md']:
        assert (out / path).exists(), path
    assert json.loads((out / 'manifest.json').read_text(encoding='utf-8')) == manifest
    box = manifest['items'][0]
    assert box['status'] == 'created'
    assert box['num_intersections'] == {'scoot': 8, 'drl_proposed': 8, 'drl_macro': 8}
    assert {(r['method'], r['config_id']) for r in box['results']} == {('scoot', 1), ('drl_proposed', 1), ('drl_macro', 2)}
    assert 'a_box/queue_avg.png' in (out / 'index.md').read_text(encoding='utf-8')


def test_runReport_formats(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_num_best', 'formats': ['png', 'pdf']}])

    runReport(report, catalog, log=quiet)

    assert (tmp_path / 'out' / 'a_num_best' / 'num_best.pdf').exists()


def test_runReport_dry_run_writes_nothing(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_box'}])
    lines = []

    runReport(report, catalog, dry_run=True, log=lines.append)

    assert not (tmp_path / 'out').exists()
    assert any('drl_macro' in line and '交差点     8' in line for line in lines)


def test_runReport_only_makes_given_items(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_box'}, {'plot': 'a_num_best'}])

    manifest = runReport(report, catalog, only=['a_num_best'], log=quiet)

    assert [item['id'] for item in manifest['items']] == ['a_num_best']
    assert not (tmp_path / 'out' / 'a_box').exists()


def test_runReport_only_rejects_unknown_name(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_box'}])

    with pytest.raises(KeyError, match='no_such'):
        runReport(report, catalog, only=['no_such'], log=quiet)


def test_runReport_skips_items_without_results(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_box', 'layouts': ['no_such_layout']}])
    lines = []

    manifest = runReport(report, catalog, log=lines.append)

    assert manifest['items'][0]['status'] == 'empty'
    assert any('当てはまる結果がない' in line for line in lines)


def test_runReport_loads_shared_data_once(tmp_path, catalog, monkeypatch):
    calls = []
    original = runner.loadScenarioValues

    def counting(selected, metric_names, params=None, jobs=8):
        calls.append(list(metric_names))
        return original(selected, metric_names, params, jobs)

    monkeypatch.setattr(runner, 'loadScenarioValues', counting)
    report = makeReport(tmp_path, figures=[{'plot': 'a_box', 'metrics': ['queue_avg']}, {'plot': 'a_num_best'}])

    runReport(report, catalog, log=quiet)

    assert calls == [['queue_avg', 'speed_avg']]


def test_runReport_in_parallel_processes(tmp_path, catalog):
    report = makeReport(tmp_path, figures=[{'plot': 'a_box'}, {'plot': 'a_num_best'}])

    manifest = runReport(report, catalog, jobs=2, log=quiet)

    assert [item['status'] for item in manifest['items']] == ['created', 'created']
    assert (tmp_path / 'out' / 'a_box' / 'queue_avg.png').exists()


def test_runReport_shows_shared_warnings_once(tmp_path, catalog):
    report = makeReport(tmp_path, defaults={'methods': ['scoot'], 'where': {'cfg.no_such_key': 1}},
                        figures=[{'plot': 'a_box'}, {'plot': 'a_num_best'}])
    lines = []

    runReport(report, catalog, log=lines.append)

    assert sum('cfg.no_such_key' in line for line in lines) == 1
