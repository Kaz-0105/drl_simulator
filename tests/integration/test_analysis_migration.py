"""移行の確認: 今の misc/analysis/performance_metric_stats と新しい analysis/ の集計が同じ値になるか。

実データ（data/performance_metrics）を使うので slow にしている。移行（docs/todo/analysis-plan.md の段階 4）が
終わったら消す。data/ の場所は環境変数 ANALYSIS_DATA_DIR で変えられる（worktree から本体の data/ を使うとき）。

    ANALYSIS_DATA_DIR=../simulator_drl/data uv run pytest -m slow tests/integration/test_analysis_migration.py
"""
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

from analysis import DATA_DIR, ROOT_DIR
from analysis.catalog import flattenConfig, scanCatalog
from analysis.loaders import loadScenarioValues
from analysis.methods import Method, selectMethods
from analysis.summaries import aggregateNetwork, countBest, describeMethods, improvementRate

pytestmark = pytest.mark.slow

STATS_DIR = ROOT_DIR / 'misc' / 'analysis' / 'performance_metric_stats'
DRL_VARIANTS = {
    # 今のスクリプトの名前: (新しい手法の名前, ミクロ状態を使うか, フェーズ数)
    'macro': ('drl_macro', False, None),
    '4-phase': ('drl_4phase', True, 4),
    'proposed': ('drl_proposed', True, 17),
}


@pytest.fixture(scope='module')
def data_dir():
    path = Path(os.environ.get('ANALYSIS_DATA_DIR', DATA_DIR)).resolve()
    if not (path / 'performance_metrics').is_dir():
        pytest.skip(f"実データがありません: {path / 'performance_metrics'}")
    return path


@pytest.fixture(scope='module')
def catalog(data_dir):
    return scanCatalog(data_dir)


def loadLegacyModule(kind: str, data_dir: Path):
    """今のスクリプトを読み込み，data/ の場所を差し替える。"""
    path = STATS_DIR / kind / 'make_csv.py'
    spec = importlib.util.spec_from_file_location(f"legacy_stats_{kind}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.root_dir_path = data_dir.parent
    return module


def loadLegacyConfig(kind: str) -> dict:
    with open(STATS_DIR / kind / 'config.yaml', 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def translateConfig(config: dict):
    """今のスクリプトの config.yaml を，新しい手法の定義と共通の条件に書き直す。

    Returns:
        (methods, where, labels, params)
        labels: 新しい手法の名前 → 今のスクリプトの手法の名前
    """
    target = config['target']
    where = {
        'layout': {'in': target['layout']},
        **flattenConfig(config['simulator'], 'sim'),
    }
    if 'inflow' in target:
        where['inflow'] = {'in': target['inflow']}
    if target['seed']['fix_flg']:
        where['sim.seed'] = target['seed']['fix_value']

    methods, labels = [], {}

    def add(name, label, method_where):
        methods.append(Method(name=name, label=label, where=method_where, order=len(methods)))
        labels[name] = label

    if target['control_method']['scoot']:
        add('scoot', config['name']['method']['scoot'], {'control_method': 'scoot', **flattenConfig(config['scoot'], 'cfg')})
    for phase_name, enabled in target['control_method']['mpc'].items():
        if not enabled:
            continue
        num_phases = int(phase_name.split('-')[0])
        mpc_config = yaml.safe_load(yaml.safe_dump(config['mpc']))
        mpc_config['objective_function']['signal_change']['weight'] = target['signal_change_weight'][phase_name]
        add(f"mpc_{num_phases}", config['name']['method']['mpc'][phase_name], {
            'control_method': 'mpc', 'cfg.phases.4-road': num_phases, **flattenConfig(mpc_config, 'cfg'),
        })
    for variant, enabled in target['control_method']['drl'].items():
        if not enabled:
            continue
        name, micro, num_phases = DRL_VARIANTS[variant]
        method_where = {
            'control_method': 'drl',
            **flattenConfig(config['drl'], 'cfg'),
            **{f"cfg.state.vehicle.{key}": micro for key in ('position', 'speed', 'route')},
        }
        if num_phases is not None:
            method_where['cfg.num_phases'] = num_phases
        add(name, config['name']['method']['drl'][variant], method_where)

    params = {'delay_type': target['delay_type']}
    if 'spillback' in target:
        assert target['spillback']['count_type'] == 'intersection', '道路ごとの数え方はまだ移していない'
        thresholds = set(target['spillback']['threshold'].values())
        assert len(thresholds) == 1, 'レイアウトごとに違う閾値はまだ移していない'
        params['spillback_threshold'] = thresholds.pop()
    return methods, where, labels, params


def newValues(catalog, config):
    methods, where, labels, params = translateConfig(config)
    metric_names = [m for m in config['target']['performance_metrics']]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        selected, _ = selectMethods(catalog, methods, where=where)
    values = loadScenarioValues(selected, metric_names, params)
    values['method'] = values['method'].cat.rename_categories(labels)
    return values, metric_names


def assertFramesClose(old: pd.DataFrame, new: pd.DataFrame, keys: list, columns: list, atol: float = 1e-9):
    old = old.set_index(keys).sort_index()
    new = new.set_index(keys).sort_index()
    missing = old.index.difference(new.index)
    extra = new.index.difference(old.index)
    assert missing.empty and extra.empty, f"行が一致しない\n今だけにある: {list(missing)[:10]}\n新だけにある: {list(extra)[:10]}"
    for column in columns:
        pd.testing.assert_series_equal(
            old[column].astype(float), new.loc[old.index, column].astype(float),
            check_names=False, atol=atol, rtol=0,
        )


def test_single_intersection_values_match(catalog, data_dir):
    config = loadLegacyConfig('single')
    old = loadLegacyModule('single', data_dir).getPerformanceMetricDf(loadLegacyConfig('single'))
    new, metric_names = newValues(catalog, config)

    assert not old.empty
    new['method'] = new['method'].astype(str)
    assertFramesClose(old, new, ['method', 'layout', 'inflow', 'intersection'], metric_names)


def test_single_intersection_stats_match(catalog, data_dir, tmp_path, capsys):
    config = loadLegacyConfig('single')
    module = loadLegacyModule('single', data_dir)
    old_values = module.getPerformanceMetricDf(loadLegacyConfig('single'))
    module.saveStats(old_values, loadLegacyConfig('single'), tmp_path)
    old = pd.read_csv(tmp_path / 'performance_metric_stat.csv').rename(columns={'performance_metric': 'metric'})
    # 今のスクリプトは値のない組（報酬のない SCOOT の reward）にも欠損の行を出す。新しい集計は出さない
    old = old.dropna(subset=['mean'])

    values, metric_names = newValues(catalog, config)
    stats = improvementRate(describeMethods(values, metric_names), baseline=config['name']['method']['scoot'])
    stats = stats.merge(countBest(values, metric_names), on=['metric', 'method'])
    numeric = ['mean', 'worst', 'std', 'q1', 'q2', 'q3', 'iqr', 'improve_rate']
    stats[numeric] = stats[numeric].round(2)

    assertFramesClose(old, stats, ['metric', 'method'], numeric + ['num_best', 'num_outliers'], atol=1e-6)


def test_multiple_intersection_network_values_match(catalog, data_dir):
    config = loadLegacyConfig('multiple')
    old = loadLegacyModule('multiple', data_dir).getPerformanceMetricDf(loadLegacyConfig('multiple'))
    values, metric_names = newValues(catalog, config)
    network = aggregateNetwork(values, metric_names)
    network['method'] = network['method'].astype(str)

    assert not old.empty
    assertFramesClose(old, network, ['method', 'layout', 'inflow'], ['count'] + metric_names)


# --- 段階 2: レポート（config/analysis/reports/）が今の図と同じ結果を選ぶか ---

NUM_BEST_DIR = ROOT_DIR / 'misc' / 'analysis' / 'num_best_plots'


def loadLegacyNumBest(kind: str, data_dir: Path):
    path = NUM_BEST_DIR / kind / 'plot.py'
    spec = importlib.util.spec_from_file_location(f"legacy_num_best_{kind}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.root_dir_path = data_dir.parent
    with open(NUM_BEST_DIR / kind / 'config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return module, config


@pytest.mark.parametrize('kind, report_name', [('single', 'single_7-4-1'), ('multiple', 'multiple_9-4-1')])
def test_report_num_best_matches_legacy_plot(catalog, data_dir, kind, report_name):
    """num_best_plots の 1 位の回数と，レポートの a_num_best の値が同じになる（手法の選び方まで含めて確かめる）。"""
    from analysis.registry import getPlot
    from analysis.report import loadReport
    from analysis.runner import loadInputs

    module, config = loadLegacyNumBest(kind, data_dir)
    legacy = module.getPerformanceMetricStatDf(module.getPerformanceMetricDf(config), config)
    legacy = legacy.rename(columns={'performance_metric': 'metric'})

    spec = next(item for item in loadReport(report_name).items if item.type == 'a_num_best')
    inputs, _ = loadInputs(catalog, [spec], log=lambda *args: None)
    new = getPlot('a_num_best').prepare(inputs[spec.id], spec)
    new['method'] = new['method'].astype(str).map(spec.methodLabel)

    assert not legacy.empty
    assertFramesClose(legacy, new, ['metric', 'method'], ['num_best'])
