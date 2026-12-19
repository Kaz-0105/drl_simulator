from pathlib import Path

import pytest

from training.plan import (
    PlanError, buildConfig, diffOverrides, expandBlocks, findBlock, parsePlan, validatePlan,
)

BASE = {
    'experiment': {'seed': 1, 'layout': 'x', 'inflow': 'y'},
    'simulation': {'duration_seconds': 500, 'runtime': {'config_reload_enabled': True}},
    'controller': {'type': 'mpc', 'drl': {
        'mode': 'test',
        'stopping': {'type': 'interval', 'episodes': 40, 'interval': 100},
        'reward': {'common': {'gamma': 0.95}},
    }},
}


def matrixPlan(**extra):
    raw = {
        'name': 'p',
        'overrides': {'controller.drl.reward.common.gamma': 0.8},
        'sets': [{'name': 's', 'episodes_per_block': 10, 'layouts': ['A', 'A-sb'], 'inflows': ['i1', 'i2', 'i3']}],
    }
    raw.update(extra)
    return parsePlan(raw)


def test_組み合わせのセットはレイアウトを外側にして展開する():
    blocks = matrixPlan().blocks
    assert [(b.layout, b.inflow) for b in blocks] == [
        ('A', 'i1'), ('A', 'i2'), ('A', 'i3'), ('A-sb', 'i1'), ('A-sb', 'i2'), ('A-sb', 'i3')]
    assert [(b.start, b.end) for b in blocks] == [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60)]
    assert [b.index for b in blocks] == [1, 2, 3, 4, 5, 6]


def test_inflow_majorでは流入を外側にする():
    blocks = expandBlocks([{'episodes_per_block': 5, 'order': 'inflow_major', 'layouts': ['A', 'B'], 'inflows': ['i1', 'i2']}])
    assert [(b.layout, b.inflow) for b in blocks] == [('A', 'i1'), ('B', 'i1'), ('A', 'i2'), ('B', 'i2')]


def test_個別のブロックはセットの後ろに累計で続く():
    blocks = expandBlocks([
        {'episodes_per_block': 10, 'layouts': ['A'], 'inflows': ['i1'], 'snapshot_after': True},
        {'name': 'long', 'duration_seconds': 1000, 'blocks': [{'layout': 'B', 'inflow': 'i1', 'episodes': 5}]},
    ])
    assert (blocks[1].start, blocks[1].end, blocks[1].duration_seconds) == (11, 15, 1000)
    assert blocks[0].snapshot_after and not blocks[1].snapshot_after
    assert blocks[0].duration_seconds is None


def test_snapshot_afterはセットの最後のブロックだけに付く():
    blocks = expandBlocks([{'episodes_per_block': 1, 'layouts': ['A'], 'inflows': ['i1', 'i2'], 'snapshot_after': True}])
    assert [b.snapshot_after for b in blocks] == [False, True]


@pytest.mark.parametrize('raw', [
    {'sets': [{'episodes_per_block': 1, 'layouts': ['A'], 'inflows': ['i']}]},
    {'name': 'p'},
    {'name': 'p', 'sets': [{'layouts': ['A'], 'inflows': ['i']}]},
    {'name': 'p', 'sets': [{'episodes_per_block': 1, 'order': 'bad', 'layouts': ['A'], 'inflows': ['i']}]},
    {'name': 'p', 'sets': [{'blocks': [{'layout': 'A', 'episodes': 3}]}]},
])
def test_書き方の誤りはPlanErrorにする(raw):
    with pytest.raises(PlanError):
        parsePlan(raw)


def test_buildConfigは計画とブロックの値を当てもとを変えない():
    plan = matrixPlan()
    config = buildConfig(BASE, plan, plan.blocks[3])
    assert config['experiment'] == {'seed': 1, 'layout': 'A-sb', 'inflow': 'i1'}
    assert config['controller']['type'] == 'drl'
    assert config['controller']['drl']['mode'] == 'train'
    assert config['controller']['drl']['stopping'] == {'type': 'episode', 'episodes': 40, 'interval': 100}
    assert config['controller']['drl']['reward']['common']['gamma'] == 0.8
    assert config['simulation'] == {'duration_seconds': 500, 'runtime': {'config_reload_enabled': False}}
    assert BASE['controller']['drl']['reward']['common']['gamma'] == 0.95


def test_ブロックの時間はoverridesより優先する():
    plan = parsePlan({'name': 'p', 'overrides': {'simulation.duration_seconds': 500},
                      'sets': [{'duration_seconds': 1000, 'blocks': [{'layout': 'A', 'inflow': 'i', 'episodes': 1}]}]})
    assert buildConfig(BASE, plan, plan.blocks[0])['simulation']['duration_seconds'] == 1000


def test_diffOverridesは値が違うものだけ返す():
    plan = matrixPlan(overrides={'controller.drl.reward.common.gamma': 0.8, 'experiment.seed': 1})
    assert diffOverrides(BASE, plan) == [('controller.drl.reward.common.gamma', 0.95, 0.8)]


def test_findBlockは学習済みの数から次のブロックを選ぶ():
    blocks = matrixPlan().blocks
    assert findBlock(blocks, 0).index == 1
    assert findBlock(blocks, 10).index == 2
    assert findBlock(blocks, 37).index == 4   # 途中で止まったブロックの続き
    assert findBlock(blocks, 60) is None


def makeLayout(root: Path, group: str, name: str, inflows: list[str]):
    d = root / 'layout' / group / name / 'link_input_tags'
    d.mkdir(parents=True)
    for i in inflows:
        (d / f'{i}.csv').write_text('', encoding='utf-8')


def test_validatePlanはないレイアウト流入キーを挙げる(tmp_path):
    makeLayout(tmp_path, 'g', 'A', ['i1', 'i2', 'i3'])
    makeLayout(tmp_path, 'g', 'A-sb', ['i1', 'i2'])
    plan = matrixPlan(overrides={'controller.drl.reward.common.gama': 0.8, 'experiment.layout': 'A'},
                      reference='docs/none.csv')
    errors = validatePlan(plan, tmp_path, BASE)
    assert any('gama' in e for e in errors)
    assert any('experiment.layout' in e and '自動' in e for e in errors)
    assert any('i3' in e and 'A-sb' in e for e in errors)
    assert any('docs/none.csv' in e for e in errors)
    assert len(errors) == 4


def test_validatePlanは正しい計画なら空(tmp_path):
    makeLayout(tmp_path, 'g', 'A', ['i1', 'i2', 'i3'])
    makeLayout(tmp_path, 'h', 'A-sb', ['i1', 'i2', 'i3'])
    assert validatePlan(matrixPlan(), tmp_path, BASE) == []


def test_リポジトリの学習計画は誤りがない():
    import yaml
    from training.plan import loadPlan
    root = Path(__file__).resolve().parents[3]
    with (root / 'config' / 'config.yaml').open(encoding='utf-8') as f:
        base = yaml.safe_load(f)
    paths = sorted((root / 'config' / 'training').glob('*.yaml'))
    assert paths
    for path in paths:
        plan = loadPlan(path)
        assert validatePlan(plan, root, base) == [], path.name
