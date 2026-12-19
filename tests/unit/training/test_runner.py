from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml

from training.plan import parsePlan
from training.runner import (
    TrainingError, detectConfigDir, listSessionCounts, loadState, requestStop, runPlan, summarize,
)

BASE_CONFIG = {
    'experiment': {'seed': 1, 'layout': 'x', 'inflow': 'y'},
    'simulation': {'duration_seconds': 500, 'runtime': {'config_reload_enabled': False}},
    'controller': {'type': 'drl', 'drl': {
        'mode': 'train',
        'stopping': {'type': 'episode', 'episodes': 40, 'interval': 100},
        'reward': {'common': {'gamma': 0.95}},
    }},
}


def makePlan(**extra):
    raw = {
        'name': 'p',
        'retries': 1,
        'overrides': {'controller.drl.reward.common.gamma': 0.8},
        'sets': [{'episodes_per_block': 3, 'layouts': ['A', 'A-sb'], 'inflows': ['i1']}],
    }
    raw.update(extra)
    return parsePlan(raw)


@pytest.fixture
def root(tmp_path):
    (tmp_path / 'config').mkdir()
    with (tmp_path / 'config' / 'config.yaml').open('w', encoding='utf-8') as f:
        f.write('# original\n')
        yaml.safe_dump(BASE_CONFIG, f)
    return tmp_path


def appendEpisodes(root: Path, config_dir: str, n: int, layout: str, inflow: str, reward: float = 1.0):
    session = root / 'data' / 'drl' / config_dir / 'session'
    session.mkdir(parents=True, exist_ok=True)
    path = session / 'session.csv'
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    start = len(df) + 1
    rows = pd.DataFrame({'episode': range(start, start + n), 'total_reward': reward,
                         'avg_queue_length': 10.0, 'layout': layout, 'inflow': inflow})
    pd.concat([df, rows], ignore_index=True).to_csv(path, index=False)


class FakeMain:
    """main.py の代わり。config.yaml を読み，stopping.episodes まで session.csv に行を足す。"""

    def __init__(self, config_dir='simulator_1/config_1', crash_after=None, layout_override=None):
        self.config_dir = config_dir
        self.crash_after = list(crash_after or [])   # 実行ごとに，何エピソード足して落ちるか
        self.layout_override = layout_override
        self.configs = []

    def __call__(self, root: Path, log_path: Path) -> int:
        with (root / 'config' / 'config.yaml').open(encoding='utf-8') as f:
            config = yaml.safe_load(f)
        self.configs.append(config)
        target = config['controller']['drl']['stopping']['episodes']
        counts = listSessionCounts(root)
        done = counts.get(self.config_dir, 0)
        n = target - done
        code = 0
        if self.crash_after:
            n = min(n, self.crash_after.pop(0))
            code = 1
        if n > 0:
            appendEpisodes(root, self.config_dir, n, self.layout_override or config['experiment']['layout'],
                           config['experiment']['inflow'])
        return code


def test_計画を最後まで実行しconfigを戻す(root):
    fake = FakeMain()
    state = runPlan(makePlan(), root, launch=fake)
    assert state['status'] == 'finished'
    assert state['config_dir'] == 'simulator_1/config_1'
    assert [c['experiment']['layout'] for c in fake.configs] == ['A', 'A-sb']
    assert [c['controller']['drl']['stopping']['episodes'] for c in fake.configs] == [3, 6]
    assert fake.configs[0]['controller']['drl']['reward']['common']['gamma'] == 0.8
    assert (root / 'config' / 'config.yaml').read_text(encoding='utf-8').startswith('# original')
    assert not (root / 'config' / 'config.yaml.training-backup').exists()
    assert len(state['history']) == 2


def test_実行し直すと終わったブロックを飛ばす(root):
    runPlan(makePlan(), root, launch=FakeMain())
    fake = FakeMain()
    state = runPlan(makePlan(), root, launch=fake)
    assert fake.configs == []
    assert state['status'] == 'finished'


def test_途中で落ちたら続きから実行し直す(root):
    fake = FakeMain(crash_after=[2])
    state = runPlan(makePlan(), root, launch=fake)
    assert state['status'] == 'finished'
    assert [c['controller']['drl']['stopping']['episodes'] for c in fake.configs] == [3, 3, 6]
    assert state['history'][0]['attempts'] == 2


def test_進まない実行が続いたら失敗にしconfigを戻す(root):
    fake = FakeMain(crash_after=[0, 0, 0])
    with pytest.raises(TrainingError, match='進まなかった'):
        runPlan(makePlan(), root, launch=fake)
    assert len(fake.configs) == 2   # retries: 1 なので 2 回まで
    assert loadState(root, makePlan())['status'] == 'failed'
    assert (root / 'config' / 'config.yaml').read_text(encoding='utf-8').startswith('# original')


def test_保存先が変わったら止める(root):
    runPlan(makePlan(sets=[{'episodes_per_block': 3, 'layouts': ['A'], 'inflows': ['i1']}]), root, launch=FakeMain())
    with pytest.raises(TrainingError, match='保存先'):
        runPlan(makePlan(), root, launch=FakeMain(config_dir='simulator_1/config_2'))


def test_session_csvのレイアウトが計画と違えば止める(root):
    with pytest.raises(TrainingError, match='layout'):
        runPlan(makePlan(), root, launch=FakeMain(layout_override='Z'))


def test_止める指示があればブロックの切れ目で止まる(root):
    plan = makePlan()
    requestStop(root)
    fake = FakeMain()
    state = runPlan(plan, root, launch=fake)
    assert state['status'] == 'stopped'
    assert fake.configs == []
    assert not (root / 'data' / 'drl' / '_training' / 'STOP').exists()


def test_snapshot_afterのブロックの後にモデルをコピーする(root):
    plan = makePlan(sets=[{'episodes_per_block': 3, 'layouts': ['A'], 'inflows': ['i1'], 'snapshot_after': True}])
    runPlan(plan, root, launch=FakeMain())
    assert (root / 'data' / 'drl' / '_snapshots' / 'p' / 'ep3' / 'session' / 'session.csv').exists()


def test_config_dirを指定すると既存のモデルの続きから学習する(root):
    appendEpisodes(root, 'simulator_1/config_3', 3, 'A', 'i1')
    fake = FakeMain(config_dir='simulator_1/config_3')
    state = runPlan(makePlan(), root, launch=fake, config_dir='simulator_1/config_3')
    assert [c['experiment']['layout'] for c in fake.configs] == ['A-sb']
    assert state['status'] == 'finished'


def test_試運転は最初のブロックを1エピソード短く回し作ったものを消す(root):
    from training.runner import runTrial
    fake = FakeMain()
    result = runTrial(makePlan(), root, seconds=200, launch=fake)
    assert result['ok']
    config = fake.configs[0]
    assert config['simulation']['duration_seconds'] == 200
    assert config['controller']['drl']['stopping']['episodes'] == 1
    assert config['experiment']['layout'] == 'A'
    assert listSessionCounts(root) == {}
    assert (root / 'config' / 'config.yaml').read_text(encoding='utf-8').startswith('# original')


def test_学習の保存先があれば試運転しない(root):
    from training.runner import runTrial
    appendEpisodes(root, 'simulator_1/config_1', 1, 'A', 'i1')
    with pytest.raises(TrainingError, match='空のとき'):
        runTrial(makePlan(), root, seconds=200, launch=FakeMain())


def test_plotは学習曲線の図を書き出す(root):
    from training.plot import plotCurves
    plan = makePlan(reference='ref.csv')
    pd.DataFrame({'episode': range(1, 7), 'total_reward': 1.0, 'avg_queue_length': 2.0}).to_csv(root / 'ref.csv', index=False)
    runPlan(plan, root, launch=FakeMain())
    out = plotCurves(plan, root, root / 'curve.png')
    assert out.exists() and out.stat().st_size > 0


def test_detectConfigDirは増えた保存先を返す():
    assert detectConfigDir({'a': 1}, {'a': 1, 'b': 2}) == 'b'
    assert detectConfigDir({'a': 1}, {'a': 1}) is None
    with pytest.raises(TrainingError):
        detectConfigDir({}, {'a': 1, 'b': 1})


def test_summarizeは元の学習曲線と比べて低いブロックを知らせる(root):
    plan = makePlan(reference='ref.csv')
    pd.DataFrame({'episode': range(1, 7), 'total_reward': [90, 92, 91, 95, 96, 94],
                  'avg_queue_length': 20.0}).to_csv(root / 'ref.csv', index=False)
    runPlan(plan, root, launch=FakeMain())   # 報酬はすべて 1.0
    s = summarize(plan, root)
    assert s['done'] == 6 and s['total'] == 6 and s['status'] == 'finished'
    assert s['blocks'][0]['current']['reward'] == 1.0
    assert s['blocks'][0]['reference']['reward'] == pytest.approx(91.0)
    assert len([a for a in s['alerts'] if 'かなり低い' in a]) == 2
    assert s['sec_per_episode'] is not None


def test_summarizeは進んでいない時間とNaNを知らせる(root):
    plan = makePlan()
    appendEpisodes(root, 'simulator_1/config_1', 2, 'A', 'i1', reward=float('nan'))
    state_dir = root / 'data' / 'drl' / '_training' / 'p'
    state_dir.mkdir(parents=True)
    import json
    (state_dir / 'state.json').write_text(json.dumps({
        'plan': 'p', 'config_dir': 'simulator_1/config_1', 'status': 'running', 'history': [],
        'started_at': datetime.now().isoformat()}), encoding='utf-8')
    s = summarize(plan, root, now=datetime.now() + timedelta(hours=3))
    assert any('NaN' in a for a in s['alerts'])
    assert any('増えていない' in a for a in s['alerts'])
