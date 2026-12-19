"""Vissim を実際に動かすスモークテスト（drl test / mpc / scoot）。

3 つの制御手法を別々のプロセスで並列に回し（Vissim の起動だけは 1 つずつ），
それぞれ短い時間（SIMULATION_SECONDS）だけシミュレーションする。
例外なく終わり，performance_metrics.csv が出ることを確かめる。

設定・レイアウトは tmp_path に作った仮のルートにコピーして使うので，
リポジトリの config.yaml・layout/・data/ は変わらない。

変更の前後の比較（before / after）:
    uv run pytest -m vissim --smoke-save=<dir>       # 変更前: 結果を <dir>/<手法>/ に保存
    uv run pytest -m vissim --smoke-baseline=<dir>   # 変更後: 保存した結果と比べる
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytestmark = pytest.mark.vissim

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]

METHODS = ['drl', 'mpc', 'scoot']
LAYOUT_NAME = '7-4-1'  # DRL は epsilons.csv が要るので，それを持つ一番小さいレイアウト
INFLOW_NAME = 'balanced_800'
SIMULATION_SECONDS = 100
TIMEOUT_SECONDS = 600  # 1 手法あたり。これを超えたら止めて失敗にする
STARTUP_TIMEOUT_SECONDS = 180  # 次の手法の起動まで待つ最長の時間
STARTED_MARKER = 'status: start simulation'  # Simulation._showInfo('start') の出力

# DRL で使う学習済みモデル（data/drl からの相対パス）。学習がうまくいっているもの:
# 7-4-1 を含む 120 エピソードの学習で，平均待ち行列 37.2 -> 17.5，報酬 82 -> 109（最初と最後の 2 割の平均）。
DRL_MODEL = 'simulator_1/config_3'


def _drlDataDirPath() -> Path:
    """学習済みモデルのある data/drl。

    data/drl は git 管理外で worktree にはないので，worktree で動かしたときは
    メインの作業ディレクトリ（git の共通ディレクトリの親）のものを使う。
    """
    drl_dir_path = ROOT_DIR_PATH / 'data' / 'drl'
    if drl_dir_path.exists():
        return drl_dir_path
    common_dir = subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=ROOT_DIR_PATH, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(common_dir).parent / 'data' / 'drl'


def _deepUpdate(target: dict, source: dict) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deepUpdate(target[key], value)
        else:
            target[key] = value


def _applyDrlModelSettings(drl_config: dict, model_config_dir_path: Path) -> None:
    """学習済みモデルの DRL 設定（data/drl/.../config_*/config.yaml）を config.yaml の drl に上書きする。

    MasterAgent は config.yaml の DRL 設定と一致する config_* のモデルを読むので，
    設定をモデルに合わせておかないと，別のモデル（または未学習）で動いてしまう。
    保存されている設定は内部の名前なので，config.yaml の名前に読み替える。
    """
    saved = yaml.safe_load((model_config_dir_path / 'config.yaml').read_text(encoding='utf-8'))
    key_map = {
        'state': 'observation',
        'reward': 'reward',
        'architecture': 'network',
        'framework': 'algorithm',
    }
    for saved_key, config_key in key_map.items():
        _deepUpdate(drl_config[config_key], saved[saved_key])
    drl_config['decision_duration_steps'] = saved['duration_steps']


def _copyTrainedModel(root_dir_path: Path) -> None:
    """DRL_MODEL の学習済みモデル（config.yaml と model/）だけを仮のルートにコピーする。

    buffer/ や session/ は test では使わないのでコピーしない。
    本物のモデルを書き換えないように，ハードリンクではなくコピーにする。
    """
    source_config_dir_path = _drlDataDirPath() / DRL_MODEL
    destination_config_dir_path = root_dir_path / 'data' / 'drl' / DRL_MODEL
    destination_config_dir_path.mkdir(parents=True)
    shutil.copy2(
        source_config_dir_path.parent / 'config.yaml',
        destination_config_dir_path.parent / 'config.yaml',
    )
    shutil.copy2(source_config_dir_path / 'config.yaml', destination_config_dir_path / 'config.yaml')
    shutil.copytree(source_config_dir_path / 'model', destination_config_dir_path / 'model')


def _assertTrainedModelUsed(root_dir_path: Path) -> None:
    """DRL_MODEL が使われたこと（＝ほかの config_* が新しく作られていないこと）。"""
    drl_dir_path = root_dir_path / 'data' / 'drl'
    used = sorted(path.relative_to(drl_dir_path).as_posix() for path in drl_dir_path.glob('simulator_*/config_*'))
    assert used == [DRL_MODEL], f'{DRL_MODEL} ではないモデルで動いた（未学習を含む）: {used}'


def _makeRoot(root_dir_path: Path, method: str) -> None:
    """method 用の仮のルート（config/ と layout/）を作る。"""
    config_dir_path = root_dir_path / 'config'
    shutil.copytree(ROOT_DIR_PATH / 'config' / 'meta', config_dir_path / 'meta')

    config = yaml.safe_load((ROOT_DIR_PATH / 'config' / 'config.yaml').read_text(encoding='utf-8'))
    config['experiment']['layout'] = LAYOUT_NAME
    config['experiment']['inflow'] = INFLOW_NAME
    config['simulation']['duration_seconds'] = SIMULATION_SECONDS
    config['simulation']['runtime']['config_reload_enabled'] = False
    config['controller']['type'] = method
    config['controller']['drl']['mode'] = 'test'
    if method == 'drl':
        _applyDrlModelSettings(config['controller']['drl'], _drlDataDirPath() / DRL_MODEL)
        _copyTrainedModel(root_dir_path)
    (config_dir_path / 'config.yaml').write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8',
    )

    layout_dir_path = next(
        path for path in (ROOT_DIR_PATH / 'layout').glob(f'*/{LAYOUT_NAME}') if path.is_dir()
    )
    shutil.copytree(
        layout_dir_path,
        root_dir_path / 'layout' / layout_dir_path.parent.name / LAYOUT_NAME,
        ignore=shutil.ignore_patterns('*.results', 'simulator_*', '*.err'),
    )


def _selectedMethods(session):
    """今回実行するテスト（-k などで絞った後）に含まれる手法。"""
    return [
        item.callspec.params['method']
        for item in session.items
        if item.originalname == 'test_smoke' and hasattr(item, 'callspec')
    ]


def _waitStarted(process, root_dir_path):
    """Vissim に接続してシミュレーションを始めるまで（または終了するまで）待つ。"""
    log_path = root_dir_path / 'stdout.log'
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline and process.poll() is None:
        if STARTED_MARKER in log_path.read_text(encoding='utf-8', errors='replace'):
            return
        time.sleep(1)


@pytest.fixture(scope='module')
def runs(request, tmp_path_factory):
    """選ばれた手法を並列に回す。値は method -> (Popen, root_dir_path, log_file)。

    Vissim は同時に起動すると COM の接続に失敗し，60 秒待ってやり直すことになるので，
    起動だけは 1 つずつ行い，前のプロセスがシミュレーションを始めてから次を起動する。
    """
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES='',  # CPU で動かす（GPU の非決定性を避ける）
        PYTHONUNBUFFERED='1',  # 起動の完了を stdout.log ですぐ見られるように
    )
    started = {}
    for method in _selectedMethods(request.session):
        root_dir_path = tmp_path_factory.mktemp(f'smoke_{method}')
        _makeRoot(root_dir_path, method)
        log_file = (root_dir_path / 'stdout.log').open('w', encoding='utf-8')
        process = subprocess.Popen(
            [sys.executable, '-m', 'tests.vissim.run_simulator', str(root_dir_path)],
            cwd=ROOT_DIR_PATH, env=env, stdout=log_file, stderr=subprocess.STDOUT,
        )
        started[method] = (process, root_dir_path, log_file)
        _waitStarted(process, root_dir_path)

    yield started

    for process, _, log_file in started.values():
        if process.poll() is None:
            process.kill()
            process.wait()
        log_file.close()


def _wait(process, root_dir_path, log_file):
    try:
        process.wait(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        pytest.fail(f'{TIMEOUT_SECONDS} 秒で終わらなかった（ログ: {root_dir_path / "stdout.log"}）')
    finally:
        log_file.flush()
    log_text = (root_dir_path / 'stdout.log').read_text(encoding='utf-8', errors='replace')
    assert process.returncode == 0, f'終了コード {process.returncode}\n{log_text[-5000:]}'


def _collectMetrics(root_dir_path: Path) -> dict:
    """performance_metrics.csv を，config_* より下の相対パスをキーにして集める。"""
    metrics = {}
    for csv_path in (root_dir_path / 'data' / 'performance_metrics').rglob('performance_metrics.csv'):
        parts = csv_path.parts
        config_index = max(i for i, part in enumerate(parts) if part.startswith('config_'))
        metrics[Path(*parts[config_index + 1:]).as_posix()] = csv_path
    return metrics


@pytest.mark.parametrize('method', METHODS)
def test_smoke(method, runs, request):
    process, root_dir_path, log_file = runs[method]
    _wait(process, root_dir_path, log_file)
    if method == 'drl':
        _assertTrainedModelUsed(root_dir_path)

    metrics = _collectMetrics(root_dir_path)
    assert metrics, 'performance_metrics.csv が出ていない'
    for key, csv_path in metrics.items():
        frame = pd.read_csv(csv_path)
        assert len(frame) > 0, f'{key} が空'
        assert frame['time'].max() >= SIMULATION_SECONDS - 10, f'{key} が最後まで記録されていない'

    save_dir = request.config.getoption('--smoke-save')
    if save_dir:
        method_dir_path = Path(save_dir) / method
        if method_dir_path.exists():
            shutil.rmtree(method_dir_path)
        for key, csv_path in metrics.items():
            destination = method_dir_path / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(csv_path, destination)

    baseline_dir = request.config.getoption('--smoke-baseline')
    if baseline_dir:
        baseline_dir_path = Path(baseline_dir) / method
        assert baseline_dir_path.exists(), f'比較元がない: {baseline_dir_path}'
        baseline = {
            path.relative_to(baseline_dir_path).as_posix(): path
            for path in baseline_dir_path.rglob('performance_metrics.csv')
        }
        assert sorted(metrics) == sorted(baseline), '出力されたファイルの組が変更前と違う'
        differences = []
        for key in sorted(metrics):
            before = pd.read_csv(baseline[key])
            after = pd.read_csv(metrics[key])
            try:
                pd.testing.assert_frame_equal(after, before, check_exact=False, atol=1e-6)
            except AssertionError as error:
                differences.append(f'{key}: {error}')
        assert not differences, '変更前と結果が違う:\n' + '\n\n'.join(differences[:5])
