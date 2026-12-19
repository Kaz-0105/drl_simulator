"""学習計画をブロックごとに `main.py` で実行し，進み具合を記録する。

- 記録は data/drl/_training/<計画名>/ に置く（state.json，ブロックごとのログ）。
- config/config.yaml はブロックごとに書き換える。もとの内容は config.yaml.training-backup に
  退避し，計画が終わる・止まる・失敗すると戻す。途中で強制終了したときは退避が残るので，
  次の実行はそれをもとの内容として使う。
- 何度実行しても，学習済みのエピソード数から続きのブロックを選ぶ。
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from training.plan import Block, Plan, buildConfig, findBlock

BACKUP_SUFFIX = '.training-backup'
STOP_FILE = 'STOP'

Launcher = Callable[[Path, Path], int]


class TrainingError(RuntimeError):
    pass


# ---------------------------------------------------------------- パス・状態


def drlDir(root: Path) -> Path:
    return root / 'data' / 'drl'


def trainingDir(root: Path) -> Path:
    return drlDir(root) / '_training'


def planDir(root: Path, plan: Plan) -> Path:
    return trainingDir(root) / plan.name


def nowText() -> str:
    return datetime.now().isoformat(timespec='seconds')


def loadState(root: Path, plan: Plan) -> dict:
    path = planDir(root, plan) / 'state.json'
    if path.exists():
        with path.open('r', encoding='utf-8') as f:
            return json.load(f)
    return {'plan': plan.name, 'config_dir': None, 'status': 'new', 'history': []}


def saveState(root: Path, plan: Plan, state: dict) -> None:
    state['updated_at'] = nowText()
    path = planDir(root, plan) / 'state.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------- 学習の保存先


def readSession(session_csv: Path) -> pd.DataFrame | None:
    if not session_csv.exists():
        return None
    with session_csv.open('r', encoding='utf-8', newline='') as f:
        return pd.read_csv(f)


def sessionCsv(root: Path, config_dir: str) -> Path:
    return drlDir(root) / config_dir / 'session' / 'session.csv'


def listSessionCounts(root: Path) -> dict[str, int]:
    """data/drl/simulator_*/config_* ごとの学習済みエピソード数。"""
    counts: dict[str, int] = {}
    for config_dir in drlDir(root).glob('simulator_*/config_*'):
        if not config_dir.is_dir():
            continue
        rel = config_dir.relative_to(drlDir(root)).as_posix()
        df = readSession(config_dir / 'session' / 'session.csv')
        counts[rel] = 0 if df is None else len(df)
    return counts


def detectConfigDir(before: dict[str, int], after: dict[str, int]) -> str | None:
    """実行の前後で学習済みエピソード数が増えた保存先を返す。"""
    grown = [rel for rel, n in after.items() if n > before.get(rel, 0)]
    if len(grown) > 1:
        raise TrainingError(f'複数の保存先でエピソードが増えた: {grown}')
    return grown[0] if grown else None


def countEpisodes(root: Path, config_dir: str | None) -> int:
    if config_dir is None:
        return 0
    df = readSession(sessionCsv(root, config_dir))
    return 0 if df is None else len(df)


# ---------------------------------------------------------------- config.yaml


def configPath(root: Path) -> Path:
    return root / 'config' / 'config.yaml'


def loadBaseConfig(root: Path) -> dict:
    """もとの config.yaml を読む（退避があればそちらを，なければ退避を作ってから）。"""
    path = configPath(root)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
    with backup.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def restoreConfig(root: Path) -> None:
    path = configPath(root)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if backup.exists():
        shutil.copy2(backup, path)
        backup.unlink()


def writeConfig(root: Path, config: dict) -> None:
    with configPath(root).open('w', encoding='utf-8') as f:
        f.write('# 学習計画の実行中に training/runner.py が書いたもの。もとの内容は config.yaml.training-backup\n')
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


# ---------------------------------------------------------------- 実行


def launchMain(root: Path, log_path: Path) -> int:
    """main.py を実行し，出力をログに書く。終了コードを返す。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.run([sys.executable, 'main.py'], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def stopRequested(root: Path) -> bool:
    return (trainingDir(root) / STOP_FILE).exists()


def clearStop(root: Path) -> None:
    path = trainingDir(root) / STOP_FILE
    if path.exists():
        path.unlink()


def requestStop(root: Path) -> Path:
    path = trainingDir(root) / STOP_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(nowText(), encoding='utf-8')
    return path


def checkSessionTail(root: Path, config_dir: str, block: Block, n_new: int) -> None:
    """このブロックで増えた行のレイアウト・流入が計画どおりか確かめる。"""
    if n_new <= 0:
        return
    df = readSession(sessionCsv(root, config_dir))
    tail = df.tail(n_new)
    for col, expected in (('layout', block.layout), ('inflow', block.inflow)):
        if col in tail and not (tail[col].astype(str) == expected).all():
            raise TrainingError(f'session.csv の {col} が計画（{expected}）と違う: {sorted(set(tail[col].astype(str)))}')


def snapshot(root: Path, plan: Plan, config_dir: str, episode: int) -> Path:
    dest = drlDir(root) / '_snapshots' / plan.name / f'ep{episode}'
    if dest.exists():
        return dest
    shutil.copytree(drlDir(root) / config_dir, dest)
    return dest


def log(root: Path, plan: Plan, message: str) -> None:
    line = f'[{nowText()}] {message}'
    print(line, flush=True)
    path = planDir(root, plan) / 'runner.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def runPlan(plan: Plan, root: Path, launch: Launcher = launchMain, config_dir: str | None = None, pid: int | None = None) -> dict:
    """計画を最後まで（または止める指示・失敗まで）実行し，最後の state を返す。"""
    state = loadState(root, plan)
    if config_dir is not None:
        if state['config_dir'] not in (None, config_dir):
            raise TrainingError(f'state.json の保存先 {state["config_dir"]} と指定 {config_dir} が違う')
        state['config_dir'] = config_dir
    state.update(status='running', pid=pid, started_at=nowText(), message='')
    saveState(root, plan, state)
    log(root, plan, f'計画 {plan.name} を開始（全 {len(plan.blocks)} ブロック，{plan.total_episodes} エピソード）')

    base = loadBaseConfig(root)
    try:
        while True:
            if stopRequested(root):
                clearStop(root)
                state.update(status='stopped', message='止める指示（STOP）で止めた')
                log(root, plan, state['message'])
                break

            done = countEpisodes(root, state['config_dir'])
            block = findBlock(plan.blocks, done)
            if block is None:
                state.update(status='finished', message=f'{done} エピソードまで学習した')
                log(root, plan, state['message'])
                break

            state['current_block'] = block.index
            saveState(root, plan, state)
            record = {'block': block.index, 'start_time': nowText(), 'episodes_before': done, 'attempts': 0}
            failures = 0
            while done < block.end:
                if failures > plan.retries:
                    raise TrainingError(f'ブロック {block.index} が {failures} 回続けて進まなかった。ログ: {planDir(root, plan) / "logs"}')
                record['attempts'] += 1
                log(root, plan, f'ブロック {block.index}/{len(plan.blocks)}: {block.layout} × {block.inflow}，'
                                f'エピソード {done + 1}–{block.end}（{record["attempts"]} 回目）')
                writeConfig(root, buildConfig(base, plan, block))
                before = listSessionCounts(root)
                log_path = planDir(root, plan) / 'logs' / f'block_{block.index:02d}_try{record["attempts"]}.log'
                code = launch(root, log_path)
                after = listSessionCounts(root)

                grown = detectConfigDir(before, after)
                if grown is not None:
                    if state['config_dir'] is None:
                        state['config_dir'] = grown
                        log(root, plan, f'保存先: data/drl/{grown}')
                    elif grown != state['config_dir']:
                        raise TrainingError(f'保存先が {state["config_dir"]} から {grown} に変わった（設定がずれて別のモデルになった）')
                new_done = countEpisodes(root, state['config_dir'])
                if state['config_dir']:
                    checkSessionTail(root, state['config_dir'], block, new_done - done)

                if new_done <= done:
                    failures += 1
                    log(root, plan, f'進まなかった（終了コード {code}）。ログ: {log_path}')
                elif code != 0 or new_done < block.end:
                    log(root, plan, f'途中で止まった（終了コード {code}，{new_done} エピソードまで）。続きから実行し直す')
                done = new_done
                saveState(root, plan, state)

            record.update(end_time=nowText(), episodes_after=done)
            state['history'].append(record)
            if block.snapshot_after:
                dest = snapshot(root, plan, state['config_dir'], block.end)
                log(root, plan, f'{block.end} エピソード目のモデルを {dest} にコピーした')
            saveState(root, plan, state)
    except BaseException as error:
        state.update(status='failed', message=f'{type(error).__name__}: {error}')
        log(root, plan, f'失敗: {state["message"]}')
        raise
    finally:
        restoreConfig(root)
        state['pid'] = None
        saveState(root, plan, state)
    return state


def runTrial(plan: Plan, root: Path, seconds: int, launch: Launcher = launchMain) -> dict:
    """最初のブロックを 1 エピソード・短い時間だけ実行して動くか確かめ，作ったものを消す。

    本番の学習と同じ保存先にできてしまうので，data/drl に学習の保存先がまだないときだけ実行する。
    """
    existing = listSessionCounts(root)
    if existing:
        raise TrainingError(f'data/drl に学習の保存先がすでにある（{sorted(existing)}）。試運転は空のときだけ行う')
    first = plan.blocks[0]
    trial_block = Block(index=1, set_name='trial', start=1, end=1, layout=first.layout,
                        inflow=first.inflow, duration_seconds=seconds)
    log_path = trainingDir(root) / '_trial' / 'trial.log'
    base = loadBaseConfig(root)
    try:
        writeConfig(root, buildConfig(base, plan, trial_block))
        code = launch(root, log_path)
        after = listSessionCounts(root)
    finally:
        restoreConfig(root)
    result = {'exit_code': code, 'log': str(log_path), 'episodes': after}
    ok = code == 0 and list(after.values()) == [1]
    if ok:
        checkSessionTail(root, next(iter(after)), trial_block, 1)
    for rel in after:
        simulator_dir = drlDir(root) / rel.split('/')[0]
        if simulator_dir.exists():
            shutil.rmtree(simulator_dir)
    result['ok'] = ok
    return result


# ---------------------------------------------------------------- 進み具合


def processAlive(pid: int | None) -> bool | None:
    """プロセスが生きているか（調べられなければ None）。"""
    if not pid:
        return None
    if sys.platform != 'win32':
        return None
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def summarize(plan: Plan, root: Path, now: datetime | None = None) -> dict:
    """計画の進み具合・ブロックごとの平均・元の学習曲線との比較・気になる点をまとめる。"""
    now = now or datetime.now()
    state = loadState(root, plan)
    config_dir = state.get('config_dir')
    df = readSession(sessionCsv(root, config_dir)) if config_dir else None
    done = 0 if df is None else len(df)
    ref = readSession(root / plan.reference) if plan.reference else None

    def stats(frame: pd.DataFrame | None, block: Block):
        if frame is None:
            return None
        part = frame[(frame['episode'] >= block.start) & (frame['episode'] <= block.end)] if 'episode' in frame else frame.iloc[block.start - 1:block.end]
        if part.empty:
            return None
        return {
            'n': len(part),
            'reward': float(part['total_reward'].mean()),
            'reward_std': float(part['total_reward'].std(ddof=0)),
            'queue': float(part['avg_queue_length'].mean()),
        }

    alerts: list[str] = []
    rows = []
    for block in plan.blocks:
        cur, rf = stats(df, block), stats(ref, block)
        rows.append({'block': block.index, 'set': block.set_name, 'episodes': f'{block.start}-{block.end}',
                     'layout': block.layout, 'inflow': block.inflow, 'current': cur, 'reference': rf})
        if cur and rf and cur['n'] >= 3:
            margin = max(2 * rf['reward_std'], 0.05 * abs(rf['reward']))
            if cur['reward'] < rf['reward'] - margin:
                alerts.append(f'ブロック {block.index}（{block.layout} × {block.inflow}）の平均報酬 {cur["reward"]:.1f} が元 {rf["reward"]:.1f} よりかなり低い')

    if df is not None:
        bad = df[['total_reward', 'avg_queue_length']].map(lambda v: not math.isfinite(v)).any(axis=1)
        if bad.any():
            alerts.append(f'報酬か待ち行列長が NaN / inf のエピソード: {df.loc[bad, "episode"].tolist() if "episode" in df else bad[bad].index.tolist()}')

    status = state.get('status')
    alive = processAlive(state.get('pid'))
    last_update = None
    if config_dir and sessionCsv(root, config_dir).exists():
        last_update = datetime.fromtimestamp(sessionCsv(root, config_dir).stat().st_mtime)
    if status == 'running':
        if alive is False:
            alerts.append('state は running だが実行プロセスがない（強制終了・PC の再起動などで止まった可能性）')
        since = last_update or (datetime.fromisoformat(state['started_at']) if state.get('started_at') else None)
        if since and (now - since).total_seconds() > plan.stall_hours * 3600:
            alerts.append(f'{(now - since).total_seconds() / 3600:.1f} 時間エピソードが増えていない')
    if status == 'failed':
        alerts.append(f'失敗で止まった: {state.get("message")}')

    # 残り時間: この計画で終わったブロックの 1 エピソードあたりの時間から
    eta = None
    secs, eps = 0.0, 0
    for h in state.get('history', []):
        if h.get('end_time') and h.get('episodes_after', 0) > h.get('episodes_before', 0):
            secs += (datetime.fromisoformat(h['end_time']) - datetime.fromisoformat(h['start_time'])).total_seconds()
            eps += h['episodes_after'] - h['episodes_before']
    sec_per_episode = secs / eps if eps else None
    if sec_per_episode and status == 'running':
        eta = now.timestamp() + sec_per_episode * (plan.total_episodes - done)

    return {
        'plan': plan.name,
        'status': status,
        'started_at': state.get('started_at'),
        'message': state.get('message', ''),
        'config_dir': config_dir,
        'done': done,
        'total': plan.total_episodes,
        'current_block': state.get('current_block'),
        'blocks_total': len(plan.blocks),
        'process_alive': alive,
        'last_update': last_update.isoformat(timespec='seconds') if last_update else None,
        'sec_per_episode': sec_per_episode,
        'eta': datetime.fromtimestamp(eta).isoformat(timespec='minutes') if eta else None,
        'recent': [] if df is None else df.tail(5)[[c for c in ('episode', 'total_reward', 'avg_queue_length', 'layout', 'inflow') if c in df]].to_dict('records'),
        'blocks': rows,
        'alerts': alerts,
    }
