"""DRL の学習計画を扱うコマンド。

    uv run python -m training show   <計画>            展開したブロックの表と，config.yaml との違い・誤りを出す
    uv run python -m training run    <計画> [<計画> ...] [--config-dir simulator_1/config_1]
                                                      計画を順に実行する（数日かかる。切り離して起動する）
    uv run python -m training status <計画> [--json]   進み具合と元の学習曲線との比較
    uv run python -m training trial  <計画> [--seconds 200]
                                                      最初のブロックを 1 エピソードだけ短く回して動くか確かめる（作ったものは消す）
    uv run python -m training plot   <計画> [--out <png>]  学習曲線を元の曲線と重ねて描く
    uv run python -m training stop                     いま実行中のブロックが終わったら止める

<計画> は config/training/ のファイル名（拡張子なし）かパス。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from training.plan import Plan, PlanError, diffOverrides, loadPlan, validatePlan
from training.runner import (
    TrainingError, configPath, planDir, requestStop, runPlan, runTrial, summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def resolvePlan(name: str) -> Plan:
    path = Path(name)
    if not path.exists():
        path = ROOT / 'config' / 'training' / f'{name}.yaml'
    if not path.exists():
        raise SystemExit(f'学習計画が見つからない: {name}')
    try:
        return loadPlan(path)
    except PlanError as error:
        raise SystemExit(f'学習計画の誤り（{path}）: {error}')


def readBase() -> dict:
    path = configPath(ROOT)
    backup = path.with_name(path.name + '.training-backup')
    with (backup if backup.exists() else path).open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def fmt(value) -> str:
    return '-' if value is None else f'{value:.1f}' if isinstance(value, float) else str(value)


def cmdShow(args) -> int:
    plan = resolvePlan(args.plan)
    base = readBase()
    errors = validatePlan(plan, ROOT, base)
    print(f'# 学習計画 {plan.name}（{plan.source}）')
    if plan.description:
        print(plan.description.strip())
    print(f'\n全 {len(plan.blocks)} ブロック，{plan.total_episodes} エピソード。1 ブロック = 1 回の main.py の実行\n')
    print('| ブロック | セット | エピソード | レイアウト | 流入 | 時間 [s] | 終わったらコピー |')
    print('| --- | --- | --- | --- | --- | --- | --- |')
    default_duration = plan.overrides.get('simulation.duration_seconds', base['simulation']['duration_seconds'])
    for b in plan.blocks:
        duration = b.duration_seconds if b.duration_seconds is not None else default_duration
        print(f'| {b.index} | {b.set_name} | {b.start}–{b.end} | {b.layout} | {b.inflow} | {duration} | {"○" if b.snapshot_after else ""} |')

    if not errors:
        diff = diffOverrides(base, plan)
        same = len(plan.overrides) - len(diff)
        print(f'\n## overrides（config.yaml と違う値 {len(diff)} 件，同じ値 {same} 件）\n')
        if diff:
            print('| キー | config.yaml | 計画 |')
            print('| --- | --- | --- |')
            for key, current, value in diff:
                print(f'| {key} | {current} | {value} |')
    if plan.reference:
        print(f'\n比べる学習曲線: {plan.reference}')
    if errors:
        print('\n## 誤り\n')
        for e in errors:
            print(f'- {e}')
        return 1
    print('\n誤りなし')
    return 0


def cmdRun(args) -> int:
    plans = [resolvePlan(p) for p in args.plans]
    if args.config_dir and len(plans) > 1:
        raise SystemExit('--config-dir は計画を 1 つだけ渡すときに使う')
    base = readBase()
    for plan in plans:
        errors = validatePlan(plan, ROOT, base)
        if errors:
            raise SystemExit(f'学習計画 {plan.name} に誤りがある:\n' + '\n'.join(f'- {e}' for e in errors))
    for plan in plans:
        try:
            state = runPlan(plan, ROOT, config_dir=args.config_dir, pid=os.getpid())
        except TrainingError as error:
            print(f'計画 {plan.name} が失敗した: {error}', file=sys.stderr)
            return 1
        if state['status'] != 'finished':
            return 0
    return 0


def cmdStatus(args) -> int:
    plan = resolvePlan(args.plan)
    s = summarize(plan, ROOT)
    if args.json:
        print(json.dumps(s, ensure_ascii=False, indent=2, default=str))
        return 0
    print(f'# {s["plan"]}: {s["status"]}  {s["done"]}/{s["total"]} エピソード'
          f'（ブロック {fmt(s["current_block"])}/{s["blocks_total"]}）')
    if s['message']:
        print(s['message'])
    print(f'保存先: data/drl/{s["config_dir"]}  最終更新: {fmt(s["last_update"])}  '
          f'プロセス: {({True: "動いている", False: "ない", None: "-"})[s["process_alive"]]}')
    if s['sec_per_episode']:
        print(f'1 エピソード {s["sec_per_episode"] / 60:.1f} 分，終わる見込み {fmt(s["eta"])}')
    print('\n## 気になる点\n')
    print('\n'.join(f'- {a}' for a in s['alerts']) or '- なし')
    print('\n## ブロックごとの平均（今回 / 元）\n')
    print('| ブロック | エピソード | レイアウト | 流入 | 件数 | 報酬 | 元の報酬 | 待ち行列長 | 元の待ち行列長 |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in s['blocks']:
        cur, ref = r['current'] or {}, r['reference'] or {}
        if not cur and not args.all:
            continue
        print(f'| {r["block"]} | {r["episodes"]} | {r["layout"]} | {r["inflow"]} | {cur.get("n", 0)} | '
              f'{fmt(cur.get("reward"))} | {fmt(ref.get("reward"))} | {fmt(cur.get("queue"))} | {fmt(ref.get("queue"))} |')
    if s['recent']:
        print('\n## 直近のエピソード\n')
        for row in s['recent']:
            print('- ' + ', '.join(f'{k}={fmt(v)}' for k, v in row.items()))
    return 0


def cmdTrial(args) -> int:
    plan = resolvePlan(args.plan)
    errors = validatePlan(plan, ROOT, readBase())
    if errors:
        raise SystemExit('学習計画に誤りがある:\n' + '\n'.join(f'- {e}' for e in errors))
    b = plan.blocks[0]
    print(f'試運転: {b.layout} × {b.inflow}，1 エピソード，{args.seconds} 秒', flush=True)
    try:
        result = runTrial(plan, ROOT, args.seconds)
    except TrainingError as error:
        print(f'試運転できない: {error}', file=sys.stderr)
        return 1
    print(f'{"成功" if result["ok"] else "失敗"}（終了コード {result["exit_code"]}，'
          f'できたエピソード {result["episodes"]}）。ログ: {result["log"]}')
    print('試運転で作った学習の保存先は消した')
    return 0 if result['ok'] else 1


def cmdPlot(args) -> int:
    from training.plot import plotCurves
    plan = resolvePlan(args.plan)
    out = Path(args.out) if args.out else planDir(ROOT, plan) / 'curve.png'
    print(plotCurves(plan, ROOT, out, window=args.window))
    return 0


def cmdStop(args) -> int:
    path = requestStop(ROOT)
    print(f'止める指示を書いた: {path}。実行中のブロックが終わったところで止まる')
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m training', description='DRL の学習計画を扱う')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('show'); p.add_argument('plan'); p.set_defaults(func=cmdShow)
    p = sub.add_parser('run'); p.add_argument('plans', nargs='+'); p.add_argument('--config-dir'); p.set_defaults(func=cmdRun)
    p = sub.add_parser('status'); p.add_argument('plan'); p.add_argument('--json', action='store_true')
    p.add_argument('--all', action='store_true', help='まだ始まっていないブロックも出す'); p.set_defaults(func=cmdStatus)
    p = sub.add_parser('trial'); p.add_argument('plan'); p.add_argument('--seconds', type=int, default=200)
    p.set_defaults(func=cmdTrial)
    p = sub.add_parser('plot'); p.add_argument('plan'); p.add_argument('--out'); p.add_argument('--window', type=int, default=5)
    p.set_defaults(func=cmdPlot)
    p = sub.add_parser('stop'); p.set_defaults(func=cmdStop)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
