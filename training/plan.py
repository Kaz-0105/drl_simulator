"""DRL の学習計画ファイル（config/training/*.yaml）を読み，ブロックの並びに展開する。

学習計画は「どのレイアウト・流入で何エピソードずつ，どの順に学習するか」を書いたもの。
1 ブロック = (レイアウト, 流入, 時間) を固定した 1 回の `main.py` の実行。

計算だけを行い，ファイルの書き出しや Vissim の実行はしない（runner.py が行う）。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ORDERS = ('layout_major', 'inflow_major')


class PlanError(ValueError):
    """学習計画の書き方の誤り。"""


@dataclass(frozen=True)
class Block:
    index: int              # 1 始まりの通し番号
    set_name: str
    start: int              # このブロックで学習する最初のエピソード（累計，1 始まり）
    end: int                # このブロックで学習する最後のエピソード（累計）
    layout: str
    inflow: str
    duration_seconds: int | None
    snapshot_after: bool = False

    @property
    def episodes(self) -> int:
        return self.end - self.start + 1


@dataclass
class Plan:
    name: str
    description: str
    overrides: dict[str, Any]
    blocks: list[Block]
    reference: str | None = None
    retries: int = 2
    stall_hours: float = 2.0
    source: Path | None = None
    raw: dict = field(default_factory=dict)

    @property
    def total_episodes(self) -> int:
        return self.blocks[-1].end if self.blocks else 0


def loadPlan(path: str | Path) -> Plan:
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    plan = parsePlan(raw)
    plan.source = path
    return plan


def parsePlan(raw: dict) -> Plan:
    if not isinstance(raw, dict):
        raise PlanError('学習計画は YAML の辞書で書く')
    name = raw.get('name')
    if not name or not isinstance(name, str):
        raise PlanError('name（計画の名前）がない')
    sets = raw.get('sets')
    if not sets:
        raise PlanError('sets（学習の並び）がない')
    overrides = raw.get('overrides') or {}
    if not isinstance(overrides, dict):
        raise PlanError('overrides は「ドット区切りのキー: 値」の辞書で書く')
    return Plan(
        name=name,
        description=raw.get('description', '') or '',
        overrides=overrides,
        blocks=expandBlocks(sets),
        reference=raw.get('reference'),
        retries=int(raw.get('retries', 2)),
        stall_hours=float(raw.get('stall_hours', 2.0)),
        raw=raw,
    )


def expandBlocks(sets: list[dict]) -> list[Block]:
    """sets を通し番号付きのブロックの並びに展開する。

    セットの書き方は 2 通り:
    - 組み合わせ: layouts × inflows を episodes_per_block ずつ。order で回す順を決める
      （layout_major: レイアウトが外側，inflow_major: 流入が外側）
    - 個別: blocks に {layout, inflow, episodes, duration_seconds} を並べる
    """
    blocks: list[Block] = []
    episode = 0
    for set_no, s in enumerate(sets, start=1):
        set_name = s.get('name') or f'set_{set_no}'
        snapshot_after = bool(s.get('snapshot_after', False))
        default_duration = s.get('duration_seconds')
        items: list[tuple[str, str, int, Any]] = []

        if 'blocks' in s:
            for b in s['blocks']:
                for key in ('layout', 'inflow', 'episodes'):
                    if key not in b:
                        raise PlanError(f'セット「{set_name}」のブロックに {key} がない')
                items.append((b['layout'], b['inflow'], int(b['episodes']), b.get('duration_seconds', default_duration)))
        else:
            layouts = s.get('layouts')
            inflows = s.get('inflows')
            n = s.get('episodes_per_block')
            if not layouts or not inflows or not n:
                raise PlanError(f'セット「{set_name}」には layouts, inflows, episodes_per_block か，blocks が要る')
            order = s.get('order', 'layout_major')
            if order not in ORDERS:
                raise PlanError(f'セット「{set_name}」の order は {ORDERS} のどれか（{order!r} になっている）')
            if order == 'layout_major':
                pairs = [(l, i) for l in layouts for i in inflows]
            else:
                pairs = [(l, i) for i in inflows for l in layouts]
            items = [(l, i, int(n), default_duration) for l, i in pairs]

        for k, (layout, inflow, n, duration) in enumerate(items):
            if n <= 0:
                raise PlanError(f'セット「{set_name}」のエピソード数は 1 以上にする')
            blocks.append(Block(
                index=len(blocks) + 1,
                set_name=set_name,
                start=episode + 1,
                end=episode + n,
                layout=str(layout),
                inflow=str(inflow),
                duration_seconds=int(duration) if duration is not None else None,
                snapshot_after=snapshot_after and k == len(items) - 1,
            ))
            episode += n
    return blocks


# ---------------------------------------------------------------- config.yaml


def getDotted(config: dict, key: str) -> Any:
    node = config
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(key)
        node = node[part]
    return node


def setDotted(config: dict, key: str, value: Any) -> None:
    parts = key.split('.')
    node = config
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(key)
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(key)
    node[parts[-1]] = value


def blockSettings(block: Block) -> dict[str, Any]:
    """ブロックごとに config.yaml に書く値（学習計画の overrides より後に当てる）。"""
    settings: dict[str, Any] = {
        'controller.type': 'drl',
        'controller.drl.mode': 'train',
        'controller.drl.stopping.type': 'episode',
        'controller.drl.stopping.episodes': block.end,
        'simulation.runtime.config_reload_enabled': False,
        'experiment.layout': block.layout,
        'experiment.inflow': block.inflow,
    }
    if block.duration_seconds is not None:
        settings['simulation.duration_seconds'] = block.duration_seconds
    return settings


def buildConfig(base: dict, plan: Plan, block: Block) -> dict:
    """もとの config.yaml に，計画の overrides とブロックの値を当てたものを返す。"""
    config = copy.deepcopy(base)
    for key, value in {**plan.overrides, **blockSettings(block)}.items():
        setDotted(config, key, value)
    return config


def diffOverrides(base: dict, plan: Plan) -> list[tuple[str, Any, Any]]:
    """overrides のうち，もとの config.yaml と値が違うもの: (キー, もとの値, 計画の値)。"""
    rows = []
    for key, value in plan.overrides.items():
        current = getDotted(base, key)
        if current != value:
            rows.append((key, current, value))
    return rows


# ---------------------------------------------------------------- 確認


def findLayoutDir(root: Path, layout: str) -> Path | None:
    for path in (root / 'layout').glob(f'*/{layout}'):
        if path.is_dir():
            return path
    return None


def validatePlan(plan: Plan, root: Path, base: dict) -> list[str]:
    """学習計画の誤りを文で返す（なければ空）。"""
    errors: list[str] = []
    for key in plan.overrides:
        try:
            getDotted(base, key)
        except KeyError:
            errors.append(f'overrides のキー {key} が config.yaml にない')
    for key in ('controller.drl.stopping.episodes', 'experiment.layout', 'experiment.inflow'):
        if key in plan.overrides:
            errors.append(f'{key} はブロックごとに自動で決まるので overrides に書かない')

    checked: set[tuple[str, str]] = set()
    for block in plan.blocks:
        if (block.layout, block.inflow) in checked:
            continue
        checked.add((block.layout, block.inflow))
        layout_dir = findLayoutDir(root, block.layout)
        if layout_dir is None:
            errors.append(f'レイアウト {block.layout} が layout/ にない（ブロック {block.index}）')
            continue
        if not (layout_dir / 'link_input_tags' / f'{block.inflow}.csv').exists():
            errors.append(f'流入 {block.inflow} がレイアウト {block.layout} にない（ブロック {block.index}）')

    if plan.reference and not (root / plan.reference).exists():
        errors.append(f'reference のファイル {plan.reference} がない')
    return errors


def findBlock(blocks: list[Block], done_episodes: int) -> Block | None:
    """学習済みのエピソード数から，次に実行するブロックを返す（全部終わっていれば None）。"""
    for block in blocks:
        if done_episodes < block.end:
            return block
    return None
