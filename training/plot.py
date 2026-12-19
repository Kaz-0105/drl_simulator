"""今回の学習曲線を，計画の reference（元の学習曲線）と重ねて描く。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from training.plan import Plan  # noqa: E402
from training.runner import loadState, readSession, sessionCsv  # noqa: E402

METRICS = (('total_reward', '報酬（エピソード合計）'), ('avg_queue_length', '平均待ち行列長 [m]'))


def plotCurves(plan: Plan, root: Path, out: Path, window: int = 5) -> Path:
    state = loadState(root, plan)
    current = readSession(sessionCsv(root, state['config_dir'])) if state.get('config_dir') else None
    reference = readSession(root / plan.reference) if plan.reference else None
    if current is None:
        raise FileNotFoundError(f'計画 {plan.name} の session.csv がまだない')

    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(10, 6), sharex=True)
    for ax, (col, label) in zip(axes, METRICS):
        for df, name, color in ((reference, '元', '#9aa0a6'), (current, '今回', '#1a73e8')):
            if df is None or col not in df:
                continue
            x = df['episode'] if 'episode' in df else range(1, len(df) + 1)
            ax.plot(x, df[col], color=color, alpha=0.25, linewidth=0.8)
            ax.plot(x, df[col].rolling(window, min_periods=1).mean(), color=color, linewidth=1.8,
                    label=f'{name}（{window} エピソード移動平均）')
        for block in plan.blocks[1:]:
            ax.axvline(block.start - 0.5, color='#dadce0', linewidth=0.6, zorder=0)
        ax.set_ylabel(label)
        ax.grid(axis='y', color='#eeeeee')
    axes[0].legend(loc='lower right', frameon=False)
    axes[0].set_title(f'{plan.name}（縦線はブロックの切れ目）')
    axes[-1].set_xlabel('エピソード')
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
