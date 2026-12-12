"""手法ごとの統計量（平均・最悪値・標準偏差・四分位・外れ値の数），基準手法に対する変化率，1 位の回数。

misc/analysis/performance_metric_stats の performance_metric_stat.csv と同じ列。
tex は論文用に「平均 ± 標準偏差（基準に対する変化率）」を手法 × 指標で並べる。
"""
import pandas as pd

from analysis.plots.a_num_best import SCENARIO_KEYS
from analysis.plots.common import scenarioValues
from analysis.registry import TableBase, registerTable
from analysis.summaries import countBest, describeMethods, improvementRate


@registerTable('stats')
class StatsTable(TableBase):
    options = {
        'baseline': None,        # 変化率の基準にする手法（なければ変化率を出さない）
        'digits': 2,
    }

    def make(self, inputs, spec) -> pd.DataFrame:
        values = scenarioValues(inputs.values, spec.metrics, spec.scale)
        stats = describeMethods(values, spec.metrics)
        if stats.empty:
            return stats
        baseline = spec.options['baseline']
        if baseline and baseline in set(stats['method']):
            stats = improvementRate(stats, baseline)
        stats = stats.merge(countBest(values, spec.metrics, SCENARIO_KEYS[spec.scale]), on=['metric', 'method'], how='left')
        numeric = [c for c in ['mean', 'worst', 'std', 'q1', 'q2', 'q3', 'iqr', 'improve_rate'] if c in stats]
        stats[numeric] = stats[numeric].round(spec.options['digits'])
        return stats

    def toTex(self, stats: pd.DataFrame, spec) -> str:
        digits = spec.options['digits']
        metrics = [name for name in spec.metrics if name in set(stats['metric'])]
        methods = [m.name for m in spec.methods if m.name in set(stats['method'])]
        cells = stats.set_index(['method', 'metric'])
        header = ['Method'] + [_escape(spec.metric(name).axisLabel) for name in metrics]
        lines = [
            r'\begin{tabular}{l' + 'c' * len(metrics) + '}',
            r'\toprule',
            ' & '.join(header) + r' \\',
            r'\midrule',
        ]
        for method in methods:
            row = [_escape(spec.methodLabel(method))]
            for name in metrics:
                if (method, name) not in cells.index:
                    row.append('--')
                    continue
                cell = cells.loc[(method, name)]
                text = f"{cell['mean']:.{digits}f} $\\pm$ {cell['std']:.{digits}f}"
                if 'improve_rate' in cell and pd.notna(cell['improve_rate']):
                    text += f" ({cell['improve_rate']:+.1f}\\%)"
                row.append(text)
            lines.append(' & '.join(row) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}', '']
        return '\n'.join(lines)


def _escape(text: str) -> str:
    for char in ('&', '%', '$', '#', '_', '{', '}'):
        text = text.replace(char, '\\' + char)
    return text
