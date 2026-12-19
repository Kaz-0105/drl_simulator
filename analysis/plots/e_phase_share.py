"""E. 制御の振る舞い: フェーズの種類ごとの選択割合（手法ごとの棒）。

全シナリオの時刻を合わせて数える。フェーズ 0（全赤）と欠損は数えない。
"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.plots.common import presentMethods
from analysis.registry import Panel, PlotBase, registerPlot

PHASE_TYPES = ['Type 1', 'Type 2', 'Type 3', 'Others']


@registerPlot('e_phase_share')
class PhaseSharePlot(PlotBase):
    category = 'E'
    requires = 'time_series'
    scales = None
    options = {
        'max_phase': 8,          # TODO: 今は使っていない（種類の境目は phaseType で固定）
    }

    def prepare(self, inputs, spec):
        df = inputs.series.copy()
        df = df[df['phase'].notna() & (df['phase'] > 0)]
        df['phase_type'] = df['phase'].map(phaseType)
        counts = df.groupby(['method', 'phase_type'], observed=True).size().rename('count').reset_index()
        counts['ratio'] = counts['count'] / counts.groupby('method')['count'].transform('sum')
        return counts

    def panels(self, df, spec):
        return [Panel(name='phase_share', data=df)]

    def draw(self, panel, spec):
        df = panel.data.assign(method_label=panel.data['method'].astype(str).map(spec.methodLabel))
        order = [spec.methodLabel(name) for name in presentMethods(df, spec)]

        fig, ax = plt.subplots(figsize=(max(10, 1.6 * len(order)), 6))
        sns.barplot(
            ax=ax, data=df, x='method_label', y='ratio', order=order,
            hue='phase_type', hue_order=PHASE_TYPES, errorbar=None,
        )
        ax.set_ylabel('Phase Selection Ratio')
        ax.set_xlabel('')
        ax.tick_params(axis='x', labelrotation=35, labelsize='small', pad=6)
        ax.legend(title='Phase Type', loc='upper left', bbox_to_anchor=(1.01, 1))
        fig.subplots_adjust(left=0.14, right=0.78, bottom=0.3, top=0.96)   # 凡例を右の外に置く
        return fig


def phaseType(phase) -> str:
    """フェーズ番号 → 種類（1〜2: Type 1，3〜4: Type 2，5〜8: Type 3，それ以上: Others）。

    TODO: e_phase_outflow の phaseType と境目が違う（あちらは 1 だけが Type 1）。どちらが正しいか確かめる。
    """
    if phase <= 2:
        return 'Type 1'
    if phase <= 4:
        return 'Type 2'
    if phase <= 8:
        return 'Type 3'
    return 'Others'
