"""A. 基準と同じシナリオでの平均値を比べ，良くなったときに正になる改善率を描く。"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.plots.common import pairedValues, presentMethods
from analysis.registry import Panel, PlotBase, registerPlot


@registerPlot('a_improvement')
class ImprovementPlot(PlotBase):
    category = 'A'
    options = {'baseline': None}  # 省略時は結果のある先頭の手法

    def prepare(self, inputs, spec):
        pairs = pairedValues(inputs.values, spec)
        means = pairs.groupby(['metric', 'baseline', 'method'], observed=True, as_index=False).agg(
            reference=('reference', 'mean'), mean=('value', 'mean'), count=('value', 'size'),
        )
        means = means[means['reference'] != 0].copy()
        sign = means['metric'].map(lambda name: 1 if spec.metric(name).better == 'higher' else -1)
        means['value'] = sign * (means['mean'] - means['reference']) / means['reference'].abs() * 100
        return means

    def panels(self, df, spec):
        return [Panel(name='improvement', data=df)] if not df.empty else []

    def draw(self, panel, spec):
        df = panel.data
        methods = presentMethods(df, spec)
        metrics = [m for m in spec.metrics if m in set(df['metric'])]
        fig, ax = plt.subplots()
        sns.barplot(
            ax=ax, data=df, x='metric', y='value', order=metrics, hue='method', hue_order=methods,
            palette={m: spec.methodColor(m) for m in methods}, saturation=1, errorbar=None,
        )
        ax.axhline(0, color='0.25', lw=0.9)
        ax.set_xticks(range(len(metrics)), [spec.metric(m).shortLabel for m in metrics])
        ax.set_xlabel('')
        ax.set_ylabel(f"Improvement over {spec.methodLabel(df['baseline'].iloc[0])} [%]")
        ax.legend(handles=ax.get_legend_handles_labels()[0], labels=[spec.methodLabel(m) for m in methods])
        fig.tight_layout()
        return fig
