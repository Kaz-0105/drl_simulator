"""A. 総合性能: シナリオごとに 1 位になった回数（手法 × 指標の棒グラフ）。

scale: intersection なら（レイアウト，流入，交差点）ごと，network なら（レイアウト，流入）ごとに 1 位を決める。
同点のときは並び順が先の手法を 1 位とする（analysis.summaries.countBest）。
"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.plots.common import presentMethods, scenarioValues
from analysis.registry import Panel, PlotBase, registerPlot
from analysis.summaries import countBest

SCENARIO_KEYS = {
    'intersection': ['layout', 'inflow', 'intersection'],
    'network': ['layout', 'inflow'],
}


@registerPlot('a_num_best')
class NumBestPlot(PlotBase):
    category = 'A'
    options = {
        'title': 'Comparison of Best Performance Counts',
        'ylabel': 'Number of Best Performances',
        'palette': 'muted',      # 指標の色
    }

    def prepare(self, inputs, spec):
        values = scenarioValues(inputs.values, spec.metrics, spec.scale)
        return countBest(values, spec.metrics, SCENARIO_KEYS[spec.scale])

    def panels(self, df, spec):
        return [Panel(name='num_best', data=df)] if not df.empty else []

    def draw(self, panel, spec):
        df = panel.data.assign(
            method_label=panel.data['method'].astype(str).map(spec.methodLabel),
            metric_label=panel.data['metric'].map(lambda name: spec.metric(name).shortLabel),
        )
        order = [spec.methodLabel(name) for name in presentMethods(df, spec)]
        metric_labels = [spec.metric(name).shortLabel for name in spec.metrics]
        colors = sns.color_palette(spec.options['palette'], n_colors=len(metric_labels))

        fig, ax = plt.subplots()
        sns.barplot(
            ax=ax, data=df, x='method_label', y='num_best', order=order,
            hue='metric_label', hue_order=metric_labels, palette=dict(zip(metric_labels, colors)),
            edgecolor='black', linewidth=1.5,
        )
        ax.set_xlabel('')
        ax.set_ylabel(spec.options['ylabel'])
        ax.set_ylim(bottom=-0.03 * max(df['num_best'].max(), 1))
        ax.set_title(spec.options['title'])
        ax.legend(title='')
        fig.tight_layout()
        return fig
