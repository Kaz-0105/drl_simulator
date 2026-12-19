"""A. 同じシナリオの基準手法と比較手法を等しい縮尺で描く。"""
import matplotlib.pyplot as plt

from analysis.plots.common import pairedValues, presentMethods
from analysis.registry import PlotBase, registerPlot


@registerPlot('a_scatter')
class ScatterPlot(PlotBase):
    category = 'A'
    options = {'baseline': None}

    def prepare(self, inputs, spec):
        return pairedValues(inputs.values, spec)

    def draw(self, panel, spec):
        df = panel.data
        metric = spec.metric(panel.context['metric'])
        fig, ax = plt.subplots()
        for method in presentMethods(df, spec):
            points = df[df['method'] == method]
            ax.scatter(points['reference'], points['value'], s=22, alpha=0.75, edgecolors='0.25',
                       linewidths=0.35, color=spec.methodColor(method), label=spec.methodLabel(method))
        low, high = min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color='0.35', ls='--', lw=1, zorder=0)
        ax.set(xlim=(low, high), ylim=(low, high), aspect='equal')
        ax.set_xlabel(spec.methodLabel(df['baseline'].iloc[0]))
        ax.set_ylabel('Comparison method')
        side = 'Below' if metric.better == 'lower' else 'Above'
        ax.set_title(f"{metric.axisLabel}  ·  {side} the line is better")
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        fig.tight_layout()
        return fig
