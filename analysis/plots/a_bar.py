"""A. 総合性能: 交差点ごとの値を手法で並べた棒グラフ（レイアウト × 流入 × 指標ごとに 1 枚）。"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.loaders import readIntersectionNames
from analysis.plots.common import longValues, presentMethods, valueLimits
from analysis.registry import Panel, PlotBase, registerPlot


@registerPlot('a_bar')
class BarPlot(PlotBase):
    category = 'A'
    options = {
        'xticklabels': 'id',     # id: 交差点番号 / name: intersections.csv の name / [ラベル]: 交差点番号の順に書く
        'xlabel': 'Intersection',
        'top_margin': 1.3,
    }

    def prepare(self, inputs, spec):
        if spec.scale != 'intersection':
            raise ValueError("a_bar は交差点ごとの図なので scale: intersection だけに対応しています")
        long = longValues(inputs.values, spec.metrics, 'intersection')
        long['intersection'] = long['intersection'].astype(int)
        return long

    def panels(self, df, spec):
        panels = []
        for (layout, inflow), group in df.groupby(['layout', 'inflow'], sort=True):
            for metric in spec.metrics:
                data = group[group['metric'] == metric]
                if not data.empty:
                    context = {'layout': layout, 'inflow': inflow, 'metric': metric}
                    panels.append(Panel(name=f"{layout}/{inflow}/{metric}", data=data, context=context))
        return panels

    def draw(self, panel, spec):
        df = panel.data.assign(method_label=panel.data['method'].astype(str).map(spec.methodLabel))
        metric = spec.metric(panel.context['metric'])
        intersections = sorted(df['intersection'].unique())
        hue_order = [spec.methodLabel(name) for name in presentMethods(df, spec)]

        fig, ax = plt.subplots()
        sns.barplot(
            ax=ax, data=df, x='intersection', y='value', order=intersections,
            hue='method_label', hue_order=hue_order, palette=spec.methodPalette(),
        )
        ax.set_xticks(range(len(intersections)))
        ax.set_xticklabels(self._tickLabels(intersections, panel.context['layout'], spec.options['xticklabels']))
        ax.set_title(spec.inflowLabel(panel.context['inflow']))
        ax.set_xlabel(spec.options['xlabel'])
        ax.set_ylabel(metric.axisLabel)
        bottom, top = valueLimits(df['value'], spec.options['top_margin'])
        if top is not None:
            ax.set_ylim(bottom=bottom, top=top)
        ax.legend(title='')
        fig.tight_layout()
        return fig

    @staticmethod
    def _tickLabels(intersections, layout, setting):
        if setting == 'id':
            return [str(i) for i in intersections]
        if setting == 'name':
            names = readIntersectionNames(layout)
            return [names.get(i, str(i)) for i in intersections]
        return [setting[i - 1] for i in intersections]
