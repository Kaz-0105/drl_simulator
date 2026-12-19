"""B. 均等流入量別の平均値。layout_groups で分岐長などを分けて同じ縦軸で比較できる。"""
import matplotlib.pyplot as plt

from analysis.plots.common import layoutGroups, longValues, presentMethods
from analysis.registry import PlotBase, registerPlot


@registerPlot('b_sweep')
class SweepPlot(PlotBase):
    category = 'B'
    options = {
        'x': 'inflow',
        'layout_groups': None,  # {表示名: [レイアウトのパターン]}。省略時は全レイアウトをまとめる
    }

    def prepare(self, inputs, spec):
        if spec.options['x'] != 'inflow':
            raise ValueError('b_sweep の x は inflow にしてください')
        long = longValues(inputs.values, spec.metrics, spec.scale)
        # unbalanced_1 などの末尾の数字は流入量ではない。
        long['volume'] = long['inflow'].str.extract(r'^balanced_([0-9]+)$', expand=False)
        long = long.dropna(subset=['volume']).copy()
        long['volume'] = long['volume'].astype(int)
        groups = spec.options['layout_groups']
        long['group'] = layoutGroups(long['layout'], groups) if groups else ''
        return long.groupby(['group', 'metric', 'method', 'volume'], observed=True, as_index=False).agg(
            value=('value', 'mean'), count=('value', 'size'),
        )

    def draw(self, panel, spec):
        df = panel.data
        groups = [g for g in (spec.options['layout_groups'] or ['']) if g in set(df['group'])]
        fig, axes = plt.subplots(1, len(groups), sharey=True, squeeze=False)
        volumes = sorted(df['volume'].unique())
        methods = presentMethods(df, spec)
        for ax, group in zip(axes[0], groups):
            data = df[df['group'] == group]
            for i, method in enumerate(methods):
                line = data[data['method'] == method].set_index('volume')['value'].reindex(volumes)
                ax.plot(volumes, line, color=spec.methodColor(method), label=spec.methodLabel(method),
                        marker='os^DvPX*'[i % 8], markersize=6, markeredgecolor='0.25', markeredgewidth=0.5)
            ax.set_xticks(volumes)
            ax.set_xlabel('Inflow [veh/h]')
            ax.set_title(group)
        axes[0, 0].set_ylabel(spec.metric(panel.context['metric']).axisLabel)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=min(4, len(methods)))
        fig.tight_layout(rect=(0, 0.09 if len(methods) <= 4 else 0.2, 1, 1))
        return fig
