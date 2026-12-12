"""A. 総合性能: 手法ごとの箱ひげ図（シナリオごとの値を点で重ねる）。

scale: intersection なら 1 点 1 交差点，network なら 1 点 1 道路網（交差点の平均）。
point_groups で，点の色をレイアウトのグループ（例: 右折分岐の長さ）で分けられる。
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from analysis.plots.common import layoutGroups, longValues, presentMethods, valueLimits
from analysis.registry import PlotBase, registerPlot


@registerPlot('a_box')
class BoxPlot(PlotBase):
    category = 'A'
    options = {
        'points': True,          # シナリオごとの値を点で重ねる
        'point_groups': None,    # {title: 凡例の題, groups: {表示名: [レイアウトのパターン]}, colors: [色], ncol: 2}
        'point_alpha': 0.6,
        'top_margin': 1.2,       # 縦軸の上端（最大値の倍率）
        'seed': 0,               # 点を横にずらす乱数（同じ図が出るように固定する）
    }

    def prepare(self, inputs, spec):
        long = longValues(inputs.values, spec.metrics, spec.scale)
        groups = spec.options['point_groups']
        if groups:
            long['group'] = layoutGroups(long['layout'], groups['groups'])
        return long

    def draw(self, panel, spec):
        df = panel.data.assign(method_label=panel.data['method'].astype(str).map(spec.methodLabel))
        metric = spec.metric(panel.context['metric'])
        order = [spec.methodLabel(name) for name in presentMethods(df, spec)]
        options = spec.options

        fig, ax = plt.subplots()
        sns.boxplot(
            ax=ax, data=df, x='method_label', y='value', order=order,
            hue='method_label', hue_order=order, palette=spec.methodPalette(), legend=False,
            width=0.5, linewidth=2.5, showfliers=False, showmeans=True,
            meanprops={
                'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'black',
                'markersize': 10, 'markeredgewidth': 2,
            },
        )
        np.random.seed(options['seed'])   # seaborn の stripplot は numpy の乱数で点をずらす
        groups = options['point_groups']
        if options['points'] and groups:
            labels = list(groups['groups'])
            colors = groups.get('colors') or sns.color_palette('muted', n_colors=len(labels))
            sns.stripplot(
                ax=ax, data=df.dropna(subset=['group']), x='method_label', y='value', order=order,
                hue='group', hue_order=labels, palette=dict(zip(labels, colors)),
                alpha=options['point_alpha'], jitter=True, size=8,
            )
            ax.legend(title=groups.get('title', ''), ncol=groups.get('ncol', len(labels)))
        elif options['points']:
            sns.stripplot(
                ax=ax, data=df, x='method_label', y='value', order=order,
                color='black', alpha=options['point_alpha'], jitter=True, size=8,
            )

        ax.set_title(metric.label)
        ax.set_xlabel('')
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        ax.set_ylabel(metric.axisLabel, fontweight='bold')
        bottom, top = valueLimits(df['value'], options['top_margin'])
        if top is not None:
            ax.set_ylim(bottom=bottom, top=top)
        fig.tight_layout()
        return fig
