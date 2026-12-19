"""F. 学習過程: エピソードごとの報酬の推移（DRL）。

横軸は，手法 × レイアウト × 流入ごとに 1 から数え直したエピソード番号（relative_episode）。
hue: method なら全部を 1 枚にして手法で色を分け，2 手法以上なら 2 つ目 − 1 つ目の差も右に描く。
hue: inflow なら手法 × レイアウトごとに 1 枚にして流入で色を分ける。
"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.plots.common import presentMethods
from analysis.registry import Panel, PlotBase, registerPlot

RUN = ['method', 'layout', 'inflow']


@registerPlot('f_reward')
class RewardPlot(PlotBase):
    category = 'F'
    requires = 'session'
    scales = None
    options = {
        'hue': 'method',         # method / inflow
        'difference': True,      # 手法どうしの報酬の差を描く（hue: method で 2 手法以上のとき）
    }

    def prepare(self, inputs, spec):
        df = inputs.series.copy().sort_values(RUN + ['episode'])
        df['relative_episode'] = df.groupby(RUN, observed=True).cumcount() + 1
        return df

    def panels(self, df, spec):
        if spec.options['hue'] == 'inflow':
            return [
                Panel(name=f"{method}/{layout}", data=data)
                for (method, layout), data in df.groupby(['method', 'layout'], sort=False, observed=True)
            ]
        return [Panel(name='reward', data=df)]

    def draw(self, panel, spec):
        df = panel.data.assign(method_label=panel.data['method'].astype(str).map(spec.methodLabel))
        present = presentMethods(df, spec)
        has_difference = spec.options['difference'] and len(present) > 1

        if has_difference:
            fig, (ax, diff_ax) = plt.subplots(1, 2, figsize=(12, 4))
        else:
            fig, ax = plt.subplots(1, 1, figsize=(7, 4))
        hue, hue_order = None, None
        if spec.options['hue'] == 'method' and len(present) > 1:
            hue, hue_order = 'method_label', [spec.methodLabel(name) for name in present]
        elif spec.options['hue'] == 'inflow':
            hue = 'inflow'
        sns.lineplot(ax=ax, data=df, x='relative_episode', y='total_reward', hue=hue, hue_order=hue_order)
        ax.set_xlabel('Relative Episode')
        ax.set_ylabel('Total Reward')

        if has_difference:
            self._drawDifference(diff_ax, df, baseline=present[0], other=present[1])
        fig.tight_layout()
        return fig

    @staticmethod
    def _drawDifference(ax, df, baseline, other):
        """other − baseline の報酬の差（レイアウト × 流入で平均）。"""
        pivot = df.pivot_table(index=['layout', 'inflow', 'relative_episode'], columns='method', values='total_reward')
        if baseline in pivot and other in pivot:
            difference = (pivot[other] - pivot[baseline]).groupby(level='relative_episode').mean()
            ax.plot(difference.index, difference.values)
        ax.set_xlabel('Relative Episode')
        ax.set_ylabel('Reward Difference')
