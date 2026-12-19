"""C. 時間変化: 2 指標の時間軌跡（x・y に指標をとり，時刻の順に点を結ぶ）。

scale: network なら時刻ごとに交差点を平均する。intersection なら交差点の値をそのまま使う。
レイアウト × 流入ごとに 1 枚。
"""
import matplotlib.pyplot as plt

from analysis.metrics import getMetric
from analysis.registry import Panel, PlotBase, registerPlot


@registerPlot('c_trajectory')
class TrajectoryPlot(PlotBase):
    category = 'C'
    requires = 'time_series'
    scales = ('network', 'intersection')
    options = {
        'x': 'queue_avg',        # 横軸の指標
        'y': 'speed_avg',        # 縦軸の指標
        'start_time': 0,         # この時刻 [s] 以降を描く
        'down_sampling': 1,      # n 点に 1 点だけ描く
        'window': 1,             # TODO: 移動平均（今は使っていない）
    }

    def prepare(self, inputs, spec):
        df = inputs.series.copy()
        if 'road' in df:
            df = df[df['road'].isna()]
        x = getMetric(spec.options['x']).seriesColumn(spec.params)
        y = getMetric(spec.options['y']).seriesColumn(spec.params)
        if x not in df or y not in df:
            raise ValueError('軌跡に必要な時系列指標がありません')

        line_keys = ['method', 'layout', 'inflow']
        if spec.scale == 'network':
            df = df.groupby(line_keys + ['time'], observed=True)[[x, y]].mean().reset_index()
        else:
            line_keys += ['intersection']
            if spec.intersections is not None:
                df = df[df['intersection'].isin(spec.intersections)]
        df = df[df['time'] >= spec.options['start_time']]

        step = max(1, int(spec.options['down_sampling']))
        df = df[df.groupby(line_keys, observed=True).cumcount() % step == 0]
        return df.assign(x=df[x], y=df[y])

    def panels(self, df, spec):
        return [
            Panel(name=f"{layout}/{inflow}/trajectory", data=data, context={'metric': 'trajectory'})
            for (layout, inflow), data in df.groupby(['layout', 'inflow'], sort=False, observed=True)
        ]

    def draw(self, panel, spec):
        fig, ax = plt.subplots()
        # observed=False: データのない手法も（空の線として）凡例に出す
        for method, data in panel.data.groupby('method', sort=False, observed=False):
            ax.plot(data['x'], data['y'], marker='o', label=spec.methodLabel(str(method)))
        ax.set_xlabel(getMetric(spec.options['x']).axisLabel)
        ax.set_ylabel(getMetric(spec.options['y']).axisLabel)
        ax.legend()
        fig.tight_layout()
        return fig
