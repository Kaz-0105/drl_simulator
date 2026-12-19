"""G. 計算コスト: 制御 1 回あたりの計算時間の累積分布（calc_time.csv）。

流入で色を分けた図（by_inflow）と，手法で色を分けた図（by_method）の 2 枚を作る。
"""
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.registry import Panel, PlotBase, registerPlot

HUES = {   # 図の名前 → 色を分ける列
    'by_inflow': 'inflow',
    'by_method': 'method_label',
}


@registerPlot('g_calc_time')
class CalcTimePlot(PlotBase):
    category = 'G'
    requires = 'calc_time'
    scales = None
    options = {}

    def prepare(self, inputs, spec):
        return inputs.series.copy().dropna(subset=['calc_time'])

    def panels(self, df, spec):
        return [Panel(name=name, data=df) for name in HUES]

    def draw(self, panel, spec):
        df = panel.data.assign(method_label=panel.data['method'].astype(str).map(spec.methodLabel))
        fig, ax = plt.subplots()
        sns.ecdfplot(ax=ax, data=df, x='calc_time', hue=HUES[panel.name])
        ax.set_xlabel('Calculation Time [s]')
        ax.set_ylabel('Cumulative Probability')
        fig.tight_layout()
        return fig
