"""G. 制御計算時間の分布。"""
import matplotlib.pyplot as plt
import seaborn as sns
from analysis.registry import PlotBase, Panel, registerPlot

@registerPlot('g_calc_time')
class CalcTimePlot(PlotBase):
    category='G'; requires='calc_time'; scales=None; options={}
    def prepare(self,inputs,spec):
        d=inputs.series.copy(); d=d.dropna(subset=['calc_time']); return d
    def panels(self,df,spec):
        return [Panel('by_inflow',df),Panel('by_method',df)]
    def draw(self,panel,spec):
        d=panel.data.copy(); d['method_label']=d.method.astype(str).map(spec.methodLabel)
        fig,ax=plt.subplots(); hue='inflow' if panel.name=='by_inflow' else 'method_label'
        sns.ecdfplot(ax=ax,data=d,x='calc_time',hue=hue)
        ax.set_xlabel('Calculation Time [s]'); ax.set_ylabel('Cumulative Probability'); fig.tight_layout(); return fig
