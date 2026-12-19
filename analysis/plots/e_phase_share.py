"""E. フェーズ種類の選択割合。"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from analysis.registry import PlotBase, Panel, registerPlot

@registerPlot('e_phase_share')
class PhaseSharePlot(PlotBase):
    category='E'; requires='time_series'; scales=None; options={'max_phase':8}
    def prepare(self,inputs,spec):
        d=inputs.series.copy(); d=d[d.phase.notna() & (d.phase>0)]
        d['phase_type']=d.phase.map(lambda x:'Type 1' if x<=2 else ('Type 2' if x<=4 else ('Type 3' if x<=8 else 'Others')))
        c=d.groupby(['method','phase_type'],observed=True).size().rename('count').reset_index()
        c['ratio']=c['count']/c.groupby('method')['count'].transform('sum')
        return c
    def panels(self,df,spec): return [Panel('phase_share',df)]
    def draw(self,panel,spec):
        d=panel.data.copy(); d['method_label']=d.method.astype(str).map(spec.methodLabel)
        present=[spec.methodLabel(m.name) for m in spec.methods if m.name in set(d.method.astype(str))]
        fig,ax=plt.subplots(figsize=(max(10,1.6*len(present)),6)); sns.barplot(ax=ax,data=d,x='method_label',y='ratio',hue='phase_type',hue_order=['Type 1','Type 2','Type 3','Others'],order=present,errorbar=None)
        ax.set_ylabel('Phase Selection Ratio'); ax.set_xlabel(''); ax.tick_params(axis='x',labelrotation=35,labelsize='small',pad=6); ax.legend(title='Phase Type',loc='upper left',bbox_to_anchor=(1.01,1)); fig.subplots_adjust(left=0.14,right=0.78,bottom=0.3,top=0.96); return fig
