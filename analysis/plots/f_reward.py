"""F. 学習中の報酬推移。"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from analysis.registry import PlotBase, Panel, registerPlot

@registerPlot('f_reward')
class RewardPlot(PlotBase):
    category='F'; requires='session'; scales=None
    options={'hue':'method','difference':True}
    def prepare(self,inputs,spec):
        d=inputs.series.copy().sort_values(['method','layout','inflow','episode'])
        d['relative_episode']=d.groupby(['method','layout','inflow'],observed=True).cumcount()+1
        return d
    def panels(self,df,spec):
        if spec.options['hue']=='inflow':
            return [Panel(f'{m}/{layout}',g) for (m,layout),g in df.groupby(['method','layout'],sort=False,observed=True)]
        return [Panel('reward',df)]
    def draw(self,panel,spec):
        d=panel.data.copy(); d['method_label']=d.method.astype(str).map(spec.methodLabel)
        present=[m.name for m in spec.methods if m.name in set(d.method.astype(str))]
        has_difference=spec.options['difference'] and len(present)>1
        fig,axes=plt.subplots(1,2 if has_difference else 1,figsize=(12 if has_difference else 7,4))
        ax=axes[0] if hasattr(axes,'__len__') else axes
        hue='method_label' if spec.options['hue']=='method' and len(present)>1 else ('inflow' if spec.options['hue']=='inflow' else None)
        sns.lineplot(ax=ax,data=d,x='relative_episode',y='total_reward',hue=hue,hue_order=[spec.methodLabel(name) for name in present] if hue=='method_label' else None)
        ax.set_xlabel('Relative Episode'); ax.set_ylabel('Total Reward')
        if has_difference:
            pivot=d.pivot_table(index=['layout','inflow','relative_episode'],columns='method',values='total_reward')
            baseline=present[0]
            other=present[1]
            if baseline in pivot and other in pivot:
                difference=(pivot[other]-pivot[baseline]).groupby(level='relative_episode').mean()
                axes[1].plot(difference.index,difference.values)
            axes[1].set_ylabel('Reward Difference'); axes[1].set_xlabel('Relative Episode')
        fig.tight_layout(); return fig
