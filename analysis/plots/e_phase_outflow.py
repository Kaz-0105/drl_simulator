"""E. フェーズ別の選択割合・流出率・報酬。"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from analysis.registry import PlotBase, Panel, registerPlot

@registerPlot('e_phase_outflow')
class PhaseOutflowPlot(PlotBase):
    category='E'; requires='time_series'; scales=None; also_requires='summary'
    options={'start_time':0,'worse':{'rate':10},'rows':[{'value':'phase','group':'worse'},{'value':'outflow_rate','group':'worse'},{'value':'reward','group':'worse'}], 'specific':{}}
    def prepare(self,inputs,spec):
        d=inputs.series.copy(); d=d[d['road'].isna()] if 'road' in d else d; d=d[d.time>spec.options['start_time']]
        scenario=['layout','inflow','intersection']; metric=spec.metrics[0] if spec.metrics else 'queue_avg'
        summary=inputs.values
        if summary is None: summary=pd.DataFrame()
        if metric not in summary and metric in d: summary=d
        means=summary.groupby(['method']+scenario,observed=True)[metric].mean().unstack('method') if metric in summary else pd.DataFrame()
        a,b=[m.name for m in spec.methods[:2]]; worse=set()
        if len(means) and a in means and b in means:
            base=means[a]; candidate=means[b]; rate=(candidate-base)/base.abs().replace(0,float('nan'))*100
            threshold=spec.options['worse'].get('absolute')
            worse=set(means.index[(rate>=spec.options['worse'].get('rate',10)) & ((threshold is None)|(candidate>=threshold))])
        outputs=[]
        for ri,row in enumerate(spec.options['rows']):
            group=row.get('group','all'); cur=d
            if group=='worse': cur=cur[cur.set_index(scenario).index.isin(worse)]
            elif group=='not_worse': cur=cur[~cur.set_index(scenario).index.isin(worse)]
            elif group=='specific': cur=cur.merge(pd.DataFrame([spec.options.get('specific',{})]),on=[c for c in scenario if c in spec.options.get('specific',{})])
            for method,g in cur.groupby('method',observed=True):
                kind=row.get('value','phase')
                g=g.copy(); g['phase_type']=g.phase.map(lambda x:('Type 1' if x==1 else ('Type 2' if x<=4 else ('Type 3' if x<=8 else 'Others'))) if pd.notna(x) and x>0 else None)
                for phase,h in g.groupby('phase_type',dropna=True):
                    v=(len(h)/len(g) if kind=='phase' else (h.outflow.sum()/(len(h)*float(h.time_step.iloc[0]))*3600 if kind=='outflow_rate' else h.reward.mean()))
                    outputs.append({'row':ri,'value_type':kind,'group':group,'method':method,'phase_type':phase,'value':v,'num_scenarios':g[scenario].drop_duplicates().shape[0]})
                if kind=='outflow_rate': outputs.append({'row':ri,'value_type':kind,'group':group,'method':method,'phase_type':'Total','value':g.outflow.sum()/(len(g)*float(g.time_step.iloc[0]))*3600,'num_scenarios':g[scenario].drop_duplicates().shape[0]})
            if not len(cur):
                for method in [m.name for m in spec.methods]:
                    outputs.append({'row':ri,'value_type':row.get('value','phase'),'group':group,'method':method,'phase_type':'Total','value':float('nan'),'num_scenarios':0})
        return pd.DataFrame(outputs)
    def panels(self,df,spec): return [Panel('phase_outflow',df)]
    def draw(self,panel,spec):
        df=panel.data; fig,axes=plt.subplots(1,3,figsize=(16,4)); titles=['Phase Selection Ratio','Phase-Specific Outflow Rate','Phase-Specific Average Reward']
        for ax,(kind,title) in zip(axes,zip(['phase','outflow_rate','reward'],titles)):
            d=df[df.value_type==kind]; d=d.assign(method_label=d.method.astype(str).map(spec.methodLabel)); sns.barplot(ax=ax,data=d,x='method_label',y='value',hue='phase_type',errorbar=None); ax.set_title(title); ax.set_xlabel('')
        fig.tight_layout(); return fig
