"""C. 2 指標の時間軌跡。"""
import matplotlib.pyplot as plt
import seaborn as sns
from analysis.metrics import getMetric
from analysis.registry import PlotBase, registerPlot

@registerPlot('c_trajectory')
class TrajectoryPlot(PlotBase):
    category='C'; requires='time_series'; scales=('network','intersection')
    options={'x':'queue_avg','y':'speed_avg','start_time':0,'down_sampling':1,'window':1}
    def prepare(self,inputs,spec):
        d=inputs.series.copy(); d=d[d['road'].isna()] if 'road' in d else d
        x=getMetric(spec.options['x']).seriesColumn(spec.params); y=getMetric(spec.options['y']).seriesColumn(spec.params)
        if x not in d or y not in d: raise ValueError('軌跡に必要な時系列指標がありません')
        keys=['method','layout','inflow','time'] + (['intersection'] if spec.scale=='intersection' else [])
        if spec.scale=='network': d=d.groupby(keys,observed=True)[[x,y]].mean().reset_index()
        else: d=d[d.intersection.isin(spec.intersections)] if spec.intersections is not None else d
        d=d[d.time>=spec.options['start_time']]
        n=max(1,int(spec.options['down_sampling'])); d=d.sort_values('time').groupby(keys[:-1],observed=True).nth(list(range(0,999999,n))).reset_index() if False else d
        d=d[d.groupby(['method','layout','inflow']+(['intersection'] if spec.scale=='intersection' else [])).cumcount()%n==0]
        d['x']=d[x]; d['y']=d[y]; return d
    def panels(self,df,spec):
        return [self._panel(k,g) for k,g in df.groupby(['layout','inflow'],sort=False,observed=True)]
    def _panel(self,key,data):
        from analysis.registry import Panel
        return Panel(f'{key[0]}/{key[1]}/trajectory',data,{'metric':'trajectory'})
    def draw(self,panel,spec):
        fig,ax=plt.subplots()
        for method,g in panel.data.groupby('method',sort=False):
            ax.plot(g.x,g.y,marker='o',label=spec.methodLabel(str(method)))
        ax.set_xlabel(getMetric(spec.options['x']).axisLabel); ax.set_ylabel(getMetric(spec.options['y']).axisLabel); ax.legend(); fig.tight_layout(); return fig
