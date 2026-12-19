"""C. 時系列の比較。"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.metrics import getMetric
from analysis.registry import Panel, PlotBase, registerPlot


@registerPlot('c_time_series')
class TimeSeriesPlot(PlotBase):
    category = 'C'
    requires = 'time_series'
    scales = ('network', 'intersection', 'road', 'lane')
    options = {'window': 1, 'road_labels': {}, 'start_time': 0}

    def prepare(self, inputs, spec):
        df = inputs.series.copy()
        metrics = [getMetric(m).seriesColumn(spec.params, spec.scale) for m in spec.metrics]
        if spec.scale in ('road','lane'):
            rows=[]
            road_ids=sorted({int(c.rsplit('_road',1)[1]) for c in df.columns if '_road' in c and c.rsplit('_road',1)[1].isdigit()})
            for _, original in df.iterrows():
                for road in road_ids:
                    item=original.to_dict(); item['road']=road
                    for column in original.index:
                        if column.endswith(f'_road{road}'):
                            item[column.rsplit('_road',1)[0]]=original[column]
                    rows.append(item)
            df=pd.DataFrame(rows)
        metrics = [m for m in metrics if m in df.columns]
        if not metrics:
            raise ValueError('時系列に指定された指標がありません')
        if spec.scale in ('network','intersection') and 'road' in df:
            df=df[df['road'].isna()]
        identity = ['method', 'layout', 'inflow']
        if spec.scale == 'network': identity += ['time']
        elif spec.scale == 'intersection': identity += ['intersection', 'time']
        elif spec.scale in ('road', 'lane'): identity += ['intersection', 'road', 'time']
        if spec.scale == 'lane':
            metrics = [m for m in metrics if m == 'queue_avg']
            if not metrics: raise ValueError('車線ごとの時系列は待ち行列長の指標だけに対応しています')
        if spec.scale == 'network':
            # All intersections must contribute at each instant.
            totals = df.groupby(['method','layout','inflow'], observed=True)['intersection'].nunique()
            df = df.dropna(subset=metrics)
            counts = df.groupby(['method','layout','inflow','time'], observed=True)['intersection'].nunique()
            df = df.join(counts.rename('_count'), on=['method','layout','inflow','time']).join(totals.rename('_total'), on=['method','layout','inflow'])
            df = df[df['_count'] == df['_total']].drop(columns=['_count','_total'])
            grouped = df.groupby(identity, observed=True)[metrics].agg({m: ('mean' if m.endswith('_avg') else 'max') for m in metrics}).reset_index()
        else:
            grouped = df
            if spec.intersections is not None: grouped = grouped[grouped.intersection.isin(spec.intersections)]
            if spec.scale == 'road':
                # Data already contains per-road columns.
                pass
            elif spec.scale == 'lane':
                rows=[]
                for _, row in grouped.iterrows():
                    for lane in ('main','right'):
                        col=f"queue_{lane}"
                        if col in grouped.columns:
                            item=row.to_dict(); item.update(lane=lane,queue_avg=item[col]); rows.append(item)
                grouped=pd.DataFrame(rows)
        window=max(1,int(spec.options['window']))
        outputs=[]
        for metric, metric_name in zip(metrics, spec.metrics):
            d=grouped.copy()
            d['value']=d[metric]
            d['metric']=metric_name
            d=d[d.time >= spec.options['start_time']]
            keys=[c for c in ('method','layout','inflow','intersection','road','lane') if c in d]
            if window>1:
                d=d.sort_values('time')
                d['value']=d.groupby(keys, observed=True)['value'].transform(lambda x:x.rolling(window,min_periods=window).mean())
                d=d.dropna(subset=['value'])
            outputs.append(d)
        result=pd.concat(outputs,ignore_index=True) if outputs else pd.DataFrame()
        if not result.empty and spec.scale=='network':
            # Compare methods only over their shared time range within each scenario.
            ranges=result.groupby(['layout','inflow','metric','method'],observed=True).time.agg(['min','max'])
            ranges=ranges.groupby(level=[0,1,2]).agg({'min':'max','max':'min'}).reset_index()
            result=result.merge(ranges,on=['layout','inflow','metric']).query('time >= min and time <= max').drop(columns=['min','max'])
        return result

    def panels(self, df, spec):
        panels=[]
        group=['layout','inflow','metric']
        if spec.scale!='network': group += ['intersection']
        for key, part in df.groupby(group,sort=False,observed=True):
            key=key if isinstance(key,tuple) else (key,)
            metric=key[2]
            name='/'.join(map(str,key[:2]))+(f'/intersection_{key[-1]}' if spec.scale!='network' else '')+'/'+metric
            panels.append(Panel(name,part,{'metric':metric}))
        return panels

    def draw(self,panel,spec):
        df=panel.data
        metric=getMetric(panel.context['metric'])
        methods=list(dict.fromkeys(df.method.astype(str)))
        if spec.scale in ('road','lane'):
            fig,axes=plt.subplots(1,len(methods),squeeze=False,figsize=(6*len(methods),4))
            for ax,method in zip(axes[0],methods):
                sub=df[df.method.astype(str)==method]
                if spec.scale=='lane': sub=sub.assign(series=sub.apply(lambda r:f"{spec.options['road_labels'].get(int(r.road),f'Road {r.road}')} - {'Main' if r.lane=='main' else 'Right-Turn'} Lane",axis=1))
                else: sub=sub.assign(series=sub.road.map(lambda r:spec.options['road_labels'].get(int(r),f'Road {r}')))
                sns.lineplot(ax=ax,data=sub,x='time',y='value',hue='series',style='series')
                ax.set_title(spec.methodLabel(method))
            axes[0,-1].legend()
            axes[0,0].set_ylabel(metric.axisLabel)
        else:
            fig,ax=plt.subplots()
            sns.lineplot(ax=ax,data=df,x='time',y='value',hue=df.method.astype(str).map(spec.methodLabel),hue_order=[spec.methodLabel(m) for m in methods])
            ax.set_ylabel(metric.axisLabel); ax.set_xlabel('Time [s]'); ax.legend()
        fig.tight_layout(); return fig
