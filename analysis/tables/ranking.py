"""指標値でシナリオを並べた表。"""
from analysis.plots.common import scenarioValues
from analysis.registry import TableBase, registerTable

@registerTable('ranking')
class RankingTable(TableBase):
    options={'sort_by':None}
    def make(self,inputs,spec):
        metric=spec.options['sort_by'] or (spec.metrics[0] if spec.metrics else None)
        if metric not in spec.metrics: raise ValueError('sort_by は metrics に含めてください')
        d=scenarioValues(inputs.values,[metric],spec.scale).sort_values(metric,ascending=spec.metric(metric).better=='lower')
        d['rank']=d.groupby('method',observed=True).cumcount()+1
        return d[['method','layout','inflow','rank',metric]]
