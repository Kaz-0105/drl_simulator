"""シナリオを指標の値で良い順に並べ，手法ごとに順位を付けた表。

scale: network なら 1 行 1 道路網（交差点の平均）。
TODO: scale: intersection でも出力に intersection の列がない（同じレイアウト × 流入の交差点を区別できない）。
"""
from analysis.plots.common import scenarioValues
from analysis.registry import TableBase, registerTable


@registerTable('ranking')
class RankingTable(TableBase):
    options = {
        'sort_by': None,         # 並べる指標（metrics に含める。省略すると metrics の 1 つ目）
    }

    def make(self, inputs, spec):
        metric = spec.options['sort_by'] or (spec.metrics[0] if spec.metrics else None)
        if metric not in spec.metrics:
            raise ValueError('sort_by は metrics に含めてください')
        ascending = spec.metric(metric).better == 'lower'
        df = scenarioValues(inputs.values, [metric], spec.scale).sort_values(metric, ascending=ascending)
        df['rank'] = df.groupby('method', observed=True).cumcount() + 1
        return df[['method', 'layout', 'inflow', 'rank', metric]]
