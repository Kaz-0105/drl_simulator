"""DRL の学習中のエピソード報酬（total_reward）の平均と標準偏差（手法 × レイアウト × 流入ごと）。"""
from analysis.registry import TableBase, registerTable


@registerTable('reward_stats')
class RewardStatsTable(TableBase):
    requires = 'session'
    scales = None
    options = {}

    def make(self, inputs, spec):
        stats = inputs.series.groupby(['method', 'layout', 'inflow'], observed=True)['total_reward'].agg(mean='mean', std='std')
        return stats.reset_index()
