"""学習エピソード報酬の平均と標準偏差。"""
from analysis.registry import TableBase, registerTable

@registerTable('reward_stats')
class RewardStatsTable(TableBase):
    requires='session'; scales=None; options={}
    def make(self,inputs,spec):
        d=inputs.series
        return d.groupby(['method','layout','inflow'],observed=True).total_reward.agg(mean='mean',std='std').reset_index()
