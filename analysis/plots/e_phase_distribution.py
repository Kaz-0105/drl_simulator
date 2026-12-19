"""E. 交差点ごとの切り替え回数と全赤を除く区間ごとの継続時間の累積分布。"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.loaders import SCENARIO_COLUMNS
from analysis.plots.common import presentMethods
from analysis.plots.phase_runs import phaseRuns
from analysis.registry import PlotBase, Panel, registerPlot


@registerPlot('e_phase_distribution')
class PhaseDistributionPlot(PlotBase):
    category = 'E'
    requires = 'phase_series'
    scales = None

    def prepare(self, inputs, spec):
        runs = phaseRuns(inputs.series)
        changes = runs.groupby(SCENARIO_COLUMNS, observed=True, as_index=False)['changed'].sum()
        durations = runs.loc[runs['phase'] > 0, SCENARIO_COLUMNS + ['phase', 'start', 'duration']]
        return pd.concat([
            changes.rename(columns={'changed': 'value'}).assign(metric='phase_changes'),
            durations.rename(columns={'duration': 'value'}).assign(metric='duration'),
        ], ignore_index=True)

    def panels(self, df, spec):
        return [Panel(name=metric, data=data) for metric, data in df.groupby('metric', sort=False)]

    def draw(self, panel, spec):
        fig, ax = plt.subplots()
        for method in presentMethods(panel.data, spec):
            values = panel.data.loc[panel.data['method'] == method, 'value']
            sns.ecdfplot(ax=ax, x=values, color=spec.methodColor(method), label=spec.methodLabel(method))
        ax.set_xlabel(spec.metric('phase_changes').axisLabel if panel.name == 'phase_changes' else 'Phase Duration [s]')
        ax.set_ylabel('Cumulative Probability')
        ax.legend()
        fig.tight_layout()
        return fig
