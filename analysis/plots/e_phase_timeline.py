"""E. 同じ交差点のフェーズ番号を手法ごとに横一列に並べる。"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from analysis.plots.common import presentMethods
from analysis.plots.phase_runs import phaseRuns
from analysis.registry import Panel, PlotBase, registerPlot
from analysis.summaries import SCENARIO_KEYS


@registerPlot('e_phase_timeline')
class PhaseTimelinePlot(PlotBase):
    category = 'E'
    requires = 'phase_series'
    scales = None

    def prepare(self, inputs, spec):
        return phaseRuns(inputs.series)

    def panels(self, df, spec):
        return [
            Panel(name=f"{layout}/{inflow}/intersection_{intersection}", data=data)
            for (layout, inflow, intersection), data in df.groupby(SCENARIO_KEYS, observed=True)
        ]

    def draw(self, panel, spec):
        df = panel.data
        phases = sorted(df['phase'].unique())
        palette = plt.get_cmap('tab20').colors
        colors = {p: palette[(p - 1) % len(palette)] if p else '#333333' for p in phases}
        fig, ax = plt.subplots()
        labels = []
        for method in presentMethods(df, spec):
            records = df[df['method'] == method].groupby(['simulator_id', 'config_id'], observed=True)
            for (sim, config), runs in records:
                label = spec.methodLabel(method)
                if len(records) > 1:
                    label += f" (sim {sim}, cfg {config})"
                ax.broken_barh(list(zip(runs['start'], runs['duration'])), (len(labels) - 0.34, 0.68),
                               facecolors=runs['phase'].map(colors).tolist())
                labels.append(label)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.margins(x=0)
        ax.set_xlabel('Time [s]')
        row = df.iloc[0]
        ax.set_title(f"{spec.layoutLabel(row.layout)}  ·  {spec.inflowLabel(row.inflow)}  ·  Intersection {row.intersection}")
        ax.grid(False, axis='y')
        handles = [Patch(facecolor=colors[p], label=str(p) if p else 'All-red') for p in phases]
        ax.legend(handles=handles, title='Phase', loc='upper center', bbox_to_anchor=(0.5, -0.14),
                  ncol=min(6, len(handles)), columnspacing=1.1, handlelength=1.2)
        fig.tight_layout()
        return fig
