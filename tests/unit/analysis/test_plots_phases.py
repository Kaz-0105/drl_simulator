"""全赤・欠測・実験の境界を含むフェーズ記録。"""
import pandas as pd

from analysis.registry import getPlot
from analysis.runner import Inputs
from tests.unit.analysis.test_plots import makeSpec


def phases(name):
    spec = makeSpec(plot=name, methods=['scoot'])
    series = pd.DataFrame({
        'config_id': [1] * 7 + [2, 2],
        'time': [1, 3, 5, 7, 9, 11, 15, 1, 3],
        'phase': [1, 1, 0, 2, None, 2, 3, 4, 4],
    }).assign(layout='L', inflow='I', simulator_id=1, intersection=5, method='scoot', time_step=2)
    plot = getPlot(name)
    df = plot.prepare(Inputs(series=series.iloc[::-1]), spec)
    return df, plot.panels(df, spec)


def test_timeline_has_one_row_per_contiguous_run_and_keeps_all_red():
    df, panels = phases('e_phase_timeline')
    assert [p.name for p in panels] == ['L/I/intersection_5']
    assert df[['phase', 'start', 'duration']].values.tolist() == [
        [1, 1, 4], [0, 5, 2], [2, 7, 2], [2, 11, 2], [3, 15, 2], [4, 1, 4],
    ]


def test_distributions_count_changes_per_run_and_exclude_all_red_durations():
    _, panels = phases('e_phase_distribution')
    changes, durations = panels
    assert changes.data['value'].tolist() == [2, 0]
    assert durations.data['value'].tolist() == [4, 2, 2, 2, 4]
