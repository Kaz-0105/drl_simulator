import math

import pandas as pd
import pytest

from analysis.metrics import METRICS, getMetric, summarizeTimeSeries


def series():
    return pd.DataFrame({
        'queue_avg': [1.0, 2.0, None, 3.0],
        'queue_max': [100.0, 170.0, 200.0, 150.0],
        'delay_avg_1': [1.0, 1.0, 1.0, 1.0],
        'delay_avg_2': [5.0, 5.0, 5.0, 5.0],
        'delay_max': [4.0, 4.0, 4.0, 8.0],
        'speed_avg': [30.0, 40.0, 50.0, None],
        'phase': [0, 0, 3, 1],
        'reward': [None, 1.0, 2.0, 3.0],
    })


def test_means_ignore_missing_values():
    values = summarizeTimeSeries(series(), ['queue_avg', 'speed_avg', 'delay_max'])

    assert values == {'queue_avg': 2.0, 'speed_avg': 40.0, 'delay_max': 5.0}


@pytest.mark.parametrize('delay_type, expected', [(1, 1.0), (2, 5.0)])
def test_delay_avg_uses_delay_type(delay_type, expected):
    assert summarizeTimeSeries(series(), ['delay_avg'], {'delay_type': delay_type}) == {'delay_avg': expected}


def test_phase_changes_counts_switches():
    assert summarizeTimeSeries(series(), ['phase_changes']) == {'phase_changes': 2}


def test_reward_is_sum_and_missing_without_column():
    assert summarizeTimeSeries(series(), ['reward']) == {'reward': 6.0}
    assert math.isnan(summarizeTimeSeries(series().drop(columns='reward'), ['reward'])['reward'])


def test_spillback_events_counts_seconds_over_threshold():
    params = {'spillback_threshold': 160, 'time_step': 2}

    assert summarizeTimeSeries(series(), ['spillback_events'], params) == {'spillback_events': 4}


def test_spillback_events_requires_threshold():
    with pytest.raises(KeyError, match='spillback_threshold'):
        summarizeTimeSeries(series(), ['spillback_events'], {'time_step': 2})


def test_unknown_metric_raises():
    with pytest.raises(KeyError, match='no_such_metric'):
        getMetric('no_such_metric')


def test_every_metric_has_direction_and_label():
    for name, metric in METRICS.items():
        assert metric.name == name
        assert metric.better in ('lower', 'higher')
        assert metric.label


@pytest.mark.parametrize('name, params, column, combine', [
    ('queue_avg', {}, 'queue_avg', 'mean'),
    ('queue_max', {}, 'queue_max', 'max'),
    ('delay_avg', {'delay_type': 2}, 'delay_avg_2', 'mean'),
    ('delay_max', {}, 'delay_max', 'max'),
    ('speed_avg', {}, 'speed_avg', 'mean'),
])
def test_series_column_and_combine(name, params, column, combine):
    metric = getMetric(name)

    assert metric.seriesColumn({'delay_type': 1, **params}) == column
    assert metric.combine == combine


def test_road_series_uses_speed_column():
    assert getMetric('speed_avg').seriesColumn({'delay_type': 1}, scale='road') == 'speed'
    assert getMetric('queue_avg').seriesColumn({'delay_type': 1}, scale='road') == 'queue_avg'


@pytest.mark.parametrize('name', ['phase_changes', 'reward', 'spillback_events'])
def test_metrics_without_series_column_raise(name):
    with pytest.raises(ValueError, match='時系列'):
        getMetric(name).seriesColumn({'delay_type': 1})
