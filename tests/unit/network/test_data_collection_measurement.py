"""`DataCollectionMeasurement`（計測器の通過台数の記録と流率）の特性テスト。

`num_vehs_record` は DRL の報酬・状態や結果の保存（outflow）が DataFrame として読むので，
dtype や index の種類まで今のままであることを確かめる。
"""
import pytest

from libs.object import Object
from objects.data_collections import DataCollectionMeasurement
from tests.fakes.stubs import StubObject
from tests.fakes.vissim_com import FakeCom
from tests.helpers.frames import frame_to_snapshot
from objects.simulator_port import FakeAdapter

TIME_STEP = 2
# Vissim の 'Vehs(Current, Last, All)'。計測がまだないときは None が返る
NUM_VEHS_SEQUENCE = [None, 0, 1, 0, 2, None, 3, 1, 0, 0] * 4  # 40 ステップ（DURATION / TIME_STEP = 30 を超える）


def make_measurement(start_time=1.0):
    measurement = DataCollectionMeasurement.__new__(DataCollectionMeasurement)
    Object.__init__(measurement)
    measurement.com = FakeCom({'No': 8})
    measurement.network = StubObject(
        simulation=StubObject(current_time=start_time, time_step=TIME_STEP),
        vissim=StubObject(simulator_port=FakeAdapter()),
    )
    measurement._initProps({'No': 8})
    measurement.type = 'single'
    return measurement


def run_steps(measurement, num_vehs_sequence):
    simulation = measurement.network.simulation
    trace = []
    for num_vehs in num_vehs_sequence:
        measurement.update(num_vehs)
        trace.append({
            'current_num_vehs': measurement.get('current_num_vehs'),
            'flow_rate': measurement.get('flow_rate'),
            'flow_rate_3': measurement.getFlowRate(duration_step=3),
            'flow_rate_default': measurement.getFlowRate(),
            'flow_rate_type': type(measurement.get('flow_rate')).__name__,
            'num_records': len(measurement.get('num_vehs_record')),
        })
        simulation.current_time += TIME_STEP
    return trace


def test_initial_record(snapshot):
    measurement = make_measurement()
    snapshot.assert_match('initial_record', frame_to_snapshot(measurement.get('num_vehs_record')))


def test_flow_rate_before_first_update_raises():
    measurement = make_measurement()
    with pytest.raises(ZeroDivisionError):
        measurement.get('flow_rate')


def test_update_sequence(snapshot):
    measurement = make_measurement()
    trace = run_steps(measurement, NUM_VEHS_SEQUENCE)
    snapshot.assert_match('update_sequence', trace)
    snapshot.assert_match('final_record', frame_to_snapshot(measurement.get('num_vehs_record')))


def test_record_is_readable_with_tail(snapshot):
    """DRL の報酬は `num_vehs_record['num_vehs'].tail(n)` で読む。"""
    measurement = make_measurement()
    run_steps(measurement, NUM_VEHS_SEQUENCE[:7])
    record = measurement.get('num_vehs_record')
    tail = record['num_vehs'].tail(5)
    snapshot.assert_match('tail', {
        'list': tail.tolist(),
        'sum': tail.sum(),
        'sum_type': type(tail.sum()).__name__,
    })


def test_measurements_fetch_num_vehs_in_one_com_call():
    from objects.data_collections import DataCollectionMeasurements
    from libs.container import Container
    from tests.fakes.vissim_com import FakeComCollection, InlineExecutor

    measurements = DataCollectionMeasurements.__new__(DataCollectionMeasurements)
    Container.__init__(measurements)
    first, second = make_measurement(), make_measurement()
    first.id, second.id = 8, 9
    measurements.add(first)
    measurements.add(second)
    measurements.executor = InlineExecutor()
    from objects.simulator_port import FakeAdapter
    from tests.fakes.stubs import StubObject
    measurements.network = StubObject(vissim=StubObject(simulator_port=FakeAdapter()))
    measurements.com = FakeComCollection([
        {'No': 9, 'Vehs(Current, Last, All)': 2},
        {'No': 8, 'Vehs(Current, Last, All)': None},
    ])

    measurements.update()

    assert measurements.com.calls == [('GetMultipleAttributes', ('No', 'Vehs(Current, Last, All)'))]
    assert first.get('current_num_vehs') == 0
    assert second.get('current_num_vehs') == 2


def test_data_collection_point_reads_through_measurement():
    from objects.data_collections import DataCollectionPoint

    measurement = make_measurement()
    run_steps(measurement, [1, 2, 3])
    point = DataCollectionPoint.__new__(DataCollectionPoint)
    Object.__init__(point)
    point.id = 8
    point.data_collection_measurement = measurement

    assert point.get('flow_rate') == measurement.get('flow_rate')
    assert point.get('current_num_vehs') == 3
    assert point.get('num_vehs_record')['num_vehs'].tolist() == [1.0, 2.0, 3.0]
    assert point.getFlowRate(duration_step=2) == measurement.getFlowRate(duration_step=2)
