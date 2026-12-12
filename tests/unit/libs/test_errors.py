import logging

import pytest

from libs.errors import SimulatorError, coded_call


def test_coded_call_returns_operation_result():
    assert coded_call('TEST-001', 'operation failed', lambda value: value + 1, 2) == 3


def test_coded_call_adds_code_and_keeps_original_cause(caplog):
    def fail():
        raise ValueError('bad input')

    with caplog.at_level(logging.ERROR, logger='libs.errors'):
        with pytest.raises(SimulatorError, match=r'\[TEST-002\]') as exc_info:
            coded_call('TEST-002', 'input parsing failed', fail)

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert 'bad input' in str(exc_info.value.__cause__)
    assert '[TEST-002]' in caplog.text


def test_coded_call_does_not_replace_an_existing_code():
    original = SimulatorError('TEST-003', 'specific failure')

    def fail():
        raise original

    with pytest.raises(SimulatorError) as exc_info:
        coded_call('TEST-999', 'outer operation failed', fail)

    assert exc_info.value is original
