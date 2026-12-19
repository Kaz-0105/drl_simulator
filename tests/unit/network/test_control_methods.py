"""制御手法の表（objects/control_methods.py）のテスト。"""
import pytest

from objects.control_methods import CONTROL_METHODS, getControlMethod, getFutureSteps, resetControllerAttrs
from tests.fakes.stubs import StubConfig, StubObject

INFO_MAP = {
    'drl_info': {'duration_steps': 9},
    'mpc_info': {'remained_steps': 3, 'utilize_steps': 5},
    'scoot_legacy_info': {'limits': {'cycle': {'max': 120}, 'split': {'min': 7}}},
    'max_pressure_info': {'decision_steps': 4},
}


@pytest.mark.parametrize('control_method, expected', [
    ('drl', 10), ('bc', 10), ('mpc', 8), ('scoot', 2), ('scoot_legacy', 99), ('max_pressure', 5),
])
def test_future_steps(control_method, expected):
    config = StubConfig(simulator_info={'control_method': control_method}, **INFO_MAP)
    assert getFutureSteps(config) == expected


def test_unknown_control_method_is_not_supported():
    with pytest.raises(NotImplementedError):
        getControlMethod('fixed_time')


@pytest.mark.parametrize('control_method', ['drl', 'mpc', 'scoot', 'scoot_legacy', 'max_pressure'])
@pytest.mark.parametrize('scope', ['intersection', 'signal_controller'])
def test_reset_controller_attrs(control_method, scope):
    network = StubObject(control_method=control_method, drl_framework='apex')
    attrs = getattr(CONTROL_METHODS[control_method], f'{scope}_controller_attrs')
    element = StubObject(**{attr: object() for attr in attrs})

    resetControllerAttrs(element, network, scope)

    assert all(getattr(element, attr) is None for attr in attrs)


def test_reset_drl_intersection_clears_master_agent():
    network = StubObject(control_method='drl', drl_framework='apex')
    element = StubObject(master_agent=object(), local_agent=object())

    resetControllerAttrs(element, network, 'intersection')

    assert element.master_agent is None and element.local_agent is None


def test_reset_rejects_other_drl_framework():
    network = StubObject(control_method='drl', drl_framework='rainbow')
    with pytest.raises(NotImplementedError):
        resetControllerAttrs(StubObject(), network, 'intersection')


def test_reset_rejects_bc():
    network = StubObject(control_method='bc')
    with pytest.raises(NotImplementedError):
        resetControllerAttrs(StubObject(), network, 'signal_controller')
