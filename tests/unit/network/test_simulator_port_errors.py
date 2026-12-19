import pytest

from libs.errors import SimulatorError
from objects.simulator_port import VissimComAdapter


class FakeSimulation:
    def __init__(self, run_error=None):
        self.run_error = run_error

    def SetAttValue(self, name, value):
        pass

    def RunContinuous(self):
        if self.run_error:
            raise self.run_error


class FakeVissim:
    def __init__(self, simulation=None, network_error=None, layout_error=None):
        self.Simulation = simulation or FakeSimulation()
        self.network_error = network_error
        self.layout_error = layout_error

    def LoadNet(self, path):
        if self.network_error:
            raise self.network_error

    def LoadLayout(self, path):
        if self.layout_error:
            raise self.layout_error


def test_network_load_failure_has_its_own_code():
    adapter = VissimComAdapter(FakeVissim(network_error=OSError('missing network')))

    with pytest.raises(SimulatorError, match=r'\[VIS-002\]') as exc_info:
        adapter.load('network.inpx', 'network.layx')

    assert isinstance(exc_info.value.__cause__, OSError)


def test_layout_load_failure_has_its_own_code():
    adapter = VissimComAdapter(FakeVissim(layout_error=OSError('missing layout')))

    with pytest.raises(SimulatorError, match=r'\[VIS-003\]') as exc_info:
        adapter.load('network.inpx', 'network.layx')

    assert isinstance(exc_info.value.__cause__, OSError)


def test_simulation_run_failure_has_its_own_code():
    adapter = VissimComAdapter(FakeVissim(simulation=FakeSimulation(RuntimeError('COM failure'))))

    with pytest.raises(SimulatorError, match=r'\[VIS-005\]') as exc_info:
        adapter.run_until(10)

    assert isinstance(exc_info.value.__cause__, RuntimeError)


class ReloadingVissim:
    """LoadNet で Simulation が作り直される Vissim（本物では，読み込み前の Simulation は使えなくなる）。"""

    def __init__(self):
        self.Simulation = StaleSimulation()

    def LoadNet(self, path):
        self.Simulation = LoadedSimulation()

    def LoadLayout(self, path):
        pass


class StaleSimulation:
    def AttValue(self, name):
        raise RuntimeError(f'Could not find attribute with ID {name.upper()}.')


class LoadedSimulation:
    def AttValue(self, name):
        return 0.0


def test_simulation_is_looked_up_after_network_load():
    adapter = VissimComAdapter(ReloadingVissim())
    adapter.load('network.inpx', 'network.layx')

    assert adapter.get_simulation_time() == 0.0
