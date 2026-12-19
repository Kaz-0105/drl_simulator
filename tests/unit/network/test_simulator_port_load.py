"""VissimComAdapter がネットワークを読み込んだ後の Simulation を使うことのテスト。

本物の Vissim では，LoadNet の前に取った Simulation は読み込み後に使えない
（AttValue('SimSec') が "Could not find attribute with ID SIMSEC" になる）。
"""
from unittest.mock import Mock

from objects.simulator_port import VissimComAdapter


class FakeSimulation:
    def __init__(self, loaded):
        self.loaded = loaded
        self.attributes = {}

    def AttValue(self, name):
        if not self.loaded:
            raise RuntimeError(f'Could not find attribute with ID {name.upper()}.')
        return 0.0

    def SetAttValue(self, name, value):
        if not self.loaded:
            raise RuntimeError(f'Could not find attribute with ID {name.upper()}.')
        self.attributes[name] = value

    def RunContinuous(self):
        pass


class FakeVissim:
    """LoadNet のたびに Simulation が新しいオブジェクトに変わる Vissim。"""

    def __init__(self):
        self.Simulation = FakeSimulation(loaded=False)

    def LoadNet(self, path):
        self.Simulation = FakeSimulation(loaded=True)

    def LoadLayout(self, path):
        pass


def test_simulation_time_is_read_from_simulation_after_load():
    adapter = VissimComAdapter(FakeVissim())
    adapter.load('network.inpx', 'network.layx')

    assert adapter.get_simulation_time() == 0.0


def test_run_settings_go_to_simulation_after_load():
    vissim = FakeVissim()
    adapter = VissimComAdapter(vissim)
    adapter.load('network.inpx', 'network.layx')

    adapter.configure('RandSeed', 1)

    assert vissim.Simulation.attributes == {'RandSeed': 1}


def test_stop_removes_only_the_completed_episode():
    com = Mock()
    runs = com.Net.SimulationRuns
    runs.GetMultipleAttributes.side_effect = [((7,),), ((7,), (8,)), ((7,),), ((7,),)]
    adapter = VissimComAdapter(com)
    adapter.configure_run(1, 100)
    adapter.stop()
    adapter.configure_run(2, 100)
    adapter.stop()

    assert com.Simulation.Stop.call_count == 2
    runs.ItemByKey.assert_called_once_with(8)
    runs.RemoveSimulationRun.assert_called_once_with(runs.ItemByKey.return_value)
