"""Small port for the simulator operations used by the simulation loop."""

from typing import Protocol
from libs.errors import ErrorCode, coded_call


class SimulatorPort(Protocol):
    def get_simulation_time(self) -> float: ...

    def load(self, network_path: str, layout_path: str) -> None: ...

    def enable_quick_mode(self) -> None: ...

    def configure_run(self, seed: int, simulation_period: float) -> None: ...

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None: ...

    def read_attributes(self, collection, attributes: tuple): ...

    def read_vehicle_attributes(self, link, attributes: tuple): ...

    def get_child(self, target, child_name: str): ...

    def get_all(self, collection): ...

    def get_network(self): ...

    def set_attribute(self, target, attribute: str, value) -> None: ...

    def configure(self, attribute: str, value) -> None: ...

    def set_signal_state(self, signal_group_com, state: int) -> None: ...

    def run_until(self, simulation_time: float) -> None: ...

    def stop(self) -> None: ...

    def shutdown(self) -> None: ...


class VissimComAdapter:
    """COM adapter for simulator lifecycle and run control."""

    def __init__(self, vissim_com):
        self._vissim = vissim_com
        self._previous_runs = set()

    @property
    def _simulation(self):
        # LoadNet の前に取った Simulation は使えなくなるので，使うたびに取り直す
        return self._vissim.Simulation

    def load(self, network_path: str, layout_path: str) -> None:
        coded_call(ErrorCode.VISSIM_LOAD_NETWORK, f'Vissim network file load failed: {network_path}', self._vissim.LoadNet, network_path)
        coded_call(ErrorCode.VISSIM_LOAD_LAYOUT, f'Vissim layout file load failed: {layout_path}', self._vissim.LoadLayout, layout_path)

    def enable_quick_mode(self) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim quick mode setup failed', self._vissim.Graphics.SetAttValue, 'QuickMode', True)

    def configure_run(self, seed: int, simulation_period: float) -> None:
        self._previous_runs = self._run_numbers()
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'RandSeed', seed)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'SimPeriod', simulation_period)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'UseAllCores', True)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'UseMaxSimSpeed', True)

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None:
        evaluation = self._vissim.Evaluation
        for prefix in ('Delays', 'Queues', 'DataColl'):
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}CollectData', True)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}FromTime', 0)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}ToTime', simulation_period)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}Interval', time_step)

    def read_attributes(self, collection, attributes: tuple):
        return coded_call(ErrorCode.VISSIM_READ, f'Vissim collection read failed: {attributes}', collection.GetMultipleAttributes, attributes)

    def read_vehicle_attributes(self, link, attributes: tuple):
        return coded_call(ErrorCode.VISSIM_READ, f'Vissim vehicle read failed: {attributes}', link.Vehs.GetMultipleAttributes, attributes)

    def get_child(self, target, child_name: str):
        return coded_call(ErrorCode.VISSIM_LOOKUP, f'Vissim object lookup failed: {child_name}', getattr, target, child_name)

    def get_all(self, collection):
        return coded_call(ErrorCode.VISSIM_READ, 'Vissim collection enumeration failed', collection.GetAll)

    def get_network(self):
        return coded_call(ErrorCode.VISSIM_LOOKUP, 'Vissim network object lookup failed', lambda: self._vissim.Net)

    def set_attribute(self, target, attribute: str, value) -> None:
        coded_call(ErrorCode.VISSIM_WRITE, f'Vissim attribute write failed: {attribute}', target.SetAttValue, attribute, value)

    def set_signal_state(self, signal_group_com, state: int) -> None:
        self.set_attribute(signal_group_com, 'SigState', state)

    def _run_numbers(self):
        runs = self.get_child(self.get_network(), 'SimulationRuns')
        return {number for (number,) in self.read_attributes(runs, ('No',))}

    def stop(self) -> None:
        coded_call(ErrorCode.VISSIM_RUN, 'Vissim simulation stop failed', self._simulation.Stop)
        # KEEPALL でも保存済みの中間回だけを破棄する。開始前の履歴には触れない。
        added = self._run_numbers() - self._previous_runs
        if len(added) == 1:
            runs = self.get_child(self.get_network(), 'SimulationRuns')
            run = coded_call(ErrorCode.VISSIM_LOOKUP, 'Simulation run lookup failed', runs.ItemByKey, added.pop())
            coded_call(ErrorCode.VISSIM_CONFIGURE, 'Simulation result cleanup failed', runs.RemoveSimulationRun, run)

    def shutdown(self) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim shutdown failed', self._vissim.Exit)

    def get_simulation_time(self) -> float:
        return coded_call(ErrorCode.VISSIM_READ, 'Vissim simulation clock read failed', self._simulation.AttValue, 'SimSec')

    def configure(self, attribute: str, value) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim simulation setting failed: {attribute}', self._simulation.SetAttValue, attribute, value)

    def run_until(self, simulation_time: float) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim stop time setup failed: {simulation_time}', self.configure, 'SimBreakAt', simulation_time)
        coded_call(ErrorCode.VISSIM_RUN, f'Vissim failed while running to {simulation_time}', self._simulation.RunContinuous)


class FakeAdapter:
    """In-memory simulator port for tests that do not need Vissim."""

    def __init__(self, simulation_time: float = 0.0, network=None):
        self.simulation_time = simulation_time
        self.network = network
        self.calls = []
        self.settings = {}
        self.evaluation_settings = {}
        self.signal_states = []
        self.loaded_files = None
        self.quick_mode = False
        self.closed = False

    def get_simulation_time(self) -> float:
        return self.simulation_time

    def load(self, network_path: str, layout_path: str) -> None:
        self.loaded_files = (network_path, layout_path)

    def enable_quick_mode(self) -> None:
        self.quick_mode = True

    def configure_run(self, seed: int, simulation_period: float) -> None:
        self.settings.update({
            'RandSeed': seed,
            'SimPeriod': simulation_period,
            'UseAllCores': True,
            'UseMaxSimSpeed': True,
        })

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None:
        for prefix in ('Delays', 'Queues', 'DataColl'):
            self.evaluation_settings.update({
                f'{prefix}CollectData': True,
                f'{prefix}FromTime': 0,
                f'{prefix}ToTime': simulation_period,
                f'{prefix}Interval': time_step,
            })

    def read_attributes(self, collection, attributes: tuple):
        self.calls.append(('read_attributes', tuple(attributes)))
        return collection.GetMultipleAttributes(attributes)

    def read_vehicle_attributes(self, link, attributes: tuple):
        self.calls.append(('read_vehicle_attributes', tuple(attributes)))
        return self.read_attributes(link.Vehs, attributes)

    def get_child(self, target, child_name: str):
        self.calls.append(('get_child', child_name))
        return getattr(target, child_name)

    def get_all(self, collection):
        self.calls.append(('get_all',))
        return collection.GetAll()

    def get_network(self):
        return self.network

    def set_attribute(self, target, attribute: str, value) -> None:
        self.calls.append(('set_attribute', attribute, value))
        target.SetAttValue(attribute, value)

    def configure(self, attribute: str, value) -> None:
        self.settings[attribute] = value

    def set_signal_state(self, signal_group_com, state: int) -> None:
        self.signal_states.append((signal_group_com, state))
        signal_group_com.SetAttValue('SigState', state)

    def run_until(self, simulation_time: float) -> None:
        self.simulation_time = simulation_time

    def stop(self) -> None:
        self.simulation_time = 0.0

    def shutdown(self) -> None:
        self.closed = True
