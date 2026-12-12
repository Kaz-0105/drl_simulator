"""Small port for the simulator operations used by the simulation loop."""

from typing import Protocol


class SimulatorPort(Protocol):
    def get_simulation_time(self) -> float: ...

    def load(self, network_path: str, layout_path: str) -> None: ...

    def enable_quick_mode(self) -> None: ...

    def configure_run(self, seed: int, simulation_period: float) -> None: ...

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None: ...

    def read_attributes(self, collection, attributes: tuple): ...

    def read_vehicle_attributes(self, link, attributes: tuple): ...

    def get_attribute(self, target, attribute: str): ...

    def get_child(self, target, child_name: str): ...

    def get_all(self, collection): ...

    def get_count(self, collection) -> int: ...

    def get_network(self): ...

    def set_attribute(self, target, attribute: str, value) -> None: ...

    def configure(self, attribute: str, value) -> None: ...

    def set_signal_state(self, signal_group_com, state: int) -> None: ...

    def run_until(self, simulation_time: float) -> None: ...

    def shutdown(self) -> None: ...


class VissimComAdapter:
    """COM adapter for simulator lifecycle and run control."""

    def __init__(self, vissim_com):
        self._vissim = vissim_com
        self._simulation = vissim_com.Simulation

    def load(self, network_path: str, layout_path: str) -> None:
        self._vissim.LoadNet(network_path)
        self._vissim.LoadLayout(layout_path)

    def enable_quick_mode(self) -> None:
        self._vissim.Graphics.SetAttValue('QuickMode', True)

    def configure_run(self, seed: int, simulation_period: float) -> None:
        self.configure('RandSeed', seed)
        self.configure('SimPeriod', simulation_period)
        self.configure('UseAllCores', True)
        self.configure('UseMaxSimSpeed', True)

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None:
        evaluation = self._vissim.Evaluation
        for prefix in ('Delays', 'Queues', 'DataColl'):
            evaluation.SetAttValue(f'{prefix}CollectData', True)
            evaluation.SetAttValue(f'{prefix}FromTime', 0)
            evaluation.SetAttValue(f'{prefix}ToTime', simulation_period)
            evaluation.SetAttValue(f'{prefix}Interval', time_step)

    def read_attributes(self, collection, attributes: tuple):
        return collection.GetMultipleAttributes(attributes)

    def read_vehicle_attributes(self, link, attributes: tuple):
        return link.Vehs.GetMultipleAttributes(attributes)

    def get_attribute(self, target, attribute: str):
        return target.AttValue(attribute)

    def get_child(self, target, child_name: str):
        return getattr(target, child_name)

    def get_all(self, collection):
        return collection.GetAll()

    def get_count(self, collection) -> int:
        return collection.Count

    def get_network(self):
        return self._vissim.Net

    def set_attribute(self, target, attribute: str, value) -> None:
        target.SetAttValue(attribute, value)

    def set_signal_state(self, signal_group_com, state: int) -> None:
        self.set_attribute(signal_group_com, 'SigState', state)

    def shutdown(self) -> None:
        self._vissim.Exit()

    def get_simulation_time(self) -> float:
        return self._simulation.AttValue('SimSec')

    def configure(self, attribute: str, value) -> None:
        self._simulation.SetAttValue(attribute, value)

    def run_until(self, simulation_time: float) -> None:
        self.configure('SimBreakAt', simulation_time)
        self._simulation.RunContinuous()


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

    def get_attribute(self, target, attribute: str):
        self.calls.append(('get_attribute', attribute))
        return target.AttValue(attribute)

    def get_child(self, target, child_name: str):
        self.calls.append(('get_child', child_name))
        return getattr(target, child_name)

    def get_all(self, collection):
        self.calls.append(('get_all',))
        return collection.GetAll()

    def get_count(self, collection) -> int:
        self.calls.append(('get_count',))
        return collection.Count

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

    def shutdown(self) -> None:
        self.closed = True
