"""Small port for the simulator operations used by the simulation loop."""

from typing import Protocol


class SimulatorPort(Protocol):
    def get_simulation_time(self) -> float: ...

    def configure(self, attribute: str, value) -> None: ...

    def run_until(self, simulation_time: float) -> None: ...


class VissimComAdapter:
    """COM adapter for time, run control, and simulation settings."""

    def __init__(self, vissim_com):
        self._simulation = vissim_com.Simulation

    def get_simulation_time(self) -> float:
        return self._simulation.AttValue('SimSec')

    def configure(self, attribute: str, value) -> None:
        self._simulation.SetAttValue(attribute, value)

    def run_until(self, simulation_time: float) -> None:
        self.configure('SimBreakAt', simulation_time)
        self._simulation.RunContinuous()
