"""Stable error codes for failures at simulator operation boundaries."""

import logging
from collections.abc import Callable
from typing import TypeVar


logger = logging.getLogger(__name__)
T = TypeVar('T')


class ErrorCode:
    CONFIG_READ = 'CFG-001'
    CONFIG_PARSE = 'CFG-002'
    CONFIG_LAYOUT = 'CFG-003'
    CONFIG_LAYOUT_CSV = 'CFG-004'
    CONFIG_METADATA_CSV = 'CFG-005'
    CONFIG_SCHEMA = 'CFG-006'
    CONFIG_PHASE_PROBS = 'CFG-007'
    VISSIM_CONNECT = 'VIS-001'
    VISSIM_LOAD_NETWORK = 'VIS-002'
    VISSIM_LOAD_LAYOUT = 'VIS-003'
    VISSIM_CONFIGURE = 'VIS-004'
    VISSIM_RUN = 'VIS-005'
    VISSIM_SIGNAL = 'VIS-006'
    VISSIM_READ = 'VIS-007'
    VISSIM_WRITE = 'VIS-008'
    VISSIM_LOOKUP = 'VIS-009'
    NETWORK_BUILD = 'NET-001'
    NETWORK_PARAMETERS = 'NET-002'
    VISSIM_ACTIVATE = 'VIS-010'
    SIMULATION_SETUP = 'SIM-001'
    SIMULATION_STEP = 'SIM-002'
    SIMULATION_SAVE = 'SIM-003'
    DRL_RUN = 'CTL-001'
    MPC_RUN = 'CTL-002'
    BC_RUN = 'CTL-003'
    SCOOT_RUN = 'CTL-004'
    SCOOT_LEGACY_RUN = 'CTL-005'
    MAX_PRESSURE_RUN = 'CTL-006'
    WATCHER_STOP = 'LIFE-001'
    OBSERVER_STOP = 'LIFE-002'
    OBSERVER_START = 'LIFE-003'
    WATCHER_START = 'LIFE-004'
    ASYNC_TASK = 'ASYNC-001'
    ASYNC_WAIT = 'ASYNC-002'
    ASYNC_SUBMIT = 'ASYNC-003'
    FILE_READ = 'IO-001'
    FILE_WRITE = 'IO-002'


class SimulatorError(RuntimeError):
    """An operation failure with a stable, searchable error code."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f'[{code}] {message}')


def coded_call(code: str, message: str, operation: Callable[..., T], *args, **kwargs) -> T:
    """Run one operation and attach its local error code if it fails."""
    try:
        return operation(*args, **kwargs)
    except SimulatorError:
        raise
    except Exception as error:
        logger.exception('[%s] %s', code, message)
        raise SimulatorError(code, message) from error
