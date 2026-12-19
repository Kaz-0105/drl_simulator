"""`Vissim.run` のエピソードの繰り返しと，設定変更の監視（ConfigChangeHandler）の後始末のテスト。"""
from pathlib import Path

import pytest

from libs.common import Common
from objects import vissim as vissim_module
from objects.network import Network
from objects.simulation import Simulation
from objects.simulator_port import FakeAdapter
from objects.vissim import ConfigChangeHandler, Vissim
from tests.fakes.stubs import StubObject


class RecordingStub(Common):
    def __init__(self, log, name, **attributes):
        super().__init__()
        self.log = log
        self.name = name
        for key, value in attributes.items():
            self.set(key, value)

    def __getattr__(self, method_name):
        if method_name.startswith('__'):
            raise AttributeError(method_name)
        return lambda *args, **kwargs: self.log.append(f"{self.name}.{method_name}")


class EpisodeSimulation(Common):
    """num_episodes 回目の run の後に finish_flg が True になる。"""

    def __init__(self, log, num_episodes):
        super().__init__()
        self.log = log
        self.num_episodes = num_episodes
        self.num_runs = 0

    @property
    def finish_flg(self):
        return self.num_runs >= self.num_episodes

    def run(self):
        self.num_runs += 1
        self.log.append('simulation.run')


def make_vissim(log, num_episodes, config_change_flg):
    vissim = Vissim.__new__(Vissim)
    Common.__init__(vissim)
    vissim.config_change_flg = config_change_flg
    vissim.simulation_id = 1
    vissim.simulation = EpisodeSimulation(log, num_episodes)
    vissim.config = RecordingStub(log, 'config', update_flg=False)
    vissim.network = RecordingStub(log, 'network')
    vissim.simulation.activate = lambda episode: log.append(f'prepare {episode}')
    vissim.executor = RecordingStub(log, 'executor')
    vissim.simulator_port = StubObject(
        stop=lambda: log.append('simulation.Stop'),
        shutdown=lambda: log.append('com.Exit'),
    )
    if config_change_flg:
        vissim.config_change_handler = RecordingStub(log, 'config_change_handler')
    vissim._open = lambda: log.append('open')
    return vissim


def test_config_change_handler_keeps_watching_until_last_episode():
    log = []
    vissim = make_vissim(log, num_episodes=3, config_change_flg=True)

    vissim.run()

    assert log.count('simulation.run') == 3
    assert log.count('config_change_handler.stop') == 1
    assert log.index('config_change_handler.stop') > max(i for i, entry in enumerate(log) if entry == 'simulation.run')


def test_run_without_config_change_handler():
    log = []
    vissim = make_vissim(log, num_episodes=2, config_change_flg=False)

    vissim.run()

    assert log == [
        'open', 'prepare 1', 'network.activate', 'simulation.run',
        'simulation.Stop', 'prepare 2', 'network.activate', 'simulation.run',
        'com.Exit', 'config.stopObserver', 'executor.shutdown',
    ]
    assert vissim.get('simulation_id') == 2


def test_config_change_handler_watches_layout_dir_of_root(monkeypatch, tmp_path):
    scheduled = []

    class FakeObserver:
        def schedule(self, handler, path, recursive):
            scheduled.append((Path(path), recursive))

        def start(self):
            pass

    monkeypatch.setattr(vissim_module, 'Observer', FakeObserver)
    config = StubObject(simulator_info={'control_method': 'drl'})
    vissim = StubObject(config=config, root_dir_path=tmp_path)

    ConfigChangeHandler(vissim)

    assert scheduled == [(tmp_path / 'layout', True)]


def test_network_simulation_count_is_simulation_id():
    network = Network.__new__(Network)
    Common.__init__(network)
    network.vissim = StubObject(simulation_id=4)

    assert network.get('simulation_count') == 4


@pytest.mark.parametrize('failure', ['open', 'run', 'stop'])
def test_episode_failure_closes_session_once_and_preserves_cause(failure):
    log = []
    vissim = make_vissim(log, num_episodes=2, config_change_flg=True)

    def fail():
        raise KeyboardInterrupt()

    def fail_exit():
        log.append('com.Exit')
        raise RuntimeError('exit failed')

    if failure == 'open':
        vissim._open = fail
    elif failure == 'run':
        vissim.simulation.run = fail
    else:
        vissim.simulator_port.stop = fail
    vissim.simulator_port.shutdown = fail_exit

    with pytest.raises(KeyboardInterrupt) as exc:
        vissim.run()

    assert 'VIS-004' in exc.value.__notes__[0]
    assert log[-4:] == ['com.Exit', 'config_change_handler.stop', 'config.stopObserver', 'executor.shutdown']
    assert log.count('com.Exit') == 1
    assert 'prepare 2' not in log


def test_rebuilds_topology_after_config_reload():
    log = []
    vissim = make_vissim(log, num_episodes=4, config_change_flg=True)
    reuse = []

    def prepare(episode):
        if episode == 2:
            vissim.config.update_flg = True

    vissim.config.update = lambda: vissim.config.set('update_flg', False)
    vissim.simulation.activate = prepare
    vissim.network.activate = lambda reuse_topology: reuse.append(reuse_topology)
    vissim.run()

    assert reuse == [False, True, False, True]
    assert log.count('open') == 1


def test_connect_failure_before_port_creation_still_stops_workers():
    log = []
    vissim = make_vissim(log, num_episodes=1, config_change_flg=False)
    del vissim.simulator_port

    def fail():
        raise OSError('unavailable')

    vissim._open = fail
    with pytest.raises(vissim_module.SimulatorError, match='VIS-010') as error:
        vissim.run()

    assert isinstance(error.value.__cause__, OSError)
    assert log == ['config.stopObserver', 'executor.shutdown']


def test_next_episode_requires_reset_clock():
    port = FakeAdapter(simulation_time=123)
    simulation = Simulation.__new__(Simulation)
    simulation.vissim = StubObject(simulator_port=port)
    simulation.config = StubObject(simulator_info={'seed': 5})
    simulation.control_method = 'scoot'
    simulation.simulation_time = 100
    simulation.time_step = 2
    with pytest.raises(RuntimeError, match='SimSec=123'):
        simulation.activate(2)

    port.stop()
    simulation.activate(2)
    assert simulation.current_time == 0
    assert port.settings['RandSeed'] == 5
