"""`Vissim.run` のエピソードの繰り返しと，設定変更の監視（ConfigChangeHandler）の後始末のテスト。"""
from pathlib import Path

from libs.common import Common
from objects import vissim as vissim_module
from objects.network import Network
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
    vissim.config = RecordingStub(log, 'config')
    vissim.executor = RecordingStub(log, 'executor')
    vissim.simulator_port = StubObject(shutdown=lambda: log.append('com.Exit'))
    if config_change_flg:
        vissim.config_change_handler = RecordingStub(log, 'config_change_handler')
    vissim._activate = lambda: setattr(vissim, 'com', RecordingStub(log, 'com')) or log.append('activate')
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

    assert log.count('simulation.run') == 2
    assert log.count('com.Exit') == 2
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
