"""既存のモデルを必要としない Vissim の連続実行テスト。"""
import pytest

from objects.simulation import Simulation
from objects.vissim import Vissim
from tests.vissim import test_smoke


@pytest.mark.vissim
@pytest.mark.slow
def test_repeated_episodes(tmp_path, monkeypatch):
    # 通常は単発の SCOOT を 3 回実行し，学習や探索による違いを除いて比較する。
    monkeypatch.setattr(test_smoke, 'LAYOUT_NAME', '1-4-1')
    monkeypatch.setattr(test_smoke, 'SIMULATION_SECONDS', 30)
    test_smoke._makeRoot(tmp_path, 'scoot')
    seeds = (1, 2, 1)
    monkeypatch.setattr(Simulation, 'finish_flg', property(lambda sim: sim.id == len(seeds)))
    vissim = Vissim(tmp_path)
    run = vissim.simulation.run
    results = []
    roads = []

    def recordEpisode():
        simulation = vissim.simulation
        assert simulation.current_time == 0
        assert simulation.seed == seeds[len(results)]
        roads.append(vissim.network.roads)
        run()
        metrics = test_smoke._collectMetrics(tmp_path)
        assert metrics
        results.append({name: path.read_bytes() for name, path in metrics.items()})
        if len(results) < len(seeds):
            vissim.config.get('simulator_info')['seed'] = seeds[len(results)]

    monkeypatch.setattr(vissim.simulation, 'run', recordEpisode)
    vissim.run()

    assert all(ledger is roads[0] for ledger in roads)
    assert results[0] != results[1]
    assert results[0] == results[2]
    assert len(list((tmp_path / 'layout').rglob('*.db'))) <= 1
