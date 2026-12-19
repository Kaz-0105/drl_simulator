import copy

import pytest
import torch

from objects.neural_networks.apex.proto_q_net import ProtoQNet
from tests.fakes.stubs import MasterAgent, StubConfig

NUM_ROADS = 4
NUM_VEHICLES = 10
# 道路ごとの車線数。車線数の違う道路を混ぜて，lanes / road のサブネットワークが複数できるようにする
NUM_LANES_MAP = {1: 3, 2: 2, 3: 3, 4: 2}

# 状態量をすべて使うときの特徴量の数（config/config.py の _initNumFeaturesMap と同じ数え方）
#   vehicle: position + speed + route(num_roads) + 車両の有無
#   lane: length + num_vehicles + type(3)
#   road: queue + delay + inflow + route(num_roads - 1)
#   intersection: フェーズ数（= 行動数）
NUM_FEATURES_MAP = {
    'vehicle': {3: 6, 4: 7, 5: 8},
    'lane': 5,
    'road': {3: 5, 4: 6, 5: 7},
    'intersection': {3: 4, 4: 4, 5: 10},
}

DRL_INFO = {
    'state': {'vehicle': {'number': NUM_VEHICLES}},
    'architecture': {
        'proto': {
            'hidden_layers': {'number': {
                'vehicle_encoder': 2, 'vehicles': 1, 'lane_encoder': 2, 'lane': 1, 'lanes': 1,
                'road_encoder': 2, 'road': 1, 'roads': 1, 'intersection_encoder': 2,
                'intersection': 1, 'dueling': 2,
            }},
            'compression': {
                'type': 'linear',
                'rate': {
                    'vehicle_encoder': 5.0, 'vehicles': 1.0, 'lane_encoder': 5.0, 'lane': 1.0,
                    'lanes': 0.5, 'road_encoder': 5.0, 'road': 1.0, 'roads': 0.5,
                    'intersection_encoder': 5.0, 'intersection': 0.5, 'dueling': 1.0,
                },
            },
        },
        'common': {
            'initialization': {'type': 'he'},
            'activation_function': {'type': 'leaky_relu', 'leaky_relu': {'alpha': 0.01}},
        },
    },
}


def make_agent(device, drl_info=None, num_features_map=None, num_action_phases=None):
    config = StubConfig(
        drl_info=drl_info or DRL_INFO,
        num_features_map=num_features_map or NUM_FEATURES_MAP,
    )
    return MasterAgent(
        id=1,
        config=config,
        device=device,
        num_roads=NUM_ROADS,
        num_max_phases=NUM_FEATURES_MAP['intersection'][NUM_ROADS],
        num_action_phases=num_action_phases or NUM_FEATURES_MAP['intersection'][NUM_ROADS],
        num_lanes_map=NUM_LANES_MAP,
    )


def make_states(batch_size, num_features_map=NUM_FEATURES_MAP):
    """ProtoQNet.forward に渡す状態量（ダミー）を作る。"""
    roads = {}
    for road_id, num_lanes in NUM_LANES_MAP.items():
        lanes = {}
        for lane_id in range(1, num_lanes + 1):
            lanes[f"lane_{lane_id}"] = {
                'vehicles': torch.randn(batch_size, NUM_VEHICLES, num_features_map['vehicle'][NUM_ROADS]),
                'lane': torch.randn(batch_size, num_features_map['lane']),
            }
        roads[f"road_{road_id}"] = {
            'lanes': lanes,
            'road': torch.randn(batch_size, num_features_map['road'][NUM_ROADS]),
        }
    return {
        'roads': roads,
        'intersection': torch.randn(batch_size, num_features_map['intersection'][NUM_ROADS]),
    }


@pytest.mark.parametrize('batch_size', [1, 8])
def test_output_shape_is_batch_by_num_actions(device, batch_size):
    net = ProtoQNet(make_agent(device))
    q_values = net(make_states(batch_size))

    assert q_values.shape == (batch_size, NUM_FEATURES_MAP['intersection'][NUM_ROADS])
    assert torch.isfinite(q_values).all()


def test_output_size_follows_num_action_phases(device):
    # 状態量（前のフェーズの one-hot）は全フェーズ分のまま，出力だけを 1〜N に絞る
    num_features_map = copy.deepcopy(NUM_FEATURES_MAP)
    num_features_map['intersection'] = {3: 4, 4: 17, 5: 10}
    net = ProtoQNet(make_agent(device, num_features_map=num_features_map, num_action_phases=4))
    q_values = net(make_states(3, num_features_map=num_features_map))

    assert q_values.shape == (3, 4)


def test_sub_networks_are_made_per_lane_count(device):
    net = ProtoQNet(make_agent(device))

    assert sorted(net.network_map['lanes'].keys()) == ['2', '3']
    assert sorted(net.network_map['road'].keys()) == ['2', '3']
    assert 'vehicle_encoder' in net.network_map


def test_without_vehicle_features(device):
    num_features_map = copy.deepcopy(NUM_FEATURES_MAP)
    num_features_map['vehicle'] = {3: 0, 4: 0, 5: 0}
    net = ProtoQNet(make_agent(device, num_features_map=num_features_map))

    assert not net.vehicle_flg
    assert 'vehicle_encoder' not in net.network_map
    assert net(make_states(2)).shape == (2, NUM_FEATURES_MAP['intersection'][NUM_ROADS])


def test_gradient_flows_to_all_parameters(device):
    net = ProtoQNet(make_agent(device))
    net(make_states(4)).sum().backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, name


def test_requires_grad_false_freezes_parameters(device):
    net = ProtoQNet(make_agent(device), requires_grad=False)

    assert all(not param.requires_grad for param in net.parameters())
    assert not net(make_states(2)).requires_grad


def test_optimistic_initialization_sets_dueling_bias(device):
    net = ProtoQNet(make_agent(device))

    for part in ['value', 'advantage']:
        final_layer = net.network_map['dueling'].network_map[part][-1]
        assert torch.all(final_layer.bias == 10.0)


def test_no_initialization_when_type_is_none(device):
    drl_info = copy.deepcopy(DRL_INFO)
    drl_info['architecture']['common']['initialization']['type'] = None
    net = ProtoQNet(make_agent(device, drl_info=drl_info))

    assert not net.init_weights_flg
    final_layer = net.network_map['dueling'].network_map['value'][-1]
    assert not torch.all(final_layer.bias == 10.0)


def test_same_seed_gives_same_weights(device):
    torch.manual_seed(42)
    net_a = ProtoQNet(make_agent(device))
    torch.manual_seed(42)
    net_b = ProtoQNet(make_agent(device))

    for param_a, param_b in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(param_a, param_b)


def test_unsupported_agent_type_raises(device):
    agent = StubConfig(config=StubConfig(), device=device)
    with pytest.raises(NotImplementedError, match='Not supported agent type'):
        ProtoQNet(agent)
