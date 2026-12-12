"""LocalAgent の状態の回転（データ拡張）と学習データ作成の特性テスト。"""
from collections import deque

import pytest
import torch

from tests.fakes.intersection import load_symmetry_phase_map
from tests.fakes.local_agent import make_local_agent
from tests.fakes.stubs import StubObject

NUM_ROADS = 4
NUM_MAX_PHASES = 17
SYMMETRY_PHASE_MAP = load_symmetry_phase_map(NUM_ROADS)
PHASE_IDS = list(range(1, NUM_MAX_PHASES + 1))
SYMMETRY_TYPES = [1, 2, 3]  # 90°, 180°, 270° 回転


def make_state(phase_id):
    """`_getState` が作る state と同じ形（`_unsqueeze` 済み）。道路ごとに値を変えて区別する。"""
    intersection = torch.zeros(1, NUM_MAX_PHASES)
    intersection[0, phase_id - 1] = 1
    roads = {
        f"road_{road_id}": {
            'road': torch.full((1, 3), float(road_id)),
            'lanes': {'lane_1': {'lane': torch.full((1, 5), float(road_id))}},
        }
        for road_id in range(1, NUM_ROADS + 1)
    }
    return {'intersection': intersection, 'roads': roads}


def make_agent(**attributes):
    return make_local_agent(
        num_roads=NUM_ROADS,
        num_max_phases=NUM_MAX_PHASES,
        symmetry_phase_map=SYMMETRY_PHASE_MAP,
        **attributes,
    )


def phase_of(state):
    return int(torch.argmax(state['intersection'].flatten()).item()) + 1


# --- _rotateState ---

@pytest.mark.parametrize('symmetry_type', SYMMETRY_TYPES)
def test_rotate_state_moves_road_features(symmetry_type):
    state = make_state(phase_id=1)
    rotated = make_agent()._rotateState(state, symmetry_type)

    for road_id in range(1, NUM_ROADS + 1):
        new_road_id = (road_id + symmetry_type - 1) % NUM_ROADS + 1
        # 今の挙動: コピーせず同じオブジェクトを付け替える
        assert rotated['roads'][f"road_{new_road_id}"] is state['roads'][f"road_{road_id}"]


@pytest.mark.parametrize('symmetry_type', SYMMETRY_TYPES)
@pytest.mark.parametrize('phase_id', PHASE_IDS)
def test_rotate_state_maps_phase_by_symmetry_table(phase_id, symmetry_type):
    rotated = make_agent()._rotateState(make_state(phase_id), symmetry_type)

    assert phase_of(rotated) == SYMMETRY_PHASE_MAP[phase_id][symmetry_type]
    assert rotated['intersection'].sum().item() == 1


def test_rotated_intersection_is_not_unsqueezed():
    """今の挙動: 元の state の intersection は (1, 17) だが，回転後は (17,) になる。"""
    rotated = make_agent()._rotateState(make_state(phase_id=1), 1)

    assert rotated['intersection'].shape == (NUM_MAX_PHASES,)


@pytest.mark.parametrize('phase_id', PHASE_IDS)
def test_rotating_four_times_returns_original(phase_id):
    agent = make_agent()
    state = make_state(phase_id)

    rotated = state
    for _ in range(4):
        rotated = agent._rotateState(rotated, 1)

    assert phase_of(rotated) == phase_id
    for road_id in range(1, NUM_ROADS + 1):
        assert rotated['roads'][f"road_{road_id}"] is state['roads'][f"road_{road_id}"]


@pytest.mark.parametrize('phase_id', PHASE_IDS)
def test_rotating_twice_by_90_equals_rotating_by_180(phase_id):
    agent = make_agent()
    state = make_state(phase_id)

    twice = agent._rotateState(agent._rotateState(state, 1), 1)
    once = agent._rotateState(state, 2)

    assert phase_of(twice) == phase_of(once)
    for road_id in range(1, NUM_ROADS + 1):
        assert twice['roads'][f"road_{road_id}"] is once['roads'][f"road_{road_id}"]


# --- _runDataAugmentation ---

def make_learning_data(action=5):
    return {
        'state': make_state(phase_id=1),
        'action': action,
        'cumulative_reward': 0.25,
        'next_state': make_state(phase_id=action),
        'done_flg': 0,
    }


@pytest.mark.parametrize('augmentation_type, expected_symmetry_types', [
    (0, []),           # 道路ごとに車線数が違う: 拡張しない
    (1, [1, 2, 3]),    # 全道路の車線数が同じ: 90°, 180°, 270°
    (2, [2]),          # 向かい合う道路の車線数が同じ: 180° のみ
])
def test_run_data_augmentation_adds_rotated_data(augmentation_type, expected_symmetry_types):
    agent = make_agent(data_augmentation_type=augmentation_type, learning_data_list=[])
    learning_data = make_learning_data(action=5)

    agent._runDataAugmentation(learning_data)

    assert len(agent.learning_data_list) == len(expected_symmetry_types)
    for data, symmetry_type in zip(agent.learning_data_list, expected_symmetry_types):
        assert data['action'] == SYMMETRY_PHASE_MAP[5][symmetry_type]
        assert phase_of(data['state']) == SYMMETRY_PHASE_MAP[1][symmetry_type]
        assert phase_of(data['next_state']) == SYMMETRY_PHASE_MAP[5][symmetry_type]
        assert data['cumulative_reward'] == learning_data['cumulative_reward']
        assert data['done_flg'] == learning_data['done_flg']


# --- _updateLearningDataList ---

def make_learning_agent(td_steps=3, future_phase_ids=(1,), num_states=None, data_augmentation_flg=False):
    num_states = td_steps + 1 if num_states is None else num_states
    agent = make_agent(
        td_steps=td_steps,
        gamma=0.9,
        signal_controller=StubObject(future_phase_ids=list(future_phase_ids)),
        state_record=deque([make_state(phase_id) for phase_id in range(1, num_states + 1)], maxlen=td_steps + 1),
        action_record=deque([2, 3, 4], maxlen=td_steps),
        reward_record=deque([1.0, 2.0, 3.0], maxlen=td_steps),
        done_flg=False,
        learning_data_list=[],
        data_augmentation_flg=data_augmentation_flg,
    )
    if data_augmentation_flg:
        agent.data_augmentation_type = 1
    return agent


def test_update_learning_data_list_uses_discounted_cumulative_reward():
    agent = make_learning_agent()
    agent._updateLearningDataList()

    assert len(agent.learning_data_list) == 1
    data = agent.learning_data_list[0]
    assert data['cumulative_reward'] == pytest.approx(1.0 + 0.9 * 2.0 + 0.9 ** 2 * 3.0)
    assert data['action'] == 2
    assert data['state'] is agent.state_record[0]
    assert data['next_state'] is agent.state_record[-1]
    assert data['done_flg'] == 0


def test_update_learning_data_list_skips_until_state_record_is_full():
    agent = make_learning_agent(num_states=3)
    agent._updateLearningDataList()

    assert agent.learning_data_list == []


def test_update_learning_data_list_skips_while_phases_are_scheduled():
    agent = make_learning_agent(future_phase_ids=(1, 1))
    agent._updateLearningDataList()

    assert agent.learning_data_list == []


def test_update_learning_data_list_adds_augmented_data():
    agent = make_learning_agent(data_augmentation_flg=True)
    agent._updateLearningDataList()

    assert len(agent.learning_data_list) == 1 + 3
