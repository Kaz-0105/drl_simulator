import numpy as np
import pytest

from objects.buffers.apex_buffer import SumTree
from tests.fakes.stubs import StubConfig, StubObject

INITIAL_PRIORITY = 1.0


def make_buffer(tmp_path, size, current_size=0, simulation_id=1, episode=1,
                reset_flg=False, reset_interval=None, shared_resources=None):
    """SumTree が読む属性だけを持つ ApexBuffer のスタブ。"""
    config = StubConfig(drl_info={
        'framework': {'apex': {'buffer': {'priority': {'initial_value': INITIAL_PRIORITY}}}},
    })
    attributes = dict(
        config=config,
        shared_resources=shared_resources,
        simulation_id=simulation_id,
        episode=episode,
        size=size,
        current_size=current_size,
        next_data_id=current_size % size,
        reset_flg=reset_flg,
        buffer_file_path_map={'tree': tmp_path / 'tree.h5'},
    )
    if reset_flg:
        attributes['reset_interval'] = reset_interval
    return StubObject(**attributes)


def leaves(tree):
    return tree.tree_array[tree.num_leaves - 1:]


def sample_many(tree, number, repeat):
    """sample は current_size より多く引くと全件を返すので，number 件ずつ repeat 回引く。"""
    return [data_id for _ in range(repeat) for data_id in tree.sample(number)]


@pytest.mark.parametrize('size, num_leaves', [(1, 1), (4, 4), (5, 8), (8, 8), (1000, 1024)])
def test_num_leaves_is_next_power_of_two(tmp_path, size, num_leaves):
    tree = SumTree(make_buffer(tmp_path, size))
    assert tree.num_leaves == num_leaves
    assert len(tree.tree_array) == 2 * num_leaves - 1
    assert tree.total_priority == 0


def test_update_with_default_priority(tmp_path):
    buffer = make_buffer(tmp_path, size=8)
    tree = SumTree(buffer)

    tree.update([0, 1, 2])
    buffer.set('current_size', 3)

    assert tree.total_priority == pytest.approx(3 * INITIAL_PRIORITY)
    assert list(tree.priority_list) == [INITIAL_PRIORITY] * 3


def test_root_is_sum_of_leaves(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=5))
    priorities = [0.5, 1.5, 2.0, 3.0, 4.0]
    tree.update(list(range(5)), priorities)

    assert tree.total_priority == pytest.approx(sum(priorities))
    assert leaves(tree).sum() == pytest.approx(sum(priorities))


def test_every_internal_node_is_sum_of_children(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=8))
    tree.update(list(range(8)), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    tree.update([2, 5], [10.0, 0.5])

    for node_id in range(tree.num_leaves - 1):
        left, right = 2 * node_id + 1, 2 * node_id + 2
        assert tree.tree_array[node_id] == pytest.approx(tree.tree_array[left] + tree.tree_array[right])


def test_update_overwrites_priority(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=4))
    tree.update([0, 1, 2, 3], [1.0, 1.0, 1.0, 1.0])
    tree.update([1], [5.0])

    assert list(leaves(tree)) == [1.0, 5.0, 1.0, 1.0]
    assert tree.total_priority == pytest.approx(8.0)


def test_sample_returns_all_ids_when_not_enough_data(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=8, current_size=3))
    tree.update([0, 1, 2])
    assert tree.sample(5) == [0, 1, 2]


def test_sample_is_sorted_and_within_current_size(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=5, current_size=5))
    tree.update(list(range(5)), [1.0, 2.0, 3.0, 4.0, 5.0])

    for _ in range(100):
        data_id_list = tree.sample(5)

        assert len(data_id_list) == 5
        assert data_id_list == sorted(data_id_list)
        assert all(0 <= data_id < 5 for data_id in data_id_list)


def test_sample_frequency_is_proportional_to_priority(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=4, current_size=4))
    priorities = [1.0, 2.0, 3.0, 4.0]
    tree.update(list(range(4)), priorities)

    data_id_list = sample_many(tree, number=4, repeat=5000)
    counts = np.bincount(data_id_list, minlength=4)

    expected = np.array(priorities) / sum(priorities)
    np.testing.assert_allclose(counts / len(data_id_list), expected, atol=0.02)


def test_sample_never_picks_zero_priority(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=4, current_size=4))
    tree.update(list(range(4)), [1.0, 0.0, 1.0, 0.0])

    assert set(sample_many(tree, number=4, repeat=250)) == {0, 2}


def test_reset_sets_initial_priority_to_current_data(tmp_path, capsys):
    buffer = make_buffer(tmp_path, size=8, current_size=3)
    tree = SumTree(buffer)
    tree.update([0, 1, 2], [5.0, 6.0, 7.0])

    tree.reset()

    assert list(leaves(tree)) == [INITIAL_PRIORITY] * 3 + [0.0] * 5
    assert tree.total_priority == pytest.approx(3 * INITIAL_PRIORITY)
    assert 'buffer priority reset' in capsys.readouterr().out


@pytest.mark.parametrize('episode, reset_expected', [(4, True), (5, False)])
def test_priority_is_reset_on_init_every_interval(tmp_path, episode, reset_expected):
    tree = SumTree(make_buffer(tmp_path, size=4, current_size=4))
    tree.update(list(range(4)), [5.0, 6.0, 7.0, 8.0])
    tree.save()

    reloaded = SumTree(make_buffer(
        tmp_path, size=4, current_size=4, episode=episode, reset_flg=True, reset_interval=2,
    ))

    if reset_expected:
        assert list(leaves(reloaded)) == [INITIAL_PRIORITY] * 4
    else:
        assert list(leaves(reloaded)) == [5.0, 6.0, 7.0, 8.0]


def test_save_and_load(tmp_path):
    tree = SumTree(make_buffer(tmp_path, size=5, current_size=5))
    tree.update(list(range(5)), [1.0, 2.0, 3.0, 4.0, 5.0])
    tree.save()

    reloaded = SumTree(make_buffer(tmp_path, size=5, current_size=5))

    np.testing.assert_array_equal(reloaded.tree_array, tree.tree_array)
    assert reloaded.tree_array.dtype == np.float32


def test_second_simulation_takes_tree_from_shared_resources(tmp_path):
    saved_array = np.arange(7, dtype=np.float32)
    shared_resources = StubObject(buffer=StubObject(sum_tree=StubObject(tree_array=saved_array)))

    tree = SumTree(make_buffer(tmp_path, size=4, simulation_id=2, shared_resources=shared_resources))

    assert tree.tree_array is saved_array
