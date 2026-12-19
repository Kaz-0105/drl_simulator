"""DRL の行動（出力層）に使うフェーズを 1〜N に絞る計算（objects/action_phases.py）のテスト。"""
import pandas as pd
import pytest

from objects import action_phases
from tests.fakes.intersection import load_phases_df, load_symmetry_phase_map


class TestResolveNumActionPhases:
    def test_null_uses_all_phases(self):
        info = {'3-road': None, '4-road': None, '5-road': None}
        assert action_phases.resolveNumActionPhases(info, num_roads=4, num_max_phases=17) == 17

    def test_missing_key_uses_all_phases(self):
        # 以前の config.yaml（action_phases がない）でも動く
        assert action_phases.resolveNumActionPhases(None, num_roads=4, num_max_phases=17) == 17
        assert action_phases.resolveNumActionPhases({}, num_roads=4, num_max_phases=17) == 17

    def test_value_for_the_road_count_is_used(self):
        info = {'3-road': None, '4-road': 4, '5-road': None}
        assert action_phases.resolveNumActionPhases(info, num_roads=4, num_max_phases=17) == 4
        assert action_phases.resolveNumActionPhases(info, num_roads=3, num_max_phases=4) == 4

    @pytest.mark.parametrize('value', [0, -1, 18])
    def test_out_of_range_raises(self, value):
        with pytest.raises(ValueError):
            action_phases.resolveNumActionPhases({'4-road': value}, num_roads=4, num_max_phases=17)


class TestSelectActivePhases:
    def test_only_active_phases_up_to_n(self):
        assert action_phases.selectActivePhases(load_phases_df(4), 4) == [1, 2, 3, 4]

    def test_all_phases_when_n_is_max(self):
        assert action_phases.selectActivePhases(load_phases_df(4), 17) == list(range(1, 18))

    def test_inactive_phases_are_skipped(self):
        phases_df = pd.DataFrame({'id': [1, 2, 3, 4], 'active_flg': [1, 0, 1, 1]})
        assert action_phases.selectActivePhases(phases_df, 3) == [1, 3]

    def test_no_active_phase_raises(self):
        phases_df = pd.DataFrame({'id': [1, 2], 'active_flg': [0, 0]})
        with pytest.raises(ValueError):
            action_phases.selectActivePhases(phases_df, 2)


class TestCheckSymmetryClosed:
    @pytest.mark.parametrize('num_action_phases', [2, 4, 8, 12, 16, 17])
    def test_closed_sets_pass(self, num_action_phases):
        # 十字路のフェーズは 1↔2，3↔4 の組と，5〜8 などの 4 つずつで回転に閉じている（17 は自分自身に移る）
        action_phases.checkSymmetryClosed(load_symmetry_phase_map(4), num_action_phases)

    @pytest.mark.parametrize('num_action_phases', [1, 3, 5])
    def test_not_closed_raises(self, num_action_phases):
        with pytest.raises(ValueError):
            action_phases.checkSymmetryClosed(load_symmetry_phase_map(4), num_action_phases)
