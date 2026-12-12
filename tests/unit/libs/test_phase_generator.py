"""フェーズの生成（libs/phase_generator.py）の仕様テスト。

フェーズは次の 2 条件を満たす信号グループの組:
    1) すべての流出路が使われる（効率性条件）
    2) 青信号の経路同士が交差しない（安全性条件。合流も交差に数える）
信号グループ ID は (道路の order - 1) * (道路数 - 1) + 進路 ID。進路 ID 1 が左折（左側通行）。
"""
import itertools

import pandas as pd
import pytest

from libs.phase_generator import generate_phases, is_crossing, movement_of_signal_group, phases_to_df
from objects.max_pressure import movement_of_signal_group as mp_movement_of_signal_group
from objects.max_pressure import output_road_order
from tests.fakes.intersection import PHASES_DIR


def load_phase_set(num_roads):
    df = pd.read_csv(PHASES_DIR / f"phases_{num_roads}.csv", index_col=False)
    columns = [f"signal_group{order}" for order in range(1, num_roads + 1)]
    return {tuple(sorted(int(row[column]) for column in columns)) for _, row in df.iterrows()}


# --- movement_of_signal_group ---

@pytest.mark.parametrize('num_roads', [3, 4, 5])
def test_movement_of_signal_group_matches_max_pressure_numbering(num_roads):
    for signal_group_id in range(1, num_roads * (num_roads - 1) + 1):
        input_order, route_id = mp_movement_of_signal_group(signal_group_id, num_roads)
        expected = (input_order, output_road_order(input_order, route_id, num_roads))
        assert movement_of_signal_group(signal_group_id, num_roads) == expected


# --- is_crossing（十字路。道路 order 1〜4，進路 1: 左折，2: 直進，3: 右折）---

def test_crossing_straights_from_adjacent_roads_cross():
    assert is_crossing((1, 3), (2, 4), 4)


def test_opposite_straights_do_not_cross():
    assert not is_crossing((1, 3), (3, 1), 4)


def test_opposite_right_turns_do_not_cross_in_left_hand_traffic():
    # 対向する右折同士は互いの前を通るので交差しない
    assert not is_crossing((1, 4), (3, 2), 4)


def test_right_turn_crosses_opposite_straight():
    assert is_crossing((1, 4), (3, 1), 4)


def test_merging_into_same_output_counts_as_crossing():
    # 道路 1 の直進と道路 2 の左折はどちらも道路 3 へ流出する
    assert is_crossing((1, 3), (2, 3), 4)


def test_movements_from_same_input_do_not_cross():
    assert not is_crossing((1, 2), (1, 4), 4)


# --- generate_phases ---

@pytest.mark.parametrize('num_roads, num_phases', [(3, 4), (4, 17)])
def test_generate_phases_reproduces_existing_csv(num_roads, num_phases):
    phases = generate_phases(num_roads)
    assert len(phases) == num_phases
    assert set(phases) == load_phase_set(num_roads)


@pytest.mark.parametrize('num_roads', [3, 4, 5])
def test_every_phase_uses_each_output_once_without_crossing(num_roads):
    for phase in generate_phases(num_roads):
        movements = [movement_of_signal_group(signal_group_id, num_roads) for signal_group_id in phase]
        assert sorted(output for _, output in movements) == list(range(1, num_roads + 1))
        assert not any(is_crossing(m1, m2, num_roads) for m1, m2 in itertools.combinations(movements, 2))


def test_generate_phases_for_five_roads():
    assert len(generate_phases(5)) == 76


def test_phases_5_csv_matches_generator():
    assert load_phase_set(5) == set(generate_phases(5))


# --- phases_to_df ---

def test_phases_to_df_has_same_columns_as_phases_4_csv():
    df = phases_to_df(generate_phases(4), 4)
    expected_columns = list(pd.read_csv(PHASES_DIR / 'phases_4.csv', index_col=False).columns)
    assert list(df.columns) == expected_columns
    assert list(df['id']) == list(range(1, 18))
    assert (df['active_flg'] == 1).all()


# --- config/meta/phases/phases_<道路数>.csv ---

@pytest.mark.parametrize('num_roads', [3, 4, 5])
def test_phases_csv_has_active_flg(num_roads):
    # DRL（objects/master_agents.py）は active_flg が 1 のフェーズだけを使う
    df = pd.read_csv(PHASES_DIR / f"phases_{num_roads}.csv", index_col=False)
    assert 'active_flg' in df.columns
    assert set(df['active_flg']) <= {0, 1}
