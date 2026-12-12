"""objects/rewards.py の報酬関数の仕様テスト。

LocalAgent を通した今の出力は test_reward.py（特性テスト）で固定している。
ここでは関数の性質（「全車両が待っていれば -1」など）を書く。新しい報酬はここにテストから書く。
"""
import numpy as np
import pandas as pd

from objects import rewards


def vehicles(route_id, wait_flg, position_2=None, speed=None):
    num_vehs = len(route_id)
    return pd.DataFrame({
        'route_id': route_id,
        'position_2': position_2 if position_2 is not None else [0.0] * num_vehs,
        'wait_flg': wait_flg,
        'speed': speed if speed is not None else [0.0] * num_vehs,
    })


# --- ボーナス ---

def test_movement_bonus_applies_only_to_moving_vehicles_on_bonus_routes():
    vehicles_df = vehicles(route_id=[1, 1, 2, 3], wait_flg=[False, True, False, False])

    bonus_array = rewards.movement_bonus_array(vehicles_df, bonus_route_list=[1, 2], movement_bonus=0.3)

    np.testing.assert_allclose(bonus_array, [1.3, 1.0, 1.3, 1.0])


def test_spillback_bonus_applies_to_all_vehicles_on_spillback_road():
    np.testing.assert_allclose(rewards.spillback_bonus_array(2, spillback_flg=False, spillback_bonus=0.2), [1.0, 1.0])
    np.testing.assert_allclose(rewards.spillback_bonus_array(2, spillback_flg=True, spillback_bonus=0.2), [1.2, 1.2])
