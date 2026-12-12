"""報酬の計算（LocalAgent・Vissim に依存しない関数）。

LocalAgent は道路や計測器から値を集めてここに渡すだけにする。
新しい報酬はここに関数として足し，tests/unit/agents/test_reward_functions.py でテストから書く。

足し算の順序は LocalAgent にあったときのまま変えていない（浮動小数点数の結果を変えないため）。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class PassCount:
    """交差点の計測器 1 つで数えた，直近 duration_steps ステップの通過台数。"""
    road_id: int
    route_id: int | None
    num_vehs: float


@dataclass(frozen=True)
class WaitingVehiclesParams:
    """waiting_vehicles 報酬のボーナス（config.yaml の drl.reward.waiting_vehicles.bonus）。"""
    pass_bonus: float
    movement_bonus: float
    spillback_bonus: float


# --- waiting_vehicles ---

def get_bonus_route_list_map(phase_map: dict, previous_action, num_roads: int) -> dict[int, list[int]]:
    """直前の行動（フェーズ）で青になる進路を，道路ごとにまとめる。

    信号グループ ID は (道路 ID - 1) * (道路数 - 1) + 進路 ID の並び。直前の行動がなければ空。
    """
    bonus_route_list_map = {road_id: [] for road_id in range(1, num_roads + 1)}
    if previous_action is None:
        return bonus_route_list_map

    for signal_group_id in phase_map[previous_action]:
        road_id = (signal_group_id - 1) // (num_roads - 1) + 1
        route_id = (signal_group_id - 1) % (num_roads - 1) + 1
        bonus_route_list_map[road_id].append(route_id)
    return bonus_route_list_map


def exponential_weight_array(position_2: np.ndarray, half_life: float) -> np.ndarray:
    """停止線からの距離 position_2 に対する重み。half_life [m] で 1/2 になる。"""
    decay_constant = np.log(2) / half_life
    return np.exp(-decay_constant * position_2)


def movement_bonus_array(vehicles_df: pd.DataFrame, bonus_route_list: list, movement_bonus: float) -> np.ndarray:
    """ボーナス対象の進路を走っていて，待っていない車両に (1 + movement_bonus) を掛ける。"""
    bonus_array = np.ones(vehicles_df.shape[0])
    mask = np.isin(vehicles_df['route_id'].to_numpy(), bonus_route_list) & (~vehicles_df['wait_flg'].to_numpy())
    bonus_array[mask] += movement_bonus
    return bonus_array


def spillback_bonus_array(num_vehs: int, spillback_flg: bool, spillback_bonus: float) -> np.ndarray:
    """延伸（spillback）中の道路では，全車両に (1 + spillback_bonus) を掛ける。"""
    bonus_array = np.ones(num_vehs)
    if spillback_flg:
        bonus_array += spillback_bonus
    return bonus_array


def waiting_vehicles_reward(
    vehicles_df_map: dict,
    pass_counts: list[PassCount],
    bonus_route_list_map: dict[int, list[int]],
    spillback_flg_map: dict[int, bool],
    params: WaitingVehiclesParams,
    half_life_map: dict[int, float] | None = None,
) -> float:
    """(待っていない車両) - (待っている車両) + (通過した車両) を，重みとボーナスを掛けた台数で割ったもの。

    - vehicles_df_map: {(道路 ID, 車線 ID): 車両の DataFrame}。列 route_id, position_2, wait_flg を使う。
    - half_life_map: 道路ごとの重みの半減距離。None なら重みは 1。
    - 車両も通過もなければ 0。スケーリング前の値を返す。
    """
    reward = 0
    num_vehs = 0

    # the number of waiting and not-waiting vehicles
    for (road_id, _), vehicles_df in vehicles_df_map.items():
        if vehicles_df.shape[0] == 0:
            continue

        if half_life_map is not None:
            weight_array = exponential_weight_array(vehicles_df['position_2'].to_numpy(), half_life_map[road_id])
        else:
            weight_array = np.ones(vehicles_df.shape[0])

        weight_bonus_array = (
            weight_array
            * movement_bonus_array(vehicles_df, bonus_route_list_map[road_id], params.movement_bonus)
            * spillback_bonus_array(vehicles_df.shape[0], spillback_flg_map[road_id], params.spillback_bonus)
        )

        num_vehs += (weight_bonus_array).sum()
        reward += np.dot(
            np.where(vehicles_df['wait_flg'].to_numpy(), -1.0, 1.0),
            weight_bonus_array
        )

    # the number of passing vehicles
    for pass_count in pass_counts:
        bonus = 1 + params.pass_bonus

        if pass_count.route_id in bonus_route_list_map[pass_count.road_id]:
            bonus *= (1 + params.movement_bonus)

        if spillback_flg_map[pass_count.road_id]:
            bonus *= (1 + params.spillback_bonus)

        reward += pass_count.num_vehs * bonus
        num_vehs += pass_count.num_vehs * bonus

    return reward / num_vehs if num_vehs > 0 else 0


def waiting_vehicles_reward_center(num_roads: int) -> float:
    """スケーラの中心。(3 - 道路数) / (道路数 - 1)。十字路なら -1/3。"""
    return (3 - num_roads) / (num_roads - 1)


def tanh_scale(reward: float, alpha: float, center: float) -> float:
    """tanh(alpha * (reward - center))。float32 で計算する。"""
    return torch.tanh(torch.tensor(alpha * (reward - center), dtype=torch.float32)).item()


def tanh_linear_scale(reward: float, alpha: float, center: float) -> float:
    """center より下は tanh_scale，上は alpha * (reward - center)。float32 で計算する。"""
    if reward < center:
        return tanh_scale(reward, alpha, center)
    return torch.tensor(alpha * (reward - center), dtype=torch.float32).item()


# --- speedy_vehicles ---

def speedy_vehicles_reward(
    vehicles_df_map: dict,
    max_speed_map: dict[int, float],
    pass_counts: list[PassCount],
    speed_threshold: float,
) -> float:
    """(速い車両) - (遅い車両) + (通過した車両) を台数で割ったもの。

    速度が speed_threshold * 道路の最高速度 以下なら遅い車両。車両も通過もなければ 0。
    """
    reward = 0
    num_vehs = 0
    for (road_id, _), vehicles_df in vehicles_df_map.items():
        if vehicles_df.shape[0] == 0:
            continue

        v_max = max_speed_map[road_id]
        for _, vehicle_row in vehicles_df.iterrows():
            if vehicle_row['speed'] <= speed_threshold * v_max:
                reward -= 1
            else:
                reward += 1

        num_vehs += vehicles_df.shape[0]

    for pass_count in pass_counts:
        reward += pass_count.num_vehs
        num_vehs += pass_count.num_vehs

    return reward / num_vehs if num_vehs > 0 else 0


# --- space ---

def space_reward(length_map: dict[int, float], max_queue_map: dict[int, float], num_roads: int) -> float:
    """道路ごとに空いている長さの割合を -5〜5 にして足したもの。"""
    reward = 0
    for road_order_id in range(1, num_roads + 1):
        length = length_map[road_order_id]
        space = ((length - max_queue_map[road_order_id]) / length) * 10 - 5  # -5〜5に正規化
        reward += space
    return reward


# --- throughput ---

def throughput_reward(pass_counts: list[PassCount], duration_steps: int) -> float:
    """直近 duration_steps ステップの通過台数を，1 ステップあたりにしたもの [veh/step]。"""
    reward = 0
    for pass_count in pass_counts:
        reward += pass_count.num_vehs
    return reward / duration_steps
