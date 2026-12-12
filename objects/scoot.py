"""SCOOT の計算（ScootController・Vissim に依存しない関数）。

公開文献に沿って SCOOT を再現したもの（SCOOT 本体は商用製品で，細部は公開されていない）。
    Hunt et al. (1981) SCOOT - a traffic responsive method of coordinating signals. TRRL LR 1014.
    Robertson & Bretherton (1991) Optimizing networks of traffic signals in real time - the SCOOT method.
        IEEE Trans. Vehicular Technology 40(1).

使う情報は，流入道路の上流端の感知器で数えた台数だけ。
    1. 周期流入パターン（cyclic flow profile）: サイクル内の位置ごとの到着台数を指数平滑したもの
    2. 停止線への到着の予測: 走行時間ぶんずらし，Robertson の分散モデルでかたまりをならす
    3. 待ち行列モデル: 赤で伸び，青で飽和交通流率ずつ減る。ここから遅れ・停止回数を出す
    4. 3 つの最適化器
        Split : ステージが切り替わる前に，切り替えを早める・そのまま・遅らせるのうち，
                その切り替えで青の長さが変わる移動の飽和度の最大値が最も小さいものを選ぶ
        Offset: 1 サイクルに 1 回，交差点の信号を早める・そのまま・遅らせるのうち，
                流入リンクと下流の交差点の流入リンクの PI（遅れ + 停止回数の重み付き和）が最も小さいものを選ぶ
        Cycle : 一定時間ごとに，地域の中で最も混んでいる交差点の飽和度が目標以下になる，
                最も短いサイクル長を選ぶ

時間の単位はすべてステップ（time_step 秒），交通量は台/ステップ。
テストは tests/unit/controllers/test_scoot.py。
"""
from collections.abc import Callable, Sequence
import math

import numpy as np

# Offset 最適化で同じ PI とみなす差
PI_TOLERANCE = 1e-9


# --- 信号の時間割 ---

def step_phases(stage_phase_ids: Sequence[int], stage_steps: Sequence[int]) -> list[int]:
    """ステージの並びと長さから，サイクル内のステップごとのフェーズ ID を作る。"""
    phases = []
    for phase_id, steps in zip(stage_phase_ids, stage_steps):
        phases.extend([phase_id] * int(steps))
    return phases


def green_vector(phases: Sequence[int], signal_group_id: int, phase_map: dict[int, list[int]],
                 red_steps: int) -> np.ndarray:
    """信号グループが実際に青になるステップ（サイクルの周期で考える）。

    SignalGroup.setSignalColors と同じく，赤から青に変わるときは最初の red_steps ステップを赤にする。
    """
    in_phase = np.array([signal_group_id in phase_map[phase_id] for phase_id in phases], dtype=bool)
    green = in_phase.copy()
    num_steps = len(phases)
    for step in range(num_steps):
        if not in_phase[step] or in_phase[step - 1]:
            continue
        # 赤 → 青の切り替わり
        for offset in range(red_steps):
            if not in_phase[(step + offset) % num_steps]:
                break
            green[(step + offset) % num_steps] = False
    return green


# --- 計測と予測 ---

def smoothing_weight(alpha: float, num_samples: int) -> float:
    """周期流入パターンを更新するときの新しい値の重み。

    たまっているサンプルが少ない間は単純平均（1 / (n + 1)），十分たまったら指数平滑の alpha にする。
    """
    return max(alpha, 1.0 / (num_samples + 1))


def predict_stop_line_arrivals(profile: np.ndarray, travel_steps: int, dispersion_alpha: float,
                               dispersion_beta: float) -> np.ndarray:
    """感知器の周期流入パターンから，停止線への到着パターンを予測する（Robertson の分散モデル）。

        q'(t) = F q(t - βT) + (1 - F) q'(t - 1),  F = 1 / (1 + α β T)

    T は感知器から停止線までの走行時間。パターンは周期的なので，定常になるまでサイクルを回す。
    dispersion_alpha = 0 なら，βT だけずらすだけになる。
    """
    profile = np.asarray(profile, dtype=float)
    num_steps = len(profile)
    lag = int(round(dispersion_beta * travel_steps))
    factor = 1.0 / (1.0 + dispersion_alpha * dispersion_beta * travel_steps)
    shifted = np.roll(profile, lag)
    if factor >= 1.0:
        return shifted

    arrivals = np.full(num_steps, shifted.mean())
    for _ in range(200):
        previous = arrivals.copy()
        for step in range(num_steps):
            arrivals[step] = factor * shifted[step] + (1.0 - factor) * arrivals[step - 1]
        if np.max(np.abs(arrivals - previous)) < 1e-12:
            break
    return arrivals


# --- 飽和度 ---

def movement_saturation_flows(lane_groups: Sequence[dict], turn_ratios: dict[int, float],
                              saturation_flow_per_lane: float) -> dict[int, float]:
    """進路（route_id）ごとの飽和交通流率。

    lane_groups は停止線での車線のまとまり（[{'routes': [1, 2], 'lanes': 1}, ...]）。
    いくつかの進路が同じ車線を使うときは，右左折率の割合で分け合う。
    """
    flows = {}
    for lane_group in lane_groups:
        routes = list(lane_group['routes'])
        total_ratio = sum(turn_ratios[route_id] for route_id in routes)
        capacity = lane_group['lanes'] * saturation_flow_per_lane
        for route_id in routes:
            share = turn_ratios[route_id] / total_ratio if total_ratio > 0 else 1.0 / len(routes)
            flows[route_id] = capacity * share

    missing = set(turn_ratios) - set(flows)
    if missing:
        raise ValueError(f"lane_groups does not cover routes: {sorted(missing)}")
    return flows


def degree_of_saturation(demand: float, saturation_flow: float, green_steps: float) -> float:
    """飽和度 = 1 サイクルの需要 ÷ 1 サイクルの青で流せる台数。"""
    if demand <= 0.0:
        return 0.0
    capacity = saturation_flow * green_steps
    if capacity <= 0.0:
        return math.inf
    return demand / capacity


def max_degree_of_saturation(stage_phase_ids: Sequence[int], stage_steps: Sequence[int],
                             phase_map: dict[int, list[int]], movements: Sequence[dict], red_steps: int) -> float:
    """交差点のすべての移動の飽和度の最大値。

    movements は [{'signal_group_id', 'demand'（台/サイクル）, 'saturation_flow'（台/ステップ）}, ...]。
    """
    phases = step_phases(stage_phase_ids, stage_steps)
    max_dos = 0.0
    for movement in movements:
        green_steps = int(green_vector(phases, movement['signal_group_id'], phase_map, red_steps).sum())
        max_dos = max(max_dos, degree_of_saturation(movement['demand'], movement['saturation_flow'], green_steps))
    return max_dos


# --- Split 最適化 ---

def choose_split_change(stage_phase_ids: Sequence[int], stage_steps: Sequence[int], stage_index: int,
                        change_steps: int, min_steps: int, min_current_steps: int,
                        phase_map: dict[int, list[int]], movements: Sequence[dict], red_steps: int) -> int:
    """ステージ stage_index と次のステージの切り替えを何ステップ遅らせるか（負なら早める）。

    候補は -change_steps, 0, +change_steps。サイクル長は変えない（今のステージ +δ，次のステージ -δ）。
    比べるのは，2 つのステージのどちらか一方だけで青になる移動（切り替えで青の長さが変わる移動）の
    飽和度の最大値。最も小さい候補を選び，同じなら変えない方を選ぶ。
    min_current_steps は今のステージがすでに使ったステップ数（これより短くはできない）。
    """
    next_index = stage_index + 1
    current_groups = set(phase_map[stage_phase_ids[stage_index]])
    next_groups = set(phase_map[stage_phase_ids[next_index]])
    affected = current_groups ^ next_groups
    movements = [movement for movement in movements if movement['signal_group_id'] in affected]
    if not movements:
        return 0

    best_delta, best_dos = 0, None
    for delta in sorted((0, -change_steps, change_steps), key=abs):
        steps = list(stage_steps)
        steps[stage_index] += delta
        steps[next_index] -= delta
        if steps[stage_index] < max(min_steps, min_current_steps) or steps[next_index] < min_steps:
            continue

        dos = max_degree_of_saturation(stage_phase_ids, steps, phase_map, movements, red_steps)
        if best_dos is None or dos < best_dos - PI_TOLERANCE:
            best_delta, best_dos = delta, dos
    return best_delta


# --- Offset 最適化 ---

def queue_simulation(arrivals: np.ndarray, green: np.ndarray, saturation_flow: float,
                     num_cycles: int = 10) -> dict[str, float]:
    """周期的な到着と信号で待ち行列を回し，最後の 1 サイクルの遅れ（台・ステップ）と停止回数を返す。"""
    arrivals = np.asarray(arrivals, dtype=float)
    queue = 0.0
    delay, stops = 0.0, 0.0
    for _ in range(num_cycles):
        delay, stops = 0.0, 0.0
        for step in range(len(arrivals)):
            if not green[step] or queue > 0.0:
                stops += arrivals[step]
            capacity = saturation_flow if green[step] else 0.0
            queue = max(0.0, queue + arrivals[step] - capacity)
            delay += queue
    return {'delay': delay, 'stops': stops}


def performance_index(arrivals: np.ndarray, green: np.ndarray, saturation_flow: float,
                      stop_weight_steps: float) -> float:
    """PI = 遅れ（台・ステップ）+ stop_weight_steps × 停止回数。"""
    result = queue_simulation(arrivals, green, saturation_flow)
    return result['delay'] + stop_weight_steps * result['stops']


def choose_offset_change(candidates: Sequence[int], own_links: Sequence[dict], downstream_links: Sequence[dict],
                         stop_weight_steps: float) -> int:
    """交差点の信号を何ステップ遅らせるか（負なら早める）。

    links は [{'arrivals'（停止線への到着，各交差点のサイクル位置），'green', 'saturation_flow'}, ...]。
    信号を k 遅らせると，自分の流入リンクの到着は自分のサイクル位置で k 早く見え，
    下流の交差点の流入リンクの到着は k 遅れる。PI の和が最も小さい候補を選び，同じなら変えない方を選ぶ。
    """
    best_delta, best_pi = None, None
    for delta in sorted(candidates, key=abs):
        total = 0.0
        for link in own_links:
            total += performance_index(np.roll(link['arrivals'], -delta), link['green'], link['saturation_flow'], stop_weight_steps)
        for link in downstream_links:
            total += performance_index(np.roll(link['arrivals'], delta), link['green'], link['saturation_flow'], stop_weight_steps)

        if best_pi is None or total < best_pi - PI_TOLERANCE:
            best_delta, best_pi = delta, total
    return best_delta


# --- Cycle 最適化 ---

def cycle_change_steps(cycle_steps: int, table: Sequence[dict]) -> int:
    """サイクル長に応じた 1 回の変更幅。table は [{'max_cycle': 32, 'steps': 2}, ..., {'max_cycle': None, 'steps': 8}]。"""
    for row in table:
        if row['max_cycle'] is None or cycle_steps <= row['max_cycle']:
            return int(row['steps'])
    raise ValueError(f"cycle_change table does not cover cycle {cycle_steps}")


def choose_cycle(candidates: Sequence[int], max_dos_of: Callable[[int], float], target_saturation: float) -> int:
    """飽和度の最大値が目標以下になる最も短いサイクル長。どれも満たさなければ最も長いもの。"""
    candidates = sorted(set(candidates))
    for cycle in candidates:
        if max_dos_of(cycle) <= target_saturation:
            return cycle
    return candidates[-1]


def scale_stage_steps(stage_steps: Sequence[int], new_cycle: int, min_steps: int) -> list[int]:
    """ステージの長さの比を保ったままサイクル長を new_cycle にする（各ステージは min_steps 以上）。"""
    num_stages = len(stage_steps)
    if new_cycle < num_stages * min_steps:
        raise ValueError(f"cycle {new_cycle} is shorter than {num_stages} stages x {min_steps} steps")

    # 最小に満たないステージを最小に固定し，残りを比例配分する
    fixed = set()
    while True:
        free_total = sum(stage_steps[index] for index in range(num_stages) if index not in fixed)
        free_cycle = new_cycle - min_steps * len(fixed)
        targets = [
            float(min_steps) if index in fixed else stage_steps[index] * free_cycle / free_total
            for index in range(num_stages)
        ]
        newly_fixed = {index for index in range(num_stages) if index not in fixed and targets[index] < min_steps}
        if not newly_fixed:
            break
        fixed |= newly_fixed

    # 端数は大きい順に配る（同じなら前のステージから）
    scaled = [int(math.floor(target)) for target in targets]
    order = sorted(range(num_stages), key=lambda index: (-(targets[index] - scaled[index]), index))
    for index in order[:new_cycle - sum(scaled)]:
        scaled[index] += 1
    return scaled


def resample_profile(profile: np.ndarray, new_length: int) -> np.ndarray:
    """サイクル長が変わったとき，周期流入パターンをサイクル内の位置の比で引き延ばす・縮める。"""
    profile = np.asarray(profile, dtype=float)
    old_length = len(profile)
    indices = [int(index * old_length // new_length) for index in range(new_length)]
    return profile[indices].copy()


# --- 地域 ---

def find_regions(adjacency: dict[int, set[int]]) -> list[list[int]]:
    """信号でつながった交差点のまとまり（向きは考えない連結成分）。"""
    neighbors = {node: set(adjacent) for node, adjacent in adjacency.items()}
    for node, adjacent in adjacency.items():
        for other in adjacent:
            neighbors.setdefault(other, set()).add(node)

    regions, visited = [], set()
    for start in sorted(neighbors):
        if start in visited:
            continue
        region, stack = [], [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            region.append(node)
            for other in neighbors[node]:
                if other not in visited:
                    visited.add(other)
                    stack.append(other)
        regions.append(sorted(region))
    return regions
