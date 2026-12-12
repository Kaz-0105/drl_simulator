"""交差点のフェーズ（同時に青にする信号グループの組）を生成する。

フェーズは次の 2 条件を満たす信号グループの組:
    1) すべての流出路が使われる（効率性条件）
    2) 青信号の経路同士が交差しない（安全性条件。合流も交差に数える）
2 つを合わせると「各流出路にちょうど 1 つの経路が入り，経路同士が交わらない組」になる。

交差の判定は，交差点を円とみなして行う。各道路は円周上に流出点と流入点を持ち，
道路の order 順に「流出点, 流入点」と並べる（左側通行）。経路は流入点から流出点への弦で，
2 本の弦が交わるか，流出点が同じ（合流）なら交差とみなす。

信号グループ ID の振り方は objects/max_pressure.py と同じ:
    信号グループ ID = (流入道路の order - 1) * (道路数 - 1) + 進路 ID
    進路 ID = (流出道路の order - 流入道路の order) % 道路数（1 が左折）

生成した CSV を保存する（既存のファイルは --force を付けない限り上書きしない）:
    uv run python -m libs.phase_generator 5
テストは tests/unit/libs/test_phase_generator.py。
"""
import argparse
import itertools
from pathlib import Path

import pandas as pd

PHASES_DIR = Path(__file__).resolve().parents[1] / 'config' / 'meta' / 'phases'


def movement_of_signal_group(signal_group_id: int, num_roads: int) -> tuple[int, int]:
    """信号グループ ID を（流入道路の order, 流出道路の order）に直す。"""
    input_order = (signal_group_id - 1) // (num_roads - 1) + 1
    route_id = (signal_group_id - 1) % (num_roads - 1) + 1
    output_order = (input_order - 1 + route_id) % num_roads + 1
    return input_order, output_order


def _input_point(order: int) -> int:
    return 2 * (order - 1) + 1


def _output_point(order: int) -> int:
    return 2 * (order - 1)


def is_crossing(movement1: tuple[int, int], movement2: tuple[int, int], num_roads: int) -> bool:
    """2 つの経路（流入道路の order, 流出道路の order）が交差するか。合流も交差に数える。"""
    if movement1[1] == movement2[1]:
        return True
    if movement1[0] == movement2[0]:
        return False
    low, high = sorted((_input_point(movement1[0]), _output_point(movement1[1])))
    inside = [low < point < high for point in (_input_point(movement2[0]), _output_point(movement2[1]))]
    return inside[0] != inside[1]


def generate_phases(num_roads: int) -> list[tuple[int, ...]]:
    """条件を満たすフェーズを，信号グループ ID の昇順のタプルで辞書順に返す。"""
    signal_group_ids = range(1, num_roads * (num_roads - 1) + 1)
    movement_map = {signal_group_id: movement_of_signal_group(signal_group_id, num_roads)
                    for signal_group_id in signal_group_ids}

    phases = []
    # 各流出路にちょうど 1 つの経路が入るので，フェーズの信号グループ数は道路数と同じ
    for phase in itertools.combinations(signal_group_ids, num_roads):
        movements = [movement_map[signal_group_id] for signal_group_id in phase]
        if len({output for _, output in movements}) != num_roads:
            continue
        if any(is_crossing(m1, m2, num_roads) for m1, m2 in itertools.combinations(movements, 2)):
            continue
        phases.append(phase)
    return phases


def phases_to_df(phases: list[tuple[int, ...]], num_roads: int) -> pd.DataFrame:
    """phases_<道路数>.csv の形（id, signal_group1.., active_flg）にする。"""
    rows = []
    for phase_id, phase in enumerate(phases, start=1):
        row = {'id': phase_id}
        row.update({f"signal_group{order}": signal_group_id for order, signal_group_id in enumerate(phase, start=1)})
        row['active_flg'] = 1
        rows.append(row)
    return pd.DataFrame(rows, columns=['id', *[f"signal_group{order}" for order in range(1, num_roads + 1)], 'active_flg'])


def main():
    parser = argparse.ArgumentParser(description='フェーズを生成して config/meta/phases/phases_<道路数>.csv に保存する')
    parser.add_argument('num_roads', type=int, help='1 交差点あたりの道路数')
    parser.add_argument('--force', action='store_true', help='既存のファイルを上書きする')
    args = parser.parse_args()

    file_path = PHASES_DIR / f"phases_{args.num_roads}.csv"
    if file_path.exists() and not args.force:
        raise SystemExit(f"{file_path} は既にあります。上書きするなら --force を付けてください。")

    phases_df = phases_to_df(generate_phases(args.num_roads), args.num_roads)
    phases_df.to_csv(file_path, index=False, lineterminator='\n')
    print(f"{len(phases_df)} phases -> {file_path}")


if __name__ == '__main__':
    main()
