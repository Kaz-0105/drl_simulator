"""DRL の行動（出力層）に使うフェーズを決める計算。

`controller.drl.action_phases.<道路数>-road` に N を書くと，phases_<道路数>.csv の id が 1〜N の
フェーズだけを行動にする（MPC・Max-Pressure の `phases` と同じ選び方）。null なら全フェーズ。
状態量（前のフェーズの one-hot）は全フェーズ分のまま変えない。
"""


def resolveNumActionPhases(action_phases_info, num_roads, num_max_phases):
    """行動に使うフェーズ数を返す。設定がなければ全フェーズ（num_max_phases）。"""
    value = (action_phases_info or {}).get(f"{num_roads}-road")
    if value is None:
        return num_max_phases

    value = int(value)
    if not 1 <= value <= num_max_phases:
        raise ValueError(f"action_phases の {num_roads}-road は 1〜{num_max_phases} にする（{value} になっている）")
    return value


def selectActivePhases(phases_df, num_action_phases):
    """active_flg が 1 で id が num_action_phases 以下のフェーズの id のリスト。"""
    active_phase_list = [
        int(row['id'])
        for _, row in phases_df.iterrows()
        if row['active_flg'] == 1 and int(row['id']) <= num_action_phases
    ]
    if not active_phase_list:
        raise ValueError(f"id が 1〜{num_action_phases} の有効なフェーズがない")
    return active_phase_list


def checkSymmetryClosed(symmetry_phase_map, num_action_phases):
    """データ拡張で回転したフェーズが 1〜num_action_phases に収まるか確かめる。"""
    for phase_id in range(1, num_action_phases + 1):
        for symmetry_type, symmetry_phase_id in symmetry_phase_map[phase_id].items():
            if symmetry_phase_id > num_action_phases:
                raise ValueError(
                    f"フェーズ {phase_id} を回転（type {symmetry_type}）するとフェーズ {symmetry_phase_id} になり，"
                    f"action_phases（{num_action_phases}）の外に出る。データ拡張を使うなら回転で閉じた数にする"
                )
