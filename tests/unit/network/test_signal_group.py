"""SignalGroup が信号の予定から Vissim に出す色を決める処理のテスト。

赤から青に変わるときは，最初の 1 ステップを赤にする（全赤の時間を入れる）。
"""
from collections import deque

from objects.signal_controllers import SignalGroup
from objects.simulator_port import FakeAdapter
from tests.fakes.stubs import StubObject

R = SignalGroup.RED
G = SignalGroup.GREEN


class FakeSignalGroupCom:
    def __init__(self):
        self.signal_states = []

    def SetAttValue(self, attribute, value):
        assert attribute == 'SigState'
        self.signal_states.append(value)


def make_signal_group(maxlen):
    """コンストラクタを通さずに，予定と記録だけを持つ SignalGroup を作る。"""
    signal_group = SignalGroup.__new__(SignalGroup)
    signal_group.record_list = []
    signal_group.future_signal_colors = deque(maxlen=maxlen)
    signal_group.last_requested_signal_color = None
    signal_group.com = FakeSignalGroupCom()
    signal_group.network = StubObject(
        current_time=0,
        vissim=StubObject(simulator_port=FakeAdapter()),
    )
    return signal_group


def output_colors(signal_group):
    return ''.join(record['value'] for record in signal_group.record_list)


def test_one_step_at_a_time_inserts_one_red_step_before_green():
    # SCOOT は毎ステップ 1 つずつ予定を渡し，すぐに Vissim へ出す（予定の deque の長さは 2）
    signal_group = make_signal_group(maxlen=2)
    for signal_color in [R, R, G, G, G, R, G, G]:
        signal_group.setSignalColors([signal_color])
        signal_group.setNextPhaseToVissim()

    assert output_colors(signal_group) == 'RRRGGRRG'
    assert signal_group.com.signal_states == [R, G, R, G]


def test_plan_at_once_keeps_current_output():
    # MPC / DRL は予定をまとめて渡す。今の出力を特性として固定する
    # （記録が空のときの最初の予定では，赤から青への切り替えに赤を入れない）
    signal_group = make_signal_group(maxlen=32)
    plan = [R, R, G, G, G, R, G, G]
    signal_group.setSignalColors(plan)
    for _ in plan:
        signal_group.setNextPhaseToVissim()

    assert output_colors(signal_group) == 'RRGGGRGG'

    # 2 回目以降の予定では，前の予定の最後の色から続けて判定する
    signal_group.setSignalColors([R, G, G])
    signal_group.setSignalColors([G, R, G])
    for _ in range(6):
        signal_group.setNextPhaseToVissim()

    assert output_colors(signal_group)[8:] == 'RRGGRR'
