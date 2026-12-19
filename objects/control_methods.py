"""制御手法（simulator.control_method）ごとの違いをまとめた表。

制御手法を足すときは CONTROL_METHODS に 1 行足す。
"""
from dataclasses import dataclass
from typing import Callable


def _drlFutureSteps(config):
    # +1 は現在のフェーズを含むため
    return config.get('drl_info')['duration_steps'] + 1


def _mpcFutureSteps(config):
    mpc_info = config.get('mpc_info')
    return mpc_info['remained_steps'] + mpc_info['utilize_steps']


def _scootFutureSteps(config):
    # ScootController は 1 ステップずつフェーズを渡す
    return 2


def _scootLegacyFutureSteps(config):
    limits = config.get('scoot_legacy_info')['limits']
    return limits['cycle']['max'] - 3 * limits['split']['min']


def _maxPressureFutureSteps(config):
    return config.get('max_pressure_info')['decision_steps'] + 1


@dataclass(frozen=True)
class ControlMethod:
    name: str
    # 信号の予定（SignalController.future_phase_ids / SignalGroup.future_signal_colors）の長さ
    future_steps: Callable
    # エピソードごとに None に戻す制御器の属性。None はリセットに対応していない手法
    intersection_controller_attrs: tuple | None
    signal_controller_controller_attrs: tuple | None
    # 計算時間（calc_time.csv）を記録するか
    records_calc_time: bool


CONTROL_METHODS = {
    method.name: method for method in [
        ControlMethod(
            name='drl',
            future_steps=_drlFutureSteps,
            # master_agent が残っていると MasterAgents がこの交差点を割り当て済みと判定する
            intersection_controller_attrs=('master_agent', 'local_agent'),
            signal_controller_controller_attrs=('local_agent',),
            records_calc_time=True,
        ),
        ControlMethod(
            name='mpc',
            future_steps=_mpcFutureSteps,
            intersection_controller_attrs=('mpc_controller',),
            signal_controller_controller_attrs=('mpc_controller',),
            records_calc_time=True,
        ),
        # 行動クローン。Config では受け付けないが，コードは残す（refactoring-plan.md B-6）
        ControlMethod(
            name='bc',
            future_steps=_drlFutureSteps,
            intersection_controller_attrs=None,
            signal_controller_controller_attrs=None,
            records_calc_time=True,
        ),
        ControlMethod(
            name='scoot',
            future_steps=_scootFutureSteps,
            intersection_controller_attrs=('scoot_controller',),
            signal_controller_controller_attrs=('scoot_controller',),
            records_calc_time=False,
        ),
        ControlMethod(
            name='scoot_legacy',
            future_steps=_scootLegacyFutureSteps,
            intersection_controller_attrs=('scoot_legacy_controller',),
            signal_controller_controller_attrs=('scoot_legacy_controller',),
            records_calc_time=False,
        ),
        ControlMethod(
            name='max_pressure',
            future_steps=_maxPressureFutureSteps,
            intersection_controller_attrs=('max_pressure_controller',),
            signal_controller_controller_attrs=('max_pressure_controller',),
            records_calc_time=False,
        ),
    ]
}


def getControlMethod(name):
    try:
        return CONTROL_METHODS[name]
    except KeyError:
        raise NotImplementedError(f"Not supported control method: {name}") from None


def getFutureSteps(config):
    """信号の予定を何ステップ分持つか（deque の maxlen）。"""
    name = config.get('simulator_info')['control_method']
    return getControlMethod(name).future_steps(config)


def resetControllerAttrs(element, network, scope):
    """element（交差点または信号制御器）が持つ制御器への参照を None に戻す。

    scope: 'intersection' / 'signal_controller'
    """
    name = network.get('control_method')
    if name == 'drl' and network.get('drl_framework') != 'apex':
        raise NotImplementedError(f"Not supported drl_framework: {network.get('drl_framework')}")

    method = getControlMethod(name)
    attrs = getattr(method, f'{scope}_controller_attrs')
    if attrs is None:
        raise NotImplementedError(f"Not supported control_method: {name}")

    for attr in attrs:
        setattr(element, attr, None)
