"""E. 制御の振る舞い: 2 手法のフェーズの種類ごとの選択割合・流出率・報酬。

methods の 1 つ目を基準，2 つ目を比べる手法とする。
metrics の 1 つ目（なければ queue_avg）で，比べる手法が基準より悪いシナリオ（レイアウト × 流入 × 交差点）を選び，
そのシナリオだけ（group: worse）などで集計できる。
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.registry import Panel, PlotBase, registerPlot

SCENARIO = ['layout', 'inflow', 'intersection']
PANELS = [   # (value の種類, 図の題)
    ('phase', 'Phase Selection Ratio'),
    ('outflow_rate', 'Phase-Specific Outflow Rate'),
    ('reward', 'Phase-Specific Average Reward'),
]


@registerPlot('e_phase_outflow')
class PhaseOutflowPlot(PlotBase):
    category = 'E'
    requires = 'time_series'
    also_requires = 'summary'    # 悪化したシナリオを選ぶのに要約値も読む
    scales = None
    options = {
        'start_time': 0,         # この時刻 [s] より後を使う
        'worse': {'rate': 10},   # 悪化の条件。rate: 基準に対する増加率 [%] 以上，absolute: 値がこれ以上（省略可）
        'rows': [                # 集計の組み合わせ。value: phase / outflow_rate / reward，
            {'value': 'phase', 'group': 'worse'},          # group: all / worse / not_worse / specific
            {'value': 'outflow_rate', 'group': 'worse'},
            {'value': 'reward', 'group': 'worse'},
        ],
        'specific': {},          # group: specific のシナリオ（{layout, inflow, intersection} の一部でもよい）
    }

    def prepare(self, inputs, spec):
        series = inputs.series.copy()
        if 'road' in series:
            series = series[series['road'].isna()]
        series = series[series['time'] > spec.options['start_time']]
        worse = self._worseScenarios(inputs.values, series, spec)

        outputs = []
        for row_index, row in enumerate(spec.options['rows']):
            kind = row.get('value', 'phase')
            group = row.get('group', 'all')
            selected = self._selectGroup(series, group, worse, spec.options.get('specific', {}))
            base = {'row': row_index, 'value_type': kind, 'group': group}
            for method, data in selected.groupby('method', observed=True):
                num_scenarios = data[SCENARIO].drop_duplicates().shape[0]
                outputs += [
                    {**base, 'method': method, 'phase_type': phase_type, 'value': value, 'num_scenarios': num_scenarios}
                    for phase_type, value in _phaseValues(data, kind)
                ]
            if not len(selected):
                outputs += [
                    {**base, 'method': m.name, 'phase_type': 'Total', 'value': float('nan'), 'num_scenarios': 0}
                    for m in spec.methods
                ]
        return pd.DataFrame(outputs)

    @staticmethod
    def _worseScenarios(values, series, spec) -> set:
        """2 つ目の手法が 1 つ目より悪いシナリオ（layout, inflow, intersection）の集合。"""
        base_name, candidate_name = [m.name for m in spec.methods[:2]]   # 手法が 2 つないとここで止まる
        metric = spec.metrics[0] if spec.metrics else 'queue_avg'
        summary = values if values is not None else pd.DataFrame()
        if metric not in summary and metric in series:
            summary = series   # 要約値がなければ時系列の平均を使う
        if metric not in summary:
            return set()
        means = summary.groupby(['method'] + SCENARIO, observed=True)[metric].mean().unstack('method')
        if not len(means) or base_name not in means or candidate_name not in means:
            return set()
        base = means[base_name]
        candidate = means[candidate_name]
        rate = (candidate - base) / base.abs().replace(0, float('nan')) * 100
        condition = spec.options['worse']
        threshold = condition.get('absolute')
        is_worse = (rate >= condition.get('rate', 10)) & ((threshold is None) | (candidate >= threshold))
        return set(means.index[is_worse])

    @staticmethod
    def _selectGroup(series, group, worse, specific) -> pd.DataFrame:
        if group == 'worse':
            return series[series.set_index(SCENARIO).index.isin(worse)]
        if group == 'not_worse':
            return series[~series.set_index(SCENARIO).index.isin(worse)]
        if group == 'specific':
            return series.merge(pd.DataFrame([specific]), on=[c for c in SCENARIO if c in specific])
        return series

    def panels(self, df, spec):
        return [Panel(name='phase_outflow', data=df)]

    def draw(self, panel, spec):
        df = panel.data
        fig, axes = plt.subplots(1, len(PANELS), figsize=(16, 4))
        for ax, (kind, title) in zip(axes, PANELS):
            data = df[df['value_type'] == kind]
            data = data.assign(method_label=data['method'].astype(str).map(spec.methodLabel))
            sns.barplot(ax=ax, data=data, x='method_label', y='value', hue='phase_type', errorbar=None)
            ax.set_title(title)
            ax.set_xlabel('')
        fig.tight_layout()
        return fig


def _phaseValues(data: pd.DataFrame, kind: str) -> list:
    """1 手法分の時系列から，フェーズの種類ごとの値 [(種類, 値)] を出す。

    phase: その種類だった時刻の割合（分母はフェーズ 0・欠損の時刻も含む）
    outflow_rate: 流出率 [veh/h]（流出台数 / その種類だった時間）。全体（Total）も足す
    それ以外: 報酬の平均
    """
    data = data.copy()
    data['phase_type'] = data['phase'].map(lambda phase: phaseType(phase) if pd.notna(phase) and phase > 0 else None)
    values = []
    for phase_type, part in data.groupby('phase_type', dropna=True):
        if kind == 'phase':
            value = len(part) / len(data)
        elif kind == 'outflow_rate':
            value = _outflowRate(part)
        else:
            value = part['reward'].mean()
        values.append((phase_type, value))
    if kind == 'outflow_rate':
        values.append(('Total', _outflowRate(data)))
    return values


def _outflowRate(data: pd.DataFrame) -> float:
    """流出率 [veh/h]。1 行の時間は time_step [s]。"""
    return data['outflow'].sum() / (len(data) * float(data['time_step'].iloc[0])) * 3600


def phaseType(phase) -> str:
    """フェーズ番号 → 種類（1: Type 1，2〜4: Type 2，5〜8: Type 3，それ以上: Others）。

    TODO: e_phase_share の phaseType と境目が違う（あちらは 1〜2 が Type 1）。どちらが正しいか確かめる。
    """
    if phase == 1:
        return 'Type 1'
    if phase <= 4:
        return 'Type 2'
    if phase <= 8:
        return 'Type 3'
    return 'Others'
