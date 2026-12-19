"""D. 空間の違い: 交差点（またはシナリオ）× 手法のヒートマップ。

scale: intersection なら，レイアウト × 流入 × 指標ごとに 1 枚で，行が交差点。
scale: network なら，指標ごとに 1 枚で，行がシナリオ（レイアウト × 流入。交差点の平均）。
列は手法（methods の順）。

value: raw なら指標の値そのもの（悪いほど赤）。
value: change なら baseline の手法に対する変化率 [%]（(手法 - 基準) / 基準 × 100）を，
良くなったほうが青・悪くなったほうが赤になるように 0 を中心にして塗る（指標の良い向きで色を反転する）。
基準の手法は列から外す。1 つの手法・シナリオに複数の結果があるときは平均する。
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.colors import CenteredNorm

from analysis.loaders import readIntersectionNames
from analysis.plots.common import ID_COLUMNS, longValues, presentMethods
from analysis.registry import Panel, PlotBase, registerPlot


@registerPlot('d_heatmap')
class HeatmapPlot(PlotBase):
    category = 'D'
    options = {
        'value': 'raw',          # raw: 値そのもの / change: baseline に対する変化率 [%]
        'baseline': None,        # value: change のときの基準の手法（methods に入れる）
        'limit': None,           # value: change の色の範囲（±limit %）。None ならデータの最大の絶対値
        'cmap': None,            # None なら raw は YlOrRd（悪いほど濃い），change は RdBu（良くなったほうが青）
        'annot': True,           # セルに値を書く
        'digits': 1,
        'rowlabels': 'id',       # scale: intersection の行の名前。id: 交差点番号 / name: intersections.csv の name / [ラベル]
        'ylabel': None,          # None なら intersection は 'Intersection'，network は空
        'row_height': 0.25,      # 1 行あたりの高さ [inch]。行が多くて図の既定の高さに収まらないときだけ縦に伸ばす
    }

    def prepare(self, inputs, spec):
        long = longValues(inputs.values, spec.metrics, spec.scale)
        if spec.scale == 'intersection':
            long['intersection'] = long['intersection'].astype(int)
        if spec.options['value'] == 'raw':
            return long
        if spec.options['value'] != 'change':
            raise ValueError(f"d_heatmap の value は raw か change にしてください: {spec.options['value']}")
        return _changeFromBaseline(long, spec)

    def panels(self, df, spec):
        if spec.scale == 'network':
            return super().panels(df, spec)
        panels = []
        for (layout, inflow), group in df.groupby(['layout', 'inflow'], sort=True):
            for metric in spec.metrics:
                data = group[group['metric'] == metric]
                if not data.empty:
                    context = {'layout': layout, 'inflow': inflow, 'metric': metric}
                    panels.append(Panel(name=f"{layout}/{inflow}/{metric}", data=data, context=context))
        return panels

    def draw(self, panel, spec):
        options = spec.options
        metric = spec.metric(panel.context['metric'])
        methods = presentMethods(panel.data, spec)
        df = panel.data.assign(method=panel.data['method'].astype(str))

        if spec.scale == 'network':
            df['row'] = list(zip(df['layout'], df['inflow']))
            rows = _scenarioOrder(df, spec)
            row_labels = [f"{spec.layoutLabel(layout)}, {spec.inflowLabel(inflow)}" for layout, inflow in rows]
            title = metric.label
            ylabel = options['ylabel'] or ''
        else:
            df['row'] = df['intersection']
            rows = sorted(df['intersection'].unique())
            row_labels = _intersectionLabels(rows, panel.context['layout'], options['rowlabels'])
            title = f"{metric.label}: {spec.layoutLabel(panel.context['layout'])}, {spec.inflowLabel(panel.context['inflow'])}"
            ylabel = options['ylabel'] or 'Intersection'

        matrix = df.pivot_table(index='row', columns='method', values='value', aggfunc='mean')
        matrix = matrix.reindex(index=rows, columns=methods)

        change = options['value'] == 'change'
        if change:
            lower_better = metric.better == 'lower'
            cmap = options['cmap'] or ('RdBu_r' if lower_better else 'RdBu')
            norm = CenteredNorm(vcenter=0, halfrange=options['limit'])
            color_kws = {'norm': norm}
            fmt = f"+.{options['digits']}f"
            colorbar_label = f"Change from {spec.methodLabel(options['baseline'])} [%]"
        else:
            cmap = options['cmap'] or ('YlOrRd' if metric.better == 'lower' else 'YlOrRd_r')
            color_kws = {}
            fmt = f".{options['digits']}f"
            colorbar_label = metric.axisLabel

        fig, ax = plt.subplots(figsize=_figureSize(len(rows), options['row_height']))
        sns.heatmap(
            matrix, ax=ax, cmap=cmap, annot=options['annot'], fmt=fmt,
            xticklabels=[spec.methodLabel(name) for name in methods], yticklabels=row_labels,
            linewidths=0.5, linecolor='white', cbar_kws={'label': colorbar_label}, **color_kws,
        )
        ax.grid(False)   # figure_config.yaml の格子線をセルの上に出さない
        ax.tick_params(axis='x', labelrotation=0)
        ax.tick_params(axis='y', labelrotation=0)
        ax.set_xlabel('')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        return fig


def _changeFromBaseline(long: pd.DataFrame, spec) -> pd.DataFrame:
    """value を基準の手法に対する変化率 [%] にし，もとの値を raw に残す。基準の手法と，基準のないシナリオの行は除く。"""
    baseline = spec.options['baseline']
    if baseline not in [m.name for m in spec.methods]:
        raise ValueError(f"d_heatmap の value: change には，methods に含まれる baseline が要ります: {baseline}")
    keys = [c for c in ID_COLUMNS[spec.scale] if c != 'method'] + ['metric']
    reference = (
        long[long['method'].astype(str) == baseline]
        .groupby(keys, observed=True)['value'].mean().rename('reference').reset_index()
    )
    others = long[long['method'].astype(str) != baseline].merge(reference, on=keys, how='inner')
    others = others.rename(columns={'value': 'raw'})
    others['value'] = (others['raw'] - others['reference']) / others['reference'] * 100
    return others.drop(columns='reference').reset_index(drop=True)


def _figureSize(num_rows: int, row_height: float) -> tuple:
    """図の既定の大きさ（figure_config.yaml）。行が収まらなければ高さだけ伸ばす（タイトルと軸の分を 1.5 inch とる）。"""
    width, height = plt.rcParams['figure.figsize']
    return width, max(height, num_rows * row_height + 1.5)


def _scenarioOrder(df: pd.DataFrame, spec) -> list:
    """（レイアウト，流入）を，レポートに書いた順（書いていなければ名前の順）に並べる。"""
    def order(values, given):
        present = sorted(set(values))
        if given is None:
            return {v: i for i, v in enumerate(present)}
        ranked = [v for v in given if v in present] + [v for v in present if v not in given]
        return {v: i for i, v in enumerate(ranked)}
    layout_order, inflow_order = order(df['layout'], spec.layouts), order(df['inflow'], spec.inflows)
    return sorted(set(df['row']), key=lambda row: (layout_order[row[0]], inflow_order[row[1]]))


def _intersectionLabels(intersections: list, layout: str, setting) -> list:
    if setting == 'id':
        return [str(i) for i in intersections]
    if setting == 'name':
        names = readIntersectionNames(layout)
        return [names.get(i, str(i)) for i in intersections]
    return [setting[i - 1] for i in intersections]
