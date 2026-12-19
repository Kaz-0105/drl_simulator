"""レポート（config/analysis/reports/<名前>.yaml）を読み，図・表ごとの設定（FigureSpec）にする。

レポートの形:

    name: paper_2026
    output_dir: data/analysis/reports/paper_2026   # 省略すると data/analysis/reports/<name>
    style: {...}                 # config/figure_config.yaml を上書き（任意）
    method_definitions:          # config/analysis/methods.yaml に重ねる（任意）
      drl_proposed: {label: Proposed DRL}        # 表示名だけ変える
      scoot_old: {label: SCOOT, where: {...}}     # レポートだけで使う手法を足す
    labels:                      # 表示名（任意）
      inflows: {balanced_500: 'Balanced: 500 veh/h'}
      layouts: {...}
      metrics: {delay_avg: {label: Average Delay Time, short: Delay Time}}
    defaults:                    # 全部の図・表に掛ける。図ごとに上書きできる
      layouts: [...]             # 省略するとすべて
      inflows: [...]             # 省略するとすべて
      methods: [...]             # この順に並ぶ。省略すると methods.yaml のすべて
      metrics: [...]
      intersections: [...]       # 交差点の番号（省略するとすべて。交差点・道路ごとの図で数を絞るとき）
      where: {sim.seed: 1}       # 全手法に掛ける条件
      where_for: {drl: {...}}    # その control_method の行にだけ掛ける条件
      delay_type: 1
      scale: intersection        # intersection: 交差点ごと / network: 道路網の平均 / road・lane: 道路・車線ごと
                                 # 図の種類ごとに使える scale が決まっている（省略するとその図の既定）
      formats: [png]             # 図の形式。表には掛からない（表は項目ごとに書く。既定は csv）
    figures:                     # all と書くと，登録されている図をすべて既定の設定で作る
      - plot: a_box
        name: a_box_network      # 出力先のディレクトリ名。同じ図を 2 回使うときは必須
        scale: network
        points: true             # 図の種類ごとの設定（analysis/plots/ の options）
    tables:
      - table: stats
        formats: [csv, tex]
"""
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import seaborn as sns
import yaml

from analysis import CONFIG_DIR, ROOT_DIR
from analysis.methods import DEFAULT_METHODS_PATH, Method, loadMethods, mergeMethods, orderMethods
from analysis.metrics import getMetric
from analysis.registry import PLOTS, REQUIRES, TABLES, getPlot, getTable, loadBuiltins

REPORTS_DIR = CONFIG_DIR / 'reports'
DEFAULT_OUTPUT_ROOT = ROOT_DIR / 'data' / 'analysis' / 'reports'

COMMON_KEYS = {
    'layouts', 'inflows', 'intersections', 'methods', 'metrics', 'where', 'where_for',
    'delay_type', 'spillback_threshold', 'scale', 'formats',
}
REPORT_KEYS = {'name', 'output_dir', 'style', 'method_definitions', 'labels', 'defaults', 'figures', 'tables'}
DEFAULTS = {
    'metrics': ['queue_avg', 'delay_avg', 'speed_avg'],
    'where': {},
    'where_for': {},
    'delay_type': 1,
}
DEFAULT_FORMATS = {'plot': ['png'], 'table': ['csv']}
FALLBACK_PALETTE = 'colorblind'


@dataclass
class FigureSpec:
    """図または表 1 つ分の設定（レポートの defaults と図ごとの設定を重ねたもの）。"""
    id: str
    kind: str                      # 'plot' / 'table'
    type: str                      # 登録名（a_box など）
    methods: list                  # [Method]（並び順どおり）
    metrics: list
    layouts: list = None           # None ならすべて
    inflows: list = None
    intersections: list = None
    where: dict = field(default_factory=dict)
    where_for: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)   # 要約値の計算に使う値（delay_type など）
    scale: str = 'intersection'    # None なら scale を使わない図
    requires: str = 'summary'      # 読み込むデータ（analysis.registry.REQUIRES）
    formats: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)

    # --- 読み込み ---

    @property
    def source(self) -> str:
        return REQUIRES[self.requires]

    def selectionWhere(self) -> dict:
        """一覧表の絞り込み条件（共通の where に，結果の種類・レイアウト・流入・交差点を足したもの）。

        学習記録（source: drl_session）の行にはレイアウト・流入・交差点がないので，ここでは絞らない
        （読み込むときに session.csv の行で絞る）。
        """
        where = {**self.where, 'source': self.source}
        if self.source != 'metrics':
            return where
        if self.layouts is not None:
            where['layout'] = {'in': list(self.layouts)}
        if self.inflows is not None:
            where['inflow'] = {'in': list(self.inflows)}
        if self.intersections is not None:
            where['intersection'] = {'in': list(self.intersections)}
        return where

    def dataKey(self) -> str:
        """読み込むデータが同じ図・表は同じキーになる（1 回だけ読むため）。"""
        return json.dumps({
            'requires': self.requires,
            'methods': [[m.name, m.where] for m in self.methods],
            'where': self.selectionWhere(),
            'where_for': self.where_for,
            'layouts': self.layouts,
            'inflows': self.inflows,
            'params': self.params if self.requires == 'summary' else None,
        }, sort_keys=True, default=str)

    # --- 表示 ---

    def method(self, name: str) -> Method:
        return next(m for m in self.methods if m.name == name)

    def methodLabel(self, name: str) -> str:
        return self.method(name).label

    def methodColor(self, name: str):
        method = self.method(name)
        if method.color:
            return method.color
        palette = sns.color_palette(FALLBACK_PALETTE, n_colors=max(len(self.methods), 1))
        return palette[self.methods.index(method) % len(palette)]

    def methodPalette(self) -> dict:
        """{表示名: 色}（seaborn の hue に表示名を使うとき）。"""
        return {m.label: self.methodColor(m.name) for m in self.methods}

    def metric(self, name: str):
        """指標の定義に，レポートの labels.metrics を重ねたもの。"""
        override = (self.labels.get('metrics') or {}).get(name) or {}
        return dataclasses.replace(getMetric(name), **override)

    def inflowLabel(self, name: str) -> str:
        return (self.labels.get('inflows') or {}).get(name, name)

    def layoutLabel(self, name: str) -> str:
        return (self.labels.get('layouts') or {}).get(name, name)


@dataclass
class Report:
    name: str
    output_dir: Path
    style: dict
    items: list                    # [FigureSpec]（図，表の順）
    source: Path = None


def findReport(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.suffix in ('.yaml', '.yml') and path.exists():
        return path
    path = REPORTS_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        names = ', '.join(sorted(p.stem for p in REPORTS_DIR.glob('*.yaml')))
        raise FileNotFoundError(f"レポート '{name_or_path}' がありません（{names}）")
    return path


def loadReport(name_or_path: str, methods_path: Path = DEFAULT_METHODS_PATH) -> Report:
    path = findReport(name_or_path)
    with open(path, 'r', encoding='utf-8') as f:
        definition = yaml.safe_load(f) or {}
    return buildReport(definition, loadMethods(methods_path), source=path)


def buildReport(definition: dict, methods: dict, source: Path = None) -> Report:
    unknown = set(definition) - REPORT_KEYS
    if unknown:
        raise ValueError(f"レポートに知らない項目があります: {sorted(unknown)}（使える項目: {sorted(REPORT_KEYS)}）")
    name = definition.get('name') or (source.stem if source else 'report')
    methods = mergeMethods(methods, definition.get('method_definitions'))
    defaults = definition.get('defaults') or {}
    unknown = set(defaults) - COMMON_KEYS
    if unknown:
        raise ValueError(f"defaults に知らない項目があります: {sorted(unknown)}（使える項目: {sorted(COMMON_KEYS)}）")
    labels = definition.get('labels') or {}

    loadBuiltins()
    entries = (
        [('plot', entry) for entry in _expandAll(definition.get('figures'), PLOTS, 'plot')]
        + [('table', entry) for entry in _expandAll(definition.get('tables'), TABLES, 'table')]
    )
    items = [_buildSpec(kind, entry, defaults, methods, labels) for kind, entry in entries]
    _checkUniqueIds(items)

    output_dir = Path(definition.get('output_dir') or DEFAULT_OUTPUT_ROOT / name)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    return Report(name=name, output_dir=output_dir, style=definition.get('style') or {}, items=items, source=source)


def _expandAll(entries, registry: dict, kind: str) -> list:
    """`figures: all` を，登録されているすべての図の項目にする。"""
    if entries == 'all':
        return [{kind: name} for name in registry]
    return list(entries or [])


def _buildSpec(kind: str, entry: dict, defaults: dict, methods: dict, labels: dict) -> FigureSpec:
    entry = dict(entry)
    if kind not in entry:
        raise ValueError(f"{'figures' if kind == 'plot' else 'tables'} の項目に '{kind}' がありません: {entry}")
    type_name = entry.pop(kind)
    implementation = getPlot(type_name) if kind == 'plot' else getTable(type_name)
    item_id = entry.pop('name', type_name)

    # defaults の formats は図の形式（png / pdf）。表は項目に書いた formats か csv
    shared = {k: v for k, v in defaults.items() if not (k == 'formats' and kind == 'table')}
    common = {**DEFAULTS, **shared, **{k: v for k, v in entry.items() if k in COMMON_KEYS}}
    option_values = {k: v for k, v in entry.items() if k not in COMMON_KEYS}
    unknown = set(option_values) - set(implementation.options)
    if unknown:
        raise ValueError(
            f"'{item_id}'（{type_name}）に知らない項目があります: {sorted(unknown)}"
            f"（共通: {sorted(COMMON_KEYS)}，{type_name} の項目: {sorted(implementation.options)}）"
        )
    scale = _resolveScale(item_id, type_name, implementation, common.get('scale'))
    for metric_name in common['metrics']:
        getMetric(metric_name)
    if kind == 'table' and type_name == 'ranking' and option_values.get('sort_by') is not None and option_values.get('sort_by') not in common['metrics']:
        raise ValueError('ranking の sort_by は metrics に含めてください')

    method_names = common.get('methods') or list(methods)
    params = {'delay_type': common['delay_type']}
    if 'spillback_threshold' in common:
        params['spillback_threshold'] = common['spillback_threshold']

    return FigureSpec(
        id=item_id,
        kind=kind,
        type=type_name,
        methods=orderMethods(methods, method_names),
        metrics=list(common['metrics']),
        layouts=common.get('layouts'),
        inflows=common.get('inflows'),
        intersections=common.get('intersections'),
        where=dict(common['where'] or {}),
        where_for=dict(common['where_for'] or {}),
        params=params,
        scale=scale,
        requires=implementation.requires,
        formats=list(common.get('formats') or DEFAULT_FORMATS[kind]),
        labels=labels,
        options={**implementation.options, **option_values},
    )


def _resolveScale(item_id: str, type_name: str, implementation, scale):
    """図の種類が使える scale を確かめる。省略すれば図の既定（scales の最初），scale を使わない図なら None。"""
    if implementation.scales is None:
        return None
    if scale is None:
        return implementation.scales[0]
    if scale not in implementation.scales:
        raise ValueError(f"'{item_id}'（{type_name}）の scale は {list(implementation.scales)} のどれかにしてください: {scale}")
    return scale


def _checkUniqueIds(items: list):
    seen = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"'{item.id}' が 2 回使われています。2 つ目以降に name を付けて区別してください")
        seen.add(item.id)
