"""図・表の種類の登録。

図の種類は analysis/plots/ に 1 種類 1 ファイルで書き，@registerPlot('<名前>') で登録する。
表の種類は analysis/tables/ に書き，@registerTable('<名前>') で登録する。

図の種類（クラス）に書くもの:
    category   分類（A〜G。docs/todo/analysis-plan.md の「図の分類」）
    requires   読み込むデータ（REQUIRES のどれか）
    also_requires  requires が時系列などのとき，要約値（Inputs.values）も読むなら 'summary'
    scales    使える scale（最初のものが既定）。None なら scale を使わない図
    options    この図だけで使う設定と既定値（レポートで上書きする。知らない名前はエラー）
    prepare(inputs, spec) -> DataFrame
        読み込んだデータから描画に使う整然データを作る。純粋な関数にしてテストする
    panels(df, spec) -> [Panel]
        1 つの図（ファイル）ごとに整然データを分ける（既定は指標ごと）
    draw(panel, spec) -> Figure
        描くだけ。ファイルは書かない
"""
from dataclasses import dataclass, field

import pandas as pd

PLOTS = {}
TABLES = {}

# 読み込むデータの種類 → 一覧表の source
REQUIRES = {
    'summary': 'metrics',        # 1 行 1 交差点の要約値（Inputs.values）
    'time_series': 'metrics',    # 交差点ごとの時系列（Inputs.series）
    'phase_series': 'metrics',   # 交差点の時刻・フェーズだけ（道路の CSV は不要）
    'road_series': 'metrics',    # 道路ごとの時系列（Inputs.series）
    'calc_time': 'metrics',      # 制御 1 回ごとの計算時間（Inputs.series）
    'session': 'drl_session',    # DRL の学習の記録（Inputs.series）
}
SUMMARY_SCALES = ('intersection', 'network')


@dataclass
class Panel:
    """図 1 枚分。name は出力ファイルの名前（拡張子なし，/ で区切ればサブディレクトリ）。"""
    name: str
    data: pd.DataFrame
    context: dict = field(default_factory=dict)


class PlotBase:
    category = None
    requires = 'summary'
    also_requires = None
    scales = SUMMARY_SCALES
    options = {}

    def prepare(self, inputs, spec) -> pd.DataFrame:
        raise NotImplementedError

    def panels(self, df: pd.DataFrame, spec) -> list:
        return [
            Panel(name=metric, data=df[df['metric'] == metric], context={'metric': metric})
            for metric in spec.metrics if (df['metric'] == metric).any()
        ]

    def draw(self, panel: Panel, spec):
        raise NotImplementedError


class TableBase:
    requires = 'summary'
    also_requires = None
    scales = SUMMARY_SCALES
    options = {}

    def make(self, inputs, spec) -> pd.DataFrame:
        raise NotImplementedError


def _register(registry: dict, kind: str, name: str):
    def decorator(cls):
        if name in registry:
            raise ValueError(f"{kind} '{name}' は既に登録されています")
        if cls.requires not in REQUIRES:
            raise ValueError(f"{kind} '{name}' の requires '{cls.requires}' は {sorted(REQUIRES)} のどれかにしてください")
        cls.name = name
        registry[name] = cls
        return cls
    return decorator


def registerPlot(name: str):
    return _register(PLOTS, '図', name)


def registerTable(name: str):
    return _register(TABLES, '表', name)


def loadBuiltins():
    """analysis/plots と analysis/tables を読み込んで登録する。"""
    import analysis.plots  # noqa: F401
    import analysis.tables  # noqa: F401


def getPlot(name: str):
    loadBuiltins()
    if name not in PLOTS:
        raise KeyError(f"図の種類 '{name}' は登録されていません（{', '.join(sorted(PLOTS))}）")
    return PLOTS[name]()


def getTable(name: str):
    loadBuiltins()
    if name not in TABLES:
        raise KeyError(f"表の種類 '{name}' は登録されていません（{', '.join(sorted(TABLES))}）")
    return TABLES[name]()
