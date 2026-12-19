"""C. 時間変化: 指標の時系列を手法で比べる折れ線。

scale で見る単位を選ぶ。
    network       道路網全体。時刻ごとに交差点を集約する（*_avg は平均，それ以外は最大）。
                  どれかの交差点の値が欠けた時刻は除き，手法どうしで共通の時間の範囲だけを描く
    intersection  交差点ごと（1 枚 1 交差点）
    road          道路ごと。手法ごとに横に並べ，道路を線で分ける（1 枚 1 交差点）
    lane          車線（直進・右折）ごとの待ち行列長。手法ごとに横に並べる（1 枚 1 交差点）
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analysis.metrics import getMetric
from analysis.registry import Panel, PlotBase, registerPlot

ROAD_SUFFIX = '_road'
LANES = ('main', 'right')
LANE_LABELS = {'main': 'Main', 'right': 'Right-Turn'}
SCENARIO = ['method', 'layout', 'inflow']


@registerPlot('c_time_series')
class TimeSeriesPlot(PlotBase):
    category = 'C'
    requires = 'time_series'
    scales = ('network', 'intersection', 'road', 'lane')
    options = {
        'window': 1,             # 移動平均をとる点の数（1 ならとらない）
        'road_labels': {},       # {道路番号: 表示名}（road, lane のとき。ないものは "Road <番号>"）
        'start_time': 0,         # この時刻 [s] 以降を描く
    }

    def prepare(self, inputs, spec):
        df = inputs.series.copy()
        columns = [getMetric(name).seriesColumn(spec.params, spec.scale) for name in spec.metrics]
        if spec.scale in ('road', 'lane'):
            df = _splitRoads(df)
        columns = [column for column in columns if column in df.columns]
        if not columns:
            raise ValueError('時系列に指定された指標がありません')
        if spec.scale in ('network', 'intersection') and 'road' in df:
            df = df[df['road'].isna()]
        if spec.scale == 'lane':
            columns = [column for column in columns if column == 'queue_avg']
            if not columns:
                raise ValueError('車線ごとの時系列は待ち行列長の指標だけに対応しています')

        if spec.scale == 'network':
            series = _networkSeries(df, columns)
        else:
            series = df
            if spec.intersections is not None:
                series = series[series['intersection'].isin(spec.intersections)]
            if spec.scale == 'lane':
                series = _splitLanes(series)

        # TODO: 指標の列が欠けて除かれると，列と spec.metrics の名前の対応がずれる（zip で先頭から組むため）
        outputs = [
            _metricSeries(series, column, metric_name, spec.options['start_time'], spec.options['window'])
            for column, metric_name in zip(columns, spec.metrics)
        ]
        result = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()
        if not result.empty and spec.scale == 'network':
            result = _commonTimeRange(result)
        return result

    def panels(self, df, spec):
        keys = ['layout', 'inflow', 'metric']
        if spec.scale != 'network':
            keys += ['intersection']
        panels = []
        for key, data in df.groupby(keys, sort=False, observed=True):
            layout, inflow, metric = key[:3]
            name = f"{layout}/{inflow}"
            if spec.scale != 'network':
                name += f"/intersection_{key[-1]}"
            name += f"/{metric}"
            panels.append(Panel(name=name, data=data, context={'metric': metric}))
        return panels

    def draw(self, panel, spec):
        df = panel.data
        metric = getMetric(panel.context['metric'])
        methods = list(dict.fromkeys(df['method'].astype(str)))   # データに出てくる順

        if spec.scale in ('road', 'lane'):
            fig = self._drawByMethod(df, methods, spec)
            fig.axes[0].set_ylabel(metric.axisLabel)
        else:
            fig, ax = plt.subplots()
            sns.lineplot(
                ax=ax, data=df, x='time', y='value',
                hue=df['method'].astype(str).map(spec.methodLabel),
                hue_order=[spec.methodLabel(name) for name in methods],
            )
            ax.set_ylabel(metric.axisLabel)
            ax.set_xlabel('Time [s]')
            ax.legend()
        fig.tight_layout()
        return fig

    @staticmethod
    def _drawByMethod(df, methods, spec):
        """手法ごとに横に並べ，道路（lane なら道路 × 車線）を線で分ける。"""
        road_labels = spec.options['road_labels']

        def roadLabel(road):
            return road_labels.get(int(road), f'Road {road}')

        fig, axes = plt.subplots(1, len(methods), squeeze=False, figsize=(6 * len(methods), 4))
        for ax, method in zip(axes[0], methods):
            data = df[df['method'].astype(str) == method]
            if spec.scale == 'lane':
                series = data.apply(lambda row: f"{roadLabel(row.road)} - {LANE_LABELS[row.lane]} Lane", axis=1)
            else:
                series = data['road'].map(roadLabel)
            data = data.assign(series=series)
            sns.lineplot(ax=ax, data=data, x='time', y='value', hue='series', style='series')
            ax.set_title(spec.methodLabel(method))
        axes[0, -1].legend()
        return fig


def _splitRoads(df: pd.DataFrame) -> pd.DataFrame:
    """1 行 1 時刻（列 <指標>_road<番号>）を，1 行 1 時刻 × 道路（列 road と <指標>）にする。"""
    roads = sorted({
        int(column.rsplit(ROAD_SUFFIX, 1)[1]) for column in df.columns
        if ROAD_SUFFIX in column and column.rsplit(ROAD_SUFFIX, 1)[1].isdigit()
    })
    rows = []
    for _, original in df.iterrows():
        for road in roads:
            item = original.to_dict()
            item['road'] = road
            for column in original.index:
                if column.endswith(f'{ROAD_SUFFIX}{road}'):
                    item[column.rsplit(ROAD_SUFFIX, 1)[0]] = original[column]
            rows.append(item)
    return pd.DataFrame(rows)


def _splitLanes(df: pd.DataFrame) -> pd.DataFrame:
    """列 queue_main, queue_right を，1 行 1 車線（列 lane と queue_avg）にする。"""
    rows = []
    for _, original in df.iterrows():
        for lane in LANES:
            column = f'queue_{lane}'
            if column in df.columns:
                item = original.to_dict()
                item.update(lane=lane, queue_avg=item[column])
                rows.append(item)
    return pd.DataFrame(rows)


def _networkSeries(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """時刻ごとに交差点を集約する。すべての交差点の値がそろった時刻だけを使う。"""
    totals = df.groupby(SCENARIO, observed=True)['intersection'].nunique()
    df = df.dropna(subset=columns)
    counts = df.groupby(SCENARIO + ['time'], observed=True)['intersection'].nunique()
    df = df.join(counts.rename('_count'), on=SCENARIO + ['time']).join(totals.rename('_total'), on=SCENARIO)
    df = df[df['_count'] == df['_total']].drop(columns=['_count', '_total'])
    how = {column: ('mean' if column.endswith('_avg') else 'max') for column in columns}
    return df.groupby(SCENARIO + ['time'], observed=True)[columns].agg(how).reset_index()


def _metricSeries(series: pd.DataFrame, column: str, metric_name: str, start_time, window) -> pd.DataFrame:
    """1 指標分の縦長の表（value, metric の列を足す）。start_time より前を除き，移動平均をとる。"""
    df = series.copy()
    df['value'] = df[column]
    df['metric'] = metric_name
    df = df[df['time'] >= start_time]
    window = max(1, int(window))
    if window > 1:
        keys = [c for c in ('method', 'layout', 'inflow', 'intersection', 'road', 'lane') if c in df]
        df = df.sort_values('time')
        df['value'] = df.groupby(keys, observed=True)['value'].transform(
            lambda x: x.rolling(window, min_periods=window).mean()
        )
        df = df.dropna(subset=['value'])
    return df


def _commonTimeRange(df: pd.DataFrame) -> pd.DataFrame:
    """レイアウト × 流入 × 指標ごとに，すべての手法にデータがある時間の範囲だけを残す。"""
    ranges = df.groupby(['layout', 'inflow', 'metric', 'method'], observed=True)['time'].agg(['min', 'max'])
    ranges = ranges.groupby(level=[0, 1, 2]).agg({'min': 'max', 'max': 'min'}).reset_index()
    df = df.merge(ranges, on=['layout', 'inflow', 'metric'])
    return df.query('time >= min and time <= max').drop(columns=['min', 'max'])
