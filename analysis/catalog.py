"""data/ を走査して，実験結果の一覧表（カタログ）を作る。

結果 1 件（交差点 1 つ分の結果ディレクトリ）を 1 行とする。列:

    source, layout, inflow, simulator_id, control_method, config_id, intersection, path,
    sim.<キー>（simulator_*/config.yaml）, cfg.<キー>（<手法>/config_*/config.yaml）
"""
import re
from pathlib import Path

import pandas as pd
import yaml

KEY_COLUMNS = ['source', 'layout', 'inflow', 'simulator_id', 'control_method', 'config_id', 'intersection', 'path']
SORT_COLUMNS = ['layout', 'inflow', 'simulator_id', 'control_method', 'config_id', 'intersection']

_SIMULATOR_PATTERN = re.compile(r'simulator_(\d+)')
_CONFIG_PATTERN = re.compile(r'config_(\d+)')
_INTERSECTION_PATTERN = re.compile(r'intersection_(\d+)')


def flattenConfig(config: dict, prefix: str) -> dict:
    """入れ子の設定を `prefix.a.b` のキーに平らにする。リストはタプルにする（比較できるように）。"""
    flat = {}
    for key, value in config.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict) and value:
            flat.update(flattenConfig(value, name))
        elif isinstance(value, dict):
            flat[name] = None
        elif isinstance(value, list):
            flat[name] = _toTuple(value)
        else:
            flat[name] = value
    return flat


def _toTuple(value):
    if isinstance(value, list):
        return tuple(_toTuple(v) for v in value)
    return value


def _readYaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _numberedDirs(parent: Path, pattern: re.Pattern):
    """`<名前>_<番号>` のディレクトリを番号順に返す。"""
    found = []
    for path in parent.iterdir() if parent.is_dir() else []:
        match = pattern.fullmatch(path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    return sorted(found)


def _metricsRoot(data_dir: Path) -> Path:
    return Path(data_dir) / 'performance_metrics'


def scanCatalog(data_dir: Path) -> pd.DataFrame:
    """data/performance_metrics/<layout>/<inflow>/simulator_*/<method>/config_*/intersection_*/ を走査する。"""
    rows = []
    metrics_root = _metricsRoot(data_dir)
    layout_dirs = sorted(p for p in metrics_root.iterdir() if p.is_dir()) if metrics_root.is_dir() else []
    for layout_dir in layout_dirs:
        for inflow_dir in sorted(p for p in layout_dir.iterdir() if p.is_dir()):
            for simulator_id, simulator_dir in _numberedDirs(inflow_dir, _SIMULATOR_PATTERN):
                sim_flat = flattenConfig(_readYaml(simulator_dir / 'config.yaml'), 'sim')
                for method_dir in sorted(p for p in simulator_dir.iterdir() if p.is_dir()):
                    for config_id, config_dir in _numberedDirs(method_dir, _CONFIG_PATTERN):
                        cfg_flat = flattenConfig(_readYaml(config_dir / 'config.yaml'), 'cfg')
                        for intersection_id, intersection_dir in _numberedDirs(config_dir, _INTERSECTION_PATTERN):
                            rows.append({
                                'source': 'metrics',
                                'layout': layout_dir.name,
                                'inflow': inflow_dir.name,
                                'simulator_id': simulator_id,
                                'control_method': method_dir.name,
                                'config_id': config_id,
                                'intersection': intersection_id,
                                'path': str(intersection_dir),
                                **sim_flat,
                                **cfg_flat,
                            })
    catalog = pd.DataFrame(rows)
    if catalog.empty:
        return pd.DataFrame(columns=KEY_COLUMNS)
    catalog = catalog.sort_values(SORT_COLUMNS, kind='stable').reset_index(drop=True)
    # 設定の値は型が混ざる（bool と欠損など）ので object のまま持ち，pandas に推論させない
    for column in catalog.columns:
        if column.startswith(('sim.', 'cfg.')):
            catalog[column] = catalog[column].astype(object).where(catalog[column].notna(), None)
    return catalog


def _signature(data_dir: Path) -> tuple:
    """結果のディレクトリと設定ファイルの更新時刻。結果が増えた・変わったときに変わる。

    ディレクトリの更新時刻は直下に追加・削除があると変わるので，config_* までの各階層と
    config.yaml の時刻を見れば，交差点の結果の追加まで検出できる。
    """
    metrics_root = _metricsRoot(data_dir)
    if not metrics_root.is_dir():
        return ()
    patterns = [
        '*', '*/*', '*/*/simulator_*', '*/*/simulator_*/config.yaml',
        '*/*/simulator_*/*', '*/*/simulator_*/*/config_*', '*/*/simulator_*/*/config_*/config.yaml',
    ]
    entries = {
        (str(path.relative_to(metrics_root)), path.stat().st_mtime_ns)
        for pattern in patterns
        for path in metrics_root.glob(pattern)
    }
    return tuple(sorted(entries))


def loadCatalog(data_dir: Path, cache_path: Path = None, refresh: bool = False) -> pd.DataFrame:
    """一覧表を返す。cache_path があれば，結果が変わっていない限りキャッシュを使う。"""
    if cache_path is None:
        return scanCatalog(data_dir)
    cache_path = Path(cache_path)
    signature = _signature(data_dir)
    if not refresh and cache_path.exists():
        cached = pd.read_pickle(cache_path)
        if cached.get('signature') == signature:
            return cached['catalog']
    catalog = scanCatalog(data_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({'signature': signature, 'catalog': catalog}, cache_path)
    return catalog
