"""図の体裁（config/figure_config.yaml を matplotlib の rcParams にする）。

libs/figure_config.py を移したもの。レポートの style で値を上書きできる（論文用・スライド用など）。
libs/figure_config.py は misc/analysis/ の移行が終わるまで残す（docs/todo/analysis-plan.md の段階 4）。
"""
import copy
from pathlib import Path

import matplotlib as mpl
import yaml

from analysis import ROOT_DIR

DEFAULT_STYLE_PATH = ROOT_DIR / 'config' / 'figure_config.yaml'


def deepMerge(base: dict, override: dict) -> dict:
    """入れ子の辞書を重ねる（override の値が優先）。base は書き換えない。"""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deepMerge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def loadStyle(overrides: dict = None, path: Path = DEFAULT_STYLE_PATH) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        style = yaml.safe_load(f)
    return deepMerge(style, overrides)


def toRcParams(style: dict) -> dict:
    ticks = style['ticks']
    params = {
        # figure
        'figure.figsize': tuple(style['size']),
        'figure.dpi': style['dpi']['display'],
        'savefig.dpi': style['dpi']['save'],

        # font
        'font.size': style['font']['size'],
        'font.family': style['font']['family'],
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'mathtext.default': style['font']['mathtext'],
        'mathtext.fontset': 'stix' if style['font']['family'] == 'serif' else 'cm',

        # lines
        'lines.linewidth': style['lines']['width'],
        'lines.markersize': style['lines']['markersize'],

        # axes
        'axes.titlesize': style['axes']['title']['size'],
        'axes.titleweight': style['axes']['title']['weight'],
        'axes.titlepad': style['axes']['title']['pad'],
        'axes.labelsize': style['axes']['label']['size'],
        'axes.labelweight': style['axes']['label']['weight'],
        'axes.labelpad': style['axes']['label']['pad'],
        'axes.linewidth': style['axes']['linewidth'],
        'axes.grid': style['axes']['grid']['flg'],
        'grid.linestyle': style['axes']['grid']['style'],
        'grid.alpha': style['axes']['grid']['alpha'],
        'axes.spines.top': style['axes']['spines']['top'],
        'axes.spines.right': style['axes']['spines']['right'],

        # legend
        'legend.fontsize': style['legend']['fontsize'],
    }
    for axis in ('xtick', 'ytick'):
        params.update({
            f'{axis}.labelsize': ticks['label']['size'],
            f'{axis}.direction': ticks['direction'],
            f'{axis}.major.width': ticks['major']['width'],
            f'{axis}.major.size': ticks['major']['size'],
            f'{axis}.major.pad': ticks['major']['pad'],
            f'{axis}.minor.width': ticks['minor']['width'],
            f'{axis}.minor.size': ticks['minor']['size'],
            f'{axis}.minor.pad': ticks['minor']['pad'],
        })
    return params


def applyStyle(style: dict):
    """rcParams に反映する（プロセスごとに 1 回呼ぶ）。画面を使わない Agg で描く。"""
    mpl.use('Agg')
    mpl.rcParams.update(toRcParams(style))
