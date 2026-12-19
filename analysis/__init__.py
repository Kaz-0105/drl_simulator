"""実験結果の集計・可視化（設計: docs/todo/analysis-plan.md）。

データの流れ:
    catalog（data/ の一覧表）→ methods（手法で絞り込み）→ loaders（読み込み）→ summaries（集計）→ plots / tables
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
CONFIG_DIR = ROOT_DIR / 'config' / 'analysis'
CACHE_DIR = DATA_DIR / 'analysis' / '.cache'
