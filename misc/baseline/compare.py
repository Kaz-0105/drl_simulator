"""基準結果（baseline）と新しい実行結果を比べ，一致しているかを判定する。

リファクタリングで挙動が変わっていないことを確かめるために使う。
2 つのディレクトリ以下の CSV を相対パスで対応づけ，値を列ごとに比べる。

使い方:
    uv run misc/baseline/compare.py <基準のディレクトリ> <比べるディレクトリ> [--atol 0.0] [--include-calc-time]

例:
    uv run misc/baseline/compare.py ../_baseline/run1 ../_baseline/run2
    uv run misc/baseline/compare.py ../_baseline/run1/mpc ../_baseline/run2/mpc

終了コード: 0 = すべて一致，1 = 不一致あり，2 = 引数の誤り
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 実行のたびに変わるので，既定では比べないファイル
VOLATILE_FILE_NAMES = {'calc_time.csv'}


def collectCsvFiles(root_dir_path, include_calc_time):
    csv_file_path_map = {}
    for csv_file_path in sorted(root_dir_path.rglob('*.csv')):
        if not include_calc_time and csv_file_path.name in VOLATILE_FILE_NAMES:
            continue
        csv_file_path_map[csv_file_path.relative_to(root_dir_path).as_posix()] = csv_file_path
    return csv_file_path_map


def compareFrames(base_df, target_df, atol):
    """不一致の内容を文字列のリストで返す（一致なら空）。"""
    problems = []

    if list(base_df.columns) != list(target_df.columns):
        only_base = [c for c in base_df.columns if c not in target_df.columns]
        only_target = [c for c in target_df.columns if c not in base_df.columns]
        problems.append(f"列が違う: 基準のみ={only_base}, 比較のみ={only_target}")

    if len(base_df) != len(target_df):
        problems.append(f"行数が違う: 基準={len(base_df)}, 比較={len(target_df)}")

    num_rows = min(len(base_df), len(target_df))
    time_values = base_df['time'].values if 'time' in base_df.columns else None

    for column in [c for c in base_df.columns if c in target_df.columns]:
        base_values = base_df[column].iloc[:num_rows]
        target_values = target_df[column].iloc[:num_rows]

        if pd.api.types.is_numeric_dtype(base_values) and pd.api.types.is_numeric_dtype(target_values):
            base_array = base_values.to_numpy(dtype=float)
            target_array = target_values.to_numpy(dtype=float)
            both_nan = np.isnan(base_array) & np.isnan(target_array)
            diff_array = np.abs(base_array - target_array)
            mismatch_mask = ~both_nan & ~(diff_array <= atol)
        else:
            mismatch_mask = (base_values.astype(str).to_numpy() != target_values.astype(str).to_numpy())
            diff_array = None

        if not mismatch_mask.any():
            continue

        first_index = int(np.argmax(mismatch_mask))
        where = f"time={time_values[first_index]}" if time_values is not None else f"行={first_index}"
        message = (
            f"列 '{column}': {int(mismatch_mask.sum())}/{num_rows} 行が不一致，"
            f"最初は {where}（基準={base_values.iloc[first_index]}, 比較={target_values.iloc[first_index]}）"
        )
        if diff_array is not None:
            message += f"，最大差={np.nanmax(np.where(mismatch_mask, diff_array, np.nan)):.4g}"
        problems.append(message)

    return problems


def main():
    parser = argparse.ArgumentParser(description='基準結果と新しい実行結果の CSV を比べる')
    parser.add_argument('base_dir', type=Path, help='基準のディレクトリ')
    parser.add_argument('target_dir', type=Path, help='比べるディレクトリ')
    parser.add_argument('--atol', type=float, default=0.0, help='数値の許容誤差（絶対値）。既定は 0（完全一致）')
    parser.add_argument('--include-calc-time', action='store_true', help='calc_time.csv も比べる')
    args = parser.parse_args()

    for dir_path in [args.base_dir, args.target_dir]:
        if not dir_path.is_dir():
            print(f"ディレクトリがない: {dir_path}", file=sys.stderr)
            return 2

    base_map = collectCsvFiles(args.base_dir, args.include_calc_time)
    target_map = collectCsvFiles(args.target_dir, args.include_calc_time)

    if not base_map:
        print(f"CSV が見つからない: {args.base_dir}", file=sys.stderr)
        return 2

    num_ok = 0
    failed_list = []

    for relative_path in sorted(set(base_map) | set(target_map)):
        if relative_path not in target_map:
            failed_list.append((relative_path, ['比較側にファイルがない']))
            continue
        if relative_path not in base_map:
            failed_list.append((relative_path, ['基準側にファイルがない']))
            continue

        base_df = pd.read_csv(base_map[relative_path])
        target_df = pd.read_csv(target_map[relative_path])
        problems = compareFrames(base_df, target_df, args.atol)

        if problems:
            failed_list.append((relative_path, problems))
        else:
            num_ok += 1

    for relative_path, problems in failed_list:
        print(f"NG  {relative_path}")
        for problem in problems:
            print(f"      {problem}")

    num_total = num_ok + len(failed_list)
    print(f"一致: {num_ok}/{num_total} ファイル（atol={args.atol}）")
    return 0 if not failed_list else 1


if __name__ == '__main__':
    sys.exit(main())
