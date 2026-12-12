"""DataFrame をスナップショットに保存できる形（列・dtype・index・値）に直す。

dtype や index の種類まで比べたいので，値だけでなくそれらも残す。NaN / None は None にする。
"""
import math

import pandas as pd


def frame_to_snapshot(df: pd.DataFrame) -> dict:
    return {
        'columns': [str(column) for column in df.columns],
        'dtypes': [str(dtype) for dtype in df.dtypes],
        'index_type': type(df.index).__name__,
        'index': [_plain(value) for value in df.index.tolist()],
        'values': [[_plain(value) for value in row] for row in df.astype(object).values.tolist()],
        'value_types': [[type(value).__name__ for value in row] for row in df.astype(object).values.tolist()],
    }


def _plain(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, 'item'):
        value = value.item()
        if isinstance(value, float) and math.isnan(value):
            return None
    return value
