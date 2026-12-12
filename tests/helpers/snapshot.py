"""特性テスト用のスナップショット（今の出力を期待値として保存し，比較する）。

- `ndarray` か `{名前: ndarray}` の dict は `.npz`，それ以外（数値・文字列・list・dict）は `.json` に保存する。
- 期待値ファイルは `tests/fixtures/snapshots/<テストファイルのパス>/<名前>.(npz|json)` に置く。
- 期待値がないとき，または `uv run pytest --update-snapshots` で実行したときは，今の値で期待値を書き出す。
  （期待値がないときはテストを失敗させ，書き出したことを知らせる。）
- 浮動小数点数は相対誤差 1e-9 まで一致とみなす。
"""
import json
import math
from pathlib import Path

import numpy as np

SNAPSHOT_ROOT = Path(__file__).resolve().parents[1] / 'fixtures' / 'snapshots'
REL_TOL = 1e-9
ABS_TOL = 1e-12


class SnapshotMismatch(AssertionError):
    pass


class Snapshot:
    def __init__(self, directory: Path, update: bool):
        self.directory = directory
        self.update = update

    def assert_match(self, name: str, value):
        if _is_array_like(value):
            self._assert_match_arrays(name, value)
        else:
            self._assert_match_json(name, value)

    # --- ndarray ---
    def _assert_match_arrays(self, name, value):
        arrays = {'value': value} if isinstance(value, np.ndarray) else value
        arrays = {key: np.asarray(array) for key, array in arrays.items()}
        path = self.directory / f"{name}.npz"

        if self._write_if_needed(path, lambda: np.savez_compressed(path, **arrays)):
            return

        with np.load(path) as expected:
            assert sorted(expected.files) == sorted(arrays), \
                f"{path.name}: 配列の名前が違います: expected={sorted(expected.files)}, actual={sorted(arrays)}"
            for key, actual in arrays.items():
                np.testing.assert_allclose(
                    actual, expected[key], rtol=REL_TOL, atol=ABS_TOL,
                    err_msg=f"{path.name} の '{key}' が期待値と違います",
                )

    # --- json ---
    def _assert_match_json(self, name, value):
        actual = _to_jsonable(value)
        path = self.directory / f"{name}.json"

        def write():
            path.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

        if self._write_if_needed(path, write):
            return

        expected = json.loads(path.read_text(encoding='utf-8'))
        _assert_close(actual, expected, where=path.name)

    def _write_if_needed(self, path: Path, write) -> bool:
        """期待値を書き出したら True。期待値がなかったときは書き出した上で失敗させる。"""
        if path.exists() and not self.update:
            return False

        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        write()
        if not existed and not self.update:
            raise SnapshotMismatch(f"期待値がなかったので作成しました: {path}（内容を確認してから再実行してください）")
        return True


def _is_array_like(value) -> bool:
    if isinstance(value, np.ndarray):
        return True
    return isinstance(value, dict) and len(value) > 0 and all(isinstance(v, np.ndarray) for v in value.values())


def _to_jsonable(value):
    """json に保存できる形に直す（dict のキーは文字列，tuple は list，numpy の数値は Python の数値）。"""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _assert_close(actual, expected, where):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and sorted(actual) == sorted(expected), \
            f"{where}: キーが違います: expected={sorted(expected)}, actual={sorted(actual) if isinstance(actual, dict) else actual}"
        for key in expected:
            _assert_close(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), \
            f"{where}: 長さが違います: expected={len(expected)}, actual={len(actual) if isinstance(actual, list) else actual}"
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _assert_close(actual_item, expected_item, f"{where}[{index}]")
    elif isinstance(expected, float) or isinstance(actual, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool) \
            and math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL), \
            f"{where}: expected={expected!r}, actual={actual!r}"
    else:
        assert actual == expected, f"{where}: expected={expected!r}, actual={actual!r}"
