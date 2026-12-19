import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.helpers.snapshot import SNAPSHOT_ROOT, Snapshot

TESTS_ROOT = Path(__file__).resolve().parent


def pytest_addoption(parser):
    parser.addoption(
        '--update-snapshots',
        action='store_true',
        default=False,
        help='特性テストの期待値（tests/fixtures/snapshots/）を今の出力で作り直す',
    )
    parser.addoption(
        '--smoke-save',
        default=None,
        help='Vissim スモークテストの結果をこのディレクトリに保存する（変更前の before 用）',
    )
    parser.addoption(
        '--smoke-baseline',
        default=None,
        help='Vissim スモークテストの結果を，このディレクトリに保存した before と比べる',
    )


@pytest.fixture(autouse=True)
def fix_random_seed():
    """random / numpy / torch の乱数を毎テスト同じシードで固定する。"""
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    yield


@pytest.fixture
def device():
    """テストはすべて CPU で動かす。"""
    return torch.device('cpu')


@pytest.fixture
def snapshot(request):
    """今の出力を期待値と比べる。使い方: snapshot.assert_match('名前', value)"""
    relative = Path(request.node.path).resolve().relative_to(TESTS_ROOT).with_suffix('')
    return Snapshot(
        directory=SNAPSHOT_ROOT / relative,
        update=request.config.getoption('--update-snapshots'),
    )
