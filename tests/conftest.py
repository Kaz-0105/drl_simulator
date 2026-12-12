import random

import numpy as np
import pytest
import torch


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
