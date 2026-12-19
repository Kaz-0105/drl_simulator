"""スモークテスト用に，指定したルートディレクトリで 1 回シミュレーションを回す。

使い方: uv run python -m tests.vissim.run_simulator <root_dir>

<root_dir> には config/（config.yaml と meta/）と layout/ を置いておく。
結果（data/）とログ（logs/）も <root_dir> の下に出るので，リポジトリは汚れない。

変更の前後で結果を比べられるように，Python 側の乱数を固定する
（DRL の重みの初期値など）。GPU は呼び出し側で隠して CPU で動かす。
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

from libs.logging_config import configure_logging

SEED = 0


def main(root_dir_path: Path) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    configure_logging(root_dir_path / 'logs' / 'simulator.log')
    from objects.vissim import Vissim

    Vissim(root_dir_path).run()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
