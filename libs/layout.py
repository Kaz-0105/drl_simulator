"""`layout/` 以下のレイアウトのディレクトリを扱う関数。

レイアウトは `layout/<グループ>/<layout_name>/` に置く（グループは交差点数など）。
`config.yaml` ではグループを書かず `layout_name` だけを指定し，ここで名前から探す。
"""
from pathlib import Path

# レイアウトのディレクトリであることを示すファイル
LAYOUT_MARKER_FILE_NAME = 'roads.csv'

# Vissim のファイル（network.inpx など）と Vissim の出力（*.err など）を置くディレクトリ
VISSIM_DIR_NAME = 'vissim'


def findLayoutDirPath(layout_root_dir_path: Path, layout_name: str) -> Path:
    """`layout_root_dir_path` 以下から，名前が `layout_name` のレイアウトのディレクトリを探す。"""
    candidates = sorted(
        marker_path.parent
        for marker_path in Path(layout_root_dir_path).rglob(LAYOUT_MARKER_FILE_NAME)
        if marker_path.parent.name == layout_name
    )

    if len(candidates) == 0:
        raise FileNotFoundError(f"Layout not found: {layout_name} (under {layout_root_dir_path})")
    if len(candidates) > 1:
        raise ValueError(f"Layout name is ambiguous: {layout_name} ({', '.join(str(path) for path in candidates)})")
    return candidates[0]


def getVissimFilePathMap(layout_dir_path: Path) -> dict:
    """レイアウトの Vissim のファイル（ネットワークと画面レイアウト）のパス。"""
    vissim_dir_path = Path(layout_dir_path) / VISSIM_DIR_NAME
    return {
        'inpx': vissim_dir_path / 'network.inpx',
        'layx': vissim_dir_path / 'network.layx',
    }
