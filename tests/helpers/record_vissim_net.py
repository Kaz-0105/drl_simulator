"""Vissim の道路網（初期化で読む COM の値）を JSON に書き出す。Vissim が必要。

書き出した JSON は tests/fakes/vissim_net.py の FakeVissimNet で読み込み，
Vissim なしで道路網のオブジェクトの作成と紐づけをテストするのに使う。

使い方: uv run python -m tests.helpers.record_vissim_net 7-4-1 9-3-1 ...
出力先: tests/fixtures/vissim_net/<レイアウト名>.json

値は COM が返したまま（型も変えずに）保存する。
NetworkBuilder と同じく，コレクションごとに TOPOLOGY_ATTRIBUTES の属性を GetMultipleAttributes で読む。
"""
import json
import sys
from pathlib import Path

from libs.layout import findLayoutDirPath, getVissimFilePathMap
from objects.network_builder import TOPOLOGY_ATTRIBUTES

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
OUTPUT_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'vissim_net'

# Net の下のコレクション -> 要素ごとに持つ子のコレクション
NET_COLLECTION_CHILD_MAP = {
    'Links': 'Lanes',
    'VehicleInputs': None,
    'VehicleRoutingDecisionsStatic': 'VehRoutSta',
    'SignalHeads': None,
    'SignalControllers': 'SGs',
    'QueueCounters': None,
    'VehicleTravelTimeMeasurements': None,
    'DelayMeasurements': None,
    'DataCollectionPoints': None,
    'DataCollectionMeasurements': None,
}


def _rows(collection_com, collection_name):
    attribute_names = TOPOLOGY_ATTRIBUTES[collection_name]
    return [dict(zip(attribute_names, row)) for row in collection_com.GetMultipleAttributes(attribute_names)]


def record_net(net):
    """Vissim の Net から，初期化で読む値を dict にまとめる。"""
    net_info = {}
    for collection_name, child_name in NET_COLLECTION_CHILD_MAP.items():
        collection_com = getattr(net, collection_name)
        rows = _rows(collection_com, collection_name)
        if child_name is not None:
            for row, element_com in zip(rows, collection_com.GetAll()):
                row[child_name] = _rows(getattr(element_com, child_name), child_name)
        net_info[collection_name] = rows
    return net_info


def main(layout_names):
    import win32com.client

    OUTPUT_DIR_PATH.mkdir(parents=True, exist_ok=True)
    vissim = win32com.client.Dispatch('Vissim.Vissim')
    try:
        for layout_name in layout_names:
            layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name)
            vissim.LoadNet(str(getVissimFilePathMap(layout_dir_path)['inpx']))
            net_info = record_net(vissim.Net)
            output_file_path = OUTPUT_DIR_PATH / f"{layout_name}.json"
            with open(output_file_path, 'w', encoding='utf-8', newline='\n') as f:
                json.dump(net_info, f, ensure_ascii=False, indent=1)
                f.write('\n')
            print(f"recorded: {output_file_path}")
    finally:
        vissim.Exit()


if __name__ == '__main__':
    main(sys.argv[1:])
