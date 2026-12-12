"""Vissim の道路網（初期化で読む COM の値）を JSON に書き出す。Vissim が必要。

書き出した JSON は tests/fakes/vissim_net.py の FakeVissimNet で読み込み，
Vissim なしで道路網のオブジェクトの作成と紐づけをテストするのに使う。

使い方: uv run python -m tests.helpers.record_vissim_net 7-4-1 9-3-1 ...
出力先: tests/fixtures/vissim_net/<レイアウト名>.json

値は COM が返したまま（型も変えずに）保存する。
"""
import json
import sys
from pathlib import Path

from libs.layout import findLayoutDirPath, getVissimFilePathMap

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
OUTPUT_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'vissim_net'


def _attributes(com, names):
    return {name: com.AttValue(name) for name in names}


def _numbers(collection_com):
    return [element_com.AttValue('No') for element_com in collection_com.GetAll()]


def record_net(net):
    """Vissim の Net から，初期化で読む値を dict にまとめる。"""
    links = []
    for link_com in net.Links.GetAll():
        link = _attributes(link_com, ['No', 'ToLink', 'FromLink', 'Length2D'])
        link['Lanes'] = [_attributes(lane_com, ['Index']) for lane_com in link_com.Lanes.GetAll()]
        if link['ToLink'] is not None:
            link.update(_attributes(link_com, ['ToPos', 'FromPos']))
            link['ToLane'] = _attributes(link_com.ToLane, ['Index'])
            link['FromLane'] = _attributes(link_com.FromLane, ['Index'])
        links.append(link)

    def lane_ref(com):
        # 'Lane\Link\No' と 'Lane\Index'
        return {'Link': _attributes(com.Lane.Link, ['No']), 'Index': com.Lane.AttValue('Index')}

    return {
        'Links': links,
        'QueueCounters': [
            {**_attributes(com, ['No']), 'Link': _attributes(com.Link, ['No'])}
            for com in net.QueueCounters.GetAll()
        ],
        'VehicleTravelTimeMeasurements': [
            {
                **_attributes(com, ['No']),
                'StartLink': _attributes(com.StartLink, ['No']),
                'EndLink': _attributes(com.EndLink, ['No']),
            }
            for com in net.VehicleTravelTimeMeasurements.GetAll()
        ],
        'DelayMeasurements': [
            {**_attributes(com, ['No']), 'VehTravTmMeas': _numbers(com.VehTravTmMeas)}
            for com in net.DelayMeasurements.GetAll()
        ],
        'SignalHeads': [
            {**_attributes(com, ['No']), 'Lane': lane_ref(com)}
            for com in net.SignalHeads.GetAll()
        ],
        'SignalControllers': [
            {
                **_attributes(com, ['No']),
                'SGs': [
                    {**_attributes(sg_com, ['No']), 'SigHeads': _numbers(sg_com.SigHeads)}
                    for sg_com in com.SGs.GetAll()
                ],
            }
            for com in net.SignalControllers.GetAll()
        ],
        'DataCollectionPoints': [
            {**_attributes(com, ['No', 'Pos']), 'Lane': lane_ref(com)}
            for com in net.DataCollectionPoints.GetAll()
        ],
        'DataCollectionMeasurements': [
            {**_attributes(com, ['No']), 'DataCollectionPoints': _numbers(com.DataCollectionPoints)}
            for com in net.DataCollectionMeasurements.GetAll()
        ],
        'VehicleRoutingDecisionsStatic': [
            {
                **_attributes(com, ['No']),
                'Link': _attributes(com.Link, ['No']),
                'VehRoutSta': [
                    {**_attributes(route_com, ['No']), 'DestLink': _attributes(route_com.DestLink, ['No'])}
                    for route_com in com.VehRoutSta.GetAll()
                ],
            }
            for com in net.VehicleRoutingDecisionsStatic.GetAll()
        ],
        'VehicleInputs': [_attributes(com, ['No', 'Link']) for com in net.VehicleInputs.GetAll()],
    }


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
