"""道路網のオブジェクト（道路・交差点・リンク・信号・計測器など）を作り，紐づける。

次の 3 段階を，この順に 1 か所で行う。

1. 作成（_createElements）: COM / CSV から各要素を作り，Network の台帳（network.roads など）に入れる。
   要素のコンストラクタは，自分の値（_initProps）と紐づけの置き場（_initRelations）を用意するだけで，
   ほかの要素には触らない。
2. 紐づけ（_connectElements）: 要素どうしの参照を張る。
3. 検証（_validate）: 紐づけ漏れ（None のまま）や重複がないかを確かめる。

紐づけの順番は，Container に要素を入れる順番（ひいては制御器や集計の処理順）を決めるので変えないこと。
tests/unit/network/test_network_topology.py で，紐づけの結果を Container の要素の順番まで固定している。

COM の値は，コレクションごとに `GetMultipleAttributes` の 1 回でまとめて読む（TOPOLOGY_ATTRIBUTES）。
要素ごとに `AttValue` を呼ぶと，`.` をたどるたびに COM の往復が起きて遅いため（7-4-1 で約 12 秒 → 数十ミリ秒）。
関係先は 'Lane\\Link\\No' のような関係パスで読む（Vissim 2021 で使えることを確認済み）。
"""
import math
from functools import reduce

from objects.data_collections import (
    DataCollectionMeasurement,
    DataCollectionMeasurements,
    DataCollectionPoint,
    DataCollectionPoints,
)
from objects.delay_measurements import DelayMeasurement, DelayMeasurements
from objects.intersections import Intersection, Intersections
from objects.links import Lane, Lanes, Link, Links
from objects.queue_counters import QueueCounter, QueueCounters
from objects.road_connections import connect_roads
from objects.roads import Road, Roads
from objects.signal_controllers import SignalController, SignalControllers, SignalGroup, SignalGroups
from objects.signal_heads import SignalHead, SignalHeads
from objects.travel_time_measurements import TravelTimeMeasurement, TravelTimeMeasurements
from objects.vehicle_inputs import VehicleInput, VehicleInputs
from objects.vehicle_routing_decisions import (
    VehicleRoute,
    VehicleRoutes,
    VehicleRoutingDecision,
    VehicleRoutingDecisions,
)

# 初期化で読む COM の属性（コレクション名 -> 属性名）。tests/helpers/record_vissim_net.py もこれを記録する。
TOPOLOGY_ATTRIBUTES = {
    'Links': ('No', 'ToLink\\No', 'FromLink\\No', 'ToLane\\Index', 'FromLane\\Index', 'Length2D', 'ToPos', 'FromPos'),
    'Lanes': ('Index',),
    'VehicleInputs': ('No', 'Link\\No'),
    'VehicleRoutingDecisionsStatic': ('No', 'Link\\No'),
    'VehRoutSta': ('No', 'DestLink\\No'),
    # 信号グループの SigHeads はまとめて読めないので，信号灯器の側から 'SG\\SC\\No' と 'SG\\No' で引く
    'SignalHeads': ('No', 'Lane\\Link\\No', 'Lane\\Index', 'SG\\SC\\No', 'SG\\No'),
    'SignalControllers': ('No',),
    'SGs': ('No',),
    'QueueCounters': ('No', 'Link\\No'),
    'VehicleTravelTimeMeasurements': ('No', 'StartLink\\No', 'EndLink\\No'),
    # 複数の要素を指す属性は '1,2' のようなカンマ区切りの文字列で返る
    'DelayMeasurements': ('No', 'VehTravTmMeas'),
    'DataCollectionPoints': ('No', 'Pos', 'Lane\\Link\\No', 'Lane\\Index'),
    'DataCollectionMeasurements': ('No', 'DataCollectionPoints'),
}


def parseNumbers(value):
    """複数の要素を指す属性の値（'1,2' や 1）を，番号の list にする。"""
    if value is None or value == '':
        return []
    return [int(number) for number in str(value).split(',')]


class NetworkBuilder:
    def __init__(self, network):
        self.network = network
        self.config = network.config
        self.com = network.com
        self.port = network.vissim.simulator_port

        # id(要素) -> 初期化で読んだ COM の属性（紐づけで使う）
        self.attributes_map = {}
        return

    def build(self):
        self._createElements()
        self._connectElements()
        self._validate()
        return

    # ------------------------------------------------------------------
    # 1. 作成
    # ------------------------------------------------------------------
    def _createElements(self):
        network = self.network
        net_com = self.com

        # roads and intersections (from CSV)
        network.roads = self._makeLedger(Roads)
        for _, road_row in self.config.get('roads_df').iterrows():
            network.roads.add(Road(road_row, network.roads))

        network.intersections = self._makeLedger(Intersections)
        for _, intersection_row in self.config.get('intersections_df').iterrows():
            network.intersections.add(Intersection(intersection_row, network.intersections))

        # links and their lanes
        links_com = self.port.get_child(net_com, 'Links')
        network.links = self._makeLedger(Links, com=links_com)
        link_info_map = self._makeLinkInfoMap()
        for link_com, attributes in self._readElements(links_com, 'Links'):
            link = Link(com=link_com, links=network.links, link_info=link_info_map.get(int(attributes['No']), {}), attributes=attributes)
            self._add(network.links, link, attributes)

            link.lanes = self._makeContainer(Lanes, link, link=link, network=network)
            for lane_com, lane_attributes in self._readElements(self.port.get_child(link_com, 'Lanes'), 'Lanes'):
                link.lanes.add(Lane(lane_com, link.lanes, lane_attributes))

        vehicle_inputs_com = self.port.get_child(net_com, 'VehicleInputs')
        network.vehicle_inputs = self._makeLedger(VehicleInputs, com=vehicle_inputs_com)
        for vehicle_input_com, attributes in self._readElements(vehicle_inputs_com, 'VehicleInputs'):
            self._add(network.vehicle_inputs, VehicleInput(vehicle_input_com, network.vehicle_inputs, attributes), attributes)

        # vehicle routing decisions and their vehicle routes
        routing_decisions_com = self.port.get_child(net_com, 'VehicleRoutingDecisionsStatic')
        network.vehicle_routing_decisions = self._makeLedger(VehicleRoutingDecisions, com=routing_decisions_com)
        for vehicle_routing_decision_com, attributes in self._readElements(routing_decisions_com, 'VehicleRoutingDecisionsStatic'):
            vehicle_routing_decision = VehicleRoutingDecision(vehicle_routing_decision_com, network.vehicle_routing_decisions, attributes)
            self._add(network.vehicle_routing_decisions, vehicle_routing_decision, attributes)

            vehicle_routes_com = self.port.get_child(vehicle_routing_decision_com, 'VehRoutSta')
            vehicle_routing_decision.vehicle_routes = self._makeContainer(
                VehicleRoutes, vehicle_routing_decision,
                vehicle_routing_decision=vehicle_routing_decision,
                com=vehicle_routes_com,
            )
            for vehicle_route_com, route_attributes in self._readElements(vehicle_routes_com, 'VehRoutSta'):
                vehicle_route = VehicleRoute(vehicle_route_com, vehicle_routing_decision.vehicle_routes, route_attributes)
                self._add(vehicle_routing_decision.vehicle_routes, vehicle_route, route_attributes)

        signal_heads_com = self.port.get_child(net_com, 'SignalHeads')
        network.signal_heads = self._makeLedger(SignalHeads, com=signal_heads_com)
        for signal_head_com, attributes in self._readElements(signal_heads_com, 'SignalHeads'):
            self._add(network.signal_heads, SignalHead(signal_head_com, network.signal_heads, attributes), attributes)

        # signal controllers and their signal groups
        signal_controllers_com = self.port.get_child(net_com, 'SignalControllers')
        network.signal_controllers = self._makeLedger(SignalControllers, com=signal_controllers_com)
        for signal_controller_com, attributes in self._readElements(signal_controllers_com, 'SignalControllers'):
            signal_controller = SignalController(signal_controller_com, network.signal_controllers, attributes)
            network.signal_controllers.add(signal_controller)

            signal_groups_com = self.port.get_child(signal_controller_com, 'SGs')
            signal_controller.signal_groups = self._makeContainer(
                SignalGroups, signal_controller,
                signal_controller=signal_controller,
                network=network,
                com=signal_groups_com,
            )
            for signal_group_com, group_attributes in self._readElements(signal_groups_com, 'SGs'):
                signal_controller.signal_groups.add(SignalGroup(signal_group_com, signal_controller.signal_groups, group_attributes))

        # measurements
        queue_counters_com = self.port.get_child(net_com, 'QueueCounters')
        network.queue_counters = self._makeLedger(QueueCounters, com=queue_counters_com)
        for queue_counter_com, attributes in self._readElements(queue_counters_com, 'QueueCounters'):
            self._add(network.queue_counters, QueueCounter(queue_counter_com, network.queue_counters, attributes), attributes)

        travel_time_measurements_com = self.port.get_child(net_com, 'VehicleTravelTimeMeasurements')
        network.travel_time_measurements = self._makeLedger(TravelTimeMeasurements, com=travel_time_measurements_com)
        for travel_time_measurement_com, attributes in self._readElements(travel_time_measurements_com, 'VehicleTravelTimeMeasurements'):
            travel_time_measurement = TravelTimeMeasurement(travel_time_measurement_com, network.travel_time_measurements, attributes)
            self._add(network.travel_time_measurements, travel_time_measurement, attributes)

        delay_measurements_com = self.port.get_child(net_com, 'DelayMeasurements')
        network.delay_measurements = self._makeLedger(DelayMeasurements, com=delay_measurements_com)
        for delay_measurement_com, attributes in self._readElements(delay_measurements_com, 'DelayMeasurements'):
            self._add(network.delay_measurements, DelayMeasurement(delay_measurement_com, network.delay_measurements, attributes), attributes)

        data_collection_points_com = self.port.get_child(net_com, 'DataCollectionPoints')
        network.data_collection_points = self._makeLedger(DataCollectionPoints, com=data_collection_points_com)
        for data_collection_point_com, attributes in self._readElements(data_collection_points_com, 'DataCollectionPoints'):
            data_collection_point = DataCollectionPoint(data_collection_point_com, network.data_collection_points, attributes)
            self._add(network.data_collection_points, data_collection_point, attributes)

        data_collection_measurements_com = self.port.get_child(net_com, 'DataCollectionMeasurements')
        network.data_collection_measurements = self._makeLedger(DataCollectionMeasurements, com=data_collection_measurements_com)
        for data_collection_measurement_com, attributes in self._readElements(data_collection_measurements_com, 'DataCollectionMeasurements'):
            data_collection_measurement = DataCollectionMeasurement(data_collection_measurement_com, network.data_collection_measurements, attributes)
            self._add(network.data_collection_measurements, data_collection_measurement, attributes)
        return

    def _readElements(self, collection_com, collection_name):
        """コレクションの要素の COM と，初期化で読む属性（{属性名: 値}）の組の list。属性は 1 回でまとめて読む。"""
        attribute_names = TOPOLOGY_ATTRIBUTES[collection_name]
        element_coms = self.port.get_all(collection_com)
        rows = self.port.read_attributes(collection_com, attribute_names)
        if len(element_coms) != len(rows):
            raise ValueError(f"{collection_name}: {len(element_coms)} elements, but {len(rows)} attribute rows.")
        return [(element_com, dict(zip(attribute_names, row))) for element_com, row in zip(element_coms, rows)]

    def _add(self, container, element, attributes):
        """要素を Container に入れ，紐づけで使う属性を覚えておく。"""
        container.add(element)
        self.attributes_map[id(element)] = attributes
        return

    def _attributes(self, element):
        return self.attributes_map[id(element)]

    @staticmethod
    def _makeContainer(container_class, upper_object, **attributes):
        """Container を作り，持ち主などの属性（attributes）を持たせる。"""
        container = container_class(upper_object)
        for name, value in attributes.items():
            container.set(name, value)
        return container

    def _makeLedger(self, container_class, com=None):
        """Network の台帳（network.links など）。毎ステップの一括取得に使う com を持たせる。"""
        attributes = {'network': self.network}
        if com is not None:
            attributes['com'] = com
        return self._makeContainer(container_class, self.network, **attributes)

    def _makeLinkInfoMap(self):
        """リンクの番号 -> {'input_volume': 流入量, 'type': main / right / left}（CSV に書いてあるものだけ）"""
        link_info_map = {}
        inflow_name = self.network.simulation.get('inflow_name')
        link_input_tags_df = self.config.get('link_input_tags_df_map')[inflow_name]
        for _, link_input_tag_row in link_input_tags_df.iterrows():
            link_info_map[int(link_input_tag_row['link_id'])] = {
                'input_volume': int(link_input_tag_row['input_volume'])
            }

        road_link_tags_df = self.config.get('road_link_tags_df')
        for _, road_link_tag_row in road_link_tags_df.iterrows():
            if int(road_link_tag_row['link_id']) not in link_info_map:
                link_info_map[int(road_link_tag_row['link_id'])] = {}
            link_info_map[int(road_link_tag_row['link_id'])]['type'] = road_link_tag_row['type']
        return link_info_map

    # ------------------------------------------------------------------
    # 2. 紐づけ（この順番で行う）
    # ------------------------------------------------------------------
    def _connectElements(self):
        self._connectIntersectionsAndRoads()
        self._connectLinks()
        self._connectVehicleInputs()
        self._connectVehicleRoutingDecisions()
        self._connectSignalHeads()
        self._connectSignalControllers()
        self._connectQueueCounters()
        self._connectTravelTimeMeasurements()
        self._connectDelayMeasurements()
        self._connectDataCollectionPoints()
        self._connectDataCollectionMeasurements()
        return

    def _connectIntersectionsAndRoads(self):
        for intersection in self.network.intersections.getAll():
            self._connectIntersectionRoads(intersection, 'input')
            self._setTurnRatios(intersection)
            self._connectIntersectionRoads(intersection, 'output')
        return

    def _connectIntersectionRoads(self, intersection, road_type):
        if road_type == 'input':
            intersection_roads = intersection.input_roads
        elif road_type == 'output':
            intersection_roads = intersection.output_roads
        else:
            raise NotImplementedError(f"Not supported road type: {road_type}")

        tags_df = self.config.get('intersection_road_tags_df')
        target_tags_df = tags_df[
            (tags_df['intersection_id'] == intersection.get('id')) &
            (tags_df['type'] == road_type)
        ]

        # connect intersection and roads
        for _, tag_row in target_tags_df.iterrows():
            road = self.network.roads[tag_row['road_id']]
            intersection_roads.add(road, tag_row['order_id'])

            if road_type == 'input':
                road.output_intersection = intersection
            else:
                road.input_intersection = intersection

        # validation of the number of roads
        if intersection_roads.count() != intersection.get('num_roads'):
            raise Exception(f"Intersection {intersection.get('id')} has {intersection.get('num_roads')} roads, but roads object has {intersection_roads.count()} {road_type} roads.")
        return

    def _setTurnRatios(self, intersection):
        # set turn_ratios for each input road
        input_roads = intersection.input_roads
        tags_df = self.config.get('intersection_turn_ratio_tags_df')
        target_tags_df = tags_df[tags_df['intersection_id'] == intersection.get('id')]
        turn_ratio_df = self.config.get('turn_ratio_df_map')[input_roads.count()]

        for _, tag_row in target_tags_df.iterrows():
            road_order_id = tag_row['road_order_id']
            turn_ratio_template_id = tag_row['turn_ratio_template_id']
            turn_ratio_record = turn_ratio_df[turn_ratio_df['id'] == turn_ratio_template_id]
            turn_ratios = {}
            for order_id in range(1, input_roads.count()):
                turn_ratios[order_id] = turn_ratio_record[f"ratio{order_id}"].to_numpy()[0]

            road = input_roads[road_order_id]
            road.turn_ratios = turn_ratios
        return

    def _connectLinks(self):
        links = self.network.links

        # connect connectors to links and lanes
        for link in links.getAll():
            if link.get('type') != 'connector':
                continue

            # set from_link and to_link
            attributes = self._attributes(link)
            link.from_link = links[int(attributes['FromLink\\No'])]
            link.from_link.to_links.add(link)
            link.to_link = links[int(attributes['ToLink\\No'])]
            link.to_link.from_links.add(link)

            # set to_lane and from_lane
            link.to_lane = link.to_link.lanes[int(attributes['ToLane\\Index'])]
            link.from_lane = link.from_link.lanes[int(attributes['FromLane\\Index'])]
            if link.to_link.get('type') in ['main', 'link']:
                link.to_lane.from_connectors.add(link)
                link.from_lane.to_connectors.add(link)
            elif link.to_link.get('type') in ['left', 'right']:
                link.to_lane.from_connector = link
                link.from_lane.to_connectors.add(link)
            else:
                raise NotImplementedError(f"Not supported link type for lane connection: {link.to_link.get('type')}")

        # connect links (main, right, left) to roads
        road_link_tags_df = self.config.get('road_link_tags_df')
        for _, road_link_tag_row in road_link_tags_df.iterrows():
            link = links[int(road_link_tag_row['link_id'])]
            road = self.network.roads[int(road_link_tag_row['road_id'])]

            link.road = road
            road.links.add(link)
            road.set('inflow_volume', link.get('input_volume'))

            if link.get('type') == 'main':
                road.main_link = link
                road.set('length', link.get('length'))
            elif link.get('type') == 'right':
                road.right_link = link
            elif link.get('type') == 'left':
                road.left_link = link
            else:
                raise NotImplementedError(f"Not supported link type: {link.get('type')}")

        # connect connectors to intersections, roads, and the next roads
        for link in links.getAll():
            if link.get('type') != 'connector':
                continue

            if link.to_link.get('type') in ['main', 'link']:
                # multiple intersection scenario: connector from an output road to the next intersection's input road
                if link.to_link.road.input_intersection is None:
                    from_road = link.from_link.get('road')
                    if from_road is not None:
                        connect_roads(from_road, link.to_link.road)
                    continue

                link.intersection = link.to_link.road.input_intersection
                link.intersection.connectors.add(link)

            elif link.to_link.get('type') == 'right':
                link.road = link.to_link.road
                link.road.right_connector = link
                link.road.links.add(link)

            elif link.to_link.get('type') == 'left':
                link.road = link.to_link.road
                link.road.left_connector = link
                link.road.links.add(link)

            else:
                raise NotImplementedError(f"Not supported link type for road connection: {link.to_link.get('type')}")
        return

    def _connectVehicleInputs(self):
        for vehicle_input in self.network.vehicle_inputs.getAll():
            link = self.network.links[int(self._attributes(vehicle_input)['Link\\No'])]
            vehicle_input.link = link
            link.set('vehicle_input', vehicle_input)
        return

    def _connectVehicleRoutingDecisions(self):
        for vehicle_routing_decision in self.network.vehicle_routing_decisions.getAll():
            # set link
            link = self.network.links[int(self._attributes(vehicle_routing_decision)['Link\\No'])]
            vehicle_routing_decision.link = link
            link.vehicle_routing_decision = vehicle_routing_decision

            # set road
            road = link.road
            vehicle_routing_decision.road = road
            road.vehicle_routing_decision = vehicle_routing_decision

            # set vehicle_routes
            self._connectVehicleRoutes(vehicle_routing_decision)

            # set turn_ratios and num_routes_map
            vehicle_routing_decision.turn_ratios = road.get('turn_ratios')
            num_routes_map = {route_id: 0 for route_id in range(road.output_intersection.get('num_roads'))}
            for vehicle_route in vehicle_routing_decision.vehicle_routes.getAll():
                route_id = vehicle_route.get('route_id')
                num_routes_map[route_id] += 1
            vehicle_routing_decision.num_routes_map = num_routes_map

            # set turn_ratio for each vehicle_route
            lcm = reduce(math.lcm, list(num_routes for num_routes in num_routes_map.values() if num_routes > 0))
            for vehicle_route in vehicle_routing_decision.vehicle_routes.getAll():
                route_id = vehicle_route.get('route_id')
                vehicle_route.set('turn_ratio', vehicle_routing_decision.turn_ratios[route_id] / num_routes_map[route_id] * lcm)
        return

    def _connectVehicleRoutes(self, vehicle_routing_decision):
        # make road_route_map (road id -> route id seen from the road of the vehicle routing decision)
        road = vehicle_routing_decision.road
        intersection = road.output_intersection

        road_order_map = intersection.get('road_order_map')
        target_order_id = road_order_map[road.get('id')]
        num_roads = intersection.get('num_roads')

        road_route_map = {}
        for road_id, order_id in road_order_map.items():
            route_id = (order_id - target_order_id) % num_roads
            road_route_map[road_id] = route_id

        for vehicle_route in vehicle_routing_decision.vehicle_routes.getAll():
            # set connector
            connector = self.network.links[int(self._attributes(vehicle_route)['DestLink\\No'])]
            vehicle_route.connector = connector
            connector.vehicle_route = vehicle_route
            vehicle_route.route_id = road_route_map[connector.to_link.road.get('id')]

            # set lane
            lane = connector.lanes.getAll()[0]
            vehicle_route.lane = lane
            lane.vehicle_route = vehicle_route
        return

    def _connectSignalHeads(self):
        for signal_head in self.network.signal_heads.getAll():
            # set connector
            attributes = self._attributes(signal_head)
            connector = self.network.links[int(attributes['Lane\\Link\\No'])]
            signal_head.connector = connector
            connector.signal_head = signal_head

            # set lane
            lane = connector.lanes[int(attributes['Lane\\Index'])]
            signal_head.lane = lane
            lane.signal_head = signal_head

            # set vehicle_route
            vehicle_route = connector.vehicle_route
            signal_head.vehicle_route = vehicle_route
            vehicle_route.signal_head = signal_head
            signal_head.route_id = vehicle_route.get('route_id')
        return

    def _connectSignalControllers(self):
        # (信号制御器の番号, 信号グループの番号) -> 信号灯器の list（信号灯器の台帳の順）
        signal_heads_map = {}
        for signal_head in self.network.signal_heads.getAll():
            attributes = self._attributes(signal_head)
            key = (int(attributes['SG\\SC\\No']), int(attributes['SG\\No']))
            signal_heads_map.setdefault(key, []).append(signal_head)

        for signal_controller in self.network.signal_controllers.getAll():
            for signal_group in signal_controller.signal_groups.getAll():
                self._connectSignalGroup(signal_group, signal_heads_map.get((signal_controller.get('id'), signal_group.get('id')), []))

            self._connectSignalControllerToIntersection(signal_controller)
        return

    def _connectSignalGroup(self, signal_group, signal_heads):
        # set signal_heads
        for signal_head in signal_heads:
            signal_group.signal_heads.add(signal_head)

        # set road
        road_list = []
        for signal_head in signal_group.signal_heads.getAll():
            road = signal_head.connector.from_link.road
            if road not in road_list:
                road_list.append(road)

        if len(road_list) != 1:
            raise Exception(f"SignalGroup {signal_group.get('id')} has multiple possible roads: {[road.get('id') for road in road_list]}. Please check the signal head connections.")

        signal_group.road = road_list[0]
        signal_group.road.signal_groups.add(signal_group)

        # set route_id and update route_signal_group_map
        route_list = []
        for signal_head in signal_group.signal_heads.getAll():
            if signal_head.get('route_id') not in route_list:
                route_list.append(signal_head.get('route_id'))

        if len(route_list) != 1:
            raise Exception(f"SignalGroup {signal_group.get('id')} has multiple possible route IDs: {route_list}. Please check the signal head connections.")

        signal_group.route_id = route_list[0]
        signal_group.road.get('route_signal_group_map')[signal_group.route_id] = signal_group.get('id')
        return

    def _connectSignalControllerToIntersection(self, signal_controller):
        # set intersection (the intersection whose input roads are the roads of the signal groups)
        input_road_list = []
        for signal_group in signal_controller.signal_groups.getAll():
            input_road_list.append(signal_group.road.get('id'))
        input_road_list = sorted(list(set(input_road_list)))

        for intersection in self.network.intersections.getAll():
            if input_road_list == sorted(intersection.input_roads.getMultiAttValues('id')):
                signal_controller.intersection = intersection
                break

        if signal_controller.intersection is None:
            raise ValueError(f"SignalController {signal_controller.get('id')} has no intersection whose input roads are {input_road_list}.")

        signal_controller.intersection.signal_controller = signal_controller

        # set phase_map and num_phases
        num_roads = signal_controller.intersection.get('num_roads')
        phases_df = self.config.get('phases_df_map')[num_roads]
        phase_map = {}
        for _, phase_row in phases_df.iterrows():
            tmp_signal_group_ids = []
            for signal_group_order in range(1, num_roads + 1):
                tmp_signal_group_ids.append(int(phase_row[f"signal_group{signal_group_order}"]))

            phase_map[int(phase_row['id'])] = tmp_signal_group_ids
        signal_controller.phase_map = phase_map
        signal_controller.num_phases = len(phase_map)
        return

    def _connectQueueCounters(self):
        for queue_counter in self.network.queue_counters.getAll():
            # set link
            queue_counter.link = self.network.links[int(self._attributes(queue_counter)['Link\\No'])]
            queue_counter.link.queue_counter = queue_counter

            # set road
            queue_counter.road = queue_counter.link.road
            queue_counter.road.queue_counters.add(queue_counter)
        return

    def _connectTravelTimeMeasurements(self):
        for travel_time_measurement in self.network.travel_time_measurements.getAll():
            # set link
            attributes = self._attributes(travel_time_measurement)
            start_link = self.network.links[int(attributes['StartLink\\No'])]
            end_link = self.network.links[int(attributes['EndLink\\No'])]
            travel_time_measurement.start_link = start_link
            travel_time_measurement.end_link = end_link

            if end_link.travel_time_measurements is None:
                end_link.travel_time_measurements = TravelTimeMeasurements(end_link)

            start_link.travel_time_measurements.add(travel_time_measurement)
            end_link.travel_time_measurements.add(travel_time_measurement)

            # set road
            travel_time_measurement.road = start_link.road
            travel_time_measurement.road.travel_time_measurements.add(travel_time_measurement)

            # set vehicle_route and vehicle_routing_decision
            vehicle_route = end_link.vehicle_route
            travel_time_measurement.vehicle_route = vehicle_route
            vehicle_route.travel_time_measurement = travel_time_measurement
            travel_time_measurement.route_id = vehicle_route.get('route_id')
            travel_time_measurement.vehicle_routing_decision = vehicle_route.vehicle_routing_decision
            travel_time_measurement.vehicle_routing_decision.travel_time_measurements.add(travel_time_measurement)
        return

    def _connectDelayMeasurements(self):
        delay_measurements = self.network.delay_measurements

        # connect to travel_time_measurements
        for delay_measurement in delay_measurements.getAll():
            measurement_ids = parseNumbers(self._attributes(delay_measurement)['VehTravTmMeas'])

            # 複数のVehicleTravelTimeMeasurementに接続することも可能であるが，それは認めない
            if len(measurement_ids) > 1:
                raise ValueError('DelayMeasurement is connected to multiple VehicleTravelTimeMeasurements.')

            travel_time_measurement = self.network.travel_time_measurements[measurement_ids[0]]

            delay_measurement.set('travel_time_measurement', travel_time_measurement)
            travel_time_measurement.set('delay_measurement', delay_measurement)

        # connect to links and roads
        for delay_measurement in delay_measurements.getAll():
            # start and end links of the travel_time_measurement
            travel_time_measurement = delay_measurement.travel_time_measurement
            start_link = travel_time_measurement.start_link
            end_link = travel_time_measurement.end_link

            delay_measurement.links.add(start_link)
            delay_measurement.links.add(end_link)
            delay_measurement.type_link_map['start'] = start_link.get('id')
            delay_measurement.type_link_map['end'] = end_link.get('id')

            # make delay_measurements of the links if not exists
            if start_link.has('delay_measurements') == False:
                start_link.set('delay_measurements', DelayMeasurements(start_link))
            if end_link.has('delay_measurements') == False:
                end_link.set('delay_measurements', DelayMeasurements(end_link))

            start_link.delay_measurements.add(delay_measurement)
            end_link.delay_measurements.add(delay_measurement)

            # start_link側のみ紐づくroadオブジェクトとも紐づける（end_linkはconnectorなのでroadは存在しない）
            road = start_link.road
            road.delay_measurements.add(delay_measurement)
            delay_measurement.set('road', road)

        # connect to vehicle_routes and vehicle_routing_decisions
        for delay_measurement in delay_measurements.getAll():
            end_link = delay_measurement.end_link
            vehicle_route = end_link.vehicle_route
            vehicle_route.set('delay_measurement', delay_measurement)
            delay_measurement.set('vehicle_route', vehicle_route)

            start_link = delay_measurement.start_link
            vehicle_routing_decision = start_link.vehicle_routing_decision
            vehicle_routing_decision.delay_measurements.add(delay_measurement)
            delay_measurement.set('vehicle_routing_decision', vehicle_routing_decision)
        return

    def _connectDataCollectionPoints(self):
        for data_collection_point in self.network.data_collection_points.getAll():
            attributes = self._attributes(data_collection_point)

            # set link and lane
            link = self.network.links[int(attributes['Lane\\Link\\No'])]
            data_collection_point.link = link
            link.data_collection_points.add(data_collection_point)
            data_collection_point.lane = link.lanes[int(attributes['Lane\\Index'])]
            data_collection_point.lane.data_collection_point = data_collection_point

            # set type (intersection, input, output)
            if link.get('type') == 'connector':
                if link.intersection is not None:
                    data_collection_point.type = 'intersection'
                else:
                    raise NotImplementedError(f"Unsupported connector link for DataCollectionPoint {data_collection_point.get('id')} on Link {link.get('id')}: intersection is None")
            else:
                if link.road.input_intersection is not None:
                    data_collection_point.type = 'output'
                elif link.road.output_intersection is not None:
                    data_collection_point.type = 'input'
                else:
                    raise NotImplementedError(f"Unsupported road connection for DataCollectionPoint {data_collection_point.get('id')} on Link {link.get('id')}: input_intersection is None and output_intersection is None")

            # set vehicle_route, signal_head and route_id
            if data_collection_point.type == 'intersection':
                data_collection_point.vehicle_route = link.vehicle_route
                data_collection_point.signal_head = link.signal_head
                data_collection_point.route_id = data_collection_point.vehicle_route.get('route_id')

            # set road
            if data_collection_point.type == 'intersection':
                data_collection_point.road = link.from_link.road
            else:
                data_collection_point.road = link.road
            data_collection_point.road.data_collection_points.add(data_collection_point)
        return

    def _connectDataCollectionMeasurements(self):
        for data_collection_measurement in self.network.data_collection_measurements.getAll():
            data_collection_point_ids = parseNumbers(self._attributes(data_collection_measurement)['DataCollectionPoints'])
            for data_collection_point_id in data_collection_point_ids:
                data_collection_point = self.network.data_collection_points[data_collection_point_id]
                data_collection_measurement.data_collection_points.add(data_collection_point)
                data_collection_point.data_collection_measurements.add(data_collection_measurement)

            data_collection_points = data_collection_measurement.data_collection_points
            data_collection_measurement.type = 'single' if data_collection_points.count() == 1 else 'multiple'

            if data_collection_measurement.type == 'single':
                data_collection_measurement.data_collection_point = data_collection_points.getAll()[0]
                data_collection_measurement.data_collection_point.data_collection_measurement = data_collection_measurement
        return

    # ------------------------------------------------------------------
    # 3. 検証
    # ------------------------------------------------------------------
    def _validate(self):
        errors = []

        # every intersection has its own signal controller
        intersection_controller_ids = {}
        for signal_controller in self.network.signal_controllers.getAll():
            intersection_id = signal_controller.intersection.get('id')
            intersection_controller_ids.setdefault(intersection_id, []).append(signal_controller.get('id'))
        for intersection in self.network.intersections.getAll():
            controller_ids = intersection_controller_ids.get(intersection.get('id'), [])
            if len(controller_ids) != 1:
                errors.append(f"Intersection {intersection.get('id')} must have one signal controller, but has {controller_ids}.")

        # every road has a main link, and every input road has turn ratios and a vehicle routing decision
        for road in self.network.roads.getAll():
            if road.main_link is None:
                errors.append(f"Road {road.get('id')} has no main link.")
            if road.output_intersection is None:
                continue
            if road.turn_ratios is None:
                errors.append(f"Road {road.get('id')} is an input road of Intersection {road.output_intersection.get('id')}, but has no turn ratios.")
            if road.vehicle_routing_decision is None:
                errors.append(f"Road {road.get('id')} is an input road of Intersection {road.output_intersection.get('id')}, but has no vehicle routing decision.")

        # every connector is connected to links
        for link in self.network.links.getAll():
            if link.get('type') == 'connector' and (link.from_link is None or link.to_link is None):
                errors.append(f"Connector {link.get('id')} is not connected to links.")

        if errors:
            raise ValueError("Invalid road network:\n" + "\n".join(errors))
        return
