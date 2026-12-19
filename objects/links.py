from libs.container import Container
from libs.object import Object
from objects.data_collections import DataCollectionPoints

import pandas as pd

from objects.travel_time_measurements import TravelTimeMeasurements

class Links(Container):
    """リンクの集まり。Network の台帳（network.links）と，道路・交差点・車線などに属するリンクの集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。
    """
    def __init__(self, upper_object):
        super().__init__()
        
        # set objects
        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    def update(self):
        for link in self.getAll():
            link.update()
    
        self.executor.wait()

        for link in self.getAll():
            link.lanes.update()
        
        return
        
class Link(Object):
    def __init__(self, com, links, link_info, attributes):
        super().__init__()

        self.config = links.config
        self.executor = links.executor
        self.links = links
        self.network = self.links.network

        self.com = com

        self._initProps(link_info, attributes)
        self._initRelations()
        return
    
    @property
    def length(self):
        return self.length_info['length']
    
    @property
    def to_pos(self):
        if self.get('type') != 'connector':
            raise NotImplementedError(f"to_pos is only implemented for connector link. current link type: {self.get('type')}")
        
        return self.length_info['to_pos']
    
    @property
    def from_pos(self):
        if self.get('type') != 'connector':
            raise NotImplementedError(f"from_pos is only implemented for connector link. current link type: {self.get('type')}")
        
        return self.length_info['from_pos'] 
    
    @property
    def current_queue_length(self):
        if self.queue_counter is None:
            raise NotImplementedError("current_queue_length is only implemented for link with queue_counter.")
        
        return self.queue_counter.get('current_queue_length')

    def _initProps(self, link_info, attributes):
        # set id and input_volume
        self.id = int(attributes['No'])
        self.input_volume = link_info['input_volume'] if 'input_volume' in link_info else None

        # set type (main, left, right, link, or connector)
        if 'type' in link_info:
            self.type = link_info['type']
        elif attributes['ToLink\\No'] is None:
            self.type = 'link'
        else:
            self.type = 'connector'

        # set length_info
        self.length_info = {}
        self.length_info['length'] = float(attributes['Length2D'])
        if self.type == 'connector':
            self.length_info['to_pos'] = float(attributes['ToPos'])
            self.length_info['from_pos'] = float(attributes['FromPos'])

        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        # lanes (link.lanes) は NetworkBuilder が車線と一緒に作る
        if self.type == 'connector':
            # set road (NetworkBuilder._connectLinks())
            self.road = None

            # set intersection (NetworkBuilder._connectLinks())
            self.intersection = None

            # set travel_time_measurements (NetworkBuilder._connectTravelTimeMeasurements())
            self.travel_time_measurements = None
            
        elif self.type == 'main':
            # set road (NetworkBuilder._connectLinks())
            self.road = None

            # set travel_time_measurements (NetworkBuilder._connectTravelTimeMeasurements())
            self.travel_time_measurements = TravelTimeMeasurements(self)

            # set vehicle_routing_decision (NetworkBuilder._connectVehicleRoutingDecisions())
            self.vehicle_routing_decision = None

            # set queue_counter (NetworkBuilder._connectQueueCounters())
            self.queue_counter = None

        elif self.type in ['left', 'right']:
            # set road (NetworkBuilder._connectLinks())
            self.road = None

            # set queue_counter (NetworkBuilder._connectQueueCounters())
            self.queue_counter = None

        else:
            raise NotImplementedError(f"Not supported link type: {self.type}")

        # set link (NetworkBuilder._connectLinks())
        if self.type == 'connector':
            self.from_link = None 
            self.to_link = None
            self.to_lane = None
            self.from_lane = None
        elif self.type in ['main', 'link', 'left', 'right']:
            self.from_links = Links(self)
            self.to_links = Links(self)
        else:
            raise NotImplementedError(f"Not supported link type: {self.type}")
        
        if self.type == 'connector':
            # set vehicle_route (NetworkBuilder._connectVehicleRoutingDecisions())
            self.vehicle_route = None

            # set signal_head (NetworkBuilder._connectSignalHeads())
            self.signal_head = None
        
        # set data_collection_points (NetworkBuilder._connectDataCollectionPoints())
        self.data_collection_points = DataCollectionPoints(self)
        return
    
    def update(self):
        self._getVehicleDataFromVissim()
        self.executor.submit(self._makeFormattedVehicleData)
        return
    
    # 車両データとして Vissim から読む属性と，vehicles_df での列名（この順で列ができる）
    VEHICLE_ATTRIBUTE_MAP = {
        'No': 'id',
        'Pos': 'position',
        'Length': 'length',
        'InQueue': 'in_queue',
        'Speed': 'speed',
        'Lane': 'lane_id',
        'VehRoutSta': 'vehicle_route',
        'NextLink': 'next_link_id',
    }

    def resetEpisode(self):
        if self.has('vehicles_df'):
            del self.vehicles_df
        for lane in self.lanes.getAll():
            if lane.has('vehicles_df'):
                del lane.vehicles_df

    def _getVehicleDataFromVissim(self):
        # get all attributes of all vehicles on this link in one COM call
        attribute_names = tuple(Link.VEHICLE_ATTRIBUTE_MAP.keys())
        vehicle_rows = self.network.vissim.simulator_port.read_vehicle_attributes(
            self.com,
            attribute_names,
        )

        self.vehicles_df = {}

        # if there is no vehicle, stop early and return
        if len(vehicle_rows) == 0:
            self.vehicles_df['id'] = []
            return

        columns = list(zip(*vehicle_rows))
        for column_name, values in zip(Link.VEHICLE_ATTRIBUTE_MAP.values(), columns):
            self.vehicles_df[column_name] = list(values)

        self.vehicles_df['next_link_id'] = [int(value) if value != None else None for value in self.vehicles_df['next_link_id']]
        return

    def _makeFormattedVehicleData(self):
        # if there is no vehicle, return empty DataFrame
        if len(self.vehicles_df['id']) == 0:
            self.vehicles_df = pd.DataFrame(columns=[
                'id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'link_id',
                'next_link_id', 'road_id', 'route_id',
            ])
            return

        # get link_id list
        self.vehicles_df['link_id'] = [self.id] * len(self.vehicles_df['id'])

        # get road_id list
        road_id = None if not self.has('road') else self.road.get('id')
        self.vehicles_df['road_id'] = [road_id] * len(self.vehicles_df['id'])

        # reshape lane_id ("<link_id>-<lane index>") to only lane number
        self.vehicles_df['lane_id'] = [self._getLaneIndex(lane_str) for lane_str in self.vehicles_df['lane_id']]

        # get route_id_list
        self.vehicles_df['route_id'] = [self._getRouteId(vehicle_route_str) for vehicle_route_str in self.vehicles_df['vehicle_route']]

        # remove vehicle_route column
        self.vehicles_df.pop('vehicle_route')
        
        # change to dataframe
        self.vehicles_df = pd.DataFrame(self.vehicles_df)
        self.vehicles_df = self.vehicles_df.sort_values(by='position', ascending=False)
        self.vehicles_df = self.vehicles_df.reset_index(drop=True)

        return

    def _getLaneIndex(self, lane_str):
        # lane_str is "<link_id>-<lane index>" (e.g. "12-1")
        link_id_str, _, lane_index_str = lane_str.partition('-')
        if link_id_str != str(self.id):
            raise ValueError(f"Lane '{lane_str}' does not belong to Link {self.id}")
        return int(lane_index_str)

    def _getRouteId(self, vehicle_route_str):
        # vehicle_route_str is "<vehicle routing decision id>-<vehicle route id>", or None when the vehicle has no route
        if vehicle_route_str is None:
            return 0

        # route_id of each vehicle route does not change during the simulation, so cache it for each link
        route_id_map = self.__dict__.setdefault('route_id_map', {})
        if vehicle_route_str not in route_id_map:
            decision_id_str, _, route_id_str = vehicle_route_str.partition('-')
            vehicle_routing_decisions = self.links.network.vehicle_routing_decisions
            vehicle_route = vehicle_routing_decisions[int(decision_id_str)].vehicle_routes[int(route_id_str)]
            route_id_map[vehicle_route_str] = vehicle_route.get('route_id')

        return route_id_map[vehicle_route_str]

    @property
    def queue_length(self):
        return self.queue_counter.get('current_queue_length')

class Lanes(Container):
    """車線の集まり。リンクの車線の台帳（link.lanes。NetworkBuilder が作る）と，制御器が集める車線の集まりに使う。"""
    def __init__(self, upper_object):
        super().__init__()

        # set objects
        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    def update(self):
        for lane in self.getAll():
            self.executor.submit(lane.update)
        return

class Lane(Object):
    def __init__(self, com, lanes, attributes):
        super().__init__()

        # set objects
        self.config = lanes.config
        self.executor = lanes.executor
        self.lanes = lanes
        self.link = lanes.link
        self.network = lanes.network

        # set com objects
        self.com = com

        self._initProps(attributes)
        self._initRelations()
        return
    
    @property
    def length(self):
        return self.link.get('length')

    @property
    def num_vehicles(self):
        return self.vehicles_df.shape[0]

    @property
    def num_vehs_in_queue(self):
        return self.vehicles_df[self.vehicles_df['in_queue']].shape[0]
    
    def _initProps(self, attributes):
        self.id = int(attributes['Index'])
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        if self.link.get('type') in ['main', 'link']:
            # set connector (NetworkBuilder._connectLinks())
            self.from_connectors = Links(self)
            self.to_connectors = Links(self)

            # set data_collection_point (NetworkBuilder._connectDataCollectionPoints())
            self.data_collection_point = None

        elif self.link.get('type') in ['left', 'right']:
            # set connector (NetworkBuilder._connectLinks())
            self.from_connector = None
            self.to_connectors = Links(self)

        elif self.link.get('type') == 'connector':
            # set data_collection_point (NetworkBuilder._connectDataCollectionPoints())
            self.data_collection_point = None

            # set signal_head (NetworkBuilder._connectSignalHeads())
            self.signal_head = None

            # set vehicle_route (NetworkBuilder._connectVehicleRoutingDecisions())
            self.vehicle_route = None

        else:
            raise NotImplementedError(f"Not supported link type for lane connection: {self.link.get('type')}")
            
        return

    def update(self):
        # get vehicles_df from link
        vehicles_df = self.link.get('vehicles_df')

        if vehicles_df.empty:
            self.vehicles_df = pd.DataFrame(columns=['id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'link_id', 'road_id', 'route_id'])
            return

        # set vehicles_df for each lane
        self.vehicles_df = vehicles_df[vehicles_df['lane_id'] == self.id].copy()
        return

    
    def __eq__(self, other):
        if self.__class__.__name__ != other.__class__.__name__:
            return False
        
        if self.get('id') != other.get('id'):
            return False
        
        if self.link != other.link:
            return False
        
        return True
