from libs.container import Container
from libs.object import Object
from objects.links import Links
from objects.signal_controllers import SignalGroups
from objects.queue_counters import QueueCounters
from objects.delay_measurements import DelayMeasurements
from objects.data_collections import DataCollectionPoints

import pandas as pd

from objects.travel_time_measurements import TravelTimeMeasurements


class Roads(Container): 
    """道路の集まり。Network の台帳（network.roads）と，交差点の流入・流出道路（intersection.input_roads など）に使う。

    要素の作成と紐づけは NetworkBuilder が行う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    @property
    def max_length(self):
        max_length = 0
        for road in self.getAll():
            if road.get('length') > max_length:
                max_length = road.get('length')
        
        return max_length
        
    def update(self):
        for road in self.getAll():
            road.update()
        self.executor.wait()        
        return
    
    def sync(self, type):
        for road in self.getAll():
            self.executor.submit(road.sync, type)

        self.executor.wait()
        return

class Road(Object):
    def __init__(self, road_row, roads):
        super().__init__()

        # set objects
        self.config = roads.config
        self.executor = roads.executor
        self.roads = roads
        self.network = roads.network

        self._initProps(road_row)
        self._initRelations()
        return
    
    @property
    def close_threshold(self):
        return self.max_queue_length if self.max_queue_length > self.max_speed else self.max_speed

    @property
    def max_queue_length(self):
        return self.queue_counters.get('max_queue_length')

    @property
    def spillback_flg(self):
        return self.max_queue_length > self.length * 0.8
    
    @property
    def main_queue_length(self):
        if self.main_link is None:
            raise NotImplementedError("main_queue_length is only implemented for road with main_link.")
        
        return self.main_link.get('current_queue_length')
    
    @property
    def right_queue_length(self):
        if self.right_link is None:
            raise NotImplementedError("right_queue_length is only implemented for road with right_link.")
        
        return self.right_link.get('current_queue_length')
    
    @property
    def average_delay(self):
        delays = []
        for delay_measurement in self.delay_measurements.getAll():
            delays.append(delay_measurement.get('current_delay'))
        return sum(delays) / len(delays) if len(delays) > 0 else 0
    
    @property
    def num_vehicles(self):
        return self.vehicles_df.shape[0] if self.vehicles_df is not None else 0
    
    @property
    def inflow_rate(self):
        for data_collection_point in self.data_collection_points.getAll():
            if data_collection_point.get('type') != 'input':
                continue
            if data_collection_point.data_collection_measurement is not None:
                return data_collection_point.get('flow_rate')

        # Some layouts have an input data collection point without a linked measurement.
        # Use the configured vehicle input volume (veh/h) when no detector is available.
        if self.inflow_volume is not None:
            return self.inflow_volume / 3600

        raise Exception(f"No input type data collection point found for Road {self.id}")
    
    @property
    def route_signal_color_map(self):
        route_signal_color_map = {}
        for route_id, signal_group_id in self.route_signal_group_map.items():
            signal_group = self.signal_groups[signal_group_id]
            route_signal_color_map[route_id] = signal_group.get('current_signal_color')
        
        return route_signal_color_map

    def _initProps(self, road_row):
        # set id, max_speed, type
        self.id = int(road_row['id'])
        self.max_speed = int(road_row['max_speed'])
        self.type = road_row['type']

        # set turn_ratios (NetworkBuilder._connectIntersectionsAndRoads())
        self.turn_ratios = None

        # set inflow_volume and length (NetworkBuilder._connectLinks())
        self.inflow_volume = None
        self.length = None
    
        # initialize route_signal_group_map
        self.route_signal_group_map = {}

        # initialize records
        self.speed_record_list = []
        self.speed_record_df = None
        self.num_vehs_record_list = []
        self.num_vehs_record_df = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        # set links (NetworkBuilder._connectLinks())
        self.links = Links(self)
        self.main_link = None
        self.right_link = None
        self.left_link = None
        self.right_connector = None
        self.left_connector = None

        # set intersection (NetworkBuilder._connectIntersectionsAndRoads())
        self.input_intersection = None
        self.output_intersection = None

        # set upstream_road and downstream_road (NetworkBuilder._connectLinks(), objects/road_connections.py)
        self.upstream_road = None
        self.downstream_road = None
        
        # set queue_counters (NetworkBuilder._connectQueueCounters())
        self.queue_counters = QueueCounters(self)

        # set delay_measurements (NetworkBuilder._connectDelayMeasurements())
        self.delay_measurements = DelayMeasurements(self)

        # set signal_groups (NetworkBuilder._connectSignalControllers())
        self.signal_groups = SignalGroups(self)

        # set data_collection_points (NetworkBuilder._connectDataCollectionPoints())
        self.data_collection_points = DataCollectionPoints(self)

        # set vehicle_routing_decision (NetworkBuilder._connectVehicleRoutingDecisions())
        self.vehicle_routing_decision = None

        # set travel_time_measurements (NetworkBuilder._connectTravelTimeMeasurements())
        self.travel_time_measurements = TravelTimeMeasurements(self)
        return

    def update(self):
        self.links.update()
        self.executor.submit(self.summarizeData)
        return
    
    def summarizeData(self):
        # collect non-empty vehicles_df of the links
        link_vehicles_dfs = [link.get('vehicles_df') for link in self.links.getAll() if not link.get('vehicles_df').empty]

        # concatenate them at once
        if len(link_vehicles_dfs) == 0:
            self.vehicles_df = None
        elif len(link_vehicles_dfs) == 1:
            self.vehicles_df = link_vehicles_dfs[0].copy()
        else:
            self.vehicles_df = pd.concat(link_vehicles_dfs, ignore_index=True)
        
        # sort
        if self.vehicles_df is not None:
            self.vehicles_df = self.vehicles_df.sort_values(by='position', ascending=False)
            self.vehicles_df = self.vehicles_df.reset_index(drop=True)

        # initialize vehicles_df if it is None
        if self.vehicles_df is None:
            self.vehicles_df = pd.DataFrame(columns=['id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'link_id', 'road_id', 'route_id'])

        # if the road is not input road, skip the rest of the process    
        if self.output_intersection is None:
            return
        
        # calculate route_num_vehs_map
        self.route_num_vehs_map = {route_id: 0 for route_id in range(self.output_intersection.get('num_roads'))}    
        for route_id, num_vehs in self.vehicles_df['route_id'].value_counts(sort=False).items():
            self.route_num_vehs_map[route_id] += int(num_vehs)

        # update speed_record_list
        self.speed_record_list.append({
            'time': int(self.network.get('current_time')),
            'value': self.vehicles_df['speed'].mean() if not self.vehicles_df.empty else self.max_speed,
        })

        # update num_vehs_record_list
        self.num_vehs_record_list.append({
            'time': int(self.network.get('current_time')),
            'value': self.vehicles_df.shape[0],
        })
        return

    def sync(self, type):
        if type == 'dataframe':
            self.speed_record_df = pd.DataFrame(self.speed_record_list)
            self.num_vehs_record_df = pd.DataFrame(self.num_vehs_record_list)
        else:
            raise NotImplementedError(f"Not supported type: {type}")
        return

    
