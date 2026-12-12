from libs.container import Container
from libs.object import Object
from objects.travel_time_measurements import TravelTimeMeasurements
from objects.delay_measurements import DelayMeasurements

class VehicleRoutingDecisions(Container):
    """経路の分岐点の台帳（network.vehicle_routing_decisions）。要素の作成と紐づけは NetworkBuilder が行う。"""
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return
        
class VehicleRoutingDecision(Object):
    ROAD_TYPE_MAP = {
        (1, 2): 1, # 1: 分岐前1車線，分岐後2車線
        (2, 3): 2, # 2: 分岐前2車線，分岐後3車線
        (1, 1): 3, # 3: 分岐前1車線，分岐後1車線
    }
    def __init__(self, com, vehicle_routing_decisions):
        super().__init__()

        self.config = vehicle_routing_decisions.config
        self.executor = vehicle_routing_decisions.executor
        self.vehicle_routing_decisions = vehicle_routing_decisions
        self.network = vehicle_routing_decisions.network

        self.com = com

        self._initProps()
        self._initRelations()
        return
    
    def _initProps(self):
        # set id
        self.id = int(self.network.vissim.simulator_port.get_attribute(self.com, 'No'))

        # set turn_ratios (NetworkBuilder._connectVehicleRoutingDecisions())
        self.turn_ratios = None

        # set num_routes_map (NetworkBuilder._connectVehicleRoutingDecisions())
        self.num_routes_map = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        # vehicle_routes（経路の台帳）は NetworkBuilder が経路と一緒に作る

        # set link and road (NetworkBuilder._connectVehicleRoutingDecisions())
        self.link = None
        self.road = None

        # set travel_time_measurements (NetworkBuilder._connectTravelTimeMeasurements())
        self.travel_time_measurements = TravelTimeMeasurements(self)

        # set delay_measurements (NetworkBuilder._connectDelayMeasurements())
        self.delay_measurements = DelayMeasurements(self)
        return

class VehicleRoutes(Container):
    """経路の分岐点の経路の台帳（vehicle_routing_decision.vehicle_routes）。NetworkBuilder が作る。"""
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return

class VehicleRoute(Object):
    def __init__(self, com, vehicle_routes):
        super().__init__()

        self.config = vehicle_routes.config
        self.executor = vehicle_routes.executor
        self.vehicle_routes = vehicle_routes
        self.vehicle_routing_decision = vehicle_routes.vehicle_routing_decision
        self.network = self.vehicle_routing_decision.network

        self.com = com

        self._initProps()
        self._initRelations()
        return
    
    def _initProps(self):
        # set id
        self.id = int(self.network.vissim.simulator_port.get_attribute(self.com, 'No'))

        # set route_id (NetworkBuilder._connectVehicleRoutingDecisions())
        self.route_id = None 

        # set turn_ratio
        self.turn_ratio = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        # set signal_head (NetworkBuilder._connectSignalHeads())
        self.signal_head = None

        # set connector and lane (NetworkBuilder._connectVehicleRoutingDecisions())
        self.connector = None
        self.lane = None

        # set data_collection_point (NetworkBuilder._connectDataCollectionPoints())
        self.data_collection_point = None
        return
