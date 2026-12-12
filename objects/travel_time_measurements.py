from libs.container import Container
from libs.object import Object

class TravelTimeMeasurements(Container):
    """旅行時間の計測器の集まり。Network の台帳（network.travel_time_measurements）と，
    リンク・道路・経路の分岐点に属する計測器の集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return

class TravelTimeMeasurement(Object):
    def __init__(self, com, travel_time_measurements):
        super().__init__()

        self.config = travel_time_measurements.config
        self.executor = travel_time_measurements.executor
        self.travel_time_measurements = travel_time_measurements
        self.network = travel_time_measurements.network

        self.com = com

        self._initProps()
        self._initRelations()
        return
    
    def _initProps(self):
        # set id
        self.id = self.network.vissim.simulator_port.get_attribute(self.com, 'No')

        # set route_id (NetworkBuilder._connectTravelTimeMeasurements())
        self.route_id = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder._connectTravelTimeMeasurements() が埋める）
        self.start_link = None
        self.end_link = None
        self.road = None
        self.vehicle_route = None
        self.vehicle_routing_decision = None
        return
