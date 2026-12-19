from libs.container import Container
from libs.object import Object
from objects.links import Links
import pandas as pd
import numpy as np

class DelayMeasurements(Container):
    """遅れ時間の計測器の集まり。Network の台帳（network.delay_measurements）と，
    道路・リンク・経路の分岐点に属する計測器の集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。update は台帳（com を持つ）でだけ使う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    def update(self):
        # get data from com object
        delay_rows = self.network.vissim.simulator_port.read_attributes(
            self.com,
            ('No', 'VehDelay(Current, Last, All)'),
        )

        # set current_delay for each delay measurement
        for delay_measurement_id, delay in delay_rows:
            delay_measurement = self[delay_measurement_id]
            self.executor.submit(delay_measurement.update, delay)
        
        return

    def sync(self, type):
        for delay_measurement in self.getAll():
            self.executor.submit(delay_measurement.sync, type)

        self.executor.wait()
        return

class DelayMeasurement(Object):
    def __init__(self, com, delay_measurements, attributes):
        super().__init__()

        # set objects
        self.config = delay_measurements.config
        self.executor = delay_measurements.executor
        self.delay_measurements = delay_measurements
        self.network = delay_measurements.network

        # set com object
        self.com = com
        
        # initialize properties
        self._initProps(attributes)
        self._initRelations()
        return
    
    @property
    def current_delay(self):
        for record in reversed(self.record_list):
            if not np.isnan(record['value']):
                return record['value']
        
        return 0.0

    @property
    def start_link(self):
        return self.links[self.type_link_map['start']]
    
    @property
    def end_link(self):
        return self.links[self.type_link_map['end']]
    
    @property
    def route_id(self):
        return self.travel_time_measurement.get('route_id')

    def _initProps(self, attributes):
        self.id = attributes['No']
        self.type_link_map = {}
        self.time_step = self.network.simulation.get('time_step')
        self.resetEpisode()

    def resetEpisode(self):
        self.record_list = []
        self.record_df = None
        return

    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder._connectDelayMeasurements() が埋める）
        self.links = Links(self)
        self.travel_time_measurement = None
        self.road = None
        self.vehicle_route = None
        self.vehicle_routing_decision = None
        return

    def update(self, value): 
        self.record_list.append({
            'time': int(self.network.get('current_time')),
            'value': value if value is not None else np.nan,
        })

        if value is None:
            return

        for record in reversed(self.record_list[:-1]):
            if not np.isnan(record['value']):
                break

            record['value'] = max(value - self.record_list[-1]['time'] + record['time'], 0)
            
        return

    def sync(self, type):
        if type == 'dataframe':
            self.record_df = pd.DataFrame(self.record_list)
        else:
            raise NotImplementedError(f"Not supported type: {type}")
        return
