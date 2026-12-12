from libs.container import Container
from libs.object import Object

import numpy as np
import pandas as pd

class DataCollectionPoints(Container):
    """データ収集点の集まり。Network の台帳（network.data_collection_points）と，
    リンク・道路・データ収集の計測に属するデータ収集点の集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return

class DataCollectionPoint(Object):
    def __init__(self, com, data_collection_points):
        super().__init__()

        self.config = data_collection_points.config
        self.executor = data_collection_points.executor
        self.data_collection_points = data_collection_points
        self.network = data_collection_points.network

        self.com = com

        self._initProps()
        self._initRelations()
        return
    
    @property
    def flow_rate(self):
        if self.data_collection_measurement is None:
            raise Exception(f"No single type data collection measurement found for DataCollectionPoint {self.id}, so flow rate is not available")
        
        return self.data_collection_measurement.get('flow_rate')
    
    @property
    def current_num_vehs(self):
        if self.data_collection_measurement is None:
            raise Exception(f"No single type data collection measurement found for DataCollectionPoint {self.id}, so current number of vehicles is not available")
        
        return self.data_collection_measurement.get('current_num_vehs')
    
    @property
    def num_vehs_record(self):
        if self.data_collection_measurement is None:
            raise Exception(f"No single type data collection measurement found for DataCollectionPoint {self.id}, so number of vehicles record is not available")
        
        return self.data_collection_measurement.get('num_vehs_record')
    
    def _initProps(self):
        port = self.network.vissim.simulator_port
        self.id = port.get_attribute(self.com, 'No')

        # set position on the link [m]
        self.position = float(port.get_attribute(self.com, 'Pos'))

        # set type (NetworkBuilder._connectDataCollectionPoints())
        self.type = None 

        # set route_id (NetworkBuilder._connectDataCollectionPoints())
        self.route_id = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder が埋める）
        # set link, lane and road (NetworkBuilder._connectDataCollectionPoints())
        # vehicle_route と signal_head は，交差点（type が 'intersection'）のデータ収集点にだけ作る
        self.link = None
        self.lane = None
        self.road = None

        # set data_collection_measurements (NetworkBuilder._connectDataCollectionMeasurements())
        self.data_collection_measurements = DataCollectionMeasurements(self)
        self.data_collection_measurement = None
        return

    def getFlowRate(self, duration_step=None):
        if self.data_collection_measurement is None:
            raise Exception(f"No single type data collection measurement found for DataCollectionPoint {self.id}, so flow rate is not available")
        
        return self.data_collection_measurement.getFlowRate(duration_step=duration_step)
    
class DataCollectionMeasurements(Container):
    """データ収集の計測の集まり。Network の台帳（network.data_collection_measurements）と，
    データ収集点に属する計測の集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。update は台帳（com を持つ）でだけ使う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    def update(self):
        # get id and the number of vehicles of all measurements in one COM call
        rows = self.network.vissim.simulator_port.read_attributes(
            self.com,
            ('No', 'Vehs(Current, Last, All)'),
        )
        for measurement_id, num_vehs in rows:
            measurement = self[measurement_id]
            self.executor.submit(measurement.update, num_vehs)
    
class DataCollectionMeasurement(Object):
    DURATION = 60 # seconds
    def __init__(self, com, data_collection_measurements):
        super().__init__()

        self.config = data_collection_measurements.config
        self.executor = data_collection_measurements.executor
        self.data_collection_measurements = data_collection_measurements
        self.network = data_collection_measurements.network

        self.com = com

        self._initProps()
        self._initRelations()
        return
        
    @property
    def current_time(self):
        return self.network.simulation.get('current_time')
    
    
    @property
    def time_step(self):
        return self.network.simulation.get('time_step')
    
    @property
    def num_vehs_record(self):
        # make DataFrame only when it is read, and reuse it until the next update
        if self.num_vehs_record_df is None:
            self.num_vehs_record_df = self._makeNumVehsRecordDf()
        return self.num_vehs_record_df

    def _makeNumVehsRecordDf(self):
        columns = ['time', 'num_vehs']
        if len(self.num_vehs_record_list) == 0:
            return pd.DataFrame(columns=columns)

        # same dtype and index as appending rows one by one with DataFrame.loc
        # (each row [time, num_vehs] is converted to a common dtype, e.g. float64)
        return pd.DataFrame(
            np.array(self.num_vehs_record_list),
            columns=columns,
            index=pd.Index(np.arange(len(self.num_vehs_record_list))),
        )

    @property
    def flow_rate(self):
        if self.type != 'single':
            raise Exception(f"Flow rate is only available for single type data collection measurement, but the type of DataCollectionMeasurement {self.id} is {self.type}")
        
        if len(self.num_vehs_record) > self.duration_step:
            num_vehs_sum = self.num_vehs_record['num_vehs'][-self.duration_step:].sum()
            return num_vehs_sum / (self.duration_step * self.time_step) # [veh/second]
        else:
            num_vehs_sum = self.num_vehs_record['num_vehs'].sum()
            return num_vehs_sum / (len(self.num_vehs_record) * self.time_step) # [veh/second]
        

    def _initProps(self):
        self.id = self.network.vissim.simulator_port.get_attribute(self.com, 'No')
        self.duration_step = int(DataCollectionMeasurement.DURATION / self.time_step)
        self.type = None 

        self.current_num_vehs = 0
        self.num_vehs_record_list = []   # [[time, num_vehs], ...]
        self.num_vehs_record_df = None   # cache of num_vehs_record
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder._connectDataCollectionMeasurements() が埋める）
        # data_collection_point は，データ収集点が 1 つ（type が 'single'）のときにだけ作る
        self.data_collection_points = DataCollectionPoints(self)
        return
    
    def update(self, num_vehs):
        self.current_num_vehs = 0 if num_vehs is None else num_vehs
        self.num_vehs_record_list.append([self.current_time, self.current_num_vehs])
        self.num_vehs_record_df = None
        return

    def getFlowRate(self, duration_step=None):
        if self.type != 'single':
            raise Exception(f"Flow rate is only available for single type data collection measurement, but the type of DataCollectionMeasurement {self.id} is {self.type}")
        
        if duration_step is None:
            duration_step = self.duration_step
        
        if len(self.num_vehs_record) > duration_step:
            num_vehs_sum = self.num_vehs_record['num_vehs'][-duration_step:].sum()
            return num_vehs_sum / (duration_step * self.time_step) # [veh/second]
        else:
            num_vehs_sum = self.num_vehs_record['num_vehs'].sum()
            return num_vehs_sum / (len(self.num_vehs_record) * self.time_step) # [veh/second]


    
