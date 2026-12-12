from libs.container import Container
from libs.object import Object
import pandas as pd

class QueueCounters(Container):
    """キューカウンタの集まり。Network の台帳（network.queue_counters）と，道路に属するキューカウンタの集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。update は台帳（com を持つ）でだけ使う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        self.executor = upper_object.executor
        return
    
    def update(self):
        # get data from com object
        queue_counter_ids = [tmp_data[1] for tmp_data in self.com.GetMultiAttValues('No')]
        queue_lengths = [tmp_data[1] for tmp_data in self.com.GetMultiAttValues('QLen(Current, Last)')]

        # update queue_length_record for each queue counter
        for index, queue_counter_id in enumerate(queue_counter_ids):
            self.executor.submit(self[queue_counter_id].update, queue_lengths[index])
        return
    
    def sync(self, type):
        for queue_counter in self.getAll():
            self.executor.submit(queue_counter.sync, type)
        self.executor.wait()
        return
    
    @property
    def max_queue_length(self):
        queue_length_list = [queue_counter.get('current_queue_length') for queue_counter in self.getAll()]
        return max(queue_length_list)

class QueueCounter(Object):
    def __init__(self, com, queue_counters):
        super().__init__()

        # set objects
        self.config = queue_counters.config
        self.executor = queue_counters.executor
        self.queue_counters = queue_counters
        self.network = queue_counters.network

        # set com object
        self.com = com

        # set properties
        self._initProps()
        self._initRelations()
        return

    def _initProps(self):
        # set id
        self.id = self.com.AttValue('No')

        # initialize queue_length_list
        self.record_list = []
        self.record_df = None
        return 
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder._connectQueueCounters() が埋める）
        self.link = None
        self.road = None
        return

    def update(self, value):
        self.record_list.append({
            'time': int(self.network.get('current_time')),
            'value': 0.0 if value is None else value,
        })
        return
    
    def sync(self, type):
        if type == 'dataframe':
            self.record_df = pd.DataFrame(self.record_list)
        else:
            raise NotImplementedError(f"Not supported type: {type}")
        
    @property
    def current_time(self):
        if len(self.record_list) == 0:
            return None
        else:
            return self.record_list[-1]['time']

    @property
    def current_queue_length(self):
        if len(self.record_list) == 0:
            return 0.0
        else: 
            return self.record_list[-1]['value']

    @property
    def delta_queue_length(self):
        if len(self.record_list) > 1:
            return self.record_list[-1]['value'] - self.record_list[-2]['value']

        if len(self.record_list) == 1:
            return self.record_list[-1]['value']

        if len(self.record_list) == 0:
            return 0.0

        
        
