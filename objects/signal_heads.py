from libs.container import Container
from libs.object import Object

class SignalHeads(Container):
    """信号ヘッドの集まり。Network の台帳（network.signal_heads）と，信号群に属する信号ヘッドの集まりに使う。

    台帳の要素の作成と紐づけは NetworkBuilder が行う。
    """
    def __init__(self, upper_object):
        super().__init__()

        self.config = upper_object.config
        return

class SignalHead(Object):
    def __init__(self, com, signal_heads):
        super().__init__()

        self.config = signal_heads.config
        self.signal_heads = signal_heads
        self.network = signal_heads.network
        self.com = com

        self._initProps()
        self._initRelations()
        return
    
    def _initProps(self):
        self.id = int(self.network.vissim.simulator_port.get_attribute(self.com, 'No'))
        self.route_id = None
        return
    
    def _initRelations(self):
        # 紐づけの置き場（NetworkBuilder._connectSignalHeads() が埋める）
        self.connector = None
        self.lane = None
        self.vehicle_route = None
        return
