from libs.container import Container
from libs.object import Object

class VehicleInputs(Container):
    """車両の流入の台帳（network.vehicle_inputs）。要素の作成と紐づけは NetworkBuilder が行う。"""
    def __init__(self, upper_object):
        super().__init__()
        self.config = upper_object.config
        return


class VehicleInput(Object):
    def __init__(self, com, vehicle_inputs):
        super().__init__()
        self.config = vehicle_inputs.config
        self.vehicle_inputs = vehicle_inputs
        self.network = vehicle_inputs.network
        self.com = com

        self.id = self.network.vissim.simulator_port.get_attribute(self.com, 'No')

        # set link (NetworkBuilder._connectVehicleInputs())
        self.link = None
        return
