from libs.container import Container
from libs.object import Object
from objects.max_pressure import (
    count_route_vehicles,
    downstream_load,
    output_road_order,
    phase_pressures,
    select_phase,
)


class MaxPressureControllers(Container):
    def __init__(self, network):
        super().__init__()

        self.config = network.config
        self.executor = network.executor
        self.network = network

        self._initElements()
        return

    def _initElements(self):
        for intersection_id, intersection in self.network.intersections.items(sorted_flg=True):
            self.add(MaxPressureController(self, intersection, intersection_id))
        return

    def update(self):
        for max_pressure_controller in self.getAll():
            max_pressure_controller.update()
        return


class MaxPressureController(Object):
    """交差点 1 つの Max-Pressure 制御器。

    signal_controller に残っているフェーズがなくなったら（decision_steps ごとに），
    圧力が最大のフェーズを選んで decision_steps ステップ分を渡す。
    計算は objects/max_pressure.py の関数で行う。
    """
    COUNT_TYPES = ('all', 'queue')

    def __init__(self, max_pressure_controllers, intersection, id):
        super().__init__()

        self.config = max_pressure_controllers.config
        self.executor = max_pressure_controllers.executor
        self.max_pressure_controllers = max_pressure_controllers
        self.network = max_pressure_controllers.network

        self._initProps(id)
        self._connectObjects(intersection)
        return

    def _initProps(self, id):
        self.id = id

        max_pressure_info = self.config.get('max_pressure_info')
        self.decision_steps = max_pressure_info['decision_steps']
        self.count_type = max_pressure_info['count_type']
        if self.count_type not in self.COUNT_TYPES:
            raise NotImplementedError(f"Not supported count_type: {self.count_type}")
        self.num_phases_map = max_pressure_info['phases']

        # 直近の判断で求めた圧力（確認・デバッグ用）
        self.movement_pressure_map = None
        self.phase_pressure_map = None
        return

    def _connectObjects(self, intersection):
        # set intersection and signal_controller
        self.intersection = intersection
        self.intersection.max_pressure_controller = self
        self.signal_controller = self.intersection.signal_controller
        self.signal_controller.max_pressure_controller = self

        # set roads
        self.num_roads = self.intersection.get('num_roads')
        self.input_roads = self.intersection.input_roads
        self.output_roads = self.intersection.output_roads

        # set phase_map (use phases whose id <= num_phases, the same as MPC)
        num_phases = self.num_phases_map[f"{self.num_roads}-road"]
        self.phase_map = {
            phase_id: signal_group_ids
            for phase_id, signal_group_ids in self.signal_controller.get('phase_map').items()
            if phase_id <= num_phases
        }
        return

    def _getRouteIds(self, road):
        vehicles_df = road.get('vehicles_df')
        if self.count_type == 'queue':
            vehicles_df = vehicles_df[vehicles_df['in_queue'].astype(bool)]
        return [int(route_id) for route_id in vehicles_df['route_id']]

    def _getRouteCounts(self, road):
        return count_route_vehicles(self._getRouteIds(road), road.get('turn_ratios'))

    def _getDownstreamLoad(self, output_road):
        # 網の外へ出る道路は詰まらないとみなす
        downstream_road = output_road.get('downstream_road')
        if downstream_road is None:
            return 0.0

        # 下流の車両 = 次の交差点の流入道路にいる車両 + 流出道路にいる車両。
        # 流出道路の車両は次の進路がまだ決まっていないので，route_id 0 として先の道路の右左折率で按分する
        route_ids = self._getRouteIds(downstream_road) + [0] * len(self._getRouteIds(output_road))
        turn_ratios = downstream_road.get('turn_ratios')
        return downstream_load(count_route_vehicles(route_ids, turn_ratios), turn_ratios)

    def _updatePressures(self):
        downstream_load_map = {
            order_id: self._getDownstreamLoad(output_road)
            for order_id, output_road in self.output_roads.items()
        }

        self.movement_pressure_map = {}
        for input_order_id, input_road in self.input_roads.items():
            for route_id, upstream_count in self._getRouteCounts(input_road).items():
                output_order_id = output_road_order(input_order_id, route_id, self.num_roads)
                self.movement_pressure_map[(input_order_id, route_id)] = upstream_count - downstream_load_map[output_order_id]

        self.phase_pressure_map = phase_pressures(self.phase_map, self.movement_pressure_map, self.num_roads)
        return

    def update(self):
        # 前に決めたフェーズが残っている間は何もしない
        if self.signal_controller.get('remaining_steps') > 0:
            return

        self._updatePressures()
        phase_id = select_phase(self.phase_pressure_map, self.signal_controller.get('current_phase_id'))
        self.signal_controller.setPhases([phase_id] * self.decision_steps)
        return
