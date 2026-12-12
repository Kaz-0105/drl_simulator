"""SCOOT 制御器（公開文献に沿って再現したもの）。

計算は objects/scoot.py の関数で行い，ここでは道路・感知器・信号とのやりとりと，
ステップごとの進行（どのステージの何ステップ目か，いつ最適化器を動かすか）だけを扱う。

    ScootControllers: 交差点のつながりから地域（共通のサイクル長で動く交差点のまとまり）を作り，
                      一定時間ごとに地域ごとの Cycle 最適化を行う
    ScootController : 交差点 1 つ。感知器の台数で周期流入パターンを更新し，
                      ステージの切り替え前に Split 最適化，サイクルの最後のステージで Offset 最適化を行う

隣の交差点がない場合:
    - 道路網の端から入る流入道路も，周期流入パターン・飽和度・PI は同じように計算する
    - 隣とつながっていない交差点は 1 つで 1 つの地域になり，Offset 最適化はしない
"""
import numpy as np

from libs.container import Container
from libs.object import Object
from objects.max_pressure import movement_of_signal_group
from objects.scoot import (
    choose_cycle,
    choose_offset_change,
    choose_split_change,
    cycle_change_steps,
    find_regions,
    green_vector,
    max_degree_of_saturation,
    movement_saturation_flows,
    predict_stop_line_arrivals,
    resample_profile,
    scale_stage_steps,
    smoothing_weight,
    step_phases,
)

# 上流の交差点を探すときにたどるリンクの数の上限
MAX_UPSTREAM_SEARCH_DEPTH = 5


def find_upstream_intersection(link, depth=MAX_UPSTREAM_SEARCH_DEPTH):
    """流入道路の本線リンクから上流へリンクをたどり，最初に見つかった交差点の流出道路の交差点を返す。

    交差点の流出道路（road.input_intersection がある道路）→ コネクタ（→ 中間のリンク）→ 流入道路，
    というつながりを想定する。見つからなければ None（道路網の端から入る流入道路）。
    """
    if depth <= 0:
        return None

    for connector in link.from_links.getAll():
        from_link = connector.from_link
        road = getattr(from_link, 'road', None)
        if road is not None and getattr(road, 'input_intersection', None) is not None:
            return road.input_intersection

        upstream = find_upstream_intersection(from_link, depth - 1)
        if upstream is not None:
            return upstream
    return None


class ScootControllers(Container):
    def __init__(self, network):
        super().__init__()

        self.config = network.config
        self.executor = network.executor
        self.network = network

        self._initProps()
        self._initElements()
        self._connectControllers()
        return

    def _initProps(self):
        scoot_info = self.config.get('scoot_info')
        time_step = self.network.simulation.get('time_step')

        self.cycle_interval_steps = max(1, int(round(scoot_info['cycle']['interval'] / time_step)))
        self.target_saturation = scoot_info['cycle']['target_saturation']
        self.cycle_change_table = scoot_info['cycle']['change_steps']
        self.cycle_limits = scoot_info['limits']['cycle']

        self.num_steps = 0
        self.regions = None
        return

    def _initElements(self):
        for intersection_id, intersection in self.network.intersections.items(sorted_flg=True):
            self.add(ScootController(self, intersection, intersection_id))
        return

    def _connectControllers(self):
        # 上流・下流のつながり
        for controller in self.getAll():
            controller.connectUpstream(self)

        # 地域（つながった交差点のまとまり）
        adjacency = {controller.get('id'): set(controller.get('upstream_ids')) for controller in self.getAll()}
        self.regions = find_regions(adjacency)

        for region in self.regions:
            cycles = {self[controller_id].get('cycle') for controller_id in region}
            if len(cycles) != 1:
                raise ValueError(f"Intersections {region} share a cycle, but their initial cycles differ: {sorted(cycles)}")
            for controller_id in region:
                self[controller_id].set('region', region)
        return

    def _updateCycles(self):
        for region in self.regions:
            controllers = [self[controller_id] for controller_id in region]
            if not all(controller.get('profile_ready') for controller in controllers):
                continue

            cycle = controllers[0].get('target_cycle')
            change = cycle_change_steps(cycle, self.cycle_change_table)
            candidates = [
                candidate for candidate in (cycle - change, cycle, cycle + change)
                if self.cycle_limits['min'] <= candidate <= self.cycle_limits['max']
            ]
            new_cycle = choose_cycle(
                candidates + [cycle],
                lambda candidate: max(controller.maxDegreeOfSaturation(candidate) for controller in controllers),
                self.target_saturation,
            )
            if new_cycle != cycle:
                for controller in controllers:
                    controller.requestCycle(new_cycle)
        return

    def update(self):
        if self.num_steps > 0 and self.num_steps % self.cycle_interval_steps == 0:
            self._updateCycles()

        for controller in self.getAll():
            controller.update()

        self.num_steps += 1
        return


class ScootController(Object):
    def __init__(self, scoot_controllers, intersection, id):
        super().__init__()

        self.config = scoot_controllers.config
        self.executor = scoot_controllers.executor
        self.scoot_controllers = scoot_controllers
        self.network = scoot_controllers.network

        self._initProps(id)
        self._connectObjects(intersection)
        return

    # --- 状態 ---

    @property
    def num_stages(self):
        return len(self.stage_phase_ids)

    @property
    def cycle(self):
        """保存しているステージの長さの合計（今のサイクルの一時的な変更は含まない）。"""
        return sum(self.stage_steps)

    @property
    def target_cycle(self):
        """次のサイクルから使うサイクル長。"""
        return self.pending_cycle if self.pending_cycle is not None else self.cycle

    @property
    def profile_ready(self):
        """どの流入道路も，サイクル内のすべての位置で 1 回以上数えたか。"""
        return all(int(counts.min()) > 0 for counts in self.num_samples_map.values())

    @property
    def upstream_ids(self):
        return sorted({upstream_id for upstream_id in self.upstream_map.values() if upstream_id is not None})

    @property
    def has_neighbors(self):
        return len(self.upstream_ids) > 0 or len(self.downstream_links) > 0

    @property
    def current_phase_id(self):
        return self.stage_phase_ids[self.stage_index]

    # --- 初期化 ---

    def _initProps(self, id):
        self.id = id

        scoot_info = self.config.get('scoot_info')
        simulator_info = self.config.get('simulator_info')
        self.scoot_info = scoot_info
        self.time_step = self.network.simulation.get('time_step')
        self.red_steps = simulator_info['num_red_steps']

        self.min_stage_steps = scoot_info['limits']['stage']['min']
        self.cycle_limits = scoot_info['limits']['cycle']

        self.smoothing_alpha = scoot_info['detector']['smoothing']
        self.dispersion_alpha = scoot_info['dispersion']['alpha']
        self.dispersion_beta = scoot_info['dispersion']['beta']
        self.saturation_flow_per_lane = scoot_info['saturation_flow']['per_lane'] * self.time_step  # [veh/step/lane]

        self.split_change_steps = scoot_info['split']['change_steps']
        self.split_permanent_change_steps = scoot_info['split']['permanent_change_steps']

        self.offset_flg = scoot_info['offset']['flg']
        self.offset_change_steps = scoot_info['offset']['change_steps']
        self.stop_weight_steps = scoot_info['offset']['stop_weight'] / self.time_step

        # 上流・下流のつながり（connectUpstream）と地域（ScootControllers._connectControllers）
        self.upstream_map = None
        self.downstream_links = []
        self.region = None

        # 信号の進行
        self.started_flg = False
        self.stage_index = 0
        self.elapsed_steps = 0
        self.cycle_position = 0
        self.cycle_steps = None
        self.decided_stage_indices = set()
        self.pending_offset = 0
        self.pending_cycle = None

        # サイクルごとの信号計画の記録
        self.record_list = []
        return

    def _connectObjects(self, intersection):
        # set intersection and signal_controller
        self.intersection = intersection
        self.intersection.scoot_controller = self
        self.signal_controller = self.intersection.signal_controller
        self.signal_controller.scoot_controller = self

        self.num_roads = self.intersection.get('num_roads')
        intersection_type = f"{self.num_roads}-road"
        self.phase_map = self.signal_controller.get('phase_map')

        # stages
        self.stage_phase_ids = list(self.scoot_info['stages'][intersection_type])
        self.stage_steps = list(self.scoot_info['initial']['stage_steps'][intersection_type])
        self._validateStages()
        self.cycle_steps = list(self.stage_steps)

        # roads: 感知器，走行時間，進路ごとの割合と飽和交通流率
        self.input_roads = self.intersection.input_roads
        self.detectors_map, self.travel_steps_map, self.route_share_map, self.saturation_flow_map = {}, {}, {}, {}
        lane_groups_map = self.scoot_info['saturation_flow']['lane_groups'][intersection_type]
        for order_id, road in self.input_roads.items(sorted_flg=True):
            detectors = [point for point in road.data_collection_points.getAll() if point.get('type') == 'input']
            if len(detectors) == 0:
                raise ValueError(f"Road {road.get('id')} has no input data collection point for SCOOT")
            self.detectors_map[order_id] = detectors
            self.travel_steps_map[order_id] = self._getTravelSteps(road, detectors)

            turn_ratios = road.get('turn_ratios')
            total_ratio = sum(turn_ratios.values())
            self.route_share_map[order_id] = {route_id: ratio / total_ratio for route_id, ratio in turn_ratios.items()}

            road_type = road.get('type')
            if road_type not in lane_groups_map:
                raise NotImplementedError(f"scoot.saturation_flow.lane_groups has no setting for {intersection_type} road type {road_type}")
            self.saturation_flow_map[order_id] = movement_saturation_flows(
                lane_groups_map[road_type], turn_ratios, self.saturation_flow_per_lane,
            )

        # movements（信号グループ）
        self.movement_list = []
        for signal_group_id in sorted({sg for phase_id in self.stage_phase_ids for sg in self.phase_map[phase_id]}):
            order_id, route_id = movement_of_signal_group(signal_group_id, self.num_roads)
            self.movement_list.append({'signal_group_id': signal_group_id, 'order_id': order_id, 'route_id': route_id})

        # 周期流入パターン（感知器の台数，サイクル内の位置ごと）とサンプル数
        self.profile_map = {order_id: np.zeros(self.cycle) for order_id in self.detectors_map}
        self.num_samples_map = {order_id: np.zeros(self.cycle, dtype=int) for order_id in self.detectors_map}

        self.upstream_map = {order_id: None for order_id in self.detectors_map}
        return

    def _validateStages(self):
        if len(self.stage_phase_ids) != len(self.stage_steps):
            raise ValueError(f"scoot: stages {self.stage_phase_ids} and initial stage_steps {self.stage_steps} differ in length")
        if len(self.stage_phase_ids) < 2:
            raise ValueError(f"scoot: at least 2 stages are needed: {self.stage_phase_ids}")
        if min(self.stage_steps) < self.min_stage_steps:
            raise ValueError(f"scoot: initial stage_steps {self.stage_steps} are shorter than limits.stage.min {self.min_stage_steps}")
        if self.cycle_limits['min'] < len(self.stage_phase_ids) * self.min_stage_steps:
            raise ValueError(f"scoot: limits.cycle.min {self.cycle_limits['min']} is shorter than {len(self.stage_phase_ids)} stages x limits.stage.min {self.min_stage_steps}")
        if not self.cycle_limits['min'] <= self.cycle <= self.cycle_limits['max']:
            raise ValueError(f"scoot: initial cycle {self.cycle} is out of limits.cycle {self.cycle_limits}")

        num_signal_groups = self.num_roads * (self.num_roads - 1)
        served = {sg for phase_id in self.stage_phase_ids for sg in self.phase_map[phase_id]}
        missing = set(range(1, num_signal_groups + 1)) - served
        if missing:
            raise ValueError(f"scoot: signal groups {sorted(missing)} never turn green in stages {self.stage_phase_ids}")
        return

    def _getTravelSteps(self, road, detectors):
        """感知器から停止線までの走行時間 [step]（制限速度で走るとする）。"""
        detector = detectors[0]
        if detector.get('link') is road.main_link:
            distance = road.get('length') - detector.get('position')
        else:
            distance = road.get('length')
        speed = road.get('max_speed') / 3.6  # [m/s]
        return max(0, int(round(distance / speed / self.time_step)))

    def connectUpstream(self, scoot_controllers):
        """流入道路ごとに上流の交差点を探し，上流の制御器の downstream_links に自分の流入道路を登録する。"""
        for order_id, road in self.input_roads.items(sorted_flg=True):
            upstream_intersection = find_upstream_intersection(road.main_link)
            if upstream_intersection is None or upstream_intersection is self.intersection:
                continue

            upstream_controller = scoot_controllers[upstream_intersection.get('id')]
            self.upstream_map[order_id] = upstream_controller.get('id')
            upstream_controller.downstream_links.append((self, order_id))
        return

    # --- 交通のモデル ---

    def _movementInputs(self, cycle):
        """飽和度の計算に渡す移動のリスト（需要はサイクル長 cycle のときの 1 サイクル分）。"""
        movements = []
        for movement in self.movement_list:
            order_id, route_id = movement['order_id'], movement['route_id']
            rate = float(self.profile_map[order_id].mean()) * self.route_share_map[order_id][route_id]
            movements.append({
                'signal_group_id': movement['signal_group_id'],
                'demand': rate * cycle,
                'saturation_flow': self.saturation_flow_map[order_id][route_id],
            })
        return movements

    def maxDegreeOfSaturation(self, cycle=None):
        """サイクル長を cycle にした（ステージの比は保つ）ときの，交差点の飽和度の最大値。"""
        cycle = self.cycle if cycle is None else cycle
        stage_steps = self.stage_steps if cycle == self.cycle else scale_stage_steps(self.stage_steps, cycle, self.min_stage_steps)
        return max_degree_of_saturation(
            self.stage_phase_ids, stage_steps, self.phase_map, self._movementInputs(cycle), self.red_steps,
        )

    def linkInputs(self, order_ids=None):
        """Offset 最適化に渡すリンク（移動）のリスト。到着・青は保存しているステージの長さでのサイクル位置。"""
        order_ids = self.profile_map.keys() if order_ids is None else order_ids
        phases = step_phases(self.stage_phase_ids, self.stage_steps)
        links = []
        for movement in self.movement_list:
            order_id, route_id = movement['order_id'], movement['route_id']
            if order_id not in order_ids:
                continue

            arrivals = predict_stop_line_arrivals(
                self.profile_map[order_id], self.travel_steps_map[order_id], self.dispersion_alpha, self.dispersion_beta,
            ) * self.route_share_map[order_id][route_id]
            links.append({
                'arrivals': arrivals,
                'green': green_vector(phases, movement['signal_group_id'], self.phase_map, self.red_steps),
                'saturation_flow': self.saturation_flow_map[order_id][route_id],
            })
        return links

    def shiftProfile(self, order_id, steps):
        """上流の交差点の信号が steps 遅れたので，流入道路 order_id の到着パターンを steps 遅らせる。"""
        self.profile_map[order_id] = np.roll(self.profile_map[order_id], steps)
        self.num_samples_map[order_id] = np.roll(self.num_samples_map[order_id], steps)
        return

    def requestCycle(self, cycle):
        """次のサイクルからサイクル長を cycle にする（ScootControllers の Cycle 最適化から呼ぶ）。"""
        self.pending_cycle = cycle
        return

    # --- ステップごとの処理 ---

    def _recordDetectorCounts(self):
        """直前のステップに感知器を通った台数で，周期流入パターンを更新する。"""
        position = self.cycle_position
        if position >= self.cycle:
            # Offset で一時的に延びたサイクルの延びた分は記録しない
            return

        for order_id, detectors in self.detectors_map.items():
            count = float(sum(detector.get('current_num_vehs') for detector in detectors))
            weight = smoothing_weight(self.smoothing_alpha, int(self.num_samples_map[order_id][position]))
            profile = self.profile_map[order_id]
            profile[position] = (1.0 - weight) * profile[position] + weight * count
            self.num_samples_map[order_id][position] += 1
        return

    def _startCycle(self):
        # Offset の変更: 自分の流入道路の到着は早く，下流の交差点の流入道路の到着は遅く見えるようになる
        if self.pending_offset != 0:
            for order_id in self.profile_map:
                self.shiftProfile(order_id, -self.pending_offset)
            for controller, order_id in self.downstream_links:
                controller.shiftProfile(order_id, self.pending_offset)
            self.pending_offset = 0

        # Cycle の変更
        if self.pending_cycle is not None:
            if self.pending_cycle != self.cycle:
                self.stage_steps = scale_stage_steps(self.stage_steps, self.pending_cycle, self.min_stage_steps)
                for order_id in self.profile_map:
                    self.profile_map[order_id] = resample_profile(self.profile_map[order_id], self.cycle)
                    self.num_samples_map[order_id] = resample_profile(self.num_samples_map[order_id], self.cycle).astype(int)
            self.pending_cycle = None

        self.cycle_steps = list(self.stage_steps)
        self.stage_index = 0
        self.elapsed_steps = 0
        self.cycle_position = 0
        self.decided_stage_indices = set()

        self.record_list.append({
            'time': int(self.network.simulation.get('current_time')),
            'cycle': self.cycle,
            'stage_steps': list(self.stage_steps),
        })
        return

    def _advanceStep(self):
        if not self.started_flg:
            self.started_flg = True
            self._startCycle()
            return

        self.elapsed_steps += 1
        self.cycle_position += 1
        if self.elapsed_steps < self.cycle_steps[self.stage_index]:
            return

        self.stage_index += 1
        self.elapsed_steps = 0
        if self.stage_index >= self.num_stages:
            self._startCycle()
        return

    def _decide(self):
        """ステージの終わりが近づいたら，最適化器を 1 回だけ動かす。"""
        if not self.profile_ready:
            return

        stage_index = self.stage_index
        if stage_index in self.decided_stage_indices:
            return

        last_stage_flg = stage_index == self.num_stages - 1
        change_steps = self.offset_change_steps if last_stage_flg else self.split_change_steps
        remaining_steps = self.cycle_steps[stage_index] - self.elapsed_steps  # このステップを含む
        if remaining_steps > change_steps + 1:
            return

        self.decided_stage_indices.add(stage_index)
        if last_stage_flg:
            self._optimizeOffset()
        else:
            self._optimizeSplit(stage_index)
        return

    def _optimizeSplit(self, stage_index):
        delta = choose_split_change(
            self.stage_phase_ids, self.cycle_steps, stage_index,
            change_steps=self.split_change_steps,
            min_steps=self.min_stage_steps,
            min_current_steps=self.elapsed_steps + 1,
            phase_map=self.phase_map,
            movements=self._movementInputs(self.cycle),
            red_steps=self.red_steps,
        )
        if delta == 0:
            return

        # 今のサイクルだけの変更
        self.cycle_steps[stage_index] += delta
        self.cycle_steps[stage_index + 1] -= delta

        # 保存している計画には少しだけ反映する
        permanent = self.split_permanent_change_steps if delta > 0 else -self.split_permanent_change_steps
        if (self.stage_steps[stage_index] + permanent >= self.min_stage_steps
                and self.stage_steps[stage_index + 1] - permanent >= self.min_stage_steps):
            self.stage_steps[stage_index] += permanent
            self.stage_steps[stage_index + 1] -= permanent
        return

    def _optimizeOffset(self):
        if not self.offset_flg or not self.has_neighbors:
            return

        last_index = self.num_stages - 1
        candidates = [0, self.offset_change_steps]
        if self.cycle_steps[last_index] - self.offset_change_steps >= max(self.min_stage_steps, self.elapsed_steps + 1):
            candidates.append(-self.offset_change_steps)

        downstream_links = []
        for controller, order_id in self.downstream_links:
            if controller.get('profile_ready'):
                downstream_links.extend(controller.linkInputs([order_id]))

        delta = choose_offset_change(candidates, self.linkInputs(), downstream_links, self.stop_weight_steps)
        if delta == 0:
            return

        # 最後のステージを延ばす・縮めて，次のサイクルの始まりをずらす
        self.cycle_steps[last_index] += delta
        self.pending_offset += delta
        return

    def update(self):
        if self.started_flg:
            self._recordDetectorCounts()

        self._advanceStep()
        self._decide()
        self.signal_controller.setPhases([self.current_phase_id])
        return
