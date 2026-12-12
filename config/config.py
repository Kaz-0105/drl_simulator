from libs.common import Common 
from libs.layout import findLayoutDirPath
from libs.errors import ErrorCode, SimulatorError, coded_call

import yaml
import pandas as pd
import re
import copy
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path

class Config(Common):
    def __init__(self, vissim):
        super().__init__()

        self.vissim = vissim

        self._initProps()

        # initialize save_dir_path_map 
        self._initSaveDirPathMap()
        
        # initialize num_features_map if control method is drl  
        if self.simulator_info['control_method'] == 'drl':
            self._initNumFeaturesMap()

        # initialize event handler and observer
        if self.config_change_flg:
            self.event_handler = ConfigFileEventHandler(self)
            self.observer = Observer()
            self.observer.schedule(self.event_handler, self.root_dir_path / 'config', recursive=False)
            coded_call(ErrorCode.OBSERVER_START, '設定監視の開始に失敗しました', self.observer.start)
            self._showInfo('observer_start')

        self._showInfo('finish')
        return
    
    def _initProps(self):
        # set root_dir_path
        self.root_dir_path = self.vissim.get('root_dir_path')

        # set config.yaml information
        config_path = self.root_dir_path / 'config' / 'config.yaml'
        config_text = coded_call(
            ErrorCode.CONFIG_READ, f'設定ファイルを読み込めません: {config_path}',
            config_path.read_text, encoding='utf-8',
        )
        config_yaml = coded_call(
            ErrorCode.CONFIG_PARSE, f'設定YAMLを解析できません: {config_path}',
            yaml.safe_load, config_text,
        )
        config_yaml = coded_call(
            ErrorCode.CONFIG_PARSE, f'設定項目の形式が不正です: {config_path}',
            self._normalizeConfigYaml, config_yaml,
        )

        self.simulator_info = coded_call(
            ErrorCode.CONFIG_SCHEMA, f'必須項目 simulator/save または controller 設定がありません: {config_path}',
            lambda: (config_yaml['simulator'], config_yaml['save']),
        )[0]

        if self.simulator_info['control_method'] == 'drl':
            self.drl_info = config_yaml['drl']
        elif self.simulator_info['control_method'] == 'mpc':
            self.mpc_info = config_yaml['mpc']
        elif self.simulator_info['control_method'] == 'scoot':
            self.scoot_info = config_yaml['scoot']
        elif self.simulator_info['control_method'] == 'scoot_legacy':
            self.scoot_legacy_info = config_yaml['scoot_legacy']
        elif self.simulator_info['control_method'] == 'max_pressure':
            self.max_pressure_info = config_yaml['max_pressure']
        else:
            raise SimulatorError(
                ErrorCode.CONFIG_SCHEMA,
                f"未対応の制御方式です: {self.simulator_info['control_method']}",
            )

        self.save_info = config_yaml['save']
        
        # set config_change_flg
        self.config_change_flg = self.simulator_info['config_change']['flg']

        # set layout dir path (layout/<group>/<layout_name>/ is searched by layout_name)
        self.layout_dir_path = coded_call(
            ErrorCode.CONFIG_LAYOUT,
            f"レイアウトが見つからないか、一意に決まりません: {self.simulator_info['layout_name']}",
            findLayoutDirPath, self.root_dir_path / 'layout', self.simulator_info['layout_name'],
        )

        # set network information
        csv_files = {
            'roads_df': 'roads.csv',
            'road_link_tags_df': 'road_link_tags.csv',
            'intersections_df': 'intersections.csv',
            'intersection_road_tags_df': 'intersection_road_tags.csv',
            'intersection_turn_ratio_tags_df': 'intersection_turn_ratio_tags.csv',
        }
        for property_name, filename in csv_files.items():
            csv_path = self.layout_dir_path / filename
            frame = coded_call(
                ErrorCode.CONFIG_LAYOUT_CSV, f'レイアウトCSVを読み込めません: {csv_path}',
                pd.read_csv, csv_path, index_col=False,
            )
            setattr(self, property_name, frame)
        
        if self.simulator_info['control_method'] == 'drl':
            epsilon_path = self.layout_dir_path / 'epsilons.csv'
            self.epsilons_df = coded_call(
                ErrorCode.CONFIG_LAYOUT_CSV, f'DRL設定CSVを読み込めません: {epsilon_path}',
                pd.read_csv, epsilon_path, index_col=False,
            )

        link_input_tags_dir_path = self.layout_dir_path / 'link_input_tags'
        if not link_input_tags_dir_path.exists():
            raise SimulatorError(
                ErrorCode.CONFIG_METADATA_CSV,
                f'リンク入力タグのディレクトリがありません: {link_input_tags_dir_path}',
            )
        
        self.link_input_tags_df_map = {}
        for link_input_tags_file_path in link_input_tags_dir_path.glob('*.csv'):
            self.link_input_tags_df_map[link_input_tags_file_path.stem] = coded_call(
                ErrorCode.CONFIG_METADATA_CSV,
                f'リンク入力タグCSVを読み込めません: {link_input_tags_file_path}',
                pd.read_csv, link_input_tags_file_path, index_col=False,
            )
        
        # set turn_ratio_df_map
        self.turn_ratio_df_map = {}
        turn_ratio_dir_path = self.root_dir_path / 'config' / 'meta' / 'turn_ratio'
        for tmp_file_path in turn_ratio_dir_path.glob('turn_ratio_*.csv'):
            num_roads = int(re.match(rf"turn_ratio_(\d+).csv", tmp_file_path.name)[1])
            self.turn_ratio_df_map[num_roads] = coded_call(
                ErrorCode.CONFIG_METADATA_CSV, f'右左折率CSVを読み込めません: {tmp_file_path}',
                pd.read_csv, tmp_file_path, index_col=False,
            )
        
        phases_dir_path = self.root_dir_path / 'config' / 'meta' / 'phases'

        # set phases_df_map
        self.phases_df_map = {}
        for tmp_file_path in phases_dir_path.glob('phases_*.csv'):
            num_roads = int(re.match(rf"phases_(\d+).csv", tmp_file_path.name)[1])
            self.phases_df_map[num_roads] = coded_call(
                ErrorCode.CONFIG_METADATA_CSV, f'信号フェーズCSVを読み込めません: {tmp_file_path}',
                pd.read_csv, tmp_file_path, index_col=False,
            )

        # set symmetry_phases_df_map
        self.symmetry_phases_df_map = {}
        for tmp_file_path in phases_dir_path.glob('symmetry_phases_*.csv'):
            num_roads = int(re.match(rf"symmetry_phases_(\d+).csv", tmp_file_path.name)[1])
            self.symmetry_phases_df_map[num_roads] = coded_call(
                ErrorCode.CONFIG_METADATA_CSV, f'対称フェーズCSVを読み込めません: {tmp_file_path}',
                pd.read_csv, tmp_file_path, index_col=False,
            )

        # set update_flg
        self.update_flg = False
        return

    @staticmethod
    def _normalizeConfigYaml(config_yaml):
        """Convert the public config schema into the legacy internal shape.

        The rest of the application and saved run snapshots continue to use
        the established ``*_info`` dictionaries. Keeping this boundary in one
        place lets the human-facing YAML evolve without changing controller
        behavior or result-directory identity.
        """
        if 'experiment' not in config_yaml:
            # Keep compatibility with previously copied configurations.
            return config_yaml

        experiment = config_yaml['experiment']
        simulation = config_yaml['simulation']
        runtime = simulation.get('runtime', {})
        controller = config_yaml['controller']
        method = controller['type']

        simulator_info = {
            'control_method': method,
            'seed': experiment['seed'],
            'layout_name': experiment['layout'],
            'inflow_name': experiment['inflow'],
            'simulation_time': simulation['duration_seconds'],
            'time_step': simulation['time_step_seconds'],
            'num_red_steps': simulation['red_steps'],
            'max_workers': simulation['max_workers'],
            'debug': {'flg': runtime.get('debug_enabled', False)},
            'config_change': {'flg': runtime.get('config_reload_enabled', False)},
        }

        drl = copy.deepcopy(controller.get('drl', {}))
        if drl:
            drl['simulation_type'] = drl.pop('mode')
            drl['num_phases'] = drl.pop('phases')
            drl['stop'] = drl.pop('stopping')
            drl['stop']['episode'] = drl['stop'].pop('episodes')
            drl['training'] = drl.pop('learning')
            drl['duration_steps'] = drl.pop('decision_duration_steps')
            drl['state'] = drl.pop('observation')
            drl['action'] = drl.pop('exploration')
            drl['framework'] = drl.pop('algorithm')
            drl['architecture'] = drl.pop('network')
            augmentation = drl.pop('augmentation')
            drl['data_augmentation'] = {'flg': augmentation['enabled']}
            if 'buffer' in drl['framework'].get('apex', {}):
                priority_reset = drl['framework']['apex']['buffer']['priority']['reset']
                if 'interval' in priority_reset:
                    priority_reset['episode'] = {'interval': priority_reset.pop('interval')}

        method_key_map = {
            'mpc': 'mpc',
            'scoot': 'scoot',
            'scoot_legacy': 'scoot_legacy',
            'max_pressure': 'max_pressure',
        }
        method_info = copy.deepcopy(controller.get(method, {}))
        if method == 'mpc' and method_info.get('bc_buffer'):
            method_info['bc_buffer']['flg'] = method_info['bc_buffer'].pop('enabled')
        elif method == 'scoot' and method_info.get('offset'):
            method_info['offset']['flg'] = method_info['offset'].pop('enabled')
        elif method == 'scoot_legacy':
            for section in ('split', 'pass', 'blocked', 'queue'):
                # Legacy switches are nested under emergency adjustments.
                for adjustment in method_info.get('adjustment', {}).values():
                    emergency = adjustment.get('emergency', {})
                    if section in emergency and 'enabled' in emergency[section]:
                        emergency[section]['flg'] = emergency[section].pop('enabled')

        outputs = config_yaml['outputs']
        save_info = {
            'common': {
                'performance_metrics': outputs['performance_metrics'],
                'road_scale_flg': outputs['road_level_metrics_enabled'],
            },
            'drl': {
                'model': outputs['drl']['model_enabled'],
                'buffer': outputs['drl']['replay_buffer_enabled'],
            },
        }

        normalized = {
            'simulator': simulator_info,
            'save': save_info,
            method_key_map.get(method, method): method_info,
        }
        if method == 'drl':
            normalized['drl'] = drl
        elif method not in method_key_map:
            raise NotImplementedError(f"Not supported control method: {method}")
        return normalized
        
    def _initSaveDirPathMap(self):
        self.save_dir_path_map = {}

        if self.simulator_info['control_method'] == 'drl' and self.drl_info['simulation_type'] == 'train':
            self.save_dir_path_map['metrics'] = None
            return

        common_save_dir_path = self.root_dir_path / 'data' / 'performance_metrics'
        common_save_dir_path /= self.layout_dir_path.name
        common_save_dir_path /= self.simulator_info['inflow_name']
        common_save_dir_path.mkdir(parents=True, exist_ok=True)

        # if the setting of simulator_info is same as the existing one, use the existing save_dir_path
        simulator_info = copy.deepcopy(self.simulator_info)
        simulator_info = {key: simulator_info[key] for key in ['num_red_steps', 'simulation_time','time_step', 'seed']}
        
        simulation_dir_path = None
        for tmp_dir_path in common_save_dir_path.glob('simulator_*'):
            config_file_path = tmp_dir_path / 'config.yaml'
            if not config_file_path.exists():
                continue

            with open(config_file_path, 'r', encoding='utf-8') as f:
                config_yaml = yaml.safe_load(f)
            
            if config_yaml == simulator_info:
                simulation_dir_path = tmp_dir_path
                break
        
        if simulation_dir_path is None:
            config_idx = 1
            while True:
                tmp_dir_path = common_save_dir_path / f"simulator_{config_idx}"
                if not tmp_dir_path.exists():
                    simulation_dir_path = tmp_dir_path
                    simulation_dir_path.mkdir(parents=True, exist_ok=False)

                    with open(simulation_dir_path / 'config.yaml', 'w') as f:
                        yaml.dump(simulator_info, f)
                    break

                config_idx += 1

        control_method_dir_path = simulation_dir_path / self.simulator_info['control_method']
        if self.simulator_info['control_method'] == 'mpc':
            mpc_info = copy.deepcopy(self.mpc_info)
            del mpc_info['bc_buffer']

            num_roads_set = set()
            for _, intersection_row in self.intersections_df.iterrows():
                num_roads_set.add(intersection_row['num_roads'])
            
            for intersection_type in copy.deepcopy(mpc_info['phases']).keys():
                num_roads = int(re.match(r"(\d+)-road", intersection_type)[1])
                if num_roads not in num_roads_set:
                    del mpc_info['phases'][intersection_type]

            save_dir_path = None
            for tmp_dir_path in control_method_dir_path.glob('config_*'):
                config_file_path = tmp_dir_path / 'config.yaml'
                if not config_file_path.exists():
                    continue
                
                with open(config_file_path, 'r', encoding='utf-8') as f:
                    config_yaml = yaml.safe_load(f)
                
                if config_yaml == mpc_info:
                    save_dir_path = tmp_dir_path
                    break

            if save_dir_path is None:
                config_idx = 1
                while True:
                    tmp_dir_path = control_method_dir_path / f"config_{config_idx}"
                    if not tmp_dir_path.exists():
                        save_dir_path = tmp_dir_path
                        save_dir_path.mkdir(parents=True, exist_ok=False)

                        with open(save_dir_path / 'config.yaml', 'w') as f:
                            config_yaml = mpc_info
                            yaml.dump(config_yaml, f)
                        break
                    config_idx += 1

            self.save_dir_path_map['metrics'] = save_dir_path

        elif self.simulator_info['control_method'] in ['scoot', 'scoot_legacy', 'max_pressure']:
            if self.simulator_info['control_method'] == 'scoot':
                method_info = copy.deepcopy(self.scoot_info)
            elif self.simulator_info['control_method'] == 'scoot_legacy':
                method_info = copy.deepcopy(self.scoot_legacy_info)
            else:
                # max_pressure: keep only the phase settings of the intersection types in this layout (the same as MPC)
                method_info = copy.deepcopy(self.max_pressure_info)
                num_roads_set = set(int(num_roads) for num_roads in self.intersections_df['num_roads'])
                for intersection_type in copy.deepcopy(method_info['phases']).keys():
                    if int(re.match(r"(\d+)-road", intersection_type)[1]) not in num_roads_set:
                        del method_info['phases'][intersection_type]

            save_dir_path = None
            for tmp_dir_path in control_method_dir_path.glob('config_*'):
                config_file_path = tmp_dir_path / 'config.yaml'
                if not config_file_path.exists():
                    continue

                with open(config_file_path, 'r', encoding='utf-8') as f:
                    config_yaml = yaml.safe_load(f)
                
                if config_yaml == method_info:
                    save_dir_path = tmp_dir_path
                    break
            
            if save_dir_path is None:
                config_idx = 1
                while True:
                    tmp_dir_path = control_method_dir_path / f"config_{config_idx}"
                    if not tmp_dir_path.exists():
                        save_dir_path = tmp_dir_path
                        save_dir_path.mkdir(parents=True, exist_ok=False)

                        with open(save_dir_path / 'config.yaml', 'w') as f:
                            yaml.dump(method_info, f)
                        break
                    config_idx += 1

            self.save_dir_path_map['metrics'] = save_dir_path

        elif self.simulator_info['control_method'] == 'drl':
            drl_info = copy.deepcopy(self.drl_info)

            drl_info.pop('simulation_type')
            drl_info.pop('stop')
            drl_info.pop('training')
            drl_info.pop('data_augmentation')

            # framework
            for key in copy.deepcopy(drl_info['framework']):
                if key == 'type':
                    continue
                if key == drl_info['framework']['type']:
                    continue
                drl_info['framework'].pop(key)

            if drl_info['framework']['type'] == 'apex':
                drl_info['framework']['apex'].pop('local_agent')
                drl_info['framework']['apex'].pop('target_network')
            
                drl_info['framework']['apex']['buffer'].pop('priority')

            else:
                raise NotImplementedError(f"Not supported framework type: {drl_info['framework']['type']}")
            
            # action
            drl_info.pop('action')

            # reward
            for key in copy.deepcopy(drl_info['reward']):
                if key == 'type':
                    continue
                if key == 'common':
                    continue
                if key == drl_info['reward']['type']:
                    continue
                drl_info['reward'].pop(key)
            
            # architecture
            for key in copy.deepcopy(drl_info['architecture']):
                if key == 'type':
                    continue
                if key == 'common':
                    continue
                if key == drl_info['architecture']['type']:
                    continue

                drl_info['architecture'].pop(key)

            for key in copy.deepcopy(drl_info['architecture']['common']['activation_function']):
                if key == 'type':
                    continue
                if key == drl_info['architecture']['common']['activation_function']['type']:
                    continue

                drl_info['architecture']['common']['activation_function'].pop(key)

            save_dir_path = None
            for tmp_dir_path in control_method_dir_path.glob('config_*'):
                config_file_path = tmp_dir_path / 'config.yaml'
                if not config_file_path.exists():
                    continue

                with open(config_file_path, 'r', encoding='utf-8') as f:
                    config_yaml = yaml.safe_load(f)

                if config_yaml == drl_info:
                    save_dir_path = tmp_dir_path
                    break

            if save_dir_path is None:
                config_idx = 1
                while True:
                    tmp_dir_path = control_method_dir_path / f"config_{config_idx}"
                    if not tmp_dir_path.exists():
                        save_dir_path = tmp_dir_path
                        save_dir_path.mkdir(parents=True, exist_ok=False)

                        with open(save_dir_path / 'config.yaml', 'w') as f:
                            yaml.dump(drl_info, f)
                        break
                    config_idx += 1
            
            self.save_dir_path_map['metrics'] = save_dir_path

        else:
            raise NotImplementedError(f"Not supported control method: {self.simulator_info['control_method']}")
    
        return
    
    def _initNumFeaturesMap(self):
        self.num_features_map = {}
        self.max_num_features_map = {}

        # vehicle features
        self.num_features_map['vehicle'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        self.max_num_features_map['vehicle'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        for feature_name, feature_flg in self.drl_info['state']['vehicle'].items():
            if feature_name in ['number']:
                continue

            if feature_name in ['position', 'speed']:
                self.max_num_features_map['vehicle'] = {num_roads: num_features + 1 for num_roads, num_features in self.max_num_features_map['vehicle'].items()}
                if not feature_flg:
                    continue        
                self.num_features_map['vehicle'] = {num_roads: num_features + 1 for num_roads, num_features in self.num_features_map['vehicle'].items()}
        
            elif feature_name in ['route']:
                self.max_num_features_map['vehicle'] = {num_roads: num_features + num_roads for num_roads, num_features in self.max_num_features_map['vehicle'].items()}
                if not feature_flg:
                    continue
                self.num_features_map['vehicle'] = {num_roads: num_features + num_roads for num_roads, num_features in self.num_features_map['vehicle'].items()}
            
            else:
                raise NotImplementedError(f"Not supported feature: {feature_name}")
        
        # add vehicle existence feature (if we use vehicle-scale information)
        for num_roads, num_features in self.num_features_map['vehicle'].items():
            self.max_num_features_map['vehicle'][num_roads] += 1
            if num_features == 0:
                continue
            self.num_features_map['vehicle'][num_roads] += 1

        # lane features
        self.num_features_map['lane'] = 0
        self.max_num_features_map['lane'] = 0
        for feature_name, feature_flg in self.drl_info['state']['lane'].items():
            if feature_name in ['length', 'num_vehicles']:
                self.max_num_features_map['lane'] += 1
                if not feature_flg:
                    continue
                self.num_features_map['lane'] += 1

            elif feature_name in ['type']:
                self.max_num_features_map['lane'] += 3
                if not feature_flg:
                    continue
                self.num_features_map['lane'] += 3

            else:
                raise NotImplementedError(f"Not supported feature: {feature_name}")

        # road features
        self.num_features_map['road'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        self.max_num_features_map['road'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        for feature_name, feature_flg in self.drl_info['state']['road'].items():
            if feature_name in ['queue', 'delay', 'inflow']:
                self.max_num_features_map['road'] = {num_roads: num_features + 1 for num_roads, num_features in self.max_num_features_map['road'].items()}
                if not feature_flg:
                    continue
                self.num_features_map['road'] = {num_roads: num_features + 1 for num_roads, num_features in self.num_features_map['road'].items()}
             
            elif feature_name in ['route']:
                self.max_num_features_map['road'] = {num_roads: num_features + (num_roads - 1) for num_roads, num_features in self.max_num_features_map['road'].items()}
                if not feature_flg:
                    continue
                self.num_features_map['road'] = {num_roads: num_features + (num_roads - 1) for num_roads, num_features in self.num_features_map['road'].items()}
            else:
                raise NotImplementedError(f"Not supported feature: {feature_name}")
    
        # intersection features
        self.num_features_map['intersection'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        self.max_num_features_map['intersection'] = {num_roads: 0 for num_roads in [3, 4, 5]}
        for feature_name, feature_flg in self.drl_info['state']['intersection'].items():
            if feature_name in ['phase']:
                for num_roads, phases in self.phases_df_map.items():
                    self.max_num_features_map['intersection'][num_roads] += len(phases)
                if not feature_flg:
                    continue
                for num_roads, phases in self.phases_df_map.items():
                    self.num_features_map['intersection'][num_roads] += len(phases)
            else:
                raise NotImplementedError(f"Not supported feature: {feature_name}")  
        return
    
    def _showInfo(self, type):
        print("==============================================")
        if type == 'observer_start':
            print(f"status: start observer for config change")
        elif type == 'observer_stop':
            print(f"status: stop observer for config change")
        elif type == 'finish':
            print(f"status: finish initializing config")
        else:
            raise NotImplementedError(f"Not supported type: {type}")
        return
    
    def update(self):
        self._initProps()
        self.update_flg = False
        return
    
    def stopObserver(self):
        if self.config_change_flg:
            self.observer.stop()
            self.observer.join()
            self._showInfo('observer_stop')
        return
    
class ConfigFileEventHandler(FileSystemEventHandler):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self._initProps()
        return
    
    def _initProps(self):
        root_dir_path = self.config.get('root_dir_path')
        self.config_file_path = root_dir_path / 'config' / 'config.yaml'
        return
    
    def on_modified(self, event):
        if Path(event.src_path) != self.config_file_path:
            return
        
        self.config.set('update_flg', True)
        return
