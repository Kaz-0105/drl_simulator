from libs.common import Common
from libs.layout import getVissimFilePathMap
from config.config import Config
from libs.executor import Executor
from libs.errors import ErrorCode, SimulatorError, coded_call
from libs.shared_resource import SharedResources
from objects.network import Network
from objects.simulation import Simulation
from objects.simulator_port import VissimComAdapter

import win32com.client
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import pandas as pd
import time
import torch

class Vissim(Common):
    WAIT_TIME = 60  # seconds
    MAX_COM_RETRIES = 3
    def __init__(self, root_dir_path):
        super().__init__()

        # set root_dir_path
        self.root_dir_path = root_dir_path

        # initialize config, executor, and shared_resources
        self.config = Config(self)
        self.executor = Executor(self)
        self.shared_resources = SharedResources(self)

        # init properties
        self._initProps()

        # init simulation and network
        self.simulation = Simulation(self)
        self.network = Network(self)

        # set config change handler
        if self.config_change_flg:
            self.config_change_handler = ConfigChangeHandler(self)
        
        # set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        return

    def _initProps(self):
        # set layout file path map
        simulator_info = self.config.get('simulator_info')
        self.layout_dir_path = self.config.get('layout_dir_path')
        self.layout_file_path_map = getVissimFilePathMap(self.layout_dir_path)

        # set change_handle_flg
        self.config_change_flg = simulator_info['config_change']['flg']

        # set control method
        self.control_method = simulator_info['control_method']

        # set simulation count
        self.simulation_id = 1
        return

    def _activate(self):
        if self.config.get('update_flg'):
            coded_call(ErrorCode.CONFIG_PARSE, 'Runtime configuration update failed', self.config.update)

        for attempt in range(1, self.MAX_COM_RETRIES + 1):
            try:
                self.com = coded_call(
                    ErrorCode.VISSIM_CONNECT,
                    f'Vissim COM connection failed (attempt {attempt}/{self.MAX_COM_RETRIES})',
                    win32com.client.DispatchEx, 'Vissim.Vissim',
                )
                break
            except Exception:
                if attempt == self.MAX_COM_RETRIES:
                    raise
                time.sleep(self.WAIT_TIME)

        self.simulator_port = VissimComAdapter(self.com)
        coded_call(
            ErrorCode.VISSIM_ACTIVATE, 'Vissim port initialization failed',
            self.simulator_port.load,
            self.layout_file_path_map['inpx'], self.layout_file_path_map['layx'],
        )
        self.simulator_port.enable_quick_mode()
        coded_call(ErrorCode.SIMULATION_SETUP, 'Simulation parameter initialization failed', self.simulation.activate, self.simulation_id)
        coded_call(ErrorCode.VISSIM_ACTIVATE, 'Network initialization failed', self.network.activate)
        return
    def _deactivate(self):
        self.simulator_port.shutdown()
        return
    
    def _showInfo(self, type, value=None):
        if type == 'com':
            print(f'status: fail to connect to vissim com interface. retrying... (attempt {value})')
        else:
            raise NotImplementedError(f"Not supported info type: {type}")
        return
    
    def run(self):
        try:
            while True:
                self._runEpisode()
                if self.simulation.get('finish_flg'):
                    break
                self.simulation_id += 1
        except BaseException as error:
            self._cleanup(error)
            raise
        else:
            self._cleanup()
        return

    def _runEpisode(self):
        try:
            coded_call(ErrorCode.SIMULATION_SETUP, 'Vissim/network activation failed', self._activate)
        except BaseException as error:
            self._deactivate_after_error(error)
            raise

        try:
            self.simulation.run()
        except BaseException as error:
            self._deactivate_after_error(error)
            raise
        else:
            coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim shutdown failed', self._deactivate)

    def _deactivate_after_error(self, original_error):
        if not hasattr(self, 'simulator_port'):
            return
        try:
            coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim shutdown also failed', self._deactivate)
        except Exception as cleanup_error:
            original_error.add_note(str(cleanup_error))

    def _cleanup(self, original_error=None):
        cleanup_steps = []
        if self.config_change_flg:
            cleanup_steps.append((ErrorCode.WATCHER_STOP, 'Config watcher shutdown failed', self.config_change_handler.stop))
        cleanup_steps.extend([
            (ErrorCode.OBSERVER_STOP, 'Config observer shutdown failed', self.config.stopObserver),
            (ErrorCode.ASYNC_WAIT, 'Background worker shutdown failed', self.executor.shutdown),
        ])
        first_error = None
        for code, message, operation in cleanup_steps:
            try:
                coded_call(code, message, operation)
            except Exception as error:
                if original_error is not None:
                    original_error.add_note(str(error))
                elif first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
class ConfigChangeHandler(FileSystemEventHandler):
    def __init__(self, vissim):
        # 継承
        super().__init__()

        # 設定オブジェクトと上位の紐づくオブジェクトを取得
        self.config = vissim.config
        self.vissim = vissim

        # 制御方法を取得
        simulator_info = self.config.get('simulator_info')
        self.control_method = simulator_info['control_method']

        # observerを初期化
        self._initObserver()
        return
    
    def _initObserver(self):
        self.observer = Observer()
        layout_dir_path = self.vissim.get('root_dir_path') / 'layout'
        self.observer.schedule(self, path=str(layout_dir_path), recursive=True)
        coded_call(ErrorCode.WATCHER_START, 'レイアウト変更監視の開始に失敗しました', self.observer.start)
        return

    def on_modified(self, event):
        if event.src_path.endswith('phases3.csv'):
            # 実装したときに追加する
            pass
        elif event.src_path.endswith('phases4.csv'):
            # DRLでない場合は何もしない
            if self.control_method != 'drl':
                return
            
            # phases4.csvの内容を読み込み、local_agentsのrandom_phase_probsを更新
            phases = coded_call(
                ErrorCode.CONFIG_METADATA_CSV,
                f'フェーズ設定CSVを読み込めません: {event.src_path}',
                pd.read_csv, event.src_path, index_col=False,
            )
            random_phase_probs = {}
            for _, row in phases.iterrows():
                random_phase_probs[int(row['id'])] = float(row['random_prob'])
            
            # 確率の合計を1に正規化
            sum_probs = sum(random_phase_probs.values())
            if not random_phase_probs or sum_probs <= 0:
                raise SimulatorError(
                    ErrorCode.CONFIG_PHASE_PROBS,
                    f'フェーズ確率の合計は正の値が必要です: {event.src_path}',
                )
            for key in random_phase_probs.keys():
                random_phase_probs[key] /= sum_probs
            
            network = self.vissim.network
            for local_agent in network.local_agents.getAll():
                # 十字路でない場合はスキップ
                if local_agent.get('num_roads') != 4:
                    continue

                # local_agentのrandom_phase_probsを更新
                local_agent.set('random_phase_probs', random_phase_probs)
            
            # configオブジェクトの更新
            num_roads_phases_map = self.config.get('num_roads_phases_map')
            num_roads_phases_map[4] = phases

        elif event.src_path.endswith('phases5.csv'):
            # 実装したときに修正する
            pass
            
        elif event.src_path.endswith('config.yaml'):
            # 設定ファイルが変更された場合、設定を再読み込み
            coded_call(ErrorCode.CONFIG_PARSE, '変更後の設定ファイルを読み込めません', self.config.readConfigFile)
            coded_call(ErrorCode.CONFIG_SCHEMA, '変更後の設定形式を解釈できません', self.config.reshapeDrlInfo)
        
        elif event.src_path.endswith('epsilon_schedule.csv'):
            epsilon_schedule = coded_call(
                ErrorCode.CONFIG_METADATA_CSV,
                f'epsilon schedule CSVを読み込めません: {event.src_path}',
                pd.read_csv, event.src_path, index_col=False,
            )
            self.config.set('epsilon_schedule', epsilon_schedule)
        return

    def stop(self):
        self.observer.stop()
        self.observer.join()
        return

        
        
