from concurrent.futures import ThreadPoolExecutor
import logging
from libs.common import Common
from libs.errors import ErrorCode, coded_call


logger = logging.getLogger(__name__)

class Executor(Common):
    def __init__(self, vissim):
        # 継承
        super().__init__()

        # 設定オブジェクトを取得
        self.vissim = vissim
        self.config = vissim.config

        # スレッドプールを初期化
        simulator_info = self.config.get('simulator_info')
        self.object = ThreadPoolExecutor(max_workers = simulator_info['max_workers'])

        # 稼働中のfutureオブジェクトを格納する配列を初期化
        self.futures = []

    def submit(self, func, *args):
        # スレッドプールにタスクを追加
        task_name = getattr(func, '__qualname__', repr(func))

        def run_task():
            try:
                return func(*args)
            except Exception:
                logger.exception('[%s] Background task failed: %s', ErrorCode.ASYNC_TASK, task_name)
                raise

        future = coded_call(ErrorCode.ASYNC_SUBMIT, f'Could not submit background task: {task_name}', self.object.submit, run_task)
        self.futures.append(future)
    
    def wait(self):
        # 全てのタスクが完了するまで待機
        for future in self.futures:
            try:
                future.result()
            except Exception:
                logger.exception('[%s] Background task completion failed', ErrorCode.ASYNC_WAIT)
                raise
        
        # futureを空にする
        self.futures = []

    def shutdown(self):
        # 全てのタスクが完了するまで待機
        self.wait()

        # スレッドプールをシャットダウン
        self.object.shutdown(wait = True)

        return
