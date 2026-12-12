import threading

import pytest

from libs.executor import Executor
from tests.fakes.stubs import StubConfig, StubObject


def make_executor(max_workers):
    config = StubConfig(simulator_info={'max_workers': max_workers})
    return Executor(StubObject(config=config))


@pytest.mark.parametrize('max_workers', [1, 4])
def test_wait_completes_all_submitted_tasks(max_workers):
    executor = make_executor(max_workers)
    results = []
    lock = threading.Lock()

    def task(value):
        with lock:
            results.append(value)

    for value in range(10):
        executor.submit(task, value)
    executor.wait()

    assert sorted(results) == list(range(10))
    assert executor.futures == []
    executor.shutdown()


def test_max_workers_1_keeps_submission_order():
    executor = make_executor(1)
    results = []
    for value in range(10):
        executor.submit(results.append, value)
    executor.wait()

    assert results == list(range(10))
    executor.shutdown()


def test_wait_raises_exception_from_task():
    executor = make_executor(1)

    def fail():
        raise ValueError('boom')

    executor.submit(fail)
    with pytest.raises(ValueError, match='boom'):
        executor.wait()

    # 特性テスト: 例外が出ると futures は空にならず，もう一度 wait すると同じ例外が出る
    assert len(executor.futures) == 1
    with pytest.raises(ValueError, match='boom'):
        executor.wait()

    executor.object.shutdown(wait=True)


def test_shutdown_waits_for_tasks():
    executor = make_executor(2)
    results = []
    lock = threading.Lock()

    def task(value):
        with lock:
            results.append(value)

    for value in range(5):
        executor.submit(task, value)
    executor.shutdown()

    assert sorted(results) == list(range(5))
    with pytest.raises(RuntimeError):
        executor.submit(task, 99)
