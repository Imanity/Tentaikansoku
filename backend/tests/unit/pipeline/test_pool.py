"""资源释放不能打断其他任务，空闲池应可重新创建。"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tentaikansoku.pipeline.pool import RecyclingPool


def test_recycle_waits_for_work_and_restarts_before_next_submission() -> None:
    made: list[ThreadPoolExecutor] = []

    def create() -> ThreadPoolExecutor:
        pool = ThreadPoolExecutor(max_workers=2)
        made.append(pool)
        return pool

    release = Event()
    with RecyclingPool(create) as pool:
        result = pool.submit(lambda: release.wait(5))
        pool.request_recycle()
        assert not pool.recycle_if_idle()
        release.set()
        assert result.result(timeout=5)
        pool.recycle_if_idle(wait_for_idle=1)
        with pytest.raises(RuntimeError):
            made[0].submit(lambda: 0)
        assert pool.submit(lambda: 42).result(timeout=5) == 42
        assert len(made) == 2


def test_busy_recycle_is_deferred_without_cancelling_another_job() -> None:
    made: list[ThreadPoolExecutor] = []

    def create() -> ThreadPoolExecutor:
        executor = ThreadPoolExecutor(max_workers=2)
        made.append(executor)
        return executor

    release = Event()
    pool = RecyclingPool(create)
    first = pool.submit(lambda: release.wait(5))
    pool.request_recycle()
    assert pool.submit(lambda: 7).result(timeout=5) == 7
    assert len(made) == 1
    release.set()
    assert first.result(timeout=5)
    settled = Event()
    first.add_done_callback(lambda _: settled.set())
    assert settled.wait(1)
    assert pool.submit(lambda: 9).result(timeout=5) == 9
    assert len(made) == 2
    pool.shutdown()
    with pytest.raises(RuntimeError):
        pool.submit(lambda: 0)


def test_busy_release_is_completed_even_without_a_later_submission() -> None:
    released = Event()
    finish = Event()

    class TrackedExecutor(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            released.set()

    with RecyclingPool(lambda: TrackedExecutor(max_workers=1)) as pool:
        future = pool.submit(lambda: finish.wait(5))
        pool.request_recycle()
        assert not pool.recycle_if_idle()
        finish.set()
        assert future.result(timeout=5)
        # 如取消后运行项稍晚结束，没有新任务也必须释放运行库 / CUDA context。
        assert released.wait(2)
