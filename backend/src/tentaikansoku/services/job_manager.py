"""任务管理器（ADR-0004）：每项目同时最多一个活动任务，计算分发到共享进程池。"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, get_args

import structlog

from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.executor import Executor
from tentaikansoku.pipeline.graph import Graph, GraphError
from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.operator import LogLevel, Scale
from tentaikansoku.pipeline.pool import RecyclingPool
from tentaikansoku.pipeline.review import needs_review, read_review
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import (
    JobFinishedPayload,
    JobStartedPayload,
    JobStatus,
    LogPayload,
    MetricPayload,
    PreviewReadyPayload,
    StepProgressPayload,
    StepStatusPayload,
)
from tentaikansoku.services.models import JobInfo, preview_url
from tentaikansoku.services.project_service import OpenProject, ProjectService
from tentaikansoku.storage.db import StepStateRow

_log = structlog.get_logger(__name__)
_TERMINAL_STEP: frozenset[StepStatus] = frozenset({"done", "failed", "cancelled"})
_LOG_LEVELS: frozenset[str] = frozenset(get_args(LogLevel))
_KEEP_FINISHED_JOBS = 100
_JOIN_TIMEOUT_S = 10.0


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Job:
    id: str
    project_id: str
    target: str | None
    scale: Scale
    force: bool
    plan: list[str]
    created_at: datetime
    status: JobStatus = "queued"
    finished_at: datetime | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    live: dict[str, StepStatus] = field(default_factory=dict)
    observer: _JobObserver | None = None
    thread: threading.Thread | None = None

    def info(self) -> JobInfo:
        return JobInfo(
            id=self.id,
            project_id=self.project_id,
            target=self.target,
            scale=self.scale,
            force=self.force,
            status=self.status,
            plan=list(self.plan),
            created_at=self.created_at,
            finished_at=self.finished_at,
            error=self.error,
        )


class _JobObserver:
    """把执行器回调转换为事件，并维护步骤状态的持久化。"""

    def __init__(self, job: Job, project: OpenProject, bus: EventBus) -> None:
        self._job = job
        self._project = project
        self._bus = bus

    def _publish(self, payload: Any, step: str | None) -> None:
        self._bus.publish(self._project.id, payload, job_id=self._job.id, step=step)

    def on_step_status(
        self,
        step_id: str,
        status: StepStatus,
        *,
        cache_key: str,
        duration_s: float | None = None,
        error: str | None = None,
    ) -> None:
        self._job.live[step_id] = status
        preview_hit = (
            status == "cached"
            and self._job.target == "result_preview"
            and self._job.scale == "proxy"
        )
        if status in _TERMINAL_STEP or preview_hit:
            self._project.db.upsert_step_state(
                StepStateRow(
                    step_id=step_id,
                    last_key=cache_key,
                    status="done" if preview_hit else status,
                    error=error,
                    duration_s=duration_s,
                    updated_at=_now().isoformat(),
                )
            )
        self._publish(
            StepStatusPayload(
                status=status, cache_key=cache_key, duration_s=duration_s, error=error
            ),
            step_id,
        )

    def on_progress(
        self,
        step_id: str,
        current: int,
        total: int,
        message: str,
        eta_s: float | None,
        fraction: float | None = None,
    ) -> None:
        self._publish(
            StepProgressPayload(
                current=current, total=total, message=message, eta_s=eta_s, fraction=fraction
            ),
            step_id,
        )

    def on_log(self, step_id: str, level: LogLevel, msg: str, data: dict[str, Any]) -> None:
        payload_data = dict(data)
        frame = payload_data.pop("frame_id", None)
        self._publish(
            LogPayload(
                level=level,
                msg=msg,
                frame_id=None if frame is None else str(frame),
                data=payload_data,
            ),
            step_id,
        )

    def on_metric(self, step_id: str, name: str, value: float, frame_id: str | None) -> None:
        self._publish(MetricPayload(name=name, value=value, frame_id=frame_id), step_id)

    def on_preview(self, step_id: str, cache_key: str, name: str) -> None:
        self._publish(
            PreviewReadyPayload(
                name=name, cache_key=cache_key, url=preview_url(self._project.id, cache_key, name)
            ),
            step_id,
        )


class JobManager:
    def __init__(
        self,
        projects: ProjectService,
        bus: EventBus,
        *,
        max_workers: int,
        use_processes: bool = True,
        memory_budget: int = 8 << 30,
    ) -> None:
        self._projects = projects
        self._bus = bus
        self._max_workers = max_workers
        self._memory_budget = memory_budget
        self._use_processes = use_processes
        self._pool: RecyclingPool | None = None
        self._log_queue: Any = None
        self._manager: Any = None
        self._cancelled_jobs: Any = None
        self._drain_thread: threading.Thread | None = None
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._active: dict[str, Job] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 生命周期
    def start(self) -> None:
        if not self._use_processes:
            return
        ctx = mp.get_context("spawn")
        self._manager = ctx.Manager()
        self._cancelled_jobs = self._manager.dict()
        self._log_queue = ctx.Queue()
        self._pool = RecyclingPool(self._create_pool)
        self._drain_thread = threading.Thread(
            target=self._drain_worker_logs, name="worker-log-drain", daemon=True
        )
        self._drain_thread.start()

    def _create_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self._max_workers,
            mp_context=mp.get_context("spawn"),
            initializer=workers.init_worker,
            initargs=(self._log_queue, self._cancelled_jobs),
        )

    def shutdown(self) -> None:
        with self._lock:
            running = list(self._active.values())
        for job in running:
            if self._cancelled_jobs is not None:
                self._cancelled_jobs[job.id] = True
            job.cancel_event.set()
        for job in running:
            if job.thread is not None:
                job.thread.join(timeout=_JOIN_TIMEOUT_S)
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._log_queue is not None:
            self._log_queue.put(None)
            if self._drain_thread is not None:
                self._drain_thread.join(timeout=2.0)
            self._log_queue.close()
            self._log_queue = None
        if self._manager is not None:
            self._manager.shutdown()
            self._manager = self._cancelled_jobs = None

    def _drain_worker_logs(self) -> None:
        while True:
            record = self._log_queue.get()
            if record is None:
                return
            with self._lock:
                job = self._jobs.get(record.job_id)
            if job is None or job.observer is None:
                continue
            level: LogLevel = record.level if record.level in _LOG_LEVELS else "info"
            job.observer.on_log(record.step_id, level, record.msg, record.data)

    # ---------------------------------------------------------------- 任务
    def submit(self, project_id: str, *, target: str | None, scale: Scale, force: bool) -> Job:
        project = self._projects.get(project_id)
        graph = self._projects.graph(project)
        return self.submit_graph(project_id, graph, target=target, scale=scale, force=force)

    def submit_graph(
        self,
        project_id: str,
        graph: Graph,
        *,
        target: str | None,
        scale: Scale,
        force: bool = False,
    ) -> Job:
        """运行服务构造的临时图；沿用互斥、取消、事件、缓存与任务持久化。"""
        project = self._projects.get(project_id)
        try:
            plan = graph.plan(target)
        except GraphError as exc:
            raise InvalidRequestError(
                str(exc), message_key="errors.unknown_step", params={"step": target}
            ) from exc
        job = Job(
            id=uuid.uuid4().hex,
            project_id=project_id,
            target=target,
            scale=scale,
            force=force,
            plan=plan,
            created_at=_now(),
        )
        with self._lock:
            if project_id in self._active:
                raise ConflictError(
                    "该项目已有任务在运行", message_key="errors.job_already_running"
                )
            self._active[project_id] = job
            self._jobs[job.id] = job
            self._prune_finished()
        project.db.insert_job(
            job_id=job.id,
            target=job.target,
            scale=job.scale,
            force=job.force,
            status=job.status,
            plan=job.plan,
            created_at=job.created_at.isoformat(),
        )
        job.thread = threading.Thread(
            target=self._run, args=(job, project, graph), name=f"job-{job.id[:8]}", daemon=True
        )
        job.thread.start()
        return job

    def cancel(self, project_id: str, job_id: str) -> Job:
        job = self.get(project_id, job_id)
        if self._cancelled_jobs is not None:
            self._cancelled_jobs[job.id] = True
        job.cancel_event.set()
        return job

    def get(self, project_id: str, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.project_id != project_id:
            raise NotFoundError(f"任务不存在：{job_id}", message_key="errors.job_not_found")
        return job

    def active_job(self, project_id: str) -> Job | None:
        with self._lock:
            return self._active.get(project_id)

    def wait(self, project_id: str, job_id: str, timeout: float | None = None) -> Job:
        """阻塞等待任务结束（测试与 CLI 使用）。"""
        job = self.get(project_id, job_id)
        if job.thread is not None:
            job.thread.join(timeout=timeout)
        return job

    def _run(self, job: Job, project: OpenProject, graph: Graph) -> None:
        observer = _JobObserver(job, project, self._bus)
        job.observer = observer
        job.status = "running"
        started = time.perf_counter()
        self._bus.publish(
            project.id,
            JobStartedPayload(target=job.target, plan=job.plan, scale=job.scale),
            job_id=job.id,
        )
        try:
            result = Executor(
                job_id=job.id,
                cache=project.cache,
                previews_root=project.layout.previews_dir,
                observer=observer,
                cancel_event=job.cancel_event,
                pool=self._pool,
                parallelism=self._max_workers,
                memory_budget=self._memory_budget,
                review_gate=_review_gate(project, graph),
            ).run(graph, job.target, job.scale, force=job.force)
            outcome, error = result.status, result.error
            failed_step, review_step = result.failed_step, result.review_step
        except Exception as exc:  # noqa: BLE001 —— 执行器自身故障也要以失败结束任务
            _log.exception("任务执行异常", job_id=job.id)
            outcome, error = "failed", f"{type(exc).__name__}: {exc}"
            failed_step = review_step = None

        # 暂停审核 / 结束任务时释放闲置资源；不持有 JobManager 锁，以免阻塞工作日志回传。
        if self._pool is not None:
            try:
                self._pool.request_recycle()
                self._pool.recycle_if_idle(wait_for_idle=0.1)
            except Exception:  # noqa: BLE001 -- 清理异常不能阻止已结束任务发布终态
                # 已提交的产物仍有效；清理异常也不能让任务永远停留在 running。
                _log.exception("任务资源回收失败", job_id=job.id)
        finished_at = _now()
        project.db.update_job(
            job.id, status=outcome, finished_at=finished_at.isoformat(), error=error
        )
        with self._lock:
            self._active.pop(job.project_id, None)
        self._bus.publish(
            project.id,
            JobFinishedPayload(
                status=outcome,
                duration_s=time.perf_counter() - started,
                error=error,
                failed_step=failed_step,
                review_step=review_step,
            ),
            job_id=job.id,
        )
        # 在 job.finished 事件发布之后才对外暴露结束状态：
        # 轮询者看到 finished_at 时，事件流中一定已有 job.finished。
        job.error = error
        job.status = outcome
        job.finished_at = finished_at

    def _prune_finished(self) -> None:
        finished = [jid for jid, j in self._jobs.items() if j.finished_at is not None]
        for jid in finished[: max(0, len(finished) - _KEEP_FINISHED_JOBS)]:
            del self._jobs[jid]


def _review_gate(project: OpenProject, graph: Graph) -> Callable[[str, str], bool]:
    """一键处理的审核闸门：按项目的暂停策略与批准记录决定是否在步骤后暂停。"""

    def gate(step_id: str, key: str) -> bool:
        return needs_review(
            reviewable=graph.nodes[step_id].operator.reviewable,
            policy=project.file.review_policy,
            approved=key in project.file.approved_reviews,
            request=read_review(project.cache, key),
        )

    return gate
