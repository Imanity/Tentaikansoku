from __future__ import annotations

from fastapi import APIRouter

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.schemas import RunRequest
from tentaikansoku.api.state import State
from tentaikansoku.services.models import JobInfo

router = APIRouter(prefix="/projects", tags=["jobs"], responses=ERROR_RESPONSES)


@router.post("/{project_id}/jobs", status_code=202, operation_id="runJob")
def run_job(project_id: str, body: RunRequest, state: State) -> JobInfo:
    job = state.jobs.submit(project_id, target=body.target, scale=body.scale, force=body.force)
    return job.info()


@router.get("/{project_id}/jobs/{job_id}", operation_id="getJob")
def get_job(project_id: str, job_id: str, state: State) -> JobInfo:
    return state.jobs.get(project_id, job_id).info()


@router.delete("/{project_id}/jobs/{job_id}", operation_id="cancelJob")
def cancel_job(project_id: str, job_id: str, state: State) -> JobInfo:
    """请求取消；任务会在下一个检查点停止，最终状态以 job.finished 事件为准。"""
    return state.jobs.cancel(project_id, job_id).info()
