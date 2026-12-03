// 实时事件状态：日志环形缓冲、步骤进度、任务中的实时步骤状态、指标、预览。
// 归约逻辑是纯函数 reduceEvents，便于测试。
import { create } from 'zustand';

import type { JobInfo, LogLevel, ProjectEvent, StepStatus } from '@/api/types';

export const MAX_LOGS = 5000;

export interface LogEntry {
  seq: number;
  ts: string;
  step: string | null;
  level: LogLevel;
  msg: string;
  frameId: string | null;
  data: Record<string, unknown>;
}

export interface StepProgress {
  current: number;
  total: number;
  message: string;
  etaS: number | null;
  fraction?: number | null;
}

export interface LivePreview {
  name: string;
  url: string;
  seq: number;
}

export interface ActiveJob {
  id: string;
  plan: string[];
  /** job.started 事件的序号：之后的预览才属于本次任务（回放前未知时为 0）。 */
  startSeq?: number;
}

export type ConnectionState = 'connecting' | 'open' | 'closed';

export interface EventData {
  projectId: string | null;
  lastSeq: number;
  logs: LogEntry[];
  progress: Record<string, StepProgress>;
  liveStatus: Record<string, StepStatus>;
  metrics: Record<string, Record<string, number>>;
  previews: Record<string, Record<string, LivePreview>>;
  activeJob: ActiveJob | null;
  /** 只追踪本页面提交或从新鲜概要恢复的完整任务，历史回放不触发跳转。 */
  resultJobId: string | null;
  lastFinishedJob: { id: string; status: JobInfo['status'] } | null;
  resultCompletion: string | null;
}

export function emptyEventData(projectId: string | null): EventData {
  return {
    projectId,
    lastSeq: 0,
    logs: [],
    progress: {},
    liveStatus: {},
    metrics: {},
    previews: {},
    activeJob: null,
    resultJobId: null,
    lastFinishedJob: null,
    resultCompletion: null,
  };
}

/** 把一批事件归约进状态（返回新对象，不修改输入）。重复或过期的事件按 seq 忽略。 */
export function reduceEvents(state: EventData, events: readonly ProjectEvent[]): EventData {
  let { lastSeq, progress, liveStatus, metrics, previews, activeJob } = state;
  let { resultJobId, lastFinishedJob, resultCompletion } = state;
  const newLogs: LogEntry[] = [];

  for (const ev of events) {
    if (ev.project_id !== state.projectId || ev.seq <= lastSeq) continue;
    lastSeq = ev.seq;
    const step = ev.step ?? null;
    switch (ev.type) {
      case 'job.started':
        activeJob = { id: ev.job_id ?? '', plan: ev.payload.plan, startSeq: ev.seq };
        progress = {};
        liveStatus = {};
        break;
      case 'job.finished':
        activeJob = null;
        liveStatus = {};
        lastFinishedJob = { id: ev.job_id ?? '', status: ev.payload.status };
        if (resultJobId === lastFinishedJob.id) {
          if (ev.payload.status === 'done') resultCompletion = resultJobId;
          resultJobId = null;
        }
        break;
      case 'step.status':
        if (step) liveStatus = { ...liveStatus, [step]: ev.payload.status };
        break;
      case 'step.progress':
        if (step) {
          progress = {
            ...progress,
            [step]: {
              current: ev.payload.current,
              total: ev.payload.total,
              message: ev.payload.message ?? '',
              etaS: ev.payload.eta_s ?? null,
              fraction: ev.payload.fraction ?? null,
            },
          };
        }
        break;
      case 'metric':
        // 逐帧指标（带 frame_id）由帧列表 / 质量图表展示，这里只保留步骤级指标
        if (step && !ev.payload.frame_id) {
          metrics = {
            ...metrics,
            [step]: { ...metrics[step], [ev.payload.name]: ev.payload.value },
          };
        }
        break;
      case 'preview.ready':
        if (step) {
          previews = {
            ...previews,
            [step]: {
              ...previews[step],
              [ev.payload.name]: { name: ev.payload.name, url: ev.payload.url, seq: ev.seq },
            },
          };
        }
        break;
      case 'log':
        newLogs.push({
          seq: ev.seq,
          ts: ev.ts,
          step,
          level: ev.payload.level,
          msg: ev.payload.msg,
          frameId: ev.payload.frame_id ?? null,
          data: (ev.payload.data ?? {}) as Record<string, unknown>,
        });
        break;
    }
  }

  const logs = newLogs.length === 0 ? state.logs : [...state.logs, ...newLogs].slice(-MAX_LOGS);
  return {
    ...state,
    lastSeq,
    logs,
    progress,
    liveStatus,
    metrics,
    previews,
    activeJob,
    resultJobId,
    lastFinishedJob,
    resultCompletion,
  };
}

/** 需要刷新项目概要的事件（步骤终态、任务起止）。 */
export function needsSummaryRefresh(ev: ProjectEvent): boolean {
  if (ev.type === 'job.started' || ev.type === 'job.finished' || ev.type === 'user.input') {
    return true;
  }
  if (ev.type === 'step.status') {
    return ['done', 'cached', 'failed', 'cancelled'].includes(ev.payload.status);
  }
  return false;
}

/** 需要刷新帧列表的事件：步骤产出新结果、用户修改源文件或帧选择。 */
export function needsFramesRefresh(ev: ProjectEvent): boolean {
  if (ev.type === 'user.input' || ev.type === 'job.finished') return true;
  return ev.type === 'step.status' && ['done', 'cached'].includes(ev.payload.status);
}

/**
 * 需要刷新流星候选的事件：步骤产出新结果、其他输入变化。本页面自己的审核修改已乐观更新，
 * 不再重新拉取（连续按键时避免旧结果闪回）；AI 等其他来源的审核仍会刷新。
 */
export function needsMeteorsRefresh(ev: ProjectEvent): boolean {
  if (ev.type === 'user.input') return ev.payload.kind !== 'meteor_review' || ev.actor !== 'user';
  return needsFramesRefresh(ev);
}

interface EventStore extends EventData {
  connection: ConnectionState;
  reset: (projectId: string) => void;
  apply: (events: readonly ProjectEvent[]) => void;
  setConnection: (connection: ConnectionState) => void;
  trackResultJob: (projectId: string, job: Pick<JobInfo, 'id' | 'target' | 'scale'>) => void;
}

export const useEventStore = create<EventStore>()((set) => ({
  ...emptyEventData(null),
  connection: 'closed',
  reset: (projectId) => set({ ...emptyEventData(projectId), connection: 'connecting' }),
  apply: (events) => set((state) => reduceEvents(state, events)),
  setConnection: (connection) => set({ connection }),
  trackResultJob: (projectId, job) =>
    set((state) => {
      if (state.projectId !== projectId) return state;
      if (job.target !== null || job.scale !== 'full') return { resultJobId: null };
      // 全缓存任务可能在 HTTP 响应前已经完成。
      if (state.lastFinishedJob?.id === job.id) {
        return state.lastFinishedJob.status === 'done'
          ? { resultJobId: null, resultCompletion: job.id }
          : { resultJobId: null };
      }
      return { resultJobId: job.id };
    }),
}));
