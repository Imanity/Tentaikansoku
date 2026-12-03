import type { ProjectEvent } from '@/api/types';

import {
  emptyEventData,
  MAX_LOGS,
  needsFramesRefresh,
  needsSummaryRefresh,
  reduceEvents,
  useEventStore,
} from './eventStore';

const base = { ts: '2026-11-29T12:00:00Z', project_id: 'p', actor: 'auto' as const };

describe('result completion', () => {
  const job = { id: 'j', target: null, scale: 'full' as const };
  const finished = (status: 'done' | 'paused' | 'failed' | 'cancelled' = 'done'): ProjectEvent => ({
    ...base,
    seq: 2,
    job_id: 'j',
    type: 'job.finished',
    payload: { status, duration_s: 1 },
  });

  beforeEach(() => useEventStore.getState().reset('p'));

  it('ignores historical completion until the job is explicitly tracked', () => {
    useEventStore.getState().apply([finished()]);
    expect(useEventStore.getState().resultCompletion).toBeNull();
    // 缓存命中时，完成事件可能先于 POST 响应到达。
    useEventStore.getState().trackResultJob('p', job);
    expect(useEventStore.getState().resultCompletion).toBe('j');
  });

  it('records successful full runs once and keeps the result during the next run', () => {
    useEventStore.getState().trackResultJob('p', job);
    useEventStore.getState().apply([finished()]);
    expect(useEventStore.getState().resultCompletion).toBe('j');
    useEventStore.getState().trackResultJob('p', { ...job, id: 'next' });
    useEventStore.getState().apply([
      finished(),
      {
        ...base,
        seq: 3,
        job_id: 'next',
        type: 'job.started',
        payload: { target: null, scale: 'full', plan: ['stack', 'export'] },
      },
    ]);
    expect(useEventStore.getState().resultCompletion).toBe('j');
    useEventStore.getState().reset('other');
    expect(useEventStore.getState().resultCompletion).toBeNull();
  });

  it.each(['paused', 'failed', 'cancelled'] as const)('does not navigate on %s', (status) => {
    useEventStore.getState().trackResultJob('p', job);
    useEventStore.getState().apply([finished(status)]);
    expect(useEventStore.getState().resultCompletion).toBeNull();
  });

  it.each([
    { ...job, target: 'stack' },
    { ...job, scale: 'proxy' as const },
  ])('does not navigate after targeted or proxy runs: %j', (partial) => {
    useEventStore.getState().trackResultJob('p', partial);
    useEventStore.getState().apply([finished()]);
    expect(useEventStore.getState().resultCompletion).toBeNull();
  });

  it('ignores job submissions and events from another project', () => {
    useEventStore.getState().trackResultJob('other', job);
    useEventStore.getState().apply([{ ...finished(), project_id: 'other' }]);
    expect(useEventStore.getState().resultCompletion).toBeNull();
    expect(useEventStore.getState().lastSeq).toBe(0);
  });
});

function log(seq: number, msg = `m${seq}`): ProjectEvent {
  return {
    ...base,
    seq,
    type: 'log',
    step: 'stack',
    job_id: 'j',
    payload: { level: 'info', msg, data: { n: seq } },
  };
}

describe('reduceEvents', () => {
  it('ignores duplicate and out-of-order events by seq', () => {
    const s1 = reduceEvents(emptyEventData('p'), [log(1), log(2)]);
    const s2 = reduceEvents(s1, [log(2), log(1), log(3)]);
    expect(s2.logs.map((l) => l.seq)).toEqual([1, 2, 3]);
    expect(s2.lastSeq).toBe(3);
  });

  it('tracks live step status during a job and clears it when the job finishes', () => {
    const events: ProjectEvent[] = [
      {
        ...base,
        seq: 1,
        type: 'job.started',
        job_id: 'j',
        payload: { target: 'stack', plan: ['generate', 'stack'], scale: 'full' },
      },
      {
        ...base,
        seq: 2,
        type: 'step.status',
        step: 'generate',
        job_id: 'j',
        payload: { status: 'running', cache_key: 'k' },
      },
      {
        ...base,
        seq: 3,
        type: 'step.progress',
        step: 'generate',
        job_id: 'j',
        payload: { current: 2, total: 4, message: '生成', eta_s: 1.5 },
      },
    ];
    const running = reduceEvents(emptyEventData('p'), events);
    expect(running.activeJob).toEqual({ id: 'j', plan: ['generate', 'stack'], startSeq: 1 });
    expect(running.liveStatus).toEqual({ generate: 'running' });
    expect(running.progress.generate).toEqual({
      current: 2,
      total: 4,
      message: '生成',
      etaS: 1.5,
      fraction: null,
    });

    const finished = reduceEvents(running, [
      {
        ...base,
        seq: 4,
        type: 'job.finished',
        job_id: 'j',
        payload: { status: 'done', duration_s: 3 },
      },
    ]);
    expect(finished.activeJob).toBeNull();
    expect(finished.liveStatus).toEqual({});
  });

  it('keeps the latest metric and preview per step', () => {
    const state = reduceEvents(emptyEventData('p'), [
      { ...base, seq: 1, type: 'metric', step: 'stack', payload: { name: 'snr_gain', value: 2 } },
      { ...base, seq: 2, type: 'metric', step: 'stack', payload: { name: 'snr_gain', value: 3.5 } },
      {
        ...base,
        seq: 3,
        type: 'preview.ready',
        step: 'stack',
        payload: { name: 'result', cache_key: 'k', url: '/a.png' },
      },
    ]);
    expect(state.metrics.stack).toEqual({ snr_gain: 3.5 });
    expect(state.previews.stack?.result).toEqual({ name: 'result', url: '/a.png', seq: 3 });
  });

  it('caps the log buffer', () => {
    const many = Array.from({ length: MAX_LOGS + 10 }, (_, i) => log(i + 1));
    const state = reduceEvents(emptyEventData('p'), many);
    expect(state.logs).toHaveLength(MAX_LOGS);
    expect(state.logs[0]?.seq).toBe(11);
  });
});

describe('needsSummaryRefresh', () => {
  it('refreshes on job boundaries and terminal step statuses only', () => {
    expect(needsSummaryRefresh(log(1))).toBe(false);
    expect(
      needsSummaryRefresh({
        ...base,
        seq: 1,
        type: 'step.status',
        step: 's',
        payload: { status: 'running', cache_key: 'k' },
      }),
    ).toBe(false);
    expect(
      needsSummaryRefresh({
        ...base,
        seq: 1,
        type: 'step.status',
        step: 's',
        payload: { status: 'done', cache_key: 'k' },
      }),
    ).toBe(true);
  });
});

describe('frame events', () => {
  const userInput: ProjectEvent = {
    ...base,
    actor: 'user',
    seq: 10,
    type: 'user.input',
    payload: { kind: 'selection', summary: { excluded: 1 } },
  };
  const frameMetric: ProjectEvent = {
    ...base,
    seq: 11,
    type: 'metric',
    step: 'analyze',
    payload: { name: 'star_count', value: 1200, frame_id: 'abc' },
  };

  it('user input refreshes summary and frames', () => {
    expect(needsSummaryRefresh(userInput)).toBe(true);
    expect(needsFramesRefresh(userInput)).toBe(true);
    expect(needsFramesRefresh(log(1))).toBe(false);
  });

  it('per-frame metrics are not stored as step metrics', () => {
    const state = reduceEvents(emptyEventData('p'), [frameMetric]);
    expect(state.metrics).toEqual({});
    expect(state.lastSeq).toBe(11);
  });
});
