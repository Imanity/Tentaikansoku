// 项目事件流：WebSocket 订阅，断线指数退避重连，并按 seq 续传（不丢不重）。
import { useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';

import {
  needsFramesRefresh,
  needsMeteorsRefresh,
  needsSummaryRefresh,
  useEventStore,
} from '@/stores/eventStore';

import { queryKeys } from './queries';
import { getToken } from './token';
import type { ProjectEvent } from './types';

const FLUSH_INTERVAL_MS = 50;
const MAX_RETRY_DELAY_MS = 10_000;
/** 服务端以这些关闭码拒绝时不再重连：4403 令牌无效，4404 项目未打开。 */
const FATAL_CLOSE_CODES = new Set([4403, 4404]);

export function useProjectEvents(projectId: string | undefined): void {
  const queryClient = useQueryClient();

  useEffect(() => {
    if (!projectId) return;
    const store = useEventStore.getState();
    store.reset(projectId);

    let socket: WebSocket | null = null;
    let disposed = false;
    let attempt = 0;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let flushTimer: ReturnType<typeof setTimeout> | undefined;
    let buffer: ProjectEvent[] = [];

    // 批量归约：回放历史时可能一次到达上千条事件
    const flush = () => {
      flushTimer = undefined;
      const batch = buffer;
      buffer = [];
      useEventStore.getState().apply(batch);
      if (batch.some(needsSummaryRefresh)) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.project(projectId) });
      }
      if (batch.some(needsFramesRefresh)) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.frames(projectId) });
        void queryClient.invalidateQueries({ queryKey: queryKeys.sources(projectId) });
        void queryClient.invalidateQueries({ queryKey: queryKeys.results(projectId) });
        void queryClient.invalidateQueries({ queryKey: ['halpha', projectId] });
        void queryClient.invalidateQueries({ queryKey: queryKeys.panorama(projectId) });
        void queryClient.invalidateQueries({ queryKey: queryKeys.scenario(projectId) });
      }
      if (batch.some(needsMeteorsRefresh)) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.meteors(projectId) });
        void queryClient.invalidateQueries({ queryKey: queryKeys.meteorReview(projectId) });
      }
      if (batch.some((ev) => ev.type === 'user.input' && ev.payload.kind === 'meteor_refinement')) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.meteorRefinement(projectId) });
      }
      if (batch.some((ev) => ev.type === 'user.input' && ev.payload.kind === 'calibration')) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.calibration(projectId) });
      }
      if (batch.some((ev) => ev.type === 'user.input' && ev.payload.kind === 'mask_strokes')) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.maskStrokes(projectId) });
      }
      if (
        batch.some((ev) => ev.type === 'user.input' && ev.payload.kind === 'gradient_exclusions')
      ) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.gradientExclusions(projectId) });
      }
      // 预设变化（含按焦距自动推荐）会改变各步骤的生效参数
      if (batch.some((ev) => ev.type === 'user.input' && ev.payload.kind === 'preset')) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.allStepParams(projectId) });
      }
    };

    const connect = () => {
      const since = useEventStore.getState().lastSeq;
      const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const url =
        `${protocol}://${window.location.host}/api/projects/${encodeURIComponent(projectId)}/ws` +
        `?since=${since}&token=${encodeURIComponent(getToken())}`;
      useEventStore.getState().setConnection('connecting');
      socket = new WebSocket(url);
      socket.onopen = () => {
        attempt = 0;
        useEventStore.getState().setConnection('open');
      };
      socket.onmessage = (message: MessageEvent<string>) => {
        buffer.push(JSON.parse(message.data) as ProjectEvent);
        flushTimer ??= setTimeout(flush, FLUSH_INTERVAL_MS);
      };
      socket.onclose = (event) => {
        useEventStore.getState().setConnection('closed');
        if (disposed || FATAL_CLOSE_CODES.has(event.code)) return;
        const delay = Math.min(1000 * 2 ** attempt, MAX_RETRY_DELAY_MS);
        attempt += 1;
        retryTimer = setTimeout(connect, delay);
      };
    };

    connect();
    return () => {
      disposed = true;
      clearTimeout(retryTimer);
      clearTimeout(flushTimer);
      socket?.close();
    };
  }, [projectId, queryClient]);
}
