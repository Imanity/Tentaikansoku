// TanStack Query 封装：组件只通过这些 hooks 访问后端。
import { type QueryClient, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { api, ApiError, unwrap } from './client';
import { withToken } from './token';
import type {
  FrameList,
  FrameSelectionInfo,
  MaskStroke,
  MaskStrokeLabel,
  MaskStrokesInfo,
  MeteorDecision,
  MeteorList,
  MeteorReviewInfo,
  ProjectSummary,
  ReviewPolicy,
  StarsInfo,
} from './types';

export const queryKeys = {
  project: (projectId: string) => ['project', projectId] as const,
  recent: ['recent'] as const,
  operators: ['operators'] as const,
  stepParams: (projectId: string, step: string) => ['stepParams', projectId, step] as const,
  fsRoots: ['fs', 'roots'] as const,
  fsList: (path: string) => ['fs', 'list', path] as const,
  sources: (projectId: string) => ['sources', projectId] as const,
  frames: (projectId: string) => ['frames', projectId] as const,
  stars: (url: string) => ['stars', url] as const,
  results: (projectId: string) => ['results', projectId] as const,
  maskStrokes: (projectId: string) => ['maskStrokes', projectId] as const,
  meteors: (projectId: string) => ['meteors', projectId] as const,
  meteorReview: (projectId: string) => ['meteorReview', projectId] as const,
  presets: ['presets'] as const,
  allStepParams: (projectId: string) => ['stepParams', projectId] as const,
};

// ---------------------------------------------------------------- 查询
export function useProject(projectId: string) {
  return useQuery({
    queryKey: queryKeys.project(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}', { params: { path: { project_id: projectId } } }),
      ),
    retry: false,
  });
}

export function useRecentProjects() {
  return useQuery({
    queryKey: queryKeys.recent,
    queryFn: () => unwrap(api.GET('/api/projects/recent')),
  });
}

export function useOperators() {
  return useQuery({
    queryKey: queryKeys.operators,
    queryFn: () => unwrap(api.GET('/api/operators')),
    staleTime: Infinity,
  });
}

export function useStepParams(projectId: string, step: string | null) {
  return useQuery({
    queryKey: queryKeys.stepParams(projectId, step ?? ''),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/steps/{step_id}/params', {
          params: { path: { project_id: projectId, step_id: step ?? '' } },
        }),
      ),
    enabled: step !== null,
  });
}

export function usePresets() {
  return useQuery({
    queryKey: queryKeys.presets,
    queryFn: () => unwrap(api.GET('/api/presets')),
    staleTime: Infinity,
  });
}

export function useFsRoots() {
  return useQuery({
    queryKey: queryKeys.fsRoots,
    queryFn: () => unwrap(api.GET('/api/fs/roots')),
    staleTime: Infinity,
  });
}

export function useFsList(path: string | null, dirsOnly: boolean) {
  return useQuery({
    queryKey: [...queryKeys.fsList(path ?? ''), dirsOnly],
    queryFn: () =>
      unwrap(
        api.GET('/api/fs/list', { params: { query: { path: path ?? '', dirs_only: dirsOnly } } }),
      ),
    enabled: path !== null && path !== '',
    retry: false,
  });
}

export function useSources(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.sources(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/sources', {
          params: { path: { project_id: projectId } },
        }),
      ),
    enabled,
  });
}

export function useFrames(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.frames(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/frames', {
          params: { path: { project_id: projectId } },
        }),
      ),
    enabled,
  });
}

export function useResults(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.results(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/results', {
          params: { path: { project_id: projectId } },
        }),
      ),
    enabled,
  });
}

/** 天空蒙版的人工修正笔刷（项目输入 project.mask_strokes）。 */
export function useMaskStrokes(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.maskStrokes(projectId),
    queryFn: async () =>
      asStrokesInfo(
        await unwrap(
          api.GET('/api/projects/{project_id}/inputs/mask-strokes', {
            params: { path: { project_id: projectId } },
          }),
        ),
      ),
    enabled,
  });
}

/** 流星识别的候选与生效的接受状态。 */
export function useMeteors(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.meteors(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/meteors', {
          params: { path: { project_id: projectId } },
        }),
      ),
    enabled,
  });
}

/** 流星审核结果（项目输入 project.meteor_review），含当前候选中已不存在的记录。 */
export function useMeteorReview(projectId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.meteorReview(projectId),
    queryFn: () =>
      unwrap(
        api.GET('/api/projects/{project_id}/inputs/meteor-review', {
          params: { path: { project_id: projectId } },
        }),
      ),
    enabled,
  });
}

interface WireStroke {
  label: MaskStrokeLabel;
  radius: number;
  points: readonly (readonly number[])[];
}

/** 响应里的笔迹点类型被放宽为 number[]，这里还原为 [x, y]。 */
export function asStrokesInfo(info: { strokes: readonly WireStroke[] }): MaskStrokesInfo {
  return {
    strokes: info.strokes.map((s) => ({
      label: s.label,
      radius: s.radius,
      points: s.points.map((p): [number, number] => [p[0] ?? 0, p[1] ?? 0]),
    })),
  };
}

/** 星表 URL 由帧列表给出（含产物缓存键），同一 URL 的内容不变。 */
export function useStars(url: string | null) {
  return useQuery({
    queryKey: queryKeys.stars(url ?? ''),
    queryFn: async (): Promise<StarsInfo> => {
      const resp = await fetch(withToken(url ?? ''));
      if (!resp.ok) throw new ApiError(resp.status, null);
      return (await resp.json()) as StarsInfo;
    },
    enabled: url !== null,
    staleTime: Infinity,
  });
}

// ---------------------------------------------------------------- 变更
export function useCreateProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { parent_dir: string; name: string }) =>
      unwrap(api.POST('/api/projects', { body })),
    onSuccess: (project) => {
      qc.setQueryData(queryKeys.project(project.id), project);
      void qc.invalidateQueries({ queryKey: queryKeys.recent });
    },
  });
}

export function useOpenProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (path: string) => unwrap(api.POST('/api/projects/open', { body: { path } })),
    onSuccess: (project) => {
      qc.setQueryData(queryKeys.project(project.id), project);
      void qc.invalidateQueries({ queryKey: queryKeys.recent });
    },
  });
}

export function useSetStepParams(projectId: string, step: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (values: Record<string, unknown>) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/steps/{step_id}/params', {
          params: { path: { project_id: projectId, step_id: step } },
          body: values,
        }),
      ),
    onSuccess: (params) => {
      qc.setQueryData(queryKeys.stepParams(projectId, step), params);
      void qc.invalidateQueries({ queryKey: queryKeys.project(projectId) });
    },
  });
}

export function useRunJob(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { target?: string | null; force?: boolean }) =>
      unwrap(
        api.POST('/api/projects/{project_id}/jobs', {
          params: { path: { project_id: projectId } },
          body: { target: body.target ?? null, force: body.force ?? false, scale: 'full' },
        }),
      ),
    onSuccess: () => void qc.invalidateQueries({ queryKey: queryKeys.project(projectId) }),
  });
}

export function useCancelJob(projectId: string) {
  return useMutation({
    mutationFn: (jobId: string) =>
      unwrap(
        api.DELETE('/api/projects/{project_id}/jobs/{job_id}', {
          params: { path: { project_id: projectId, job_id: jobId } },
        }),
      ),
  });
}

export function useSetSources(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { paths: string[]; prefer_raw: boolean }) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/sources', {
          params: { path: { project_id: projectId } },
          body,
        }),
      ),
    onSuccess: (sources) => {
      qc.setQueryData(queryKeys.sources(projectId), sources);
      void qc.invalidateQueries({ queryKey: queryKeys.project(projectId) });
      void qc.invalidateQueries({ queryKey: queryKeys.frames(projectId) });
    },
  });
}

/** 选择预设：覆盖全部步骤参数（各步骤的手动修改被清空）。 */
export function useSetPreset(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (preset: string) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/preset', {
          params: { path: { project_id: projectId } },
          body: { preset },
        }),
      ),
    onSuccess: (summary) => onSummary(qc, summary, true),
  });
}

/** 一键处理的暂停策略。 */
export function useSetReviewPolicy(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (policy: ReviewPolicy) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/review-policy', {
          params: { path: { project_id: projectId } },
          body: { policy },
        }),
      ),
    onSuccess: (summary) => onSummary(qc, summary, false),
  });
}

/** 审核通过某步骤当前的结果（「看起来没问题，继续」）。 */
export function useApproveReview(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (step: string) =>
      unwrap(
        api.POST('/api/projects/{project_id}/steps/{step_id}/approve', {
          params: { path: { project_id: projectId, step_id: step } },
        }),
      ),
    onSuccess: (summary) => onSummary(qc, summary, false),
  });
}

function onSummary(qc: QueryClient, summary: ProjectSummary, paramsChanged: boolean): void {
  qc.setQueryData(queryKeys.project(summary.id), summary);
  if (paramsChanged) void qc.invalidateQueries({ queryKey: queryKeys.allStepParams(summary.id) });
}

/** 整体替换蒙版笔刷；天地分离及其下游随之过期。 */
export function useSetMaskStrokes(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (strokes: MaskStroke[]) =>
      asStrokesInfo(
        await unwrap(
          api.PUT('/api/projects/{project_id}/inputs/mask-strokes', {
            params: { path: { project_id: projectId } },
            body: { strokes },
          }),
        ),
      ),
    onSuccess: (info) => {
      qc.setQueryData(queryKeys.maskStrokes(projectId), info);
      void qc.invalidateQueries({ queryKey: queryKeys.project(projectId) });
    },
  });
}

/**
 * 审核流星候选：立即更新候选列表（乐观），再按顺序提交整份审核结果。
 * decision 为 null 表示撤销人工审核、恢复自动规则。审核结果未加载时不做任何事（返回 false），
 * 避免用不完整的记录覆盖已有审核。
 */
export function useDecideMeteor(projectId: string) {
  const qc = useQueryClient();
  const listKey = queryKeys.meteors(projectId);
  const reviewKey = queryKeys.meteorReview(projectId);
  const mutation = useMutation({
    // 同一项目的提交串行执行：后一次提交总是包含前一次的修改
    scope: { id: `meteor-review:${projectId}` },
    mutationFn: (decisions: Record<string, MeteorDecision>) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/inputs/meteor-review', {
          params: { path: { project_id: projectId } },
          body: { decisions },
        }),
      ),
    onError: () => {
      void qc.invalidateQueries({ queryKey: listKey });
      void qc.invalidateQueries({ queryKey: reviewKey });
    },
  });
  const decide = (
    id: string,
    decision: MeteorDecision | null,
    options?: { onError?: (error: unknown) => void },
  ): boolean => {
    const current = qc.getQueryData<MeteorReviewInfo>(reviewKey);
    if (!current) return false;
    const next = withDecision(current.decisions, id, decision);
    qc.setQueryData<MeteorReviewInfo>(reviewKey, { decisions: next });
    const list = qc.getQueryData<MeteorList>(listKey);
    if (list) qc.setQueryData<MeteorList>(listKey, applyMeteorReview(list, next));
    mutation.mutate(next, { onError: options?.onError });
    return true;
  };
  return { decide, isPending: mutation.isPending };
}

export function withDecision(
  decisions: Record<string, MeteorDecision>,
  id: string,
  decision: MeteorDecision | null,
): Record<string, MeteorDecision> {
  const next = Object.fromEntries(Object.entries(decisions).filter(([key]) => key !== id));
  if (decision !== null) next[id] = decision;
  return next;
}

/** 与后端 MeteorCandidates.accepted 相同的规则：人工审核优先，其次自动接受高置信度流星。 */
export function applyMeteorReview(
  list: MeteorList,
  decisions: Record<string, MeteorDecision>,
): MeteorList {
  const auto = list.auto_accept ?? true;
  return {
    ...list,
    decisions_count: Object.keys(decisions).length,
    candidates: (list.candidates ?? []).map((c) => {
      const decision = decisions[c.id] ?? null;
      const accepted = decision === 'accept' || (decision === null && auto && c.accept_default);
      return { ...c, decision, accepted };
    }),
  };
}

/** 修改剔除 / 基准帧：乐观更新帧列表，失败时回滚。 */
export function useSetSelection(projectId: string) {
  const qc = useQueryClient();
  const key = queryKeys.frames(projectId);
  return useMutation({
    mutationFn: (selection: FrameSelectionInfo) =>
      unwrap(
        api.PUT('/api/projects/{project_id}/selection', {
          params: { path: { project_id: projectId } },
          body: selection,
        }),
      ),
    onMutate: async (selection) => {
      await qc.cancelQueries({ queryKey: key });
      const previous = qc.getQueryData<FrameList>(key);
      if (previous) qc.setQueryData<FrameList>(key, applySelection(previous, selection));
      return { previous };
    },
    onError: (_error, _selection, context) => {
      if (context?.previous) qc.setQueryData(key, context.previous);
    },
    onSettled: () => void qc.invalidateQueries({ queryKey: key }),
  });
}

export function applySelection(list: FrameList, selection: FrameSelectionInfo): FrameList {
  const excluded = new Set(selection.excluded);
  return {
    ...list,
    selection,
    frames: list.frames.map((f) => ({ ...f, excluded: excluded.has(f.id) })),
  };
}
