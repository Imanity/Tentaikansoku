// TanStack Query 封装：组件只通过这些 hooks 访问后端。
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { api, unwrap } from './client';

export const queryKeys = {
  project: (projectId: string) => ['project', projectId] as const,
  recent: ['recent'] as const,
  operators: ['operators'] as const,
  stepParams: (projectId: string, step: string) => ['stepParams', projectId, step] as const,
  fsRoots: ['fs', 'roots'] as const,
  fsList: (path: string) => ['fs', 'list', path] as const,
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
