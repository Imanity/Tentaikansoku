import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { JobInfo, ResultPreviewRequest } from '@/api/types';
import { renderWithProviders } from '@/test/render';

import { ResultDraftPreview } from './ResultDraftPreview';

let job: JobInfo;
let submitError: Error | null;
const cancel = vi.fn();
const create = vi.fn();
const request: ResultPreviewRequest = {
  edits: { '0123456789ab': { enabled: false } },
  gain: 0.8,
  strength: 0.6,
  candidate: '0123456789ab',
  expected_key: 'a'.repeat(32),
};
vi.mock('@/api/queries', () => ({
  useCreateResultPreview: () => ({
    isPending: false,
    isError: submitError !== null,
    error: submitError,
    mutate: create,
  }),
  useCancelJob: () => ({ mutate: cancel }),
  usePreviewJob: (_pid: string, id: string | null) => ({ data: id ? job : undefined }),
  useResultPreviewInfo: (_pid: string, key: string | null) => ({
    data: key
      ? {
          x: 10,
          y: 20,
          width: 768,
          height: 512,
          result_url: '/draft.png',
          before_url: '/saved.png',
        }
      : undefined,
  }),
}));
vi.mock('@/features/viewer/DeepZoomImage', () => ({
  DeepZoomImage: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}));
vi.mock('./CompareLayer', () => ({
  CompareLayer: ({ beforeLabel, afterLabel }: { beforeLabel: string; afterLabel: string }) => (
    <div data-testid="compare">
      {beforeLabel} / {afterLabel}
    </div>
  ),
}));

beforeEach(() => {
  vi.clearAllMocks();
  submitError = null;
  job = {
    id: 'preview-job',
    project_id: 'p',
    target: 'result_preview',
    plan: ['result_stats', 'result_preview'],
    scale: 'proxy',
    force: false,
    status: 'done',
    created_at: '2026-12-03T00:00:00Z',
    finished_at: '2026-12-03T00:00:01Z',
  };
  create.mockImplementation((_body, options) =>
    options.onSuccess({ job, cache_key: 'b'.repeat(32) }),
  );
});

it('submits a draft snapshot and compares it against the saved result with explicit labels', async () => {
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled={false} />);
  await userEvent.click(screen.getByRole('button', { name: '100% 局部预览' }));
  expect(create).toHaveBeenCalledWith(request, expect.anything());
  const modal = screen.getByRole('dialog');
  expect(within(modal).getByTestId('compare')).toHaveTextContent('已保存结果 / 本次草稿');
  expect(within(modal).getByText('原图区域 (10, 20) · 768 × 512')).toBeInTheDocument();
  await userEvent.click(within(modal).getByRole('button', { name: '返回精修' }));
  expect(cancel).not.toHaveBeenCalled();
});

it('cancels only its own running job when returning to the editor', async () => {
  job = { ...job, status: 'running', finished_at: null };
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled={false} />);
  await userEvent.click(screen.getByRole('button', { name: '100% 局部预览' }));
  await userEvent.click(screen.getByRole('button', { name: '取消预览并返回' }));
  expect(cancel).toHaveBeenCalledWith('preview-job');
});

it('shows failure without displaying a stale preview', async () => {
  job = { ...job, status: 'failed' };
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled={false} />);
  await userEvent.click(screen.getByRole('button', { name: '100% 局部预览' }));
  expect(screen.getByRole('alert')).toHaveTextContent('草稿仍然保留');
  expect(screen.queryByTestId('compare')).not.toBeInTheDocument();
});

it('keeps a failed submission in the dialog and can return without cancelling another job', async () => {
  submitError = new Error('offline');
  create.mockImplementation(() => undefined);
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled={false} />);
  await userEvent.click(screen.getByRole('button', { name: '100% 局部预览' }));
  expect(screen.getByRole('alert')).toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: '返回精修' }));
  expect(cancel).not.toHaveBeenCalled();
});

it('blocks preview when the saved result is unavailable', async () => {
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled />);
  expect(screen.getByRole('button', { name: '100% 局部预览' })).toBeDisabled();
});

it('can preview sky-center star reduction without changing the selected meteor or draft', async () => {
  renderWithProviders(<ResultDraftPreview projectId="p" request={request} disabled={false} />);
  await userEvent.click(screen.getByRole('radio', { name: '天空中央' }));
  await userEvent.click(screen.getByRole('button', { name: '100% 局部预览' }));
  expect(create).toHaveBeenCalledWith({ ...request, candidate: null }, expect.anything());
  expect(request.candidate).toBe('0123456789ab');
});
