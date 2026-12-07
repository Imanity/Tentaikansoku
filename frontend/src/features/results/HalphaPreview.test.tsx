import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ReactNode } from 'react';
import { renderWithProviders } from '@/test/render';
import { HalphaPreview } from './HalphaPreview';

const create = vi.fn();
const cancel = vi.fn();
let current: { id: string; status: string; finished_at?: string } | null;
vi.mock('@/api/queries', () => ({
  useCreateHalphaPreview: () => ({ mutate: create, isPending: false }),
  useCancelJob: () => ({ mutate: cancel }),
  usePreviewJob: () => ({ data: current }),
  useHalphaPreviewInfo: () => ({
    data: current?.status === 'done' ? { before_url: '/before', result_url: '/after' } : undefined,
  }),
}));
vi.mock('@/features/viewer/DeepZoomImage', () => ({
  DeepZoomImage: ({ children }: { children: ReactNode }) => <div>{children}</div>,
}));
vi.mock('./CompareLayer', () => ({ CompareLayer: () => <div>Hα 对比已就绪</div> }));

const request = {
  settings: { enabled: true, strength: 0.35, directory: '/survey' },
  expected_key: 'a'.repeat(32),
};

beforeEach(() => {
  vi.clearAllMocks();
  current = null;
  create.mockImplementation((_body, callbacks) =>
    callbacks.onSuccess({ job: { id: 'draft-job', status: 'running' }, cache_key: 'b'.repeat(32) }),
  );
});

it('submits the current draft with its expected result and cancels only its own job on close', async () => {
  const user = userEvent.setup();
  renderWithProviders(<HalphaPreview projectId="p" request={request} disabled={false} />);
  await user.click(screen.getByRole('button', { name: '预览 Hα 底图' }));
  expect(create).toHaveBeenCalledWith(request, expect.anything());
  await user.click(screen.getByRole('button', { name: '取消预览并返回' }));
  expect(cancel).toHaveBeenCalledWith('draft-job');
});

it('shows a completed draft without cancelling the finished job', async () => {
  current = { id: 'draft-job', status: 'done', finished_at: '2026-12-05T00:00:00Z' };
  const user = userEvent.setup();
  renderWithProviders(<HalphaPreview projectId="p" request={request} disabled={false} />);
  await user.click(screen.getByRole('button', { name: '预览 Hα 底图' }));
  await waitFor(() => expect(screen.getByText('Hα 对比已就绪')).toBeVisible());
  await user.click(screen.getByRole('button', { name: '返回设置' }));
  expect(cancel).not.toHaveBeenCalled();
});
