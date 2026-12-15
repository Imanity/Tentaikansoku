import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { PanoramaJob } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';

import { PanoramaEditor } from './PanoramaEditor';

const atlasKey = 'a'.repeat(32);
const ground = '0123456789abcdef';
const render = vi.fn();
const build = vi.fn();
const cancel = vi.fn();
let running = false;

const info = {
  available: true,
  ready: true,
  atlas_key: atlasKey,
  width: 900,
  height: 400,
  valid_fraction: 0.75,
  rms_px: 0.15,
  time_min: -600,
  time_max: 600,
  photometry_spatial_fallback: false,
  settings: {
    max_frames: 1,
    fusion: 'select',
    view: { width: 2048, height: 1365, mode: 'view', ground_frame: null },
  },
  frames: [{ id: ground, name: 'sky_01.jpg', time_seconds: 0 }],
};
function job(): PanoramaJob {
  return {
    cache_key: 'b'.repeat(32),
    preview_key: 'c'.repeat(32),
    job: {
      id: 'panorama-job',
      project_id: 'p',
      target: 'pano_view',
      plan: ['pano_view'],
      scale: 'proxy',
      force: false,
      status: running ? 'running' : 'done',
      created_at: '2026-12-15T00:00:00Z',
      finished_at: running ? null : '2026-12-15T00:00:01Z',
    },
  };
}
vi.mock('@/api/queries', () => ({
  usePanorama: () => ({ data: info }),
  useBuildPanorama: () => ({ mutate: build, isPending: false }),
  useRenderPanorama: () => ({ mutate: render, isPending: false }),
  useCancelJob: () => ({ mutate: cancel }),
  usePreviewJob: (_pid: string, id: string | null) => ({ data: id ? job().job : undefined }),
  usePanoramaOutput: (_pid: string, key: string | null) => ({
    data: key ? { preview_url: '/view.png', valid_fraction: 0.8, exports: [] } : undefined,
  }),
}));

beforeEach(() => {
  vi.clearAllMocks();
  running = false;
  info.photometry_spatial_fallback = false;
  useEventStore.getState().reset('p');
  render.mockImplementation((_body, options) => options.onSuccess(job()));
});

it('renders a pure-sky view from the existing atlas without rebuilding it', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByRole('slider', { name: '星空运动时间轴' })).toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: '更新代理预览' }));
  expect(render).toHaveBeenCalledWith(
    expect.objectContaining({
      atlas_key: atlasKey,
      export: false,
      view: expect.objectContaining({ ground_frame: null, width: 2048, height: 1365 }),
    }),
    expect.anything(),
  );
  expect(build).not.toHaveBeenCalled();
  expect(screen.getByRole('img', { name: '天空全景预览' })).toHaveAttribute(
    'src',
    '/view.png?token=',
  );
});

it('requires rebuilding after source count changes and preserves the requested count', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  const count = screen.getByRole('textbox', { name: '每处最多帧数' });
  await userEvent.clear(count);
  await userEvent.type(count, '3');
  expect(screen.getByRole('button', { name: '更新代理预览' })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: '生成天空全景' }));
  expect(build).toHaveBeenCalledWith(expect.objectContaining({ max_frames: 3 }), expect.anything());
});

it('cancels only the editor job when leaving a running view', async () => {
  running = true;
  const close = vi.fn();
  renderWithProviders(<PanoramaEditor projectId="p" onClose={close} />);
  await userEvent.click(screen.getByRole('button', { name: '更新代理预览' }));
  await userEvent.click(screen.getByRole('button', { name: '返回成片' }));
  expect(cancel).toHaveBeenCalledWith('panorama-job');
  expect(close).toHaveBeenCalledOnce();
});

it('invalidates the old atlas when background matching is changed', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole('combobox', { name: '天空背景匹配' }));
  await userEvent.click(screen.getByRole('option', { name: '保留原始背景' }));
  expect(screen.getByRole('button', { name: '更新代理预览' })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: '生成天空全景' }));
  expect(build).toHaveBeenCalledWith(
    expect.objectContaining({ photometric: 'none', max_frames: 1 }),
    expect.anything(),
  );
});

it('requests spatial matching and prevents exporting the old constant atlas', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole('combobox', { name: '天空背景匹配' }));
  await userEvent.click(screen.getByRole('option', { name: '二维渐变匹配（实验）' }));
  expect(screen.getByRole('button', { name: '生成全尺寸导出' })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: '生成天空全景' }));
  expect(build).toHaveBeenCalledWith(
    expect.objectContaining({ photometric: 'quadratic', max_frames: 1 }),
    expect.anything(),
  );
});

it('explains when spatial matching falls back to constant mode', () => {
  info.photometry_spatial_fallback = true;
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByText(/二维背景验证不足，已回退到常量模式/)).toBeInTheDocument();
});

it('selects one source explicitly when graph-cut seams are chosen', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  const count = screen.getByRole('textbox', { name: '每处最多帧数' });
  await userEvent.clear(count);
  await userEvent.type(count, '3');
  await userEvent.click(screen.getByRole('combobox', { name: '拼接融合' }));
  await userEvent.click(screen.getByRole('option', { name: '图割接缝（实验·单源）' }));
  expect(count).toHaveValue('1');
  expect(count).toBeDisabled();
  expect(screen.getByRole('button', { name: '生成全尺寸导出' })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: '生成天空全景' }));
  expect(build).toHaveBeenCalledWith(
    expect.objectContaining({ fusion: 'graph_cut', max_frames: 1 }),
    expect.anything(),
  );
});
