import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { components } from '@/api/generated/schema';

import type { PanoramaJob } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';

import { PanoramaEditor } from './PanoramaEditor';

const atlasKey = 'a'.repeat(32);
const ground = '0123456789abcdef';
const render = vi.fn();
const build = vi.fn();
const cancel = vi.fn();
const diagnose = vi.fn();
let running = false;
let diagnostic: components['schemas']['PanoramaGainReport'] | null = null;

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
  photometry_shared_fallback: false,
  photometry_model: 'offset',
  photometry_output_scale: 1,
  photometry_regional_preview_url: null as string | null,
  photometry_regional_supported: 0,
  photometry_regional_unsupported: 0,
  photometry_regional_worsened: 0,
  photometry_boundary_supported: 0,
  photometry_boundary_unsupported: 0,
  photometry_boundary_worsened: 0,
  photometry_boundary_candidate_limited: 0,
  photometry_boundary_sampling_limited: 0,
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
  usePanorama: () => ({
    data: {
      ...info,
      gain_diagnostic: diagnostic,
      gain_preview_url: diagnostic ? '/measured.jpg' : null,
    },
  }),
  useBuildPanorama: () => ({ mutate: build, isPending: false }),
  useDiagnosePanoramaGain: () => ({ mutate: diagnose, isPending: false }),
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
  diagnostic = null;
  info.photometry_spatial_fallback = false;
  info.photometry_shared_fallback = false;
  info.photometry_model = 'offset';
  info.photometry_output_scale = 1;
  info.photometry_regional_preview_url = null;
  info.photometry_regional_supported = 0;
  info.photometry_regional_unsupported = 0;
  info.photometry_regional_worsened = 0;
  info.photometry_boundary_supported = 0;
  info.photometry_boundary_unsupported = 0;
  info.photometry_boundary_worsened = 0;
  info.photometry_boundary_candidate_limited = 0;
  info.photometry_boundary_sampling_limited = 0;
  useEventStore.getState().reset('p');
  render.mockImplementation((_body, options) => options.onSuccess(job()));
  diagnose.mockImplementation((_body, options) => options.onSuccess(job()));
});

it('starts an independent diagnostic without rebuilding or rendering the sky', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole('button', { name: '诊断恒星通量' }));
  expect(diagnose).toHaveBeenCalledWith(undefined, expect.anything());
  expect(build).not.toHaveBeenCalled();
  expect(render).not.toHaveBeenCalled();
  expect(
    screen.getByText('测量共同恒星并独立留出验证，仅诊断；不应用增益，不改变天空或导出。'),
  ).toBeInTheDocument();
});

it('shows insufficient samples without presenting zero errors as an improvement', () => {
  diagnostic = {
    fit: { reason: 'insufficient_stars', train_stars: 73, validation_stars: 13, fitted: false },
    frame_ids: [],
    candidates: [],
    measured: [],
    applied: false,
  };
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByText('合格的共同恒星不足，无法可靠诊断。')).toBeInTheDocument();
  expect(screen.getByText('训练 73 星 / 留出 13 星。')).toBeInTheDocument();
  expect(screen.queryByText(/留出对数通量误差/)).not.toBeInTheDocument();
  expect(screen.getByRole('img', { name: '恒星通量测量位置' })).toHaveAttribute(
    'src',
    '/measured.jpg?token=',
  );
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

it('explains noise-consistent measurements while preserving rejection and no-application status', () => {
  diagnostic = {
    fit: {
      reason: 'gain_limit',
      train_stars: 221,
      validation_stars: 51,
      noise_consistent_stars: 205,
      unstable_stars: 5,
      fitted: true,
      gain_min: 0.383,
      gain_max: 1.069,
    },
    growth_filter: 'noise_chi2',
    frame_ids: [],
    candidates: [],
    measured: [],
    applied: false,
  };
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(
    screen.getByText('205 颗星超过旧固定跨度但与测量噪声相容；5 颗星显著不稳定。仅为测光诊断。'),
  ).toBeInTheDocument();
  expect(screen.getByText('候选增益超出0.8–1.25倍限制，未采用。')).toBeInTheDocument();
  expect(screen.getByText('恒星通量诊断（未应用）')).toBeInTheDocument();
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

it('requests shared background and invalidates exports until rebuilt', async () => {
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  await userEvent.click(screen.getByRole('combobox', { name: '天空背景匹配' }));
  await userEvent.click(screen.getByRole('option', { name: '共享背景场（实验）' }));
  expect(screen.getByRole('button', { name: '生成全尺寸导出' })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: '生成天空全景' }));
  expect(build).toHaveBeenCalledWith(
    expect.objectContaining({ photometric: 'shared', max_frames: 1 }),
    expect.anything(),
  );
});

it('explains shared fallback without claiming the candidate was applied', () => {
  info.photometry_shared_fallback = true;
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByText(/共享背景验证不足，已回退常量/)).toBeInTheDocument();
  expect(screen.queryByText(/天空与地景统一调整黑位/)).not.toBeInTheDocument();
});

it('explains the single global exposure after shared matching succeeds', () => {
  info.photometry_model = 'shared';
  info.photometry_output_scale = 0.9524;
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByText(/共享背景已通过空间留出验证/)).toBeInTheDocument();
  expect(screen.getByText(/天空与地景统一调整黑位，整体线性曝光 ×0.9524/)).toBeInTheDocument();
});

it('explains a constant preference without claiming that a spatial field passed', () => {
  info.photometry_model = 'constant_headroom';
  info.photometry_shared_fallback = true;
  info.photometry_output_scale = 0.9807;
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  expect(screen.getByText(/同样采样的常量匹配更合适/)).toBeInTheDocument();
  expect(screen.getByText(/整体线性曝光 ×0.9807/)).toBeInTheDocument();
  expect(screen.queryByText(/共享背景已通过空间留出验证/)).not.toBeInTheDocument();
});

it('exposes regional support without presenting the diagnostic as a cloud mask', async () => {
  info.photometry_regional_preview_url = '/regional.png';
  info.photometry_regional_supported = 26;
  info.photometry_regional_unsupported = 69;
  info.photometry_regional_worsened = 1;
  info.photometry_boundary_supported = 33;
  info.photometry_boundary_unsupported = 36;
  info.photometry_boundary_worsened = 1;
  info.photometry_boundary_candidate_limited = 35;
  info.photometry_boundary_sampling_limited = 1;
  renderWithProviders(<PanoramaEditor projectId="p" onClose={vi.fn()} />);
  await userEvent.click(screen.getByText('查看候选的区域验证'));
  expect(screen.getByRole('img', { name: '背景候选区域验证图' })).toHaveAttribute(
    'src',
    '/regional.png?token=',
  );
  expect(screen.getByText('有支持的配对区域 26；支持不足 69；持续退化 1。')).toBeInTheDocument();
  expect(screen.getByText(/不能判定真实云区/)).toBeInTheDocument();
  expect(screen.getByText('共同天区边缘：支持 33；不足 36；持续退化 1。')).toBeInTheDocument();
  expect(screen.getByText('不足原因：候选天区不足 35；名额或间距不足 1。')).toBeInTheDocument();
  expect(screen.getByText(/独占边缘仍缺少验证/)).toBeInTheDocument();
  expect(build).not.toHaveBeenCalled();
  expect(render).not.toHaveBeenCalled();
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
