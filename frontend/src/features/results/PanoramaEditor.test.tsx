import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';
import { PanoramaEditor } from './PanoramaEditor';

const save = vi.fn();
const run = vi.fn();
const previewFor = vi.fn();
const levelMutate = vi.fn();
const info = {
  settings: { projection: 'stereographic', frame: 'auto', ground: true, time_s: null },
  ready: true,
  supported: true,
  tracked: false,
  timeline: {
    start_s: 1_700_000_000,
    end_s: 1_700_004_000,
    anchor_s: 1_700_002_000,
    exif_time: true,
    rotation_deg_per_hour: 15,
    frames: [{ time_s: 1_700_000_000, cloud_fraction: 0.2 }],
  },
  width: 9000,
  height: 6000,
  native: false,
};
vi.mock('@/api/queries', () => ({
  usePanorama: () => ({ data: info, isLoading: false }),
  useSetPanorama: () => ({ mutateAsync: save }),
  useRunJob: () => ({ mutateAsync: run }),
  useLevelPanorama: () => ({ mutate: levelMutate, isPending: false }),
  usePanoramaPreview: (_pid: string, settings: unknown) => {
    previewFor(settings);
    return {
      data: {
        image: 'data:image/jpeg;base64,AA==',
        canvas: [-2, -1, 2, 1],
        crop: [-2, -1, 2, 1],
        camera: [-1, -0.7, 1, 0.7],
        width: 9000,
        height: 6000,
        scale_limited: false,
        native: false,
        time_s: 1_700_002_000,
      },
      isFetching: false,
      isError: false,
    };
  },
}));
vi.mock('@mantine/notifications', () => ({ notifications: { show: vi.fn() } }));

beforeEach(() => {
  vi.clearAllMocks();
  save.mockResolvedValue(info);
  run.mockResolvedValue({ id: 'j' });
  useEventStore.getState().reset('p');
});

it('edits a draft and saves it before re-rendering from the view step', async () => {
  const user = userEvent.setup();
  const onClose = vi.fn();
  renderWithProviders(<PanoramaEditor projectId="p" onClose={onClose} />);
  expect(screen.getByRole('button', { name: '应用并重新合成' })).toBeDisabled();
  expect(screen.getByText(/天空从原片重新堆栈/)).toBeInTheDocument();
  await user.click(screen.getByRole('switch', { name: /贴回地景/ }));
  expect(save).not.toHaveBeenCalled();
  // 只改贴回地景：提示只重新合成
  expect(screen.getByText(/只重新合成，天空堆栈沿用缓存/)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: '应用并重新合成' }));
  await waitFor(() => expect(run).toHaveBeenCalledWith({ target: 'export' }));
  expect(save).toHaveBeenCalledWith(expect.objectContaining({ ground: false, frame: 'auto' }));
  expect(save.mock.invocationCallOrder[0]).toBeLessThan(run.mock.invocationCallOrder[0] ?? 0);
  expect(onClose).toHaveBeenCalled();
});

it('restores the camera frame and draws a custom crop on the canvas', async () => {
  const user = userEvent.setup();
  renderWithProviders(<PanoramaEditor projectId="p" onClose={() => {}} />);
  await user.click(screen.getByRole('button', { name: '恢复原相机画幅' }));
  await user.click(screen.getByRole('button', { name: '应用并重新合成' }));
  await waitFor(() => expect(save).toHaveBeenCalled());
  expect(save).toHaveBeenLastCalledWith(
    expect.objectContaining({ projection: 'camera', frame: 'camera', time_s: null, scale: 1 }),
  );

  const canvas = screen.getByAltText('全景预览（代理图）').parentElement as HTMLElement;
  canvas.getBoundingClientRect = () =>
    ({ left: 0, top: 0, width: 400, height: 200, right: 400, bottom: 200 }) as DOMRect;
  canvas.setPointerCapture = () => {};
  fireEvent.pointerDown(canvas, { clientX: 100, clientY: 50, pointerId: 1 });
  fireEvent.pointerMove(canvas, { clientX: 300, clientY: 150, pointerId: 1 });
  fireEvent.pointerUp(canvas, { clientX: 300, clientY: 150, pointerId: 1 });
  await user.click(screen.getByRole('button', { name: '应用并重新合成' }));
  await waitFor(() =>
    expect(save).toHaveBeenLastCalledWith(
      expect.objectContaining({ frame: 'custom', crop: [-1, -0.5, 1, 0.5] }),
    ),
  );
});

function previewCanvas(): HTMLElement {
  const canvas = screen.getByAltText('全景预览（代理图）').parentElement as HTMLElement;
  canvas.getBoundingClientRect = () =>
    ({ left: 0, top: 0, width: 400, height: 200, right: 400, bottom: 200 }) as DOMRect;
  canvas.setPointerCapture = () => {};
  return canvas;
}

it('levels to two horizon points clicked on the preview and clears it again', async () => {
  const user = userEvent.setup();
  levelMutate.mockImplementation(
    (
      body: { settings: Record<string, unknown> },
      options: { onSuccess: (s: Record<string, unknown>) => void },
    ) =>
      options.onSuccess({
        ...body.settings,
        level: { elevation_deg: 18.7, tilt_deg: -0.4 },
        yaw_deg: 3,
        pitch_deg: 0,
        roll_deg: 0,
      }),
  );
  renderWithProviders(<PanoramaEditor projectId="p" onClose={() => {}} />);
  await user.click(screen.getByRole('button', { name: '按地平线校平' }));
  expect(screen.getByText(/已点 0 \/ 2/)).toBeInTheDocument();
  const canvas = previewCanvas();
  // 取点时点击不画裁切框：第一个点只做标记
  fireEvent.pointerDown(canvas, { clientX: 100, clientY: 120, pointerId: 1 });
  fireEvent.pointerUp(canvas, { clientX: 100, clientY: 120, pointerId: 1 });
  expect(screen.getAllByTestId('level-pick')).toHaveLength(1);
  expect(screen.getByText(/已点 1 \/ 2/)).toBeInTheDocument();
  expect(levelMutate).not.toHaveBeenCalled();
  fireEvent.pointerDown(canvas, { clientX: 300, clientY: 110, pointerId: 1 });
  expect(levelMutate).toHaveBeenCalledTimes(1);
  const [body] = levelMutate.mock.calls[0] as [{ settings: object; points: number[][] }];
  expect(body.settings).toEqual(expect.objectContaining({ projection: 'stereographic' }));
  // 预览画布 [-2, -1, 2, 1] 显示为 400 × 200：点按投影平面坐标发送
  const flat = body.points.flat();
  [-1, 0.2, 1, 0.1].forEach((v, i) => expect(flat[i]).toBeCloseTo(v, 9));
  expect(screen.getByText(/已校平：相机仰角 18.7°，倾斜 -0.4°/)).toBeInTheDocument();
  expect(screen.queryAllByTestId('level-pick')).toHaveLength(0);

  // 清除校平：回到相对相机光轴的朝向（与已保存的设置相同，无需应用）
  await user.click(screen.getByRole('button', { name: '清除校平' }));
  expect(screen.getByText(/想让地平线平直/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: '应用并重新合成' })).toBeDisabled();

  await user.click(screen.getByRole('button', { name: '按地平线校平' }));
  fireEvent.pointerDown(canvas, { clientX: 100, clientY: 120, pointerId: 1 });
  fireEvent.pointerDown(canvas, { clientX: 300, clientY: 110, pointerId: 1 });
  await user.click(screen.getByRole('button', { name: '应用并重新合成' }));
  await waitFor(() =>
    expect(save).toHaveBeenLastCalledWith(
      expect.objectContaining({
        level: { elevation_deg: 18.7, tilt_deg: -0.4 },
        yaw_deg: 3,
        pitch_deg: 0,
        frame: 'auto',
      }),
    ),
  );
});

it('cancels picking with Escape and then drags a crop again', async () => {
  const user = userEvent.setup();
  renderWithProviders(<PanoramaEditor projectId="p" onClose={() => {}} />);
  await user.click(screen.getByRole('button', { name: '按地平线校平' }));
  const canvas = previewCanvas();
  fireEvent.pointerDown(canvas, { clientX: 100, clientY: 120, pointerId: 1 });
  await user.keyboard('{Escape}');
  expect(screen.getByRole('button', { name: '按地平线校平' })).toBeInTheDocument();
  expect(screen.queryAllByTestId('level-pick')).toHaveLength(0);
  fireEvent.pointerDown(canvas, { clientX: 100, clientY: 50, pointerId: 1 });
  fireEvent.pointerMove(canvas, { clientX: 300, clientY: 150, pointerId: 1 });
  fireEvent.pointerUp(canvas, { clientX: 300, clientY: 150, pointerId: 1 });
  expect(levelMutate).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: '应用并重新合成' }));
  await waitFor(() =>
    expect(save).toHaveBeenLastCalledWith(
      expect.objectContaining({ frame: 'custom', crop: [-1, -0.5, 1, 0.5] }),
    ),
  );
});
