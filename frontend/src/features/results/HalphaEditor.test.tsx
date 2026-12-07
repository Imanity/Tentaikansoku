import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { notifications } from '@mantine/notifications';

import type { HalphaInfo, ResultsInfo, ExclusionStroke } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';
import { HalphaEditor } from './HalphaEditor';

const save = vi.fn();
const run = vi.fn();
let stored: HalphaInfo;
vi.mock('@/api/queries', () => ({
  useHalpha: () => ({ data: stored }),
  useSetHalpha: () => ({ mutateAsync: save }),
  useRunJob: () => ({ mutateAsync: run }),
  asStrokesInfo: (info: { strokes: ExclusionStroke[] }) => ({
    strokes: info.strokes.map((stroke) => ({
      label: stroke.label,
      radius: stroke.radius,
      points: stroke.points,
    })),
  }),
}));
vi.mock('@mantine/notifications', () => ({ notifications: { show: vi.fn() } }));
vi.mock('./HalphaPreview', () => ({ HalphaPreview: () => <button>草稿预览</button> }));
vi.mock('@/features/fs/FilePickerModal', () => ({ FilePickerModal: () => null }));
vi.mock('@/features/frames/MaskStrokeLayer', () => ({ MaskStrokeLayer: () => null }));

const results: ResultsInfo = {
  image: { layer: 'compose', key: 'k', width: 100, height: 80, fresh: true, dzi_url: '/dzi' },
};
const renderEditor = () =>
  renderWithProviders(
    <HalphaEditor projectId="p" results={results} onClose={() => {}}>
      {() => <div />}
    </HalphaEditor>,
  );

beforeEach(() => {
  vi.clearAllMocks();
  stored = {
    settings: {
      enabled: false,
      strength: 0.35,
      directory: '/survey',
      clear_above: 0.65,
      exclusions: [],
    },
    available: true,
    ready: true,
  };
  save.mockResolvedValue(stored);
  run.mockResolvedValue({ id: 'j' });
  useEventStore.getState().reset('p');
});

it('keeps changes in a draft, then saves settings before rendering', async () => {
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('switch', { name: '启用外部 Hα' }));
  expect(save).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: '应用并更新成片' }));
  await waitFor(() => expect(run).toHaveBeenCalledWith({ target: 'export' }));
  expect(save).toHaveBeenCalledWith(
    expect.objectContaining({ enabled: true, directory: '/survey' }),
  );
  expect(save.mock.invocationCallOrder[0]).toBeLessThan(run.mock.invocationCallOrder[0] ?? 0);
});

it('keeps the draft and does not render after a failed save', async () => {
  save.mockRejectedValueOnce(new Error('failed'));
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('switch', { name: '启用外部 Hα' }));
  await user.click(screen.getByRole('button', { name: '应用并更新成片' }));
  await waitFor(() => expect(notifications.show).toHaveBeenCalled());
  expect(run).not.toHaveBeenCalled();
  expect(screen.getByRole('switch', { name: '启用外部 Hα' })).toBeChecked();
});

it('discards a local edit without sending it to the backend', async () => {
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('switch', { name: '启用外部 Hα' }));
  await user.click(screen.getByRole('button', { name: '放弃修改' }));
  expect(screen.getByRole('switch', { name: '启用外部 Hα' })).not.toBeChecked();
  expect(save).not.toHaveBeenCalled();
});

it('allows disabling the layer when optional components are unavailable', async () => {
  stored = { ...stored, available: false, settings: { ...stored.settings, enabled: true } };
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('switch', { name: '启用外部 Hα' }));
  await user.click(screen.getByRole('button', { name: '应用并更新成片' }));
  await waitFor(() =>
    expect(save).toHaveBeenCalledWith(expect.objectContaining({ enabled: false })),
  );
});

it('recognizes saved brush strokes regardless of JSON field order', () => {
  stored = {
    ...stored,
    settings: {
      ...stored.settings,
      exclusions: [{ radius: 0.02, points: [[0.5, 0.3]], label: 'exclude' }],
    },
  };
  renderEditor();
  expect(screen.getByRole('button', { name: '应用并更新成片' })).toBeDisabled();
});
