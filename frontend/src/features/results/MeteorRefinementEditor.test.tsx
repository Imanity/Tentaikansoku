import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { MeteorRefinementInfo, ResultsInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';

import { MeteorRefinementEditor } from './MeteorRefinementEditor';

const save = vi.fn();
const run = vi.fn();
const setPaste = vi.fn();
const setStars = vi.fn();
let stored: MeteorRefinementInfo;
let results: ResultsInfo;
vi.mock('@/api/queries', () => ({
  useMeteorRefinement: () => ({ data: stored }),
  useMeteors: () => ({ data: { candidates: [] } }),
  useStepParams: (_pid: string, step: string) => ({
    data: { values: step === 'paste' ? { gain: 1 } : { strength: 0.4, iterations: 1 } },
  }),
  useSetMeteorRefinement: () => ({ mutateAsync: save }),
  useSetStepParams: (_pid: string, step: string) => ({
    mutateAsync: step === 'paste' ? setPaste : setStars,
  }),
  useRunJob: () => ({ mutateAsync: run }),
}));
vi.mock('@mantine/notifications', () => ({ notifications: { show: vi.fn() } }));
vi.mock('./ResultDraftPreview', () => ({ ResultDraftPreview: () => null }));

const a = '0123456789ab';
const b = '0123456789ac';
const absent = '0123456789ad';
const locate = vi.fn();
const close = vi.fn();
const renderEditor = () =>
  renderWithProviders(
    <MeteorRefinementEditor projectId="p" results={results} onClose={close} onLocate={locate}>
      {() => <div />}
    </MeteorRefinementEditor>,
  );

beforeEach(() => {
  vi.clearAllMocks();
  save.mockResolvedValue({ edits: {} });
  run.mockResolvedValue({ id: 'j' });
  setPaste.mockResolvedValue({});
  setStars.mockResolvedValue({});
  stored = { edits: { [absent]: { enabled: false, gain: 0.7 } } };
  results = {
    meteors_fresh: true,
    exports_fresh: true,
    image: {
      layer: 'compose',
      key: 'k',
      width: 100,
      height: 80,
      dzi_url: '/image.dzi',
      fresh: true,
    },
    meteors: [a, b].map((candidate, i) => ({ candidate, x: i * 20, y: 10, width: 10, height: 4 })),
  };
  useEventStore.getState().reset('p');
});

it('keeps edits in a draft, locates candidates, supports undo and saves all records before rendering', async () => {
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('option', { name: /流星 2/ }));
  expect(locate).toHaveBeenCalledWith(results.meteors?.[1]);
  const keep = screen.getByRole('switch', { name: '保留当前流星' });
  await user.click(keep);
  expect(keep).not.toBeChecked();
  expect(save).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: '撤销' }));
  expect(keep).toBeChecked();
  await user.click(keep);
  await user.click(screen.getByRole('button', { name: '应用并更新结果与导出' }));
  await waitFor(() => expect(run).toHaveBeenCalledWith({ target: 'export' }));
  expect(save).toHaveBeenCalledWith({ edits: { ...stored.edits, [b]: { enabled: false } } });
  expect(save.mock.invocationCallOrder[0]).toBeLessThan(run.mock.invocationCallOrder[0] ?? 0);
  expect(setPaste).not.toHaveBeenCalled();
  expect(setStars).not.toHaveBeenCalled();
});

it('applies single brightness, global brightness and star reduction through backend parameters', async () => {
  const user = userEvent.setup();
  renderEditor();
  for (const [label, value] of [
    ['单颗流星亮度', '0.5'],
    ['全部流星亮度', '0.8'],
    ['缩星强度', '0.6'],
  ] as const) {
    const input = screen.getByLabelText(label);
    await user.clear(input);
    await user.type(input, value);
    await user.tab();
  }
  await user.click(screen.getByRole('button', { name: '应用并更新结果与导出' }));
  await waitFor(() => expect(run).toHaveBeenCalledOnce());
  expect(save).toHaveBeenCalledWith({ edits: { ...stored.edits, [a]: { gain: 0.5 } } });
  expect(setPaste).toHaveBeenCalledWith({ gain: 0.8 });
  expect(setStars).toHaveBeenCalledWith({ strength: 0.6, iterations: 1 });
});

it('retains the draft and never starts rendering after a failed save', async () => {
  save.mockRejectedValueOnce(new Error('save failed'));
  const user = userEvent.setup();
  renderEditor();
  await user.click(screen.getByRole('switch', { name: '保留当前流星' }));
  await user.click(screen.getByRole('button', { name: '应用并更新结果与导出' }));
  await waitFor(() => expect(screen.getByRole('button', { name: '放弃草稿并关闭' })).toBeEnabled());
  expect(run).not.toHaveBeenCalled();
  expect(screen.getByRole('switch', { name: '保留当前流星' })).not.toBeChecked();
});

it('blocks editing stale extraction and restores current candidates without losing other records', async () => {
  stored.edits = { ...stored.edits, [a]: { enabled: false }, [b]: { gain: 0.5 } };
  results.meteors_fresh = false;
  const view = renderEditor();
  expect(screen.getByRole('switch', { name: '保留当前流星' })).toBeDisabled();
  results = { ...results, meteors_fresh: true };
  view.rerender(
    <MeteorRefinementEditor projectId="p" results={results} onClose={close} onLocate={locate}>
      {() => <div />}
    </MeteorRefinementEditor>,
  );
  const user = userEvent.setup();
  await user.click(screen.getByRole('button', { name: '恢复全部流星' }));
  await user.click(screen.getByRole('button', { name: '应用并更新结果与导出' }));
  await waitFor(() =>
    expect(save).toHaveBeenCalledWith({ edits: { [absent]: stored.edits?.[absent] } }),
  );
});
