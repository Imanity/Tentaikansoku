import { act, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { MemoryRouter, Route, Routes } from 'react-router';

import type { JobInfo, ProjectSummary, ResultsInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';

import { ProjectPage } from './ProjectPage';

let summary: ProjectSummary;
let results: ResultsInfo;
let fetching = false;

vi.mock('@/api/events', () => ({ useProjectEvents: vi.fn() }));
vi.mock('@/api/queries', () => ({
  useProject: () => ({
    data: summary,
    isSuccess: true,
    isFetchedAfterMount: true,
    isFetching: fetching,
  }),
  useResults: () => ({ data: results, isFetching: false }),
  useFrames: () => ({ data: { frames: [] } }),
  useMeteors: () => ({}),
  useScenario: () => ({}),
  useSetTemplate: () => ({}),
  useCancelJob: () => ({}),
}));
vi.mock('@/features/frames/useFrameShortcuts', () => ({ useFrameShortcuts: () => ({}) }));
vi.mock('@/features/frames/FramesPanel', () => ({ FramesPanel: () => null }));
vi.mock('@/features/frames/FrameViewer', () => ({ default: () => <div>原片视图</div> }));
vi.mock('@/features/logs/LogPanel', () => ({ LogPanel: () => null }));
vi.mock('@/features/pipeline/JobProgress', () => ({ JobProgress: () => null }));
vi.mock('@/features/pipeline/PipelineBar', () => ({ PipelineBar: () => null }));
vi.mock('@/features/viewer/PreviewViewer', () => ({ PreviewViewer: () => null }));
vi.mock('./ProjectHeader', () => ({ ProjectHeader: () => null }));
vi.mock('./StatusBanner', () => ({ StatusBanner: () => null }));
vi.mock('./StepPanel', () => ({ StepPanel: () => null }));
vi.mock('@/features/results/ResultView', () => ({
  default: function Result() {
    const [sky, setSky] = useState(false);
    return (
      <button onClick={() => setSky(!sky)}>{sky ? '正在查看天空层' : '正在查看最终合成'}</button>
    );
  },
}));

const job: JobInfo = {
  id: 'j',
  project_id: 'p',
  target: null,
  scale: 'full',
  force: false,
  status: 'running',
  plan: ['stack', 'paste', 'export'],
  created_at: '2026-12-03T00:00:00Z',
};

function page() {
  return (
    <MemoryRouter initialEntries={['/project/p']}>
      <Routes>
        <Route path="/project/:projectId" element={<ProjectPage />} />
      </Routes>
    </MemoryRouter>
  );
}

function finish() {
  act(() =>
    useEventStore.getState().apply([
      {
        seq: 1,
        project_id: 'p',
        ts: '2026-12-03T00:01:00Z',
        actor: 'auto',
        job_id: 'j',
        type: 'job.finished',
        payload: { status: 'done', duration_s: 60 },
      },
    ]),
  );
}

describe('ProjectPage result navigation', () => {
  beforeEach(() => {
    useEventStore.getState().reset('p');
    fetching = false;
    summary = {
      id: 'p',
      name: 'test',
      path: '',
      template: { id: 'fixed', title: 'test', description: '' },
      last_seq: 0,
      steps: ['ingest', 'stack_sky', 'meteor_paste', 'export'].map((operator) => ({
        id: operator,
        operator,
        title: operator,
        status: 'done',
        cache_key: `${operator}-key`,
        depends_on: [],
        previews: [],
      })),
    };
    results = {
      image: {
        layer: 'compose',
        key: 'meteor_paste-key',
        width: 640,
        height: 480,
        dzi_url: '/result.dzi',
        fresh: true,
      },
    };
  });

  it('opens the final result after a full run and lets the user switch back', async () => {
    useEventStore.getState().trackResultJob('p', job);
    renderWithProviders(page());
    expect(await screen.findByText('原片视图')).toBeInTheDocument();
    finish();
    expect(await screen.findByText('正在查看最终合成')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('radio', { name: '帧' }));
    expect(await screen.findByText('原片视图')).toBeInTheDocument();
    finish(); // 重复事件不能夺回当前视图。
    expect(screen.getByText('原片视图')).toBeInTheDocument();
  });

  it('waits for a fresh result and matching cache key', async () => {
    useEventStore.getState().trackResultJob('p', job);
    const image = results.image;
    if (!image) throw new Error('missing result fixture');
    results = { image: { ...image, fresh: false, key: 'old' } };
    const view = renderWithProviders(page());
    await screen.findByText('原片视图');
    finish();
    expect(screen.getByText('原片视图')).toBeInTheDocument();
    results = { image: { ...image, fresh: true, key: 'old' } };
    view.rerender(page());
    expect(screen.getByText('原片视图')).toBeInTheDocument();
    results = { image };
    view.rerender(page());
    expect(await screen.findByText('正在查看最终合成')).toBeInTheDocument();
  });

  it('resets an already open sky layer to the final composite when processing completes', async () => {
    useEventStore.getState().trackResultJob('p', job);
    renderWithProviders(page());
    await userEvent.click(screen.getByRole('radio', { name: '堆栈结果' }));
    await userEvent.click(await screen.findByText('正在查看最终合成'));
    expect(screen.getByText('正在查看天空层')).toBeInTheDocument();
    finish();
    expect(await screen.findByText('正在查看最终合成')).toBeInTheDocument();
  });

  it('ignores completed history and stale cached active jobs', async () => {
    summary = { ...summary, active_job: job };
    fetching = true; // 尚在刷新；不能把缓存中的 active_job 当作本次任务。
    renderWithProviders(page());
    await screen.findByText('原片视图');
    finish();
    expect(screen.getByText('原片视图')).toBeInTheDocument();
  });

  it('tracks a running full job when reopening the project', async () => {
    summary = { ...summary, active_job: job };
    const view = renderWithProviders(page());
    await screen.findByText('原片视图');
    summary = { ...summary, active_job: null };
    finish();
    view.rerender(page());
    expect(await screen.findByText('正在查看最终合成')).toBeInTheDocument();
  });
});
