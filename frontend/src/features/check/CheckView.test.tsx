import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { FrameEntry, FrameList, StepInfo } from '@/api/types';
import { candidate } from '@/features/meteors/testing';
import { CompareLayer } from '@/features/results/CompareLayer';
import { ViewerOverlay } from '@/features/viewer/viewerOverlay';
import { useEventStore } from '@/stores/eventStore';
import { renderWithProviders } from '@/test/render';

import CheckView from './CheckView';

const frame = (i: number, extra: Partial<FrameEntry> = {}): FrameEntry => ({
  id: `${i}`.padStart(16, '0'),
  index: i,
  name: `DSC0${i}.ARW`,
  source: `x/DSC0${i}.ARW`,
  kind: 'raw',
  width: 100,
  height: 80,
  metadata: {},
  excluded: false,
  ...extra,
});

const list: FrameList = {
  frames: [
    frame(0, { excluded: true }),
    frame(1, { quality: { star_count: 3, flags: ['few_stars'] } as never }),
    frame(2, { alignment: { status: 'failed', matched: 0 } }),
  ],
  skipped: [],
  selection: { excluded: [frame(0).id], reference: frame(1).id },
  ingested: true,
  decoded: true,
  analyzed: true,
};

const step = (id: string, operator: string, extra: Partial<StepInfo> = {}): StepInfo => ({
  id,
  operator,
  title: id,
  status: 'done',
  cache_key: 'k',
  depends_on: [],
  previews: [],
  ...extra,
});

describe('CheckView', () => {
  beforeEach(() => {
    useEventStore.getState().reset('p');
    useEventStore.getState().apply(
      [
        ['segment', 'confidence', 0.42],
        ['segment', 'ground_fraction', 0.35],
        ['segment', 'model_used', 1],
        ['segment', 'model_cuda', 1],
        ['segment', 'model_disagreement', 0.027],
        ['align', 'align_rms_median_px', 0.21],
      ].map(([s, name, value], i) => ({
        type: 'metric' as const,
        seq: i + 1,
        ts: '2026-11-30T00:00:00Z',
        project_id: 'p',
        step: s as string,
        actor: 'auto' as const,
        payload: { name: name as string, value: value as number },
      })),
    );
  });

  it('summarises the automatic results and offers fixes', async () => {
    const handlers = {
      onEditMask: vi.fn(),
      onShowMask: vi.fn(),
      onShowQuality: vi.fn(),
      onShowMeteors: vi.fn(),
      onSelectFrame: vi.fn(),
    };
    renderWithProviders(
      <CheckView
        steps={[
          step('segment', 'segment', { status: 'needs_review', review_reason: '置信度较低' }),
          step('align', 'align'),
          step('meteors', 'meteor_detect'),
        ]}
        statusOf={(s) => s.status}
        list={list}
        meteors={{
          candidates: [
            candidate('a'),
            candidate('b', { accept_default: false, accepted: false }),
            candidate('c', { kind: 'plane', accepted: false }),
          ],
          frames_checked: 9,
          fresh: true,
          auto_accept: true,
          decisions_count: 0,
        }}
        {...handlers}
      />,
    );
    expect(screen.getByText('分割评分 42%（偏低）')).toBeInTheDocument();
    expect(screen.getByText('AI 与时序融合 · GPU')).toBeInTheDocument();
    expect(screen.getByText('与经典方法分歧 2.7%（请检查边界）')).toBeInTheDocument();
    expect(screen.getByText('需审核')).toBeInTheDocument();
    expect(screen.getByText('置信度较低')).toBeInTheDocument();
    expect(screen.getByText('基准帧：第 2 帧 DSC01.ARW（手动指定）')).toBeInTheDocument();
    expect(screen.getByText('共 3 帧 · 已剔除 1 · 有异常标记 1')).toBeInTheDocument();
    expect(screen.getByText('对齐失败 1 帧 · 残差 RMS 中位数 0.21 px')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '编辑蒙版' }));
    expect(handlers.onEditMask).toHaveBeenCalled();
    await userEvent.click(screen.getByRole('button', { name: '查看基准帧' }));
    expect(handlers.onSelectFrame).toHaveBeenCalledWith(frame(1).id);

    expect(screen.getByText('流星 2 · 飞机 / 卫星 1 · 其他 0')).toBeInTheDocument();
    expect(screen.getByText('将贴回 1 颗 · 待确认 1 · 已人工审核 0')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '审核流星' }));
    expect(handlers.onShowMeteors).toHaveBeenCalled();
  });
});

describe('CompareLayer', () => {
  it('moves the divider with the keyboard', async () => {
    renderWithProviders(
      <ViewerOverlay
        value={{
          transform: { x: 0, y: 0, scale: 0.5, width: 800, height: 600 },
          zoomAt: vi.fn(),
          panBy: vi.fn(),
        }}
      >
        <CompareLayer beforeUrl="/before.jpg" />
      </ViewerOverlay>,
    );
    const slider = screen.getByRole('slider', { name: '前后对比' });
    expect(slider).toHaveAttribute('aria-valuenow', '50');
    expect(slider).toHaveStyle({ left: '200px' }); // 0.5 × 800 × 0.5
    slider.focus();
    await userEvent.keyboard('{ArrowLeft}{ArrowLeft}');
    expect(slider).toHaveAttribute('aria-valuenow', '40');
    expect(screen.getByText('基准单帧')).toBeInTheDocument();
  });
});
