import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { StepInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { useLogFilterStore } from '@/stores/logFilterStore';
import { renderWithProviders } from '@/test/render';

import { StatusBanner } from './StatusBanner';

const calls: string[] = [];

// 记录调用顺序：批准成功后才开始处理
vi.mock('@/api/queries', () => ({
  useApproveReview: () => ({
    isPending: false,
    mutate: (stepId: string, options?: { onSuccess?: () => void }) => {
      calls.push(`approve:${stepId}`);
      options?.onSuccess?.();
    },
  }),
  useRunJob: () => ({
    isPending: false,
    mutate: () => calls.push('run'),
  }),
}));

function step(overrides: Partial<StepInfo>): StepInfo {
  return {
    id: 'segment',
    operator: 'segment',
    title: '天地分离',
    status: 'done',
    cache_key: 'k',
    depends_on: [],
    previews: [],
    ...overrides,
  };
}

function setup(steps: StepInfo[], running = false) {
  const handlers = {
    onSelectStep: vi.fn(),
    onSelectFrame: vi.fn(),
    onEditMask: vi.fn(),
    onShowQuality: vi.fn(),
    onShowMeteors: vi.fn(),
  };
  renderWithProviders(
    <StatusBanner
      projectId="p1"
      steps={steps}
      statusOf={(s) => s.status}
      running={running}
      {...handlers}
    />,
  );
  return handlers;
}

describe('StatusBanner', () => {
  beforeEach(() => {
    calls.length = 0;
    useEventStore.getState().reset('p1');
    useLogFilterStore.setState({ step: '', minLevel: 'info', open: false });
  });
  it('locates a failed step: reason, hint, logs and the frame involved', async () => {
    useEventStore.getState().apply([
      {
        type: 'log',
        seq: 1,
        ts: '2026-11-30T00:00:00Z',
        project_id: 'p1',
        step: 'align',
        actor: 'auto',
        payload: { level: 'warning', msg: '对齐失败', frame_id: '0123456789abcdef', data: {} },
      },
    ]);
    const handlers = setup([
      step({
        id: 'align',
        operator: 'align',
        title: '星点对齐',
        status: 'failed',
        error: 'DecodeError: 截断',
        error_hint: '剔除该帧后重试。',
      }),
    ]);
    expect(screen.getByText('处理失败：星点对齐')).toBeInTheDocument();
    expect(screen.getByText('DecodeError: 截断')).toBeInTheDocument();
    expect(screen.getByText(/剔除该帧后重试/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '查看日志' }));
    expect(useLogFilterStore.getState()).toMatchObject({
      step: 'align',
      minLevel: 'warning',
      open: true,
    });
    expect(handlers.onSelectStep).toHaveBeenCalledWith('align');
    await userEvent.click(screen.getByRole('button', { name: '跳到出错的帧' }));
    expect(handlers.onSelectFrame).toHaveBeenCalledWith('0123456789abcdef');
  });

  it('approves a review and continues processing', async () => {
    const handlers = setup([
      step({ status: 'needs_review', reviewable: true, review_reason: '天地分离置信度较低' }),
    ]);
    expect(screen.getByText('需要审核：天地分离')).toBeInTheDocument();
    expect(screen.getByText('天地分离置信度较低')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: '编辑蒙版' }));
    expect(handlers.onEditMask).toHaveBeenCalled();
    await userEvent.click(screen.getByRole('button', { name: '看起来没问题，继续' }));
    expect(calls).toEqual(['approve:segment', 'run']);
  });

  it('stays hidden while a job runs or when nothing needs attention', () => {
    setup([step({ status: 'failed', error: 'x' })], true);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    setup([step({ status: 'done' })]);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });
});
