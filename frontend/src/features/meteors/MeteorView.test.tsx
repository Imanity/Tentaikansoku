import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { MeteorDecision, MeteorList } from '@/api/types';
import { renderWithProviders } from '@/test/render';

import MeteorView from './MeteorView';
import { candidate } from './testing';

const decide = vi.fn<(id: string, decision: MeteorDecision | null) => boolean>(() => true);
let meteors: MeteorList;

vi.mock('@/api/queries', () => ({
  useMeteors: () => ({ isPending: false, data: meteors }),
  useMeteorReview: () => ({ isSuccess: true, data: { decisions: {} } }),
  useDecideMeteor: () => ({ isPending: false, decide }),
}));

describe('MeteorView', () => {
  beforeEach(() => {
    decide.mockClear();
    meteors = {
      candidates: [
        candidate('a', { frame_index: 2 }),
        candidate('b', { confidence: 0.55, accept_default: false, accepted: false }),
        candidate('c', { kind: 'satellite', accepted: false, accept_default: false }),
      ],
      frames_checked: 9,
      fresh: true,
      auto_accept: true,
      decisions_count: 0,
    };
  });

  it('reviews candidates with the keyboard', async () => {
    const onSelectFrame = vi.fn();
    renderWithProviders(<MeteorView projectId="p" onSelectFrame={onSelectFrame} />);
    expect(screen.getByText('已检查 9 帧 · 将贴回 1 颗 · 待确认 1')).toBeInTheDocument();
    const tiles = screen.getAllByRole('option');
    expect(tiles).toHaveLength(2); // 默认只看流星
    expect(tiles[0]).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByText('第 3 帧 · DSC_a.ARW')).toBeInTheDocument();

    // R 否决当前候选并跳到下一个；A 接受；U 恢复自动；Enter 查看所在帧
    await userEvent.keyboard('r');
    expect(decide).toHaveBeenLastCalledWith('a', 'reject', expect.anything());
    expect(screen.getAllByRole('option')[1]).toHaveAttribute('aria-selected', 'true');
    await userEvent.keyboard('a');
    expect(decide).toHaveBeenLastCalledWith('b', 'accept', expect.anything());
    await userEvent.keyboard('{ArrowLeft}u{Enter}');
    expect(decide).toHaveBeenLastCalledWith('a', null, expect.anything());
    expect(onSelectFrame).toHaveBeenCalledWith('fa');
  });

  it('filters by kind and decides with the buttons', async () => {
    renderWithProviders(<MeteorView projectId="p" onSelectFrame={vi.fn()} />);
    await userEvent.click(screen.getByText('飞机 / 卫星 1'));
    expect(screen.getAllByRole('option')).toHaveLength(1);
    expect(screen.getByText('卫星')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '接受（A）' }));
    expect(decide).toHaveBeenLastCalledWith('c', 'accept', expect.anything());
  });

  it('marks meteors that fall outside the reference view', () => {
    meteors = { ...meteors, candidates: [candidate('far', { in_view: false, x0: null })] };
    renderWithProviders(<MeteorView projectId="p" onSelectFrame={vi.fn()} />);
    expect(screen.getByText('画面外')).toBeInTheDocument();
  });

  it('distinguishes human decisions from automatic suggestions with explicit status labels', () => {
    meteors = {
      ...meteors,
      candidates: [
        candidate('accepted', { decision: 'accept' }),
        candidate('rejected', { decision: 'reject', accepted: false }),
        candidate('auto'),
        candidate('skipped', { accepted: false, accept_default: false }),
      ],
    };
    renderWithProviders(<MeteorView projectId="p" onSelectFrame={vi.fn()} />);
    const tiles = screen.getAllByRole('option');
    expect(tiles).toHaveLength(4);
    const labels = ['已接受', '已否决', '自动接受', '不贴回'];
    for (const [index, tile] of tiles.entries()) {
      expect(within(tile).getByRole('status')).toHaveTextContent(labels[index] ?? '');
    }
    const [accepted, rejected] = tiles;
    if (!accepted || !rejected) throw new Error('missing review tiles');
    expect(within(accepted).getByRole('button', { name: '接受（A）' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(within(rejected).getByRole('button', { name: '否决（R）' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });

  it('translates reason keys while retaining legacy reason text', async () => {
    meteors = {
      ...meteors,
      candidates: [candidate('a', { reasons: ['单帧', 'meteors.reasons.weakBroad'] })],
    };
    renderWithProviders(<MeteorView projectId="p" onSelectFrame={vi.fn()} />);
    await userEvent.hover(screen.getByText('流星', { exact: true }));
    expect(await screen.findByRole('tooltip')).toHaveTextContent(
      '单帧 · 信号较弱且线宽较大，需审核',
    );
  });
});
