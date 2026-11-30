import { applyMeteorReview, withDecision } from '@/api/queries';
import type { MeteorEntry, MeteorList } from '@/api/types';

import { matchesFilter, moveIndex, stateOf, summarize } from './meteorModel';
import { candidate } from './testing';

const list = (candidates: MeteorEntry[], autoAccept = true): MeteorList => ({
  candidates,
  frames_checked: 5,
  fresh: true,
  auto_accept: autoAccept,
  decisions_count: 0,
});

describe('meteor review model', () => {
  it('applies decisions with the same rule as the backend', () => {
    const before = list([
      candidate('a'),
      candidate('b', { confidence: 0.5, accept_default: false, accepted: false }),
      candidate('c', { kind: 'plane', accept_default: false, accepted: false }),
    ]);
    const decisions = withDecision(withDecision({}, 'a', 'reject'), 'c', 'accept');
    const after = applyMeteorReview(before, decisions);
    expect(after.candidates?.map((c) => [c.decision, c.accepted])).toEqual([
      ['reject', false],
      [null, false],
      ['accept', true],
    ]);
    expect(after.decisions_count).toBe(2);
    // 撤销人工审核：恢复自动规则；关闭自动接受后只有人工接受的才贴回
    const reset = applyMeteorReview(before, withDecision(decisions, 'a', null));
    expect(reset.candidates?.[0]?.accepted).toBe(true);
    const manualOnly = applyMeteorReview(list(before.candidates ?? [], false), {});
    expect(manualOnly.candidates?.some((c) => c.accepted)).toBe(false);
  });

  it('summarises counts, pending and reviewed candidates', () => {
    const all = [
      candidate('a'),
      candidate('b', { accept_default: false, accepted: false }),
      candidate('c', { kind: 'satellite', accepted: false }),
      candidate('d', { kind: 'plane', decision: 'accept', accepted: true }),
      candidate('e', { kind: 'other', accepted: false }),
    ];
    const s = summarize(all);
    expect(s.counts).toEqual({ meteor: 2, transient: 2, other: 1, all: 5 });
    expect([s.accepted, s.pending, s.reviewed]).toEqual([2, 1, 1]);
    expect(all.filter((c) => matchesFilter(c, 'transient')).map((c) => c.id)).toEqual(['c', 'd']);
    expect(all.map(stateOf)).toEqual(['auto', 'skipped', 'skipped', 'accepted', 'skipped']);
  });

  it('clamps cursor moves', () => {
    expect(moveIndex(0, -1, 4)).toBe(0);
    expect(moveIndex(2, 4, 4)).toBe(3);
    expect(moveIndex(0, 1, 0)).toBe(0);
  });
});
