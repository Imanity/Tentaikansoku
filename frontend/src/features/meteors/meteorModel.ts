// 流星审核网格的纯逻辑：过滤、统计、生效状态、键盘移动。
import type { MeteorEntry, MeteorKind } from '@/api/types';

export type MeteorFilter = 'meteor' | 'transient' | 'other' | 'all';
export const METEOR_FILTERS: readonly MeteorFilter[] = ['meteor', 'transient', 'other', 'all'];

/** 候选在网格中显示的状态：人工接受 / 人工否决 / 自动接受 / 不贴回。 */
export type MeteorState = 'accepted' | 'rejected' | 'auto' | 'skipped';

export const KIND_COLORS: Record<MeteorKind, string> = {
  meteor: 'teal',
  plane: 'red',
  satellite: 'blue',
  other: 'gray',
};

export function matchesFilter(c: MeteorEntry, filter: MeteorFilter): boolean {
  switch (filter) {
    case 'meteor':
      return c.kind === 'meteor';
    case 'transient':
      return c.kind === 'plane' || c.kind === 'satellite';
    case 'other':
      return c.kind === 'other';
    case 'all':
      return true;
  }
}

export function stateOf(c: MeteorEntry): MeteorState {
  if (c.decision === 'accept') return 'accepted';
  if (c.decision === 'reject') return 'rejected';
  return c.accepted ? 'auto' : 'skipped';
}

export interface MeteorSummary {
  counts: Record<MeteorFilter, number>;
  /** 将贴回的候选数。 */
  accepted: number;
  /** 待确认：分类为流星、没有人工审核、默认不贴回（置信度不够）。 */
  pending: number;
  /** 人工审核过的候选数（只统计当前候选）。 */
  reviewed: number;
}

export function summarize(candidates: readonly MeteorEntry[]): MeteorSummary {
  const counts: Record<MeteorFilter, number> = { meteor: 0, transient: 0, other: 0, all: 0 };
  let accepted = 0;
  let pending = 0;
  let reviewed = 0;
  for (const c of candidates) {
    for (const f of METEOR_FILTERS) if (matchesFilter(c, f)) counts[f] += 1;
    if (c.accepted) accepted += 1;
    if (c.decision) reviewed += 1;
    else if (c.kind === 'meteor' && !c.accepted) pending += 1;
  }
  return { counts, accepted, pending, reviewed };
}

/** 网格中移动光标：越界时停在两端。 */
export function moveIndex(index: number, delta: number, length: number): number {
  if (length === 0) return 0;
  return Math.min(length - 1, Math.max(0, index + delta));
}
