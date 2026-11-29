import { applySelection } from '@/api/queries';
import type { FrameEntry, FrameList } from '@/api/types';

import { effectiveReference, neighbour, toggleExcluded, toggleReference } from './frameModel';

function frame(id: string, index: number, extra: Partial<FrameEntry> = {}): FrameEntry {
  return {
    id,
    index,
    name: `IMG_${index}.ARW`,
    source: `D:/photos/IMG_${index}.ARW`,
    kind: 'raw',
    width: 6000,
    height: 4000,
    metadata: {},
    excluded: false,
    ...extra,
  };
}

function list(extra: Partial<FrameList> = {}): FrameList {
  return {
    frames: [frame('a', 0), frame('b', 1), frame('c', 2)],
    skipped: [],
    selection: { excluded: [], reference: null },
    recommended_reference: 'b',
    ingested: true,
    decoded: true,
    analyzed: true,
    ...extra,
  };
}

describe('effectiveReference', () => {
  it('uses the recommendation unless the user picked one', () => {
    expect(effectiveReference(list())).toEqual({ id: 'b', manual: false });
    const picked = list({ selection: { excluded: [], reference: 'c' } });
    expect(effectiveReference(picked)).toEqual({ id: 'c', manual: true });
  });

  it('ignores an excluded recommendation', () => {
    const l = applySelection(list(), { excluded: ['b'], reference: null });
    expect(effectiveReference(l)).toBeNull();
  });
});

describe('selection toggles', () => {
  it('excluding the reference frame clears the reference', () => {
    const next = toggleExcluded({ excluded: ['a'], reference: 'b' }, 'b');
    expect(next).toEqual({ excluded: ['a', 'b'], reference: null });
    expect(toggleExcluded(next, 'a')).toEqual({ excluded: ['b'], reference: null });
  });

  it('setting a reference restores the frame; toggling again clears it', () => {
    const next = toggleReference({ excluded: ['b', 'c'], reference: null }, 'b');
    expect(next).toEqual({ excluded: ['c'], reference: 'b' });
    expect(toggleReference(next, 'b')).toEqual({ excluded: ['c'], reference: null });
  });

  it('applySelection marks excluded frames', () => {
    const l = applySelection(list(), { excluded: ['a', 'c'], reference: 'b' });
    expect(l.frames.map((f) => f.excluded)).toEqual([true, false, true]);
    expect(l.selection.reference).toBe('b');
  });
});

describe('neighbour', () => {
  const frames = list().frames;
  it('moves within bounds', () => {
    expect(neighbour(frames, 'b', 1)).toBe('c');
    expect(neighbour(frames, 'c', 1)).toBe('c');
    expect(neighbour(frames, 'a', -1)).toBe('a');
    expect(neighbour(frames, null, 1)).toBe('a');
    expect(neighbour([], 'a', 1)).toBeNull();
  });
});
