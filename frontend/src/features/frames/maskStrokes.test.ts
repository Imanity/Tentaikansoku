import { asStrokesInfo } from '@/api/queries';
import type { MaskStroke } from '@/api/types';
import { isDirty, useMaskEditStore, visibleStrokes } from '@/stores/maskEditStore';

import {
  clampRadius,
  drawStrokes,
  MAX_RADIUS,
  MIN_RADIUS,
  shouldAppend,
  toNormalized,
} from './maskStrokes';

const frame = { x: 100, y: 50, scale: 0.5, width: 2000, height: 1000 };

describe('mask stroke geometry', () => {
  it('converts element coordinates to normalized image coordinates', () => {
    expect(toNormalized(frame, 100, 50)).toEqual([0, 0]);
    expect(toNormalized(frame, 600, 300)).toEqual([0.5, 0.5]);
    // 允许略超出画面（便于涂到边缘），但会被限制
    expect(toNormalized(frame, -5000, 5000)).toEqual([-0.25, 1.25]);
    expect(toNormalized(frame, 100.01, 50)[0]).toBe(0); // 保留 4 位小数
  });

  it('samples points by distance in image-width units', () => {
    const aspect = 2; // 宽 / 高
    expect(shouldAppend([0.5, 0.5], [0.502, 0.5], 0.01, aspect)).toBe(false);
    expect(shouldAppend([0.5, 0.5], [0.504, 0.5], 0.01, aspect)).toBe(true);
    // y 方向 0.006（高度单位）= 0.003 宽度单位，刚好达到 0.3 × 半径
    expect(shouldAppend([0.5, 0.5], [0.5, 0.506], 0.01, aspect)).toBe(true);
    expect(shouldAppend([0.5, 0.5], [0.5, 0.004 + 0.5], 0.01, aspect)).toBe(false);
  });

  it('clamps the brush radius', () => {
    expect(clampRadius(1)).toBe(MAX_RADIUS);
    expect(clampRadius(0)).toBe(MIN_RADIUS);
    expect(clampRadius(0.012345)).toBe(0.0123);
  });

  it('draws strokes in order and erases with destination-out', () => {
    const ops: string[] = [];
    const ctx = {
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(() => ops.push(`fill:${ctx.globalCompositeOperation}`)),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(() => ops.push(`stroke:${ctx.globalCompositeOperation}:${ctx.lineWidth}`)),
      globalCompositeOperation: 'source-over',
      lineWidth: 1,
      lineCap: 'butt',
      lineJoin: 'miter',
      strokeStyle: '',
      fillStyle: '',
    };
    const strokes: MaskStroke[] = [
      {
        label: 'sky',
        radius: 0.01,
        points: [
          [0.1, 0.1],
          [0.2, 0.1],
        ],
      },
      { label: 'erase', radius: 0.02, points: [[0.15, 0.1]] },
    ];
    drawStrokes(ctx as unknown as CanvasRenderingContext2D, strokes, 1000, 500);
    expect(ops).toEqual(['fill:source-over', 'stroke:source-over:20', 'fill:destination-out']);
    expect(ctx.arc).toHaveBeenCalledWith(150, 50, 20, 0, Math.PI * 2);
    expect(ctx.globalCompositeOperation).toBe('source-over');
  });

  it('restores [x, y] tuples from API responses', () => {
    const info = asStrokesInfo({ strokes: [{ label: 'ground', radius: 0.01, points: [[0.3]] }] });
    expect(info.strokes[0]?.points).toEqual([[0.3, 0]]);
  });
});

describe('maskEditStore', () => {
  const saved: MaskStroke[] = [{ label: 'sky', radius: 0.01, points: [[0.5, 0.5]] }];
  const extra: MaskStroke = { label: 'ground', radius: 0.01, points: [[0.5, 0.9]] };

  beforeEach(() => useMaskEditStore.setState({ draft: null, radius: 0.01, tool: 'sky' }));

  it('builds a draft on top of the saved strokes', () => {
    const store = useMaskEditStore.getState();
    expect(visibleStrokes(store.draft, saved)).toBe(saved);
    store.add(extra, saved);
    expect(useMaskEditStore.getState().draft).toEqual([...saved, extra]);
    expect(isDirty(useMaskEditStore.getState().draft, saved)).toBe(true);
    store.undo(saved); // 撤销回到已保存的状态：不算修改
    expect(isDirty(useMaskEditStore.getState().draft, saved)).toBe(false);
    store.add(extra, saved);
    store.undo(saved);
    store.undo(saved); // 撤销也能撤掉已保存的笔刷（保存前都只是草稿）
    expect(useMaskEditStore.getState().draft).toEqual([]);
    store.undo(saved);
    expect(useMaskEditStore.getState().draft).toEqual([]);
    store.discard();
    expect(useMaskEditStore.getState().draft).toBeNull();
    store.clear();
    expect(useMaskEditStore.getState().draft).toEqual([]);
  });

  it('clamps the radius', () => {
    useMaskEditStore.getState().setRadius(10);
    expect(useMaskEditStore.getState().radius).toBe(MAX_RADIUS);
  });
});
