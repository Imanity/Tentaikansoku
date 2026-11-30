// 蒙版笔刷编辑的客户端状态：工具、笔刷大小、未保存的草稿。已保存的笔刷是服务端状态（TanStack Query）。
import { create } from 'zustand';

import type { MaskStroke, MaskStrokeLabel } from '@/api/types';
import { clampRadius, DEFAULT_RADIUS } from '@/features/frames/maskStrokes';

interface MaskEditStore {
  active: boolean;
  tool: MaskStrokeLabel;
  radius: number;
  /** 未保存的笔刷；null 表示没有本地修改（显示已保存的笔刷）。 */
  draft: MaskStroke[] | null;
  setActive: (active: boolean) => void;
  setTool: (tool: MaskStrokeLabel) => void;
  setRadius: (radius: number) => void;
  /** 以 ``saved``（服务端已保存的笔刷）为基础追加一笔。 */
  add: (stroke: MaskStroke, saved: readonly MaskStroke[]) => void;
  undo: (saved: readonly MaskStroke[]) => void;
  clear: () => void;
  /** 丢弃本地修改（保存成功后也调用：此时服务端已是最新）。 */
  discard: () => void;
}

export const useMaskEditStore = create<MaskEditStore>()((set) => ({
  active: false,
  tool: 'sky',
  radius: DEFAULT_RADIUS,
  draft: null,
  setActive: (active) => set({ active }),
  setTool: (tool) => set({ tool }),
  setRadius: (radius) => set({ radius: clampRadius(radius) }),
  add: (stroke, saved) => set((s) => ({ draft: [...(s.draft ?? saved), stroke] })),
  undo: (saved) =>
    set((s) => {
      const current = s.draft ?? saved;
      return current.length ? { draft: current.slice(0, -1) } : {};
    }),
  clear: () => set({ draft: [] }),
  discard: () => set({ draft: null }),
}));

/** 草稿是否与已保存的不同（草稿中保留的已保存笔刷是同一对象，按引用比较即可）。 */
export function isDirty(
  draft: readonly MaskStroke[] | null,
  saved: readonly MaskStroke[],
): boolean {
  if (draft === null) return false;
  return draft.length !== saved.length || draft.some((stroke, i) => stroke !== saved[i]);
}

/** 当前显示的笔刷：有草稿时显示草稿，否则显示已保存的。 */
export function visibleStrokes(
  draft: readonly MaskStroke[] | null,
  saved: readonly MaskStroke[],
): readonly MaskStroke[] {
  return draft ?? saved;
}
