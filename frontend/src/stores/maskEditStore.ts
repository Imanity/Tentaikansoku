// 笔刷编辑的客户端状态：工具、笔刷大小、未保存的草稿。已保存的笔刷是服务端状态（TanStack Query）。
// 蒙版修正（帧视图）与梯度排除区域（梯度预览）各一份，结构相同。
import { create, type StoreApi, type UseBoundStore } from 'zustand';

import type { ExclusionStrokeLabel, MaskStrokeLabel } from '@/api/types';
import { type BrushStroke, clampRadius, DEFAULT_RADIUS } from '@/features/frames/maskStrokes';

export interface StrokeEditStore<L extends string> {
  active: boolean;
  tool: L;
  radius: number;
  /** 未保存的笔刷；null 表示没有本地修改（显示已保存的笔刷）。 */
  draft: BrushStroke<L>[] | null;
  setActive: (active: boolean) => void;
  setTool: (tool: L) => void;
  setRadius: (radius: number) => void;
  /** 以 ``saved``（服务端已保存的笔刷）为基础追加一笔。 */
  add: (stroke: BrushStroke<L>, saved: readonly BrushStroke<L>[]) => void;
  undo: (saved: readonly BrushStroke<L>[]) => void;
  clear: () => void;
  /** 丢弃本地修改（保存成功后也调用：此时服务端已是最新）。 */
  discard: () => void;
}

export type StrokeEditHook<L extends string> = UseBoundStore<StoreApi<StrokeEditStore<L>>>;

export function createStrokeEditStore<L extends string>(defaultTool: L): StrokeEditHook<L> {
  return create<StrokeEditStore<L>>()((set) => ({
    active: false,
    tool: defaultTool,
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
}

/** 蒙版笔刷（帧视图中修正天地分离）。 */
export const useMaskEditStore = createStrokeEditStore<MaskStrokeLabel>('sky');

/** 梯度排除区域（梯度去除的取样预览上绘制）。 */
export const useExclusionEditStore = createStrokeEditStore<ExclusionStrokeLabel>('exclude');

/** 草稿是否与已保存的不同（草稿中保留的已保存笔刷是同一对象，按引用比较即可）。 */
export function isDirty<S>(draft: readonly S[] | null, saved: readonly S[]): boolean {
  if (draft === null) return false;
  return draft.length !== saved.length || draft.some((stroke, i) => stroke !== saved[i]);
}

/** 当前显示的笔刷：有草稿时显示草稿，否则显示已保存的。 */
export function visibleStrokes<S>(draft: readonly S[] | null, saved: readonly S[]): readonly S[] {
  return draft ?? saved;
}

/** 外部 Hα 的云区 / 排除区域；与梯度取样排除笔迹分开。 */
export const useHalphaEditStore = createStrokeEditStore<ExclusionStrokeLabel>('exclude');
