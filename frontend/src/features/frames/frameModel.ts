// 帧列表的纯函数：基准帧判定、选择切换、导航、可疑标记文案。
import type { TFunction } from 'i18next';

import type { FrameEntry, FrameList, FrameSelectionInfo, QualityFlag } from '@/api/types';

/** 生效的基准帧：用户指定优先，否则用分析推荐值（被剔除时不算）。 */
export function effectiveReference(list: FrameList): { id: string; manual: boolean } | null {
  const manual = list.selection.reference;
  if (manual && list.frames.some((f) => f.id === manual)) return { id: manual, manual: true };
  const recommended = list.recommended_reference;
  const frame = list.frames.find((f) => f.id === recommended);
  return frame && !frame.excluded ? { id: frame.id, manual: false } : null;
}

/** 切换剔除状态。被剔除的帧若是指定基准帧，同时取消指定。 */
export function toggleExcluded(selection: FrameSelectionInfo, frameId: string): FrameSelectionInfo {
  const excluded = new Set(selection.excluded);
  if (excluded.has(frameId)) {
    excluded.delete(frameId);
    return { excluded: [...excluded].sort(), reference: selection.reference };
  }
  excluded.add(frameId);
  return {
    excluded: [...excluded].sort(),
    reference: selection.reference === frameId ? null : selection.reference,
  };
}

/** 指定 / 取消指定基准帧；指定时自动恢复该帧。 */
export function toggleReference(
  selection: FrameSelectionInfo,
  frameId: string,
): FrameSelectionInfo {
  if (selection.reference === frameId) return { ...selection, reference: null };
  return {
    excluded: selection.excluded.filter((id) => id !== frameId),
    reference: frameId,
  };
}

/** 相邻帧 ID（到头时停在两端）。 */
export function neighbour(frames: readonly FrameEntry[], current: string | null, step: number) {
  if (frames.length === 0) return null;
  const index = frames.findIndex((f) => f.id === current);
  if (index < 0) return frames[0]?.id ?? null;
  const next = Math.min(frames.length - 1, Math.max(0, index + step));
  return frames[next]?.id ?? null;
}

export function flagLabels(t: TFunction, flags: readonly QualityFlag[]): string {
  return flags.map((f) => t(`quality.flags.${f}`)).join('；');
}

/** 切换一帧是否为指定的地景帧（返回排序后的新列表）。 */
export function toggleGround(groundFrames: readonly string[], frameId: string): string[] {
  const set = new Set(groundFrames);
  if (set.has(frameId)) set.delete(frameId);
  else set.add(frameId);
  return [...set].sort();
}
