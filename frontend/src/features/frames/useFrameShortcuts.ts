import { notifications } from '@mantine/notifications';
import { useEffect, useEffectEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { useSetGroundFrames, useSetSelection } from '@/api/queries';
import type { FrameEntry, FrameList, FrameSelectionInfo } from '@/api/types';
import { errorMessage } from '@/i18n';

import { toggleExcluded, toggleGround, toggleReference } from './frameModel';

const TYPING =
  'input:not([type="radio"]):not([type="checkbox"]), textarea, select, [contenteditable="true"]';

/** 帧检查快捷键（product.md §11）：← → 切换，X 剔除 / 恢复，B 基准帧，G 地景帧，S 星点，M 蒙版。帧与质量视图中都生效。 */
export function useFrameShortcuts(options: {
  projectId: string;
  list: FrameList | undefined;
  frame: FrameEntry | undefined;
  onNavigate: (step: number) => void;
  onToggleStars: () => void;
  onToggleMask: () => void;
  enabled: boolean;
}) {
  const { projectId, list, frame, onNavigate, onToggleStars, onToggleMask, enabled } = options;
  const { t } = useTranslation();
  const setSelection = useSetSelection(projectId);
  const setGround = useSetGroundFrames(projectId);

  const update = (next: FrameSelectionInfo) =>
    setSelection.mutate(next, {
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });
  const toggleGroundFrame = (frameId: string) =>
    setGround.mutate(toggleGround(list?.ground_frames ?? [], frameId), {
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (!enabled || e.ctrlKey || e.metaKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest(TYPING) || target?.closest('[role="dialog"]')) return;
    const key = e.key.toLowerCase();
    if (key === 'arrowleft' || key === 'arrowright') {
      e.preventDefault();
      onNavigate(key === 'arrowleft' ? -1 : 1);
    } else if (key === 'x' && frame && list) {
      update(toggleExcluded(list.selection, frame.id));
    } else if (key === 'b' && frame && list) {
      update(toggleReference(list.selection, frame.id));
    } else if (key === 'g' && frame && list) {
      toggleGroundFrame(frame.id);
    } else if (key === 's') {
      onToggleStars();
    } else if (key === 'm') {
      onToggleMask();
    }
  });

  useEffect(() => {
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return { update, toggleGroundFrame };
}
