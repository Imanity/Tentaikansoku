import { IconCloud, IconEraser, IconMountain } from '@tabler/icons-react';
import { useTranslation } from 'react-i18next';

import type { MaskStrokeLabel } from '@/api/types';
import { useMaskEditStore } from '@/stores/maskEditStore';

import { StrokeToolbar, type ToolOption } from './StrokeToolbar';

const TOOLS: readonly ToolOption<MaskStrokeLabel>[] = [
  ['sky', IconCloud],
  ['ground', IconMountain],
  ['erase', IconEraser],
];

interface MaskEditToolbarProps {
  strokeCount: number;
  dirty: boolean;
  saving: boolean;
  running: boolean;
  /** 当前叠加的蒙版是否对应已保存的笔刷（否则需要重新分割）。 */
  maskFresh: boolean;
  onUndo: () => void;
  onClear: () => void;
  onDiscard: () => void;
  onApply: () => void;
}

/** 蒙版笔刷工具栏：加天空 / 加地景 / 橡皮、笔刷大小、撤销、清除、放弃与应用。 */
export function MaskEditToolbar({ maskFresh, ...props }: MaskEditToolbarProps) {
  const { t } = useTranslation();
  const status = props.running
    ? t('maskEdit.running')
    : props.dirty
      ? t('maskEdit.unsaved')
      : !maskFresh && props.strokeCount > 0
        ? t('maskEdit.stale')
        : t('maskEdit.saved', { count: props.strokeCount });
  return (
    <StrokeToolbar
      {...props}
      useStore={useMaskEditStore}
      tools={TOOLS}
      toolLabel={(tool) => t(`maskEdit.tools.${tool}`)}
      status={status}
      applyLabel={t('maskEdit.apply')}
    />
  );
}
