import { ActionIcon, Button, Group, SegmentedControl, Slider, Text, Tooltip } from '@mantine/core';
import { IconArrowBackUp, IconCloud, IconEraser, IconMountain } from '@tabler/icons-react';
import { useEffect, useEffectEvent } from 'react';
import { useTranslation } from 'react-i18next';

import type { MaskStrokeLabel } from '@/api/types';
import { useMaskEditStore } from '@/stores/maskEditStore';

import { MAX_RADIUS, MIN_RADIUS } from './maskStrokes';

const TYPING = 'input:not([type="radio"]):not([type="checkbox"]), textarea, select';
const SIZE_STEP = 1.25;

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
export function MaskEditToolbar({
  strokeCount,
  dirty,
  saving,
  running,
  maskFresh,
  onUndo,
  onClear,
  onDiscard,
  onApply,
}: MaskEditToolbarProps) {
  const { t } = useTranslation();
  const tool = useMaskEditStore((s) => s.tool);
  const radius = useMaskEditStore((s) => s.radius);
  const setTool = useMaskEditStore((s) => s.setTool);
  const setRadius = useMaskEditStore((s) => s.setRadius);

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if ((e.target as HTMLElement | null)?.closest(TYPING)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      onUndo();
    } else if (e.key === '[' || e.key === ']') {
      setRadius(e.key === ']' ? radius * SIZE_STEP : radius / SIZE_STEP);
    }
  });

  useEffect(() => {
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const status = running
    ? t('maskEdit.running')
    : dirty
      ? t('maskEdit.unsaved')
      : !maskFresh && strokeCount > 0
        ? t('maskEdit.stale')
        : t('maskEdit.saved', { count: strokeCount });

  return (
    <Group
      gap="xs"
      px="sm"
      py={4}
      wrap="nowrap"
      style={{ borderTop: '1px solid var(--mantine-color-default-border)' }}
    >
      <SegmentedControl
        size="xs"
        value={tool}
        onChange={(v) => setTool(v as MaskStrokeLabel)}
        aria-label={t('maskEdit.tool')}
        data={(
          [
            ['sky', IconCloud],
            ['ground', IconMountain],
            ['erase', IconEraser],
          ] as const
        ).map(([value, Icon]) => ({
          value,
          label: (
            <Group gap={4} wrap="nowrap">
              <Icon size={14} />
              <span>{t(`maskEdit.tools.${value}`)}</span>
            </Group>
          ),
        }))}
      />
      <Text size="xs" c="dimmed" style={{ whiteSpace: 'nowrap' }}>
        {t('maskEdit.size')}
      </Text>
      <Slider
        w={120}
        size="sm"
        min={MIN_RADIUS}
        max={MAX_RADIUS}
        step={0.001}
        value={radius}
        onChange={setRadius}
        label={(v) => `${(v * 100).toFixed(1)}%`}
        aria-label={t('maskEdit.size')}
      />
      <Tooltip label={`${t('maskEdit.undo')} (Ctrl+Z)`}>
        <ActionIcon
          variant="subtle"
          onClick={onUndo}
          disabled={strokeCount === 0}
          aria-label={t('maskEdit.undo')}
        >
          <IconArrowBackUp size={18} />
        </ActionIcon>
      </Tooltip>
      <Button size="compact-sm" variant="subtle" onClick={onClear} disabled={strokeCount === 0}>
        {t('maskEdit.clear')}
      </Button>
      <Text size="xs" c={dirty ? 'yellow' : 'dimmed'} truncate style={{ flex: 1, minWidth: 0 }}>
        {status} · {t('maskEdit.hint')}
      </Text>
      <Button size="compact-sm" variant="default" onClick={onDiscard} disabled={!dirty || saving}>
        {t('maskEdit.discard')}
      </Button>
      <Tooltip label={t('maskEdit.waitForJob')} disabled={!running}>
        <Button size="compact-sm" onClick={onApply} disabled={!dirty || running} loading={saving}>
          {t('maskEdit.apply')}
        </Button>
      </Tooltip>
    </Group>
  );
}
