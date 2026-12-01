import { ActionIcon, Button, Group, SegmentedControl, Slider, Text, Tooltip } from '@mantine/core';
import { IconArrowBackUp } from '@tabler/icons-react';
import { type ComponentType, useEffect, useEffectEvent } from 'react';
import { useTranslation } from 'react-i18next';

import type { StrokeEditHook } from '@/stores/maskEditStore';

import { MAX_RADIUS, MIN_RADIUS } from './maskStrokes';

const TYPING = 'input:not([type="radio"]):not([type="checkbox"]), textarea, select';
const SIZE_STEP = 1.25;

export type ToolOption<L extends string> = readonly [L, ComponentType<{ size?: number }>];

interface StrokeToolbarProps<L extends string> {
  useStore: StrokeEditHook<L>;
  tools: readonly ToolOption<L>[];
  toolLabel: (tool: L) => string;
  /** 状态文字（已保存几笔、未保存、正在运行……）。 */
  status: string;
  applyLabel: string;
  strokeCount: number;
  dirty: boolean;
  saving: boolean;
  running: boolean;
  onUndo: () => void;
  onClear: () => void;
  onDiscard: () => void;
  onApply: () => void;
}

/** 笔刷工具栏（蒙版修正与梯度排除区域共用）：工具、笔刷大小、撤销、清除、放弃与应用。 */
export function StrokeToolbar<L extends string>({
  useStore,
  tools,
  toolLabel,
  status,
  applyLabel,
  strokeCount,
  dirty,
  saving,
  running,
  onUndo,
  onClear,
  onDiscard,
  onApply,
}: StrokeToolbarProps<L>) {
  const { t } = useTranslation();
  const tool = useStore((s) => s.tool);
  const radius = useStore((s) => s.radius);
  const setTool = useStore((s) => s.setTool);
  const setRadius = useStore((s) => s.setRadius);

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
        onChange={(v) => {
          const picked = tools.find(([value]) => value === v);
          if (picked) setTool(picked[0]);
        }}
        aria-label={t('maskEdit.tool')}
        data={tools.map(([value, Icon]) => ({
          value,
          label: (
            <Group gap={4} wrap="nowrap">
              <Icon size={14} />
              <span>{toolLabel(value)}</span>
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
          {applyLabel}
        </Button>
      </Tooltip>
    </Group>
  );
}
