import { Button, Center, Group, SegmentedControl, Stack, Text } from '@mantine/core';
import { IconBrush, IconPhoto } from '@tabler/icons-react';
import { lazy, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { withToken } from '@/api/token';
import type { StepInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { useExclusionEditStore } from '@/stores/maskEditStore';

// 用到 OpenSeadragon：按需加载，不进主包
const ExclusionEditor = lazy(() => import('@/features/gradient/ExclusionEditor'));

interface PreviewViewerProps {
  step: StepInfo | undefined;
  projectId?: string;
  /** 有任务在运行：此时不能应用排除区域。 */
  running?: boolean;
}

interface PreviewSource {
  name: string;
  url: string;
}

/** 预览图查看（M0：适应窗口显示；M1 换成 OpenSeadragon 大图查看器）。 */
export function PreviewViewer({ step, projectId, running = false }: PreviewViewerProps) {
  const { t } = useTranslation();
  const live = useEventStore((s) => (step ? s.previews[step.id] : undefined));
  const [chosen, setChosen] = useState<string | null>(null);
  const editing = useExclusionEditStore((s) => s.active);
  const setEditing = useExclusionEditStore((s) => s.setActive);

  // 实时预览（带 seq 防缓存）优先于概要中的预览
  const byName = new Map<string, PreviewSource>();
  for (const p of step?.previews ?? []) byName.set(p.name, { name: p.name, url: p.url });
  for (const p of Object.values(live ?? {})) {
    byName.set(p.name, { name: p.name, url: `${p.url}?v=${p.seq}` });
  }
  const sources = [...byName.values()];
  const current = sources.find((s) => s.name === chosen) ?? sources.at(-1);

  if (!current) {
    return (
      <Center h="100%">
        <Stack align="center" gap="xs">
          <IconPhoto size={48} stroke={1} color="var(--mantine-color-dimmed)" />
          <Text c="dimmed" size="sm">
            {t('viewer.empty')}
          </Text>
        </Stack>
      </Center>
    );
  }

  // 梯度去除：在取样预览上画排除区域
  const samples = step?.operator === 'gradient_remove' ? byName.get('samples') : undefined;
  const editToggle = samples && projectId && (
    <Button
      size="compact-xs"
      variant={editing ? 'filled' : 'default'}
      leftSection={<IconBrush size={14} />}
      onClick={() => setEditing(!editing)}
      aria-pressed={editing}
    >
      {t('exclusionEdit.edit')}
    </Button>
  );

  if (editing && samples && projectId && step) {
    return (
      <Stack h="100%" gap={0}>
        <Group justify="center" p={4}>
          {editToggle}
        </Group>
        <div style={{ flex: 1, minHeight: 0 }}>
          <ExclusionEditor
            projectId={projectId}
            stepId={step.id}
            running={running}
            imageUrl={samples.url}
            label={`${step.title} ${t('previews.samples')}`}
          />
        </div>
      </Stack>
    );
  }

  return (
    <Stack h="100%" gap="xs" p="xs">
      {(sources.length > 1 || editToggle) && (
        <Group justify="center" gap="xs">
          {sources.length > 1 && (
            <SegmentedControl
              size="xs"
              data={sources.map((s) => ({
                value: s.name,
                label: t(`previews.${s.name}`, { defaultValue: s.name }),
              }))}
              value={current.name}
              onChange={setChosen}
            />
          )}
          {editToggle}
        </Group>
      )}
      <Center style={{ flex: 1, minHeight: 0 }}>
        <img
          src={withToken(current.url)}
          alt={`${step?.title ?? ''} ${t(`previews.${current.name}`, { defaultValue: current.name })}`}
          style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
        />
      </Center>
    </Stack>
  );
}
