import { Center, SegmentedControl, Stack, Text } from '@mantine/core';
import { IconPhoto } from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { withToken } from '@/api/token';
import type { StepInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';

interface PreviewViewerProps {
  step: StepInfo | undefined;
}

interface PreviewSource {
  name: string;
  url: string;
}

/** 预览图查看（M0：适应窗口显示；M1 换成 OpenSeadragon 大图查看器）。 */
export function PreviewViewer({ step }: PreviewViewerProps) {
  const { t } = useTranslation();
  const live = useEventStore((s) => (step ? s.previews[step.id] : undefined));
  const [chosen, setChosen] = useState<string | null>(null);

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

  return (
    <Stack h="100%" gap="xs" p="xs">
      {sources.length > 1 && (
        <SegmentedControl
          size="xs"
          data={sources.map((s) => s.name)}
          value={current.name}
          onChange={setChosen}
          style={{ alignSelf: 'center' }}
        />
      )}
      <Center style={{ flex: 1, minHeight: 0 }}>
        <img
          src={withToken(current.url)}
          alt={`${step?.title ?? ''} ${current.name}`}
          style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
        />
      </Center>
    </Stack>
  );
}
