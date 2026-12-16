import {
  ActionIcon,
  Badge,
  Button,
  Center,
  Group,
  SegmentedControl,
  Stack,
  Text,
  Tooltip,
} from '@mantine/core';
import {
  IconArrowsLeftRight,
  IconDownload,
  IconFocusCentered,
  IconStack2,
  IconZoomIn,
  IconZoomOut,
} from '@tabler/icons-react';
import { type ReactNode, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useFrames, usePanorama, useResults } from '@/api/queries';
import { withToken } from '@/api/token';
import { DeepZoomImage, type ViewerApi } from '@/features/viewer/DeepZoomImage';
import { formatBytes } from '@/lib/format';
import { useEventStore } from '@/stores/eventStore';

import { CompareLayer } from './CompareLayer';
import { MeteorRefinementEditor } from './MeteorRefinementEditor';
import { HalphaEditor } from './HalphaEditor';
import { PanoramaEditor } from './PanoramaEditor';

interface ResultViewProps {
  projectId: string;
  /** 天空堆栈步骤：运行中时显示它的渐进预览。 */
  stackStepId: string | null;
}

/** 中央「堆栈结果」视图：全分辨率 DZI 查看、前后对比、导出文件下载；堆栈运行中显示渐进预览。 */
export default function ResultView({ projectId, stackStepId }: ResultViewProps) {
  const { t } = useTranslation();
  const results = useResults(projectId);
  const frames = useFrames(projectId);
  const panorama = usePanorama(projectId);
  const apiRef = useRef<ViewerApi | null>(null);
  const [layerName, setLayerName] = useState<string | null>(null);
  const [compare, setCompare] = useState(false);
  const [editing, setEditing] = useState<'meteors' | 'halpha' | 'panorama' | null>(null);
  const layers = results.data?.layers ?? [];
  const exportsFresh = results.data?.exports_fresh ?? false;
  const image = layers.find((l) => l.layer === layerName) ?? results.data?.image;
  const exports = (results.data?.exports ?? []).filter((file) => !file.name.startsWith('halpha_'));
  const reference = frames.data?.frames.find((f) => f.id === frames.data?.aligned_reference);
  // 前后对比用基准单帧：只有输出为原相机画幅时几何才一致
  const native = panorama.data?.native ?? true;
  const beforeUrl = reference?.view_url && native ? withToken(reference.view_url) : null;

  const activeJob = useEventStore((s) => s.activeJob);
  const live = useEventStore((s) => (stackStepId ? s.liveStatus[stackStepId] : undefined));
  const progress = useEventStore((s) =>
    stackStepId ? s.previews[stackStepId]?.progress : undefined,
  );
  const framesDone = useEventStore((s) =>
    stackStepId ? s.metrics[stackStepId]?.progress_frames : undefined,
  );
  const framesTotal = useEventStore((s) =>
    stackStepId ? s.metrics[stackStepId]?.progress_total : undefined,
  );
  const progressive =
    activeJob !== null &&
    progress !== undefined &&
    progress.seq > (activeJob.startSeq ?? 0) &&
    (live === 'running' || live === 'done');

  if (progressive) {
    return (
      <Stack h="100%" gap={0}>
        <Group px="sm" py={6} gap="xs" wrap="nowrap">
          <Badge size="sm" variant="light">
            {t('result.progressive')}
          </Badge>
          <Text size="xs" c="dimmed">
            {t('result.progressiveFrames', { done: framesDone ?? 0, total: framesTotal ?? 0 })}
          </Text>
        </Group>
        <Center style={{ flex: 1, minHeight: 0 }} p="xs">
          <img
            src={withToken(`${progress.url}?v=${progress.seq}`)}
            alt={t('result.progressive')}
            style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
          />
        </Center>
      </Stack>
    );
  }

  if (!image) {
    return (
      <Center h="100%">
        <Stack align="center" gap="xs">
          <IconStack2 size={48} stroke={1} color="var(--mantine-color-dimmed)" />
          <Text c="dimmed" size="sm">
            {t('result.empty')}
          </Text>
        </Stack>
      </Center>
    );
  }

  const viewer = (overlay?: ReactNode) => (
    <DeepZoomImage
      url={withToken(image.dzi_url)}
      source="dzi"
      fullWidth={image.width}
      apiRef={apiRef}
      label={t('result.title')}
    >
      {compare && beforeUrl && !editing && <CompareLayer beforeUrl={beforeUrl} />}
      {overlay}
    </DeepZoomImage>
  );
  return (
    <Stack h="100%" gap={0}>
      <Group justify="space-between" wrap="nowrap" px="sm" py={6} gap="xs">
        <Group gap={6} wrap="nowrap">
          {layers.length > 1 ? (
            <SegmentedControl
              size="xs"
              value={image.layer}
              disabled={editing !== null}
              onChange={(v) => {
                setLayerName(v);
                (document.activeElement as HTMLElement | null)?.blur();
              }}
              data={layers.map((l) => ({ value: l.layer, label: t(`result.layers.${l.layer}`) }))}
            />
          ) : (
            <Text size="sm" fw={600}>
              {t(`result.layers.${image.layer}`)}
            </Text>
          )}
          <Text size="xs" c="dimmed">
            {image.width} × {image.height}
          </Text>
          {!image.fresh && (
            <Badge size="xs" color="yellow" variant="light">
              {t('result.stale')}
            </Badge>
          )}
        </Group>
        <Group gap={4} wrap="nowrap">
          {image.layer === 'compose' && !editing && (
            <Button size="compact-xs" variant="light" onClick={() => setEditing('panorama')}>
              {t('panorama.title')}
            </Button>
          )}
          {image.layer === 'compose' && !editing && results.data?.meteors_fresh && (
            <Button size="compact-xs" variant="light" onClick={() => setEditing('meteors')}>
              {t('refine.title')}
            </Button>
          )}
          {image.layer === 'compose' && !editing && (
            <Button size="compact-xs" variant="light" onClick={() => setEditing('halpha')}>
              {t('halpha.title')}
            </Button>
          )}
          <Tooltip label={t('frame.zoomOut')}>
            <ActionIcon
              variant="subtle"
              onClick={() => apiRef.current?.zoomBy(1 / 1.6)}
              aria-label={t('frame.zoomOut')}
            >
              <IconZoomOut size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={t('frame.zoomIn')}>
            <ActionIcon
              variant="subtle"
              onClick={() => apiRef.current?.zoomBy(1.6)}
              aria-label={t('frame.zoomIn')}
            >
              <IconZoomIn size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={t('frame.fit')}>
            <ActionIcon
              variant="subtle"
              onClick={() => apiRef.current?.home()}
              aria-label={t('frame.fit')}
            >
              <IconFocusCentered size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={t('result.compareHint')}>
            <ActionIcon
              variant={compare ? 'light' : 'subtle'}
              onClick={() => setCompare(!compare)}
              aria-label={t('result.compare')}
              aria-pressed={compare}
              disabled={!beforeUrl || editing !== null}
            >
              <IconArrowsLeftRight size={18} />
            </ActionIcon>
          </Tooltip>
          {exports.map((file) => (
            <Button
              key={file.name}
              component="a"
              href={withToken(file.url)}
              download={file.name}
              size="compact-sm"
              variant="default"
              leftSection={<IconDownload size={14} />}
              title={`${file.name} · ${formatBytes(file.size)}`}
              disabled={!exportsFresh || activeJob !== null}
            >
              {t(`result.formats.${file.format}`, { defaultValue: file.name })}
            </Button>
          ))}
        </Group>
      </Group>
      <div style={{ flex: 1, minHeight: 0 }}>
        {editing === 'panorama' ? (
          <PanoramaEditor projectId={projectId} onClose={() => setEditing(null)} />
        ) : editing === 'meteors' && image.layer === 'compose' && results.data ? (
          <MeteorRefinementEditor
            projectId={projectId}
            results={results.data}
            onClose={() => setEditing(null)}
            onLocate={(m) => apiRef.current?.focusRegion(m)}
          >
            {viewer}
          </MeteorRefinementEditor>
        ) : editing === 'halpha' && image.layer === 'compose' && results.data ? (
          <HalphaEditor
            projectId={projectId}
            results={results.data}
            onClose={() => setEditing(null)}
          >
            {viewer}
          </HalphaEditor>
        ) : (
          viewer()
        )}
      </div>
      <Text size="xs" c="dimmed" px="sm" py={4}>
        {t('result.hint')}
      </Text>
    </Stack>
  );
}
