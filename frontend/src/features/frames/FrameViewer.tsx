import { ActionIcon, Badge, Button, Center, Group, Stack, Text, Tooltip } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import {
  IconBrush,
  IconChevronLeft,
  IconChevronRight,
  IconEye,
  IconEyeOff,
  IconFocusCentered,
  IconMountain,
  IconPhoto,
  IconSparkles,
  IconStar,
  IconStarFilled,
  IconZoomIn,
  IconZoomOut,
} from '@tabler/icons-react';
import { useRef } from 'react';
import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';

import { useMaskStrokes, useRunJob, useSetMaskStrokes, useStars } from '@/api/queries';
import { withToken } from '@/api/token';
import type { FrameEntry, FrameList, MaskStroke } from '@/api/types';
import { DeepZoomImage, type ViewerApi } from '@/features/viewer/DeepZoomImage';
import { errorMessage } from '@/i18n';
import { formatCaptureTime, formatExposure, formatNumber } from '@/lib/format';
import { isDirty, useMaskEditStore, visibleStrokes } from '@/stores/maskEditStore';

import { effectiveReference, flagLabels, toggleExcluded, toggleReference } from './frameModel';
import { MaskEditToolbar } from './MaskEditToolbar';
import { MaskStrokeLayer } from './MaskStrokeLayer';

const NO_STROKES: readonly MaskStroke[] = [];

interface FrameViewerProps {
  projectId: string;
  /** 有任务在运行：此时不能应用笔刷（应用后要重新运行天地分离）。 */
  running: boolean;
  list: FrameList;
  frame: FrameEntry | undefined;
  onNavigate: (step: number) => void;
  showStars: boolean;
  onToggleStars: () => void;
  showMask: boolean;
  onToggleMask: () => void;
  /** 修改剔除 / 基准帧（由 useFrameShortcuts 提供，与快捷键共用）。 */
  onSelectionChange: (selection: FrameList['selection']) => void;
  onToggleGround: (frameId: string) => void;
}

/** 中央「帧」视图：工具栏（拍摄信息、质量、剔除 / 基准帧）+ 大图查看器。 */
export default function FrameViewer({
  projectId,
  running,
  list,
  frame,
  onNavigate,
  showStars,
  onToggleStars,
  showMask,
  onToggleMask,
  onSelectionChange: update,
  onToggleGround,
}: FrameViewerProps) {
  const { t } = useTranslation();
  const apiRef = useRef<ViewerApi | null>(null);
  const stars = useStars(showStars && frame?.stars_url ? frame.stars_url : null);
  const reference = effectiveReference(list);
  const editor = useMaskEditor(projectId);
  const editing = editor.active && Boolean(frame?.view_url);

  if (!frame) {
    return (
      <Center h="100%">
        <Text c="dimmed" size="sm">
          {t('frame.noFrame')}
        </Text>
      </Center>
    );
  }

  const meta = frame.metadata;
  const quality = frame.quality;
  const isManualRef = list.selection.reference === frame.id;
  const isRef = reference?.id === frame.id;
  const isGround = (list.ground_frames ?? []).includes(frame.id);
  const facts = [
    meta.captured_local ? formatCaptureTime(meta.captured_local) : null,
    meta.exposure_s ? formatExposure(meta.exposure_s) : null,
    meta.iso ? `ISO ${meta.iso}` : null,
    meta.f_number ? `f/${formatNumber(meta.f_number)}` : null,
    meta.focal_length_mm ? `${formatNumber(meta.focal_length_mm)}mm` : null,
  ].filter(Boolean);

  return (
    <Stack h="100%" gap={0}>
      <Group justify="space-between" wrap="nowrap" px="sm" py={6} gap="xs">
        <Stack gap={0} style={{ minWidth: 0 }}>
          <Group gap={6} wrap="nowrap">
            <Text size="sm" fw={600} truncate>
              {frame.index + 1}. {frame.name}
            </Text>
            {isRef && (
              <Badge size="xs" color="yellow" variant={isManualRef ? 'filled' : 'light'}>
                {isManualRef ? t('frames.reference') : t('frames.recommended')}
              </Badge>
            )}
            {frame.excluded && (
              <Badge size="xs" color="gray">
                {t('frames.excluded')}
              </Badge>
            )}
            {quality?.flags.map((flag) => (
              <Badge key={flag} size="xs" color="orange" variant="light">
                {t(`quality.flags.${flag}`)}
              </Badge>
            ))}
          </Group>
          <Text size="xs" c="dimmed" truncate>
            {alignmentText(t, frame)}
            {facts.join(' · ')}
            {quality &&
              ` · ${t('frame.starCount', { count: quality.star_count })}` +
                (quality.fwhm != null ? ` · FWHM ${formatNumber(quality.fwhm)}px` : '')}
          </Text>
        </Stack>

        <Group gap={4} wrap="nowrap">
          <Tooltip label={t('frame.prev')}>
            <ActionIcon
              variant="subtle"
              onClick={() => onNavigate(-1)}
              aria-label={t('frame.prev')}
            >
              <IconChevronLeft size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={t('frame.next')}>
            <ActionIcon variant="subtle" onClick={() => onNavigate(1)} aria-label={t('frame.next')}>
              <IconChevronRight size={18} />
            </ActionIcon>
          </Tooltip>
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
          <Tooltip label={`${t('frame.stars')} (S)`}>
            <ActionIcon
              variant={showStars ? 'light' : 'subtle'}
              onClick={onToggleStars}
              aria-label={t('frame.stars')}
              aria-pressed={showStars}
              disabled={!frame.stars_url}
            >
              <IconSparkles size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={t('maskEdit.edit')}>
            <ActionIcon
              variant={editor.active ? 'filled' : 'subtle'}
              onClick={() => editor.setActive(!editor.active)}
              aria-label={t('maskEdit.edit')}
              aria-pressed={editor.active}
              disabled={!frame.view_url}
            >
              <IconBrush size={18} />
            </ActionIcon>
          </Tooltip>
          <Tooltip label={`${t('frame.mask')} (M)`}>
            <ActionIcon
              variant={showMask ? 'light' : 'subtle'}
              onClick={onToggleMask}
              aria-label={t('frame.mask')}
              aria-pressed={showMask}
              disabled={!list.mask_overlay_url}
            >
              <IconMountain size={18} />
            </ActionIcon>
          </Tooltip>
          <Button
            size="compact-sm"
            variant="default"
            leftSection={frame.excluded ? <IconEye size={14} /> : <IconEyeOff size={14} />}
            onClick={() => update(toggleExcluded(list.selection, frame.id))}
          >
            {frame.excluded ? t('frame.restore') : t('frame.exclude')}
          </Button>
          <Button
            size="compact-sm"
            variant={isManualRef ? 'light' : 'default'}
            color={isManualRef ? 'yellow' : undefined}
            leftSection={isManualRef ? <IconStarFilled size={14} /> : <IconStar size={14} />}
            onClick={() => update(toggleReference(list.selection, frame.id))}
          >
            {isManualRef ? t('frame.clearReference') : t('frame.setReference')}
          </Button>
          <Tooltip label={t('frame.groundHint')} multiline w={280}>
            <Button
              size="compact-sm"
              variant={isGround ? 'light' : 'default'}
              color={isGround ? 'teal' : undefined}
              leftSection={<IconMountain size={14} />}
              onClick={() => onToggleGround(frame.id)}
              aria-pressed={isGround}
            >
              {isGround ? t('frame.clearGround') : t('frame.setGround')}
            </Button>
          </Tooltip>
        </Group>
      </Group>

      {editing && (
        <MaskEditToolbar
          strokeCount={editor.strokes.length}
          dirty={editor.dirty}
          saving={editor.saving}
          running={running}
          maskFresh={list.mask_fresh ?? false}
          onUndo={editor.undo}
          onClear={editor.clear}
          onDiscard={editor.discard}
          onApply={editor.apply}
        />
      )}
      <div style={{ flex: 1, minHeight: 0 }}>
        {frame.view_url ? (
          <DeepZoomImage
            url={withToken(frame.view_url)}
            fullWidth={frame.width}
            stars={showStars ? stars.data : undefined}
            overlayUrl={
              (showMask || editing) && list.mask_overlay_url
                ? withToken(list.mask_overlay_url)
                : undefined
            }
            apiRef={apiRef}
            label={frame.name}
          >
            {editing && (
              <MaskStrokeLayer
                strokes={editor.strokes}
                tool={editor.tool}
                radius={editor.radius}
                onStroke={editor.add}
              />
            )}
          </DeepZoomImage>
        ) : (
          <Center h="100%">
            <Stack align="center" gap="xs">
              {frame.thumbnail_url ? (
                <img
                  src={withToken(frame.thumbnail_url)}
                  alt={frame.name}
                  style={{ maxWidth: '60%', opacity: 0.6 }}
                />
              ) : (
                <IconPhoto size={48} stroke={1} color="var(--mantine-color-dimmed)" />
              )}
              <Text size="xs" c="dimmed">
                {t('frame.noView')}
              </Text>
            </Stack>
          </Center>
        )}
      </div>
      <Text size="xs" c="dimmed" px="sm" py={4}>
        {quality?.flags.length ? `${flagLabels(t, quality.flags)} · ` : ''}
        {t('frame.shortcuts')}
      </Text>
    </Stack>
  );
}

/** 蒙版笔刷编辑：已保存的笔刷来自服务端，未保存的草稿在 maskEditStore。 */
function useMaskEditor(projectId: string) {
  const { t } = useTranslation();
  const store = useMaskEditStore();
  const saved = useMaskStrokes(projectId).data?.strokes ?? NO_STROKES;
  const setStrokes = useSetMaskStrokes(projectId);
  const run = useRunJob(projectId);
  const notify = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  return {
    active: store.active,
    setActive: store.setActive,
    tool: store.tool,
    radius: store.radius,
    strokes: visibleStrokes(store.draft, saved),
    dirty: isDirty(store.draft, saved),
    saving: setStrokes.isPending,
    add: (stroke: MaskStroke) => store.add(stroke, saved),
    undo: () => store.undo(saved),
    clear: store.clear,
    discard: store.discard,
    apply: () => {
      if (store.draft === null || !isDirty(store.draft, saved)) return;
      setStrokes.mutate(store.draft, {
        onSuccess: () => {
          store.discard();
          // 只重算到天地分离，先看修正后的蒙版；下游由「运行」统一更新
          run.mutate({ target: 'segment' }, { onError: notify });
        },
        onError: notify,
      });
    },
  };
}

function alignmentText(t: TFunction, frame: FrameEntry): string {
  const a = frame.alignment;
  if (!a) return '';
  if (a.status === 'reference') return `${t('frame.alignReference')} · `;
  if (a.status === 'failed') return `${t('frames.alignFailed')}（${a.reason ?? ''}） · `;
  if (a.status === 'ok' && a.rms_px != null) {
    return `${t('frame.alignRms', { rms: formatNumber(a.rms_px), matched: a.matched })} · `;
  }
  return '';
}
