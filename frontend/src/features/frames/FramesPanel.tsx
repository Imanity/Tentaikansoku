import {
  Alert,
  Badge,
  Button,
  Group,
  Loader,
  Stack,
  Switch,
  Text,
  Tooltip,
  UnstyledButton,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import {
  IconAlertTriangle,
  IconCircleX,
  IconEyeOff,
  IconFolderOpen,
  IconPhoto,
  IconMountain,
  IconStar,
  IconStarFilled,
} from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useSetSources, useSources } from '@/api/queries';
import { withToken } from '@/api/token';
import type { FrameEntry, FrameList, StepInfo } from '@/api/types';
import { FilePickerModal } from '@/features/fs/FilePickerModal';

import { CalibrationButton } from './CalibrationButton';
import { errorMessage } from '@/i18n';
import { formatBytes } from '@/lib/format';
import { readLocal, writeLocal } from '@/lib/storage';
import { useEventStore } from '@/stores/eventStore';

import classes from './FramesPanel.module.css';
import { effectiveReference, flagLabels } from './frameModel';

const PREFER_RAW_KEY = 'tks.sources.preferRaw';

interface FramesPanelProps {
  projectId: string;
  frames: FrameList | undefined;
  loading: boolean;
  selected: string | null;
  onSelect: (frameId: string) => void;
  running: boolean;
  steps?: StepInfo[];
}

/** 左栏：源文件夹 + 帧缩略图网格（状态角标：剔除 / 基准帧 / 可疑）。 */
export function FramesPanel({
  projectId,
  frames,
  loading,
  selected,
  onSelect,
  running,
  steps = [],
}: FramesPanelProps) {
  const { t } = useTranslation();
  const sources = useSources(projectId);
  const setSources = useSetSources(projectId);
  const metrics = useEventStore((s) => s.metrics);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [preferRaw, setPreferRaw] = useState(() => readLocal(PREFER_RAW_KEY) !== 'false');

  const chooseFolder = (path: string) => {
    setPickerOpen(false);
    setSources.mutate(
      { paths: [path], prefer_raw: preferRaw },
      {
        onSuccess: (info) => {
          if (info.files.length === 0) {
            notifications.show({ color: 'yellow', message: t('frames.noneAdded') });
            return;
          }
          notifications.show({ message: t('frames.added', { count: info.files.length }) });
        },
        onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
      },
    );
  };

  const list = frames?.frames ?? [];
  const reference = frames ? effectiveReference(frames) : null;
  const groundSet = new Set(frames?.ground_frames ?? []);
  const used = list.filter((f) => !f.excluded).length;
  const hasSources = (sources.data?.files.length ?? 0) > 0;

  return (
    <Stack gap="xs" h="100%">
      <Group justify="space-between" wrap="nowrap">
        <Text size="sm" fw={600}>
          {t('frames.title')}
        </Text>
        {list.length > 0 && (
          <Text size="xs" c="dimmed">
            {t('frames.used', { used, total: list.length })}
          </Text>
        )}
      </Group>

      {steps.map((step) => {
        const count = metrics[step.id]?.frames_stacked;
        const key = step.operator === 'stack_sky' ? 'frames.stackedSky' : 'frames.stackedGround';
        return (step.operator === 'stack_sky' || step.operator === 'stack_ground') &&
          (step.status === 'done' || step.status === 'cached') &&
          count !== undefined ? (
          <Text key={step.id} size="xs" c="dimmed">
            {t(key, { count })}
          </Text>
        ) : null;
      })}

      {hasSources ? (
        <Group gap={6} wrap="nowrap" justify="space-between">
          <Text size="xs" c="dimmed" truncate>
            {t('frames.sourcesSummary', {
              count: sources.data?.files.length ?? 0,
              size: formatBytes(sources.data?.total_size ?? 0),
            })}
          </Text>
          <Group gap={0} wrap="nowrap">
            <CalibrationButton projectId={projectId} running={running} />
            <Button
              size="compact-xs"
              variant="subtle"
              onClick={() => setPickerOpen(true)}
              disabled={running}
            >
              {t('frames.changeFolder')}
            </Button>
          </Group>
        </Group>
      ) : (
        <Stack align="center" gap={6} py="md">
          <IconPhoto size={32} stroke={1} color="var(--mantine-color-dimmed)" />
          <Text size="sm">{t('frames.empty')}</Text>
          <Text size="xs" c="dimmed" ta="center">
            {t('frames.emptyHint')}
          </Text>
          <Button
            size="xs"
            leftSection={<IconFolderOpen size={14} />}
            onClick={() => setPickerOpen(true)}
            loading={setSources.isPending}
          >
            {t('frames.chooseFolder')}
          </Button>
          <Switch
            size="xs"
            label={t('frames.preferRaw')}
            checked={preferRaw}
            onChange={(e) => {
              const value = e.currentTarget.checked;
              setPreferRaw(value);
              writeLocal(PREFER_RAW_KEY, String(value));
            }}
          />
        </Stack>
      )}

      {frames && list.length > 0 && !frames.ingested && (
        <Alert color="yellow" p={6} title={null}>
          <Text size="xs">{t('frames.stale')}</Text>
        </Alert>
      )}
      {hasSources && list.length === 0 && !loading && !running && (
        <Text size="xs" c="dimmed" ta="center">
          {t('frames.notIngested')}
        </Text>
      )}
      {loading && <Loader size="xs" mx="auto" />}
      {frames && frames.skipped.length > 0 && (
        <Tooltip
          multiline
          w={280}
          label={frames.skipped
            .slice(0, 8)
            .map((s) => `${s.path.split(/[\\/]/).at(-1) ?? s.path}：${s.reason}`)
            .join('\n')}
        >
          <Badge color="gray" variant="light" size="sm">
            {t('frames.skipped', { count: frames.skipped.length })}
          </Badge>
        </Tooltip>
      )}

      <div className={classes.grid} role="listbox" aria-label={t('frames.title')}>
        {list.map((frame) => (
          <FrameTile
            key={frame.id}
            frame={frame}
            selected={frame.id === selected}
            reference={reference}
            ground={groundSet.has(frame.id)}
            onSelect={onSelect}
          />
        ))}
      </div>

      <FilePickerModal
        opened={pickerOpen}
        onClose={() => setPickerOpen(false)}
        mode="directory"
        onPick={chooseFolder}
      />
    </Stack>
  );
}

interface FrameTileProps {
  frame: FrameEntry;
  selected: boolean;
  reference: { id: string; manual: boolean } | null;
  ground?: boolean;
  onSelect: (frameId: string) => void;
}

export function FrameTile({
  frame,
  selected,
  reference,
  ground = false,
  onSelect,
}: FrameTileProps) {
  const { t } = useTranslation();
  const flags = frame.quality?.flags ?? [];
  const isRef = reference?.id === frame.id;
  return (
    <UnstyledButton
      className={classes.tile}
      data-selected={selected || undefined}
      data-excluded={frame.excluded || undefined}
      onClick={() => onSelect(frame.id)}
      role="option"
      aria-selected={selected}
      aria-label={frame.name}
      title={frame.name}
    >
      {frame.thumbnail_url ? (
        <img
          className={classes.thumb}
          src={withToken(frame.thumbnail_url)}
          alt=""
          loading="lazy"
          draggable={false}
        />
      ) : (
        <div className={classes.thumb} />
      )}
      <span className={classes.index}>{frame.index + 1}</span>
      <span className={classes.badges}>
        {isRef &&
          (reference.manual ? (
            <IconStarFilled
              size={14}
              color="var(--mantine-color-yellow-4)"
              aria-label={t('frames.reference')}
            />
          ) : (
            <IconStar
              size={14}
              color="var(--mantine-color-yellow-4)"
              aria-label={t('frames.recommended')}
            />
          ))}
        {ground && (
          <IconMountain
            size={14}
            color="var(--mantine-color-teal-4)"
            aria-label={t('frames.ground')}
          />
        )}
        {frame.excluded && <IconEyeOff size={14} aria-label={t('frames.excluded')} />}
        {frame.alignment?.status === 'failed' && (
          <Tooltip label={`${t('frames.alignFailed')}：${frame.alignment.reason ?? ''}`}>
            <IconCircleX
              size={14}
              color="var(--mantine-color-red-5)"
              aria-label={t('frames.alignFailed')}
            />
          </Tooltip>
        )}
        {flags.length > 0 && (
          <Tooltip label={flagLabels(t, flags)}>
            <IconAlertTriangle
              size={14}
              color="var(--mantine-color-orange-5)"
              aria-label={flagLabels(t, flags)}
            />
          </Tooltip>
        )}
      </span>
    </UnstyledButton>
  );
}
