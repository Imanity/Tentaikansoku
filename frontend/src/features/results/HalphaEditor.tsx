import {
  Anchor,
  Badge,
  Button,
  Center,
  Group,
  Loader,
  NumberInput,
  ScrollArea,
  SegmentedControl,
  Slider,
  Stack,
  Switch,
  Text,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { type ReactNode, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { asStrokesInfo, useHalpha, useRunJob, useSetHalpha } from '@/api/queries';
import { withToken } from '@/api/token';
import type { HalphaSettings, ResultsInfo } from '@/api/types';
import { FilePickerModal } from '@/features/fs/FilePickerModal';
import { MaskStrokeLayer } from '@/features/frames/MaskStrokeLayer';
import { useEventStore } from '@/stores/eventStore';
import { useHalphaEditStore, visibleStrokes } from '@/stores/maskEditStore';
import { errorMessage } from '@/i18n';
import { HalphaPreview } from './HalphaPreview';
import classes from './MeteorRefinementEditor.module.css';

interface Props {
  projectId: string;
  results: ResultsInfo;
  onClose: () => void;
  children: (overlay?: ReactNode) => ReactNode;
}
const EMPTY: NonNullable<HalphaSettings['exclusions']> = [];

export function HalphaEditor({ projectId, results, onClose, children }: Props) {
  const { t } = useTranslation();
  const info = useHalpha(projectId);
  const save = useSetHalpha(projectId);
  const run = useRunJob(projectId);
  const store = useHalphaEditStore();
  const activeJob = useEventStore((s) => s.activeJob);
  const [draft, setDraft] = useState<HalphaSettings | null>(null);
  const [picking, setPicking] = useState(false);
  const [painting, setPainting] = useState(false);
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    useHalphaEditStore.getState().discard();
    return () => useHalphaEditStore.getState().discard();
  }, [projectId]);
  const server: HalphaSettings = {
    ...info.data?.settings,
    exclusions: asStrokesInfo({ strokes: info.data?.settings.exclusions ?? EMPTY }).strokes,
  };
  const current = draft ?? server;
  const normalized = asStrokesInfo({ strokes: current.exclusions ?? EMPTY }).strokes;
  const strokes = visibleStrokes(store.draft, normalized);
  const value: HalphaSettings = { ...current, exclusions: [...strokes] };
  // 请求 / 响应的笔迹字段顺序可能不同；按语义比较，不能把已保存笔迹误判为草稿。
  const identity = (settings: HalphaSettings) =>
    JSON.stringify([
      settings.enabled ?? false,
      settings.strength ?? 0.35,
      settings.directory ?? null,
      settings.clear_above ?? 0.65,
      (settings.exclusions ?? []).map((stroke) => [stroke.label, stroke.radius, stroke.points]),
    ]);
  const dirty = identity(value) !== identity(server);
  const busy = activeJob !== null || saving;
  const loaded = Boolean(info.data);
  const change = (update: Partial<HalphaSettings>) => setDraft({ ...value, ...update });
  const apply = async () => {
    if (!loaded || busy) return;
    setSaving(true);
    try {
      await save.mutateAsync(value);
      await run.mutateAsync({ target: 'export' });
      setDraft(null);
      store.discard();
      setPainting(false);
    } catch (error) {
      notifications.show({ color: 'red', message: errorMessage(t, error) });
    } finally {
      setSaving(false);
    }
  };
  const overlay =
    painting && !busy ? (
      <MaskStrokeLayer
        strokes={strokes}
        tool={store.tool}
        radius={store.radius}
        onStroke={(stroke) => store.add(stroke, normalized)}
      />
    ) : undefined;
  return (
    <Group gap={0} h="100%" align="stretch" wrap="nowrap">
      <div className={classes.viewer}>{children(overlay)}</div>
      <Stack className={classes.panel} p="sm" gap="xs" aria-label={t('halpha.title')}>
        <Group justify="space-between">
          <Text fw={600} size="sm">
            {t('halpha.title')}
          </Text>
          <Badge size="xs" color={dirty ? 'yellow' : 'gray'}>
            {t(dirty ? 'refine.draft' : 'refine.saved')}
          </Badge>
        </Group>
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Stack gap="sm">
            <Text size="xs" c="dimmed">
              {t('halpha.hint')}
            </Text>
            {info.isError ? (
              <Text c="red" role="alert">
                {errorMessage(t, info.error)}
              </Text>
            ) : !loaded ? (
              <Center>
                <Loader size="xs" />
              </Center>
            ) : null}
            {loaded && !info.data?.available && (
              <Text c="yellow" size="xs">
                {t('halpha.dependencies')}
              </Text>
            )}
            <Switch
              label={t('halpha.enabled')}
              checked={current.enabled ?? false}
              disabled={!loaded || busy}
              onChange={(e) => change({ enabled: e.currentTarget.checked })}
            />
            <NumberInput
              label={t('halpha.strength')}
              min={0}
              max={1}
              step={0.05}
              value={current.strength ?? 0.35}
              disabled={!loaded || busy}
              onChange={(v) => typeof v === 'number' && change({ strength: v })}
            />
            <NumberInput
              label={t('halpha.clearAbove')}
              description={t('halpha.clearHint')}
              min={0}
              max={100}
              step={5}
              value={Math.round((current.clear_above ?? 0.65) * 100)}
              disabled={!loaded || busy}
              onChange={(v) => typeof v === 'number' && change({ clear_above: v / 100 })}
              suffix="%"
            />
            <Button size="xs" variant="default" disabled={busy} onClick={() => setPicking(true)}>
              {t(current.directory ? 'halpha.changeSource' : 'halpha.selectSource')}
            </Button>
            {current.directory && (
              <Text size="xs" c="dimmed">
                {t('halpha.sourceSelected')}
              </Text>
            )}
            <Anchor size="xs" href={info.data?.source_url} target="_blank" rel="noreferrer">
              {info.data?.source ?? t('halpha.source')}
            </Anchor>
            <Text size="xs" c="dimmed">
              {t('halpha.sourceHint')}
            </Text>
            <Anchor size="xs" href={info.data?.license_url} target="_blank" rel="noreferrer">
              {t('halpha.license')}
            </Anchor>
            {info.data?.validation_rms_px != null && (
              <Text size="xs">
                {t('halpha.quality', {
                  count: info.data.matches ?? 0,
                  rms: info.data.validation_rms_px.toFixed(2),
                  p95: info.data.validation_p95_px?.toFixed(2) ?? '—',
                })}
              </Text>
            )}
            <Switch
              label={t('halpha.paint')}
              checked={painting}
              disabled={busy}
              onChange={(e) => setPainting(e.currentTarget.checked)}
            />
            {painting && (
              <>
                <SegmentedControl
                  size="xs"
                  value={store.tool}
                  onChange={(v) => store.setTool(v === 'erase' ? 'erase' : 'exclude')}
                  data={[
                    { value: 'exclude', label: t('exclusionEdit.tools.exclude') },
                    { value: 'erase', label: t('exclusionEdit.tools.erase') },
                  ]}
                />
                <Text size="xs">{t('maskEdit.size')}</Text>
                <Slider
                  min={0.002}
                  max={0.08}
                  step={0.001}
                  value={store.radius}
                  onChange={store.setRadius}
                  aria-label={t('maskEdit.size')}
                  label={(v) => `${(v * 100).toFixed(1)}%`}
                />
                <Text size="xs" c="dimmed">
                  {t('maskEdit.hint')}
                </Text>
              </>
            )}
            <Group gap="xs">
              <Button
                size="compact-xs"
                variant="default"
                disabled={busy || strokes.length === 0}
                onClick={() => store.undo(normalized)}
              >
                {t('maskEdit.undo')}
              </Button>
              <Button
                size="compact-xs"
                variant="subtle"
                disabled={busy || strokes.length === 0}
                onClick={store.clear}
              >
                {t('maskEdit.clear')}
              </Button>
            </Group>
            <Text size="xs" c="dimmed">
              {t('halpha.strokeCount', { count: strokes.length })}
            </Text>
            <HalphaPreview
              projectId={projectId}
              request={{ settings: value, expected_key: results.image?.key ?? '' }}
              disabled={!loaded || busy || !results.image?.fresh}
            />
            {(results.exports ?? [])
              .filter((file) => file.name.startsWith('halpha_'))
              .map((file) => (
                <Button
                  key={file.name}
                  size="compact-xs"
                  component="a"
                  href={withToken(file.url)}
                  download={file.name}
                  disabled={!results.exports_fresh || busy}
                  variant="default"
                >
                  {t(file.format === 'metadata' ? 'halpha.exportSource' : 'halpha.exportLayer')}
                </Button>
              ))}
          </Stack>
        </ScrollArea>
        <Button
          size="xs"
          onClick={() => void apply()}
          loading={saving}
          disabled={!loaded || busy || !dirty}
        >
          {t('halpha.apply')}
        </Button>
        <Group grow gap="xs">
          <Button
            size="xs"
            variant="default"
            disabled={busy || !dirty}
            onClick={() => {
              setDraft(null);
              store.discard();
            }}
          >
            {t('maskEdit.discard')}
          </Button>
          <Button size="xs" variant="subtle" onClick={onClose} disabled={saving}>
            {t('halpha.close')}
          </Button>
        </Group>
      </Stack>
      <FilePickerModal
        opened={picking}
        onClose={() => setPicking(false)}
        mode="directory"
        onPick={(directory) => {
          change({ directory });
          setPicking(false);
        }}
      />
    </Group>
  );
}
