import {
  Badge,
  Button,
  Center,
  Group,
  Loader,
  NumberInput,
  ScrollArea,
  Stack,
  Switch,
  Text,
  UnstyledButton,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { type ReactNode, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  useMeteorRefinement,
  useMeteors,
  useRunJob,
  useSetMeteorRefinement,
  useSetStepParams,
  useStepParams,
} from '@/api/queries';
import { withToken } from '@/api/token';
import type { MeteorEdit, ResultMeteor, ResultsInfo } from '@/api/types';
import { useViewerOverlay } from '@/features/viewer/viewerOverlay';
import { errorMessage } from '@/i18n';
import { useEventStore } from '@/stores/eventStore';

import classes from './MeteorRefinementEditor.module.css';
import { ResultDraftPreview } from './ResultDraftPreview';

interface Draft {
  edits: Record<string, MeteorEdit>;
  gain: number;
  strength: number;
}

interface Props {
  projectId: string;
  results: ResultsInfo;
  onClose: () => void;
  onLocate: (meteor: ResultMeteor) => void;
  children: (overlay: ReactNode) => ReactNode;
}

/** 精修先作为草稿；显式应用后由后台任务更新结果与导出，不在浏览器中修改成片像素。 */
export function MeteorRefinementEditor({ projectId, results, onClose, onLocate, children }: Props) {
  const { t } = useTranslation();
  const refinement = useMeteorRefinement(projectId);
  const meteors = useMeteors(projectId);
  const paste = useStepParams(projectId, 'paste');
  const stars = useStepParams(projectId, 'stars');
  const save = useSetMeteorRefinement(projectId);
  const setPaste = useSetStepParams(projectId, 'paste');
  const setStars = useSetStepParams(projectId, 'stars');
  const run = useRunJob(projectId);
  const running = useEventStore((s) => s.activeJob !== null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [history, setHistory] = useState<Draft[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [markers, setMarkers] = useState(true);
  const available = results.meteors ?? [];
  const current = available.find((m) => m.candidate === selectedId) ?? available[0];
  const loaded = refinement.data && paste.data && stars.data;
  const server: Draft = {
    edits: refinement.data?.edits ?? {},
    gain: Number(paste.data?.values.gain ?? 1),
    strength: Number(stars.data?.values.strength ?? 0.4),
  };
  const value = draft ?? server;
  const dirty = JSON.stringify(value) !== JSON.stringify(server);
  const busy = running || saving;
  const editable = Boolean(loaded && results.meteors_fresh && !busy);
  const edit = current ? value.edits[current.candidate] : undefined;
  const source = meteors.data?.candidates?.find((c) => c.id === current?.candidate);

  const change = (next: Draft) => {
    setHistory((h) => [...h.slice(-49), value]);
    setDraft(next);
  };
  const changeMeteor = (update: MeteorEdit) => {
    if (!current) return;
    change({ ...value, edits: { ...value.edits, [current.candidate]: { ...edit, ...update } } });
  };
  const select = (meteor: ResultMeteor) => {
    setSelectedId(meteor.candidate);
    onLocate(meteor);
  };
  const apply = async () => {
    if (!editable) return;
    setSaving(true);
    try {
      // 逐次保存；任何请求失败都保留草稿，允许重试，不在失败后启动渲染。
      if (JSON.stringify(value.edits) !== JSON.stringify(server.edits)) {
        await save.mutateAsync({ edits: value.edits });
      }
      if (value.gain !== server.gain) {
        await setPaste.mutateAsync({ ...paste.data?.values, gain: value.gain });
      }
      if (value.strength !== server.strength) {
        await setStars.mutateAsync({ ...stars.data?.values, strength: value.strength });
      }
      await run.mutateAsync({ target: 'export' });
      setDraft(null);
    } catch (error) {
      notifications.show({ color: 'red', message: errorMessage(t, error) });
    } finally {
      setSaving(false);
    }
  };
  const overlay = markers ? (
    <MeteorMarkers
      meteors={available}
      edits={value.edits}
      selected={current?.candidate}
      onSelect={select}
    />
  ) : null;

  return (
    <Group gap={0} h="100%" align="stretch" wrap="nowrap">
      <div className={classes.viewer}>{children(overlay)}</div>
      <Stack className={classes.panel} gap="xs" p="sm" aria-label={t('refine.title')}>
        <Group justify="space-between">
          <Text fw={600} size="sm">
            {t('refine.title')}
          </Text>
          <Badge size="xs" color={dirty ? 'yellow' : 'gray'}>
            {t(dirty ? 'refine.draft' : 'refine.saved')}
          </Badge>
        </Group>
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Stack gap="xs">
            <Text size="xs" c="dimmed">
              {t('refine.hint')}
            </Text>
            {!results.meteors_fresh && (
              <Text size="xs" c="yellow">
                {t('refine.stale')}
              </Text>
            )}
            {refinement.isError || paste.isError || stars.isError ? (
              <Text c="red" size="xs">
                {t('refine.loadError')}
              </Text>
            ) : !loaded ? (
              <Center>
                <Loader size="xs" />
              </Center>
            ) : null}
            <Switch
              label={t('refine.markers')}
              checked={markers}
              onChange={(e) => setMarkers(e.currentTarget.checked)}
            />
            <NumberInput
              label={t('refine.allGain')}
              value={value.gain}
              min={0}
              max={3}
              step={0.1}
              disabled={!editable}
              onChange={(v) => typeof v === 'number' && change({ ...value, gain: v })}
            />
            <NumberInput
              label={t('refine.stars')}
              value={value.strength}
              min={0}
              max={1}
              step={0.05}
              disabled={!editable}
              onChange={(v) => typeof v === 'number' && change({ ...value, strength: v })}
            />
            <Text size="xs" c="dimmed">
              {t('refine.count', { count: available.length })}
            </Text>
            <ScrollArea
              style={{ height: Math.min(140, Math.max(36, available.length * 36)), flexShrink: 0 }}
            >
              <Stack gap={4} role="listbox" aria-label={t('refine.list')}>
                {available.map((m, i) => {
                  const enabled = value.edits[m.candidate]?.enabled !== false;
                  return (
                    <UnstyledButton
                      key={m.candidate}
                      role="option"
                      aria-selected={m.candidate === current?.candidate}
                      className={classes.item}
                      data-selected={m.candidate === current?.candidate || undefined}
                      data-hidden={!enabled || undefined}
                      onClick={() => select(m)}
                    >
                      <Group gap="xs" justify="space-between">
                        <Text size="xs">{t('refine.number', { number: i + 1 })}</Text>
                        <Badge color={enabled ? 'teal' : 'red'} size="xs">
                          {t(enabled ? 'refine.kept' : 'refine.hidden')}
                        </Badge>
                      </Group>
                    </UnstyledButton>
                  );
                })}
              </Stack>
            </ScrollArea>
            {current && (
              <Stack gap="xs">
                {source?.crop_url && (
                  <img
                    className={classes.crop}
                    src={withToken(source.crop_url)}
                    alt={t('refine.crop')}
                  />
                )}
                {source && (
                  <Text size="xs" c="dimmed" truncate>
                    {source.frame_name}
                  </Text>
                )}
                <Switch
                  label={t('refine.keep')}
                  checked={edit?.enabled !== false}
                  disabled={!editable}
                  onChange={(e) => changeMeteor({ enabled: e.currentTarget.checked })}
                />
                <NumberInput
                  label={t('refine.gain')}
                  value={edit?.gain ?? 1}
                  min={0}
                  max={3}
                  step={0.1}
                  disabled={!editable || edit?.enabled === false}
                  onChange={(v) => typeof v === 'number' && changeMeteor({ gain: v })}
                />
                <Button
                  variant="subtle"
                  size="compact-xs"
                  disabled={!editable || !edit}
                  onClick={() => {
                    const next = Object.fromEntries(
                      Object.entries(value.edits).filter(([id]) => id !== current.candidate),
                    );
                    change({ ...value, edits: next });
                  }}
                >
                  {t('refine.resetOne')}
                </Button>
              </Stack>
            )}
          </Stack>
        </ScrollArea>
        <Group grow gap="xs">
          <Button
            size="xs"
            variant="default"
            disabled={!editable || history.length === 0}
            onClick={() => {
              setDraft(history.at(-1) ?? null);
              setHistory((h) => h.slice(0, -1));
            }}
          >
            {t('refine.undo')}
          </Button>
          <Button
            size="xs"
            variant="default"
            disabled={!editable || !available.some((m) => value.edits[m.candidate])}
            onClick={() => {
              const ids = new Set(available.map((m) => m.candidate));
              const next = Object.fromEntries(
                Object.entries(value.edits).filter(([id]) => !ids.has(id)),
              );
              change({ ...value, edits: next });
            }}
          >
            {t('refine.resetAll')}
          </Button>
        </Group>
        <ResultDraftPreview
          projectId={projectId}
          disabled={!editable || !results.image?.fresh}
          request={{
            edits: value.edits,
            gain: value.gain,
            strength: value.strength,
            candidate: current?.candidate ?? null,
            expected_key: results.image?.key ?? null,
          }}
        />
        <Button
          size="xs"
          disabled={!editable || (!dirty && results.image?.fresh && results.exports_fresh)}
          loading={busy}
          onClick={() => void apply()}
        >
          {t('refine.apply')}
        </Button>
        <Button size="compact-xs" variant="subtle" disabled={busy} onClick={onClose}>
          {t(dirty ? 'refine.discardClose' : 'refine.close')}
        </Button>
      </Stack>
    </Group>
  );
}

function MeteorMarkers({
  meteors,
  edits,
  selected,
  onSelect,
}: {
  meteors: ResultMeteor[];
  edits: Record<string, MeteorEdit>;
  selected: string | undefined;
  onSelect: (m: ResultMeteor) => void;
}) {
  const context = useViewerOverlay();
  const { t } = useTranslation();
  if (!context) return null;
  const { transform } = context;
  if (transform.scale <= 0) return null;
  return (
    <svg className={classes.markers}>
      <g transform={`translate(${transform.x} ${transform.y}) scale(${transform.scale})`}>
        {meteors.map((m, i) => (
          <g
            key={m.candidate}
            role="button"
            tabIndex={0}
            aria-label={t('refine.locate', { number: i + 1 })}
            className={classes.marker}
            data-selected={m.candidate === selected || undefined}
            data-hidden={edits[m.candidate]?.enabled === false || undefined}
            onClick={(e) => {
              e.stopPropagation();
              onSelect(m);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect(m);
              }
            }}
          >
            <rect
              x={m.x}
              y={m.y}
              width={m.width}
              height={m.height}
              fill="none"
              strokeWidth={2 / transform.scale}
            />
            <text x={m.x} y={m.y} fontSize={12 / transform.scale} stroke="none" fill="currentColor">
              {i + 1}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}
