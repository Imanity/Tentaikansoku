import {
  ActionIcon,
  Badge,
  Center,
  Group,
  Loader,
  ScrollArea,
  SegmentedControl,
  Stack,
  Text,
  Tooltip,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import {
  IconCheck,
  IconMeteor,
  IconMinus,
  IconPhoto,
  IconSparkles,
  IconX,
} from '@tabler/icons-react';
import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useDecideMeteor, useMeteorReview, useMeteors } from '@/api/queries';
import { withToken } from '@/api/token';
import type { MeteorDecision, MeteorEntry } from '@/api/types';
import { errorMessage } from '@/i18n';

import {
  KIND_COLORS,
  matchesFilter,
  METEOR_FILTERS,
  type MeteorFilter,
  type MeteorState,
  moveIndex,
  stateOf,
  summarize,
} from './meteorModel';
import classes from './MeteorView.module.css';

const TYPING =
  'input:not([type="radio"]):not([type="checkbox"]), textarea, select, [contenteditable="true"]';
const STATE_ICONS: Record<MeteorState, typeof IconCheck> = {
  accepted: IconCheck,
  rejected: IconX,
  auto: IconSparkles,
  skipped: IconMinus,
};

interface MeteorViewProps {
  projectId: string;
  onSelectFrame: (frameId: string) => void;
}

/**
 * 「流星」视图（product.md §4.3）：候选裁剪图网格，逐个接受 / 否决。
 * 键盘：方向键移动，A 接受，R 否决，U 恢复自动，Enter 查看所在帧；A / R 后自动跳到下一个。
 */
export default function MeteorView({ projectId, onSelectFrame }: MeteorViewProps) {
  const { t } = useTranslation();
  const meteors = useMeteors(projectId);
  const review = useMeteorReview(projectId);
  const { decide } = useDecideMeteor(projectId);
  const [filter, setFilter] = useState<MeteorFilter>('meteor');
  const [cursor, setCursor] = useState<string | null>(null);
  const gridRef = useRef<HTMLDivElement>(null);

  const list = meteors.data;
  const all = list?.candidates ?? [];
  const shown = all.filter((c) => matchesFilter(c, filter));
  const index = Math.max(
    0,
    shown.findIndex((c) => c.id === cursor),
  );
  const current = shown.at(index);
  const currentId = current?.id;
  const summary = summarize(all);
  const ready = review.isSuccess;

  const setDecision = (c: MeteorEntry, decision: MeteorDecision | null) =>
    decide(c.id, decision, {
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (!current || e.ctrlKey || e.metaKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest(TYPING) || target?.closest('[role="dialog"]')) return;
    const key = e.key.toLowerCase();
    const cols = columnsOf(gridRef.current);
    const moves: Record<string, number> = {
      arrowleft: -1,
      arrowright: 1,
      arrowup: -cols,
      arrowdown: cols,
    };
    const move = moves[key];
    const goTo = (delta: number) => {
      const next = shown.at(moveIndex(index, delta, shown.length));
      if (next) setCursor(next.id);
    };
    if (move !== undefined) {
      e.preventDefault();
      goTo(move);
    } else if ((key === 'a' || key === 'r') && ready) {
      setDecision(current, key === 'a' ? 'accept' : 'reject');
      goTo(1);
    } else if (key === 'u' && ready) {
      setDecision(current, null);
    } else if (key === 'enter') {
      onSelectFrame(current.frame_id);
    }
  });

  useEffect(() => {
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    if (!currentId) return;
    gridRef.current
      ?.querySelector(`[data-id="${currentId}"]`)
      ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [currentId]);

  if (meteors.isPending) {
    return (
      <Center h="100%">
        <Loader size="sm" />
      </Center>
    );
  }
  if (!list || list.frames_checked === 0) {
    return (
      <Center h="100%">
        <Stack align="center" gap="xs">
          <IconMeteor size={48} stroke={1} color="var(--mantine-color-dimmed)" />
          <Text c="dimmed" size="sm">
            {t('meteors.empty')}
          </Text>
        </Stack>
      </Center>
    );
  }

  return (
    <Stack h="100%" gap={0}>
      <Group justify="space-between" wrap="nowrap" px="sm" py={6} gap="xs">
        <Group gap="xs" wrap="nowrap">
          <SegmentedControl
            size="xs"
            value={filter}
            onChange={(v) => {
              setFilter(v as MeteorFilter);
              (document.activeElement as HTMLElement | null)?.blur();
            }}
            data={METEOR_FILTERS.map((f) => ({
              value: f,
              label: t('meteors.filter', {
                name: t(`meteors.filters.${f}`),
                count: summary.counts[f],
              }),
            }))}
          />
          {!list.fresh && (
            <Badge size="xs" color="yellow" variant="light">
              {t('meteors.stale')}
            </Badge>
          )}
        </Group>
        <Text size="xs" c="dimmed" ta="right">
          {t('meteors.summary', {
            frames: list.frames_checked ?? 0,
            accepted: summary.accepted,
            pending: summary.pending,
          })}
          {list.auto_accept === false && ` · ${t('meteors.autoOff')}`}
        </Text>
      </Group>
      <ScrollArea style={{ flex: 1, minHeight: 0 }}>
        {shown.length === 0 ? (
          <Text size="sm" c="dimmed" ta="center" mt="xl">
            {t('meteors.none')}
          </Text>
        ) : (
          <div
            ref={gridRef}
            className={classes.grid}
            role="listbox"
            aria-label={t('meteors.title')}
          >
            {shown.map((c) => (
              <MeteorTile
                key={c.id}
                candidate={c}
                active={c.id === currentId}
                ready={ready}
                onSelect={() => setCursor(c.id)}
                onOpen={() => onSelectFrame(c.frame_id)}
                onDecide={(decision) => setDecision(c, decision)}
              />
            ))}
          </div>
        )}
      </ScrollArea>
      <Text size="xs" c="dimmed" px="sm" py={4}>
        {t('meteors.keys')}
      </Text>
    </Stack>
  );
}

function columnsOf(grid: HTMLElement | null): number {
  if (!grid) return 1;
  const template = getComputedStyle(grid).gridTemplateColumns;
  return Math.max(1, template.split(' ').filter(Boolean).length);
}

interface MeteorTileProps {
  candidate: MeteorEntry;
  active: boolean;
  ready: boolean;
  onSelect: () => void;
  onOpen: () => void;
  onDecide: (decision: MeteorDecision | null) => void;
}

function MeteorTile({ candidate: c, active, ready, onSelect, onOpen, onDecide }: MeteorTileProps) {
  const { t } = useTranslation();
  const state = stateOf(c);
  const StateIcon = STATE_ICONS[state];
  // 新理由使用 i18n key；旧产物的中文理由继续原样显示。
  const reasons = (c.reasons ?? [])
    .map((reason) => t(reason, { defaultValue: reason }))
    .join(' · ');
  return (
    <div
      data-id={c.id}
      role="option"
      aria-selected={active}
      className={classes.tile}
      data-state={state}
      data-active={active || undefined}
      onClick={onSelect}
      onDoubleClick={onOpen}
    >
      <Group className={classes.status} gap={6} mb={6} role="status">
        <StateIcon size={16} aria-hidden="true" />
        <Text size="xs" fw={700}>
          {t(`meteors.states.${state}`)}
        </Text>
      </Group>
      <div className={classes.thumb}>
        {c.crop_url ? (
          <img src={withToken(c.crop_url)} alt={t(`meteors.kinds.${c.kind}`)} loading="lazy" />
        ) : (
          <IconPhoto size={28} stroke={1} color="var(--mantine-color-dimmed)" />
        )}
      </div>
      <Group gap={4} wrap="nowrap" mt={6}>
        <Tooltip label={reasons} disabled={!reasons}>
          <Badge size="xs" variant="light" color={KIND_COLORS[c.kind]}>
            {t(`meteors.kinds.${c.kind}`)}
          </Badge>
        </Tooltip>
        <Text size="xs" c="dimmed">
          {Math.round(c.confidence * 100)}%
        </Text>
        {c.in_view === false && (
          <Tooltip label={t('meteors.outsideHint')} multiline w={260}>
            <Badge size="xs" variant="outline" color="gray">
              {t('meteors.outside')}
            </Badge>
          </Tooltip>
        )}
      </Group>
      <Group gap={2} wrap="nowrap" mt={4}>
        <Text size="xs" c="dimmed" truncate style={{ flex: 1 }}>
          {t('meteors.frame', { index: c.frame_index + 1, name: c.frame_name })}
        </Text>
        <ActionIcon
          size="sm"
          variant={c.decision === 'accept' ? 'filled' : 'subtle'}
          color="teal"
          disabled={!ready}
          aria-label={t('meteors.accept')}
          aria-pressed={c.decision === 'accept'}
          onClick={(e) => {
            e.stopPropagation();
            onDecide(c.decision === 'accept' ? null : 'accept');
          }}
        >
          <IconCheck size={14} />
        </ActionIcon>
        <ActionIcon
          size="sm"
          variant={c.decision === 'reject' ? 'filled' : 'subtle'}
          color="red"
          disabled={!ready}
          aria-label={t('meteors.reject')}
          aria-pressed={c.decision === 'reject'}
          onClick={(e) => {
            e.stopPropagation();
            onDecide(c.decision === 'reject' ? null : 'reject');
          }}
        >
          <IconX size={14} />
        </ActionIcon>
      </Group>
    </div>
  );
}
