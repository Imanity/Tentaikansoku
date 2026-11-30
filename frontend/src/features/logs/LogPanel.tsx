import { Anchor, Box, Group, ScrollArea, Select, Switch, Text, TextInput } from '@mantine/core';
import { IconDownload, IconSearch } from '@tabler/icons-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { withToken } from '@/api/token';
import type { LogLevel, StepInfo } from '@/api/types';
import { formatTime } from '@/lib/format';
import { type LogEntry, useEventStore } from '@/stores/eventStore';
import { useLogFilterStore } from '@/stores/logFilterStore';

import classes from './LogPanel.module.css';

const LEVEL_RANK: Record<LogLevel, number> = { debug: 0, info: 1, warning: 2, error: 3 };
const LEVEL_COLOR: Record<LogLevel, string> = {
  debug: 'dimmed',
  info: 'blue',
  warning: 'yellow',
  error: 'red',
};
const MAX_RENDERED = 1000;

function matches(entry: LogEntry, query: string): boolean {
  if (!query) return true;
  const q = query.toLowerCase();
  return (
    entry.msg.toLowerCase().includes(q) || JSON.stringify(entry.data).toLowerCase().includes(q)
  );
}

function formatData(data: Record<string, unknown>): string {
  return Object.entries(data)
    .map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`)
    .join(' ');
}

interface LogPanelProps {
  projectId: string;
  steps: StepInfo[];
  /** 点击日志中的帧 ID 时跳转到该帧。 */
  onSelectFrame?: (frameId: string) => void;
}

/** 实时日志：按级别 / 步骤过滤、全文搜索、自动滚动、导出 JSON Lines；帧 ID 可点击跳转。 */
export function LogPanel({ projectId, steps, onSelectFrame }: LogPanelProps) {
  const { t } = useTranslation();
  const logs = useEventStore((s) => s.logs);
  const minLevel = useLogFilterStore((s) => s.minLevel);
  const setMinLevel = useLogFilterStore((s) => s.setMinLevel);
  const step = useLogFilterStore((s) => s.step);
  const setStep = useLogFilterStore((s) => s.setStep);
  const [query, setQuery] = useState('');
  const [autoscroll, setAutoscroll] = useState(true);
  const viewport = useRef<HTMLDivElement>(null);

  const filtered = useMemo(
    () =>
      logs.filter(
        (e) =>
          LEVEL_RANK[e.level] >= LEVEL_RANK[minLevel] &&
          (!step || e.step === step) &&
          matches(e, query),
      ),
    [logs, minLevel, step, query],
  );
  const shown = filtered.slice(-MAX_RENDERED);

  useEffect(() => {
    const el = viewport.current;
    if (autoscroll && el) el.scrollTop = el.scrollHeight;
  }, [shown.length, autoscroll, logs]);

  const titleOf = (id: string | null) => steps.find((s) => s.id === id)?.title ?? id ?? '';
  const levelOptions = (['debug', 'info', 'warning', 'error'] as const).map((l) => ({
    value: l,
    label: t(`levels.${l}`),
  }));

  return (
    <Box className={classes.root}>
      <Group gap="xs" className={classes.toolbar} wrap="nowrap">
        <Text size="sm" fw={600}>
          {t('logs.title')}
        </Text>
        <Select
          size="xs"
          w={96}
          data={levelOptions}
          value={minLevel}
          onChange={(v) => v && setMinLevel(v as LogLevel)}
          allowDeselect={false}
          aria-label={t('logs.level')}
        />
        <Select
          size="xs"
          w={140}
          data={[
            { value: '', label: t('logs.allSteps') },
            ...steps.map((s) => ({ value: s.id, label: s.title })),
          ]}
          value={step}
          onChange={(v) => setStep(v ?? '')}
          allowDeselect={false}
          aria-label={t('logs.step')}
        />
        <TextInput
          size="xs"
          style={{ flex: 1, maxWidth: 280 }}
          leftSection={<IconSearch size={14} />}
          placeholder={t('logs.search')}
          value={query}
          onChange={(e) => setQuery(e.currentTarget.value)}
        />
        <Switch
          size="xs"
          label={t('logs.autoscroll')}
          checked={autoscroll}
          onChange={(e) => setAutoscroll(e.currentTarget.checked)}
        />
        <Text size="xs" c="dimmed" ml="auto">
          {t('logs.count', { shown: filtered.length, total: logs.length })}
        </Text>
        <Anchor
          size="xs"
          href={withToken(`/api/projects/${encodeURIComponent(projectId)}/logs/export`)}
          download
        >
          <Group gap={4} wrap="nowrap">
            <IconDownload size={14} />
            {t('logs.export')}
          </Group>
        </Anchor>
      </Group>
      <ScrollArea className={classes.scroll} viewportRef={viewport} type="auto">
        {shown.length === 0 ? (
          <Text size="xs" c="dimmed" p="xs">
            {t('logs.empty')}
          </Text>
        ) : (
          shown.map((e) => (
            <div key={e.seq} className={classes.row}>
              <span className={classes.time}>{formatTime(e.ts)}</span>
              <Text span size="xs" c={LEVEL_COLOR[e.level]} className={classes.level}>
                {e.level.toUpperCase()}
              </Text>
              <span className={classes.step}>{titleOf(e.step)}</span>
              <span className={classes.msg}>
                {e.msg}
                {e.frameId && (
                  <span className={classes.data}>
                    {' frame='}
                    {onSelectFrame ? (
                      <Anchor
                        component="button"
                        size="xs"
                        ff="monospace"
                        onClick={() => e.frameId && onSelectFrame(e.frameId)}
                      >
                        {e.frameId}
                      </Anchor>
                    ) : (
                      e.frameId
                    )}
                  </span>
                )}
                {Object.keys(e.data).length > 0 && (
                  <span className={classes.data}> {formatData(e.data)}</span>
                )}
              </span>
            </div>
          ))
        )}
      </ScrollArea>
    </Box>
  );
}
