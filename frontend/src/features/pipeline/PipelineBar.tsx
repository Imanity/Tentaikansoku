import { Group, Paper, Text, Tooltip, UnstyledButton } from '@mantine/core';
import { IconChevronRight } from '@tabler/icons-react';
import { Fragment } from 'react';
import { useTranslation } from 'react-i18next';

import type { StepInfo, StepStatus } from '@/api/types';
import { formatDuration } from '@/lib/format';
import type { StepProgress } from '@/stores/eventStore';

import { statusMeta } from './statusMeta';

interface PipelineBarProps {
  steps: StepInfo[];
  statusOf: (step: StepInfo) => StepStatus;
  progress: Record<string, StepProgress>;
  selected: string | null;
  onSelect: (stepId: string) => void;
}

/** 管线步骤状态条：每个步骤一个可点击的卡片，显示状态、耗时或进度。 */
export function PipelineBar({ steps, statusOf, progress, selected, onSelect }: PipelineBarProps) {
  const { t } = useTranslation();
  return (
    <Group gap={2} wrap="nowrap" style={{ overflowX: 'auto', flex: 1, minWidth: 0 }}>
      {steps.map((step, i) => {
        const status = statusOf(step);
        const meta = statusMeta(status);
        const p = progress[step.id];
        let detail = t(`status.${status}`);
        if (status === 'running' && p && (p.fraction != null || p.total > 0)) {
          detail = `${Math.min(99, Math.floor((p.fraction ?? p.current / p.total) * 100))}%`;
        } else if ((status === 'done' || status === 'failed') && step.duration_s != null) {
          detail = `${t(`status.${status}`)} · ${formatDuration(step.duration_s)}`;
        }
        return (
          <Fragment key={step.id}>
            {i > 0 && (
              <IconChevronRight
                size={12}
                color="var(--mantine-color-dimmed)"
                style={{ flexShrink: 0 }}
              />
            )}
            <Tooltip label={step.error ?? step.operator} withArrow openDelay={400}>
              <UnstyledButton
                onClick={() => onSelect(step.id)}
                aria-pressed={selected === step.id}
                style={{ flexShrink: 0 }}
              >
                <Paper
                  withBorder
                  px="xs"
                  py={6}
                  style={{
                    borderColor:
                      selected === step.id ? 'var(--mantine-primary-color-filled)' : undefined,
                  }}
                >
                  <Group gap={6} wrap="nowrap">
                    <Text c={meta.color} lh={0}>
                      {meta.icon(18)}
                    </Text>
                    <div>
                      <Text size="sm" fw={500} lh={1.2} style={{ whiteSpace: 'nowrap' }}>
                        {step.title}
                      </Text>
                      <Text size="xs" c="dimmed" lh={1.2} style={{ whiteSpace: 'nowrap' }}>
                        {detail}
                      </Text>
                    </div>
                  </Group>
                </Paper>
              </UnstyledButton>
            </Tooltip>
          </Fragment>
        );
      })}
    </Group>
  );
}
