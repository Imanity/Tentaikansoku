import { Button, Group, Progress, Text } from '@mantine/core';
import { IconPlayerStop } from '@tabler/icons-react';
import { useTranslation } from 'react-i18next';

import type { StepInfo, StepStatus } from '@/api/types';
import { formatClock } from '@/lib/format';
import type { ActiveJob, StepProgress } from '@/stores/eventStore';

interface JobProgressProps {
  job: ActiveJob | null;
  steps: StepInfo[];
  statusOf: (step: StepInfo) => StepStatus;
  progress: Record<string, StepProgress>;
  onCancel: () => void;
  cancelling: boolean;
}

/** 当前任务的总体进度：已完成步骤 + 当前步骤内的进度。 */
export function JobProgress({
  job,
  steps,
  statusOf,
  progress,
  onCancel,
  cancelling,
}: JobProgressProps) {
  const { t } = useTranslation();
  if (!job) {
    return (
      <Text size="xs" c="dimmed">
        {t('pipeline.idle')}
      </Text>
    );
  }

  const planSteps = steps.filter((s) => job.plan.includes(s.id));
  const finished = planSteps.filter((s) => ['done', 'cached'].includes(statusOf(s))).length;
  const current = planSteps.find((s) => statusOf(s) === 'running');
  const isHalphaPreview = job.plan.includes('ha_preview');
  const isPreview = job.plan.includes('result_preview') || isHalphaPreview;
  const draftStep = isHalphaPreview ? job.plan.toReversed().find((id) => progress[id]) : undefined;
  const p =
    isHalphaPreview && draftStep
      ? progress[draftStep]
      : isPreview
        ? (progress.result_preview ?? progress.result_stats)
        : current
          ? progress[current.id]
          : undefined;
  const fraction = p?.fraction ?? (p && p.total > 0 ? p.current / p.total : 0);
  const overall =
    isHalphaPreview && draftStep
      ? ((job.plan.indexOf(draftStep) + fraction) / job.plan.length) * 100
      : isPreview
        ? progress.result_preview
          ? 50 + 50 * fraction
          : 50 * fraction
        : planSteps.length > 0
          ? ((finished + fraction) / planSteps.length) * 100
          : 0;

  return (
    <Group gap="sm" wrap="nowrap">
      <Text size="xs" c="dimmed" w={48}>
        {t('pipeline.overall')}
      </Text>
      <Progress
        value={overall}
        style={{ flex: 1 }}
        animated
        striped
        aria-label={t('pipeline.overall')}
      />
      <Text size="xs" style={{ whiteSpace: 'nowrap' }}>
        {isHalphaPreview
          ? t('halpha.preview')
          : isPreview
            ? t('refine.preview.title')
            : current
              ? current.title
              : ''}
        {p ? ` · ${p.message} ${p.current}/${p.total}` : ''}
        {p?.etaS != null ? ` · ${t('pipeline.eta', { time: formatClock(p.etaS) })}` : ''}
      </Text>
      <Button
        size="compact-xs"
        variant="light"
        color="red"
        leftSection={<IconPlayerStop size={14} />}
        onClick={onCancel}
        loading={cancelling}
      >
        {t('project.cancel')}
      </Button>
    </Group>
  );
}
