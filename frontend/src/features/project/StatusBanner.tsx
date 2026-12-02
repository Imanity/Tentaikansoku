import { Alert, Button, Group, Text } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconAlertTriangle, IconCircleX } from '@tabler/icons-react';
import { useTranslation } from 'react-i18next';

import { useApproveReview, useRunJob } from '@/api/queries';
import type { StepInfo, StepStatus } from '@/api/types';
import { errorMessage } from '@/i18n';
import { useEventStore } from '@/stores/eventStore';
import { useLogFilterStore } from '@/stores/logFilterStore';

interface StatusBannerProps {
  projectId: string;
  steps: StepInfo[];
  statusOf: (step: StepInfo) => StepStatus;
  running: boolean;
  onSelectStep: (stepId: string) => void;
  onSelectFrame: (frameId: string) => void;
  onEditMask: () => void;
  onShowQuality: () => void;
  onShowMeteors: () => void;
}

/**
 * 管线停下时的提示条（VIS-07 / 审核检查点）：
 * - 失败：原因 + 建议，定位到步骤日志与出错的帧，可重试；
 * - 需审核：说明为什么停下，「看起来没问题，继续」或去修正（编辑蒙版、查看质量曲线）。
 */
export function StatusBanner({
  projectId,
  steps,
  statusOf,
  running,
  onSelectStep,
  onSelectFrame,
  onEditMask,
  onShowQuality,
  onShowMeteors,
}: StatusBannerProps) {
  const { t } = useTranslation();
  const logs = useEventStore((s) => s.logs);
  const focusStep = useLogFilterStore((s) => s.focusStep);
  const run = useRunJob(projectId);
  const approve = useApproveReview(projectId);
  const notify = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  if (running) return null;
  const failed = steps.find((s) => statusOf(s) === 'failed');
  const review = steps.find((s) => statusOf(s) === 'needs_review');
  const rerun = () => run.mutate({}, { onError: notify });

  if (failed) {
    const frameId = logs.findLast(
      (e) => e.step === failed.id && e.frameId && (e.level === 'error' || e.level === 'warning'),
    )?.frameId;
    return (
      <Alert
        color="red"
        icon={<IconCircleX size={18} />}
        title={t('banner.failed', { step: failed.title })}
        py={6}
      >
        <Text size="sm">{failed.error}</Text>
        {failed.error_hint && (
          <Text size="sm" mt={2}>
            {t('banner.hint')}
            {failed.error_hint}
          </Text>
        )}
        <Group gap="xs" mt={6}>
          <Button
            size="compact-sm"
            variant="default"
            onClick={() => {
              focusStep(failed.id);
              onSelectStep(failed.id);
            }}
          >
            {t('banner.showLogs')}
          </Button>
          {frameId && (
            <Button size="compact-sm" variant="default" onClick={() => onSelectFrame(frameId)}>
              {t('banner.showFrame')}
            </Button>
          )}
          <Button size="compact-sm" color="red" onClick={rerun} loading={run.isPending}>
            {t('banner.retry')}
          </Button>
        </Group>
      </Alert>
    );
  }

  if (review) {
    return (
      <Alert
        color="yellow"
        icon={<IconAlertTriangle size={18} />}
        title={t('banner.review', { step: review.title })}
        py={6}
      >
        <Text size="sm">
          {review.review_reason ??
            t(review.operator === 'scenario' ? 'banner.reviewPreparation' : 'banner.reviewAlways')}
        </Text>
        <Group gap="xs" mt={6}>
          <Button
            size="compact-sm"
            color="yellow"
            loading={approve.isPending || run.isPending}
            onClick={() => approve.mutate(review.id, { onSuccess: rerun, onError: notify })}
          >
            {t('banner.continue')}
          </Button>
          {review.operator === 'segment' && (
            <Button size="compact-sm" variant="default" onClick={onEditMask}>
              {t('banner.editMask')}
            </Button>
          )}
          {review.operator === 'meteor_detect' && (
            <Button size="compact-sm" variant="default" onClick={onShowMeteors}>
              {t('banner.reviewMeteors')}
            </Button>
          )}
          {(review.operator === 'align' || review.operator === 'scenario') && (
            <Button size="compact-sm" variant="default" onClick={onShowQuality}>
              {t('banner.showQuality')}
            </Button>
          )}
        </Group>
      </Alert>
    );
  }
  return null;
}
