import {
  Badge,
  Button,
  Card,
  Group,
  Image,
  ScrollArea,
  SimpleGrid,
  Stack,
  Text,
} from '@mantine/core';
import { IconBrush, IconChartLine, IconMeteor, IconMountain, IconStar } from '@tabler/icons-react';
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { withToken } from '@/api/token';
import type { FrameList, MeteorList, ScenarioInfo, StepInfo, StepStatus } from '@/api/types';
import { effectiveReference } from '@/features/frames/frameModel';
import { summarize } from '@/features/meteors/meteorModel';

import { ScenarioCard } from './ScenarioCard';
import { useEventStore } from '@/stores/eventStore';

const LOW_CONFIDENCE = 0.5;

interface CheckViewProps {
  steps: StepInfo[];
  statusOf: (step: StepInfo) => StepStatus;
  list: FrameList | undefined;
  meteors: MeteorList | undefined;
  scenario?: ScenarioInfo | undefined;
  switchingTemplate?: boolean;
  onSwitchTemplate?: (template: string) => void;
  onEditMask: () => void;
  onShowMask: () => void;
  onShowQuality: () => void;
  onShowMeteors: () => void;
  onSelectFrame: (frameId: string) => void;
}

/** 「检查」视图（product.md §4.2）：自动结果一览，每张卡显示缩略图、置信度与可做的修正。 */
export default function CheckView({
  steps,
  statusOf,
  list,
  meteors,
  scenario,
  switchingTemplate = false,
  onSwitchTemplate,
  onEditMask,
  onShowMask,
  onShowQuality,
  onShowMeteors,
  onSelectFrame,
}: CheckViewProps) {
  const { t } = useTranslation();
  const metrics = useEventStore((s) => s.metrics);
  const live = useEventStore((s) => s.previews);
  const segment = steps.find((s) => s.operator === 'segment');
  const align = steps.find((s) => s.operator === 'align');
  const detect = steps.find((s) => s.operator === 'meteor_detect');
  const meteorPreview = detect ? previewUrl(detect, 'meteors', live[detect.id]?.meteors) : null;
  const meteorSummary = summarize(meteors?.candidates ?? []);

  const maskPreview = segment ? previewUrl(segment, 'mask', live[segment.id]?.mask) : null;
  const seg = segment ? (metrics[segment.id] ?? {}) : {};
  const ali = align ? (metrics[align.id] ?? {}) : {};
  const confidence = seg.confidence;

  const frames = list?.frames ?? [];
  const chosen = list ? effectiveReference(list) : undefined;
  const reference = chosen ? frames.find((f) => f.id === chosen.id) : undefined;
  const excluded = frames.filter((f) => f.excluded).length;
  const flagged = frames.filter((f) => (f.quality?.flags.length ?? 0) > 0).length;
  const failed = frames.filter((f) => f.alignment?.status === 'failed').length;
  const manual = chosen?.manual ?? false;

  return (
    <ScrollArea h="100%">
      <SimpleGrid cols={{ base: 1, md: 2, xl: 3 }} p="sm" spacing="sm">
        {scenario && scenario.fresh && onSwitchTemplate && (
          <ScenarioCard
            scenario={scenario}
            groundFrames={list?.ground_frames?.length ?? 0}
            switching={switchingTemplate}
            onSwitchTemplate={onSwitchTemplate}
          />
        )}
        <CheckCard
          icon={<IconMountain size={18} />}
          title={t('check.mask.title')}
          step={segment}
          status={segment ? statusOf(segment) : 'idle'}
          lowConfidence={
            (confidence !== undefined && confidence < LOW_CONFIDENCE) ||
            (seg.model_disagreement ?? 0) > 0.05
          }
          image={maskPreview}
          facts={[
            seg.model_used !== undefined &&
              t(seg.model_used ? 'check.mask.ai' : 'check.mask.classic', {
                device: seg.model_cuda ? 'GPU' : 'CPU',
              }),
            confidence !== undefined &&
              t('check.mask.confidence', {
                value: Math.round(confidence * 100),
                level: t(confidence < LOW_CONFIDENCE ? 'check.low' : 'check.high'),
              }),
            seg.ground_fraction !== undefined &&
              t('check.mask.ground', { value: Math.round(seg.ground_fraction * 100) }),
            t('check.mask.strokes', { count: seg.stroke_count ?? 0 }),
            seg.model_used === 1 &&
              t('check.mask.disagreement', {
                value: ((seg.model_disagreement ?? 0) * 100).toFixed(1),
              }),
          ]}
          actions={
            <>
              <Button size="compact-sm" leftSection={<IconBrush size={14} />} onClick={onEditMask}>
                {t('check.mask.edit')}
              </Button>
              <Button size="compact-sm" variant="default" onClick={onShowMask}>
                {t('check.mask.show')}
              </Button>
            </>
          }
        />
        <CheckCard
          icon={<IconStar size={18} />}
          title={t('check.reference.title')}
          step={align}
          status={align ? statusOf(align) : 'idle'}
          lowConfidence={failed > 0}
          image={reference?.thumbnail_url ? withToken(reference.thumbnail_url) : null}
          facts={[
            reference &&
              t(manual ? 'check.reference.manual' : 'check.reference.auto', {
                index: reference.index + 1,
                name: reference.name,
              }),
            t('check.reference.frames', { total: frames.length, excluded, flagged }),
            align &&
              t('check.reference.align', {
                failed,
                rms:
                  ali.align_rms_median_px !== undefined ? ali.align_rms_median_px.toFixed(2) : '—',
              }),
          ]}
          actions={
            <>
              <Button
                size="compact-sm"
                variant="default"
                leftSection={<IconChartLine size={14} />}
                onClick={onShowQuality}
              >
                {t('check.reference.quality')}
              </Button>
              {reference && (
                <Button
                  size="compact-sm"
                  variant="default"
                  onClick={() => onSelectFrame(reference.id)}
                >
                  {t('check.reference.show')}
                </Button>
              )}
            </>
          }
        />
        {detect && (
          <CheckCard
            icon={<IconMeteor size={18} />}
            title={t('check.meteor.title')}
            step={detect}
            status={statusOf(detect)}
            lowConfidence={meteorSummary.pending > 0}
            image={meteorPreview}
            facts={[
              meteors &&
                meteors.frames_checked !== undefined &&
                meteors.frames_checked > 0 &&
                t('check.meteor.frames', { count: meteors.frames_checked }),
              meteors &&
                t('check.meteor.counts', {
                  meteor: meteorSummary.counts.meteor,
                  transient: meteorSummary.counts.transient,
                  other: meteorSummary.counts.other,
                }),
              meteors &&
                t('check.meteor.accepted', {
                  accepted: meteorSummary.accepted,
                  pending: meteorSummary.pending,
                  reviewed: meteorSummary.reviewed,
                }),
            ]}
            actions={
              <Button
                size="compact-sm"
                leftSection={<IconMeteor size={14} />}
                onClick={onShowMeteors}
              >
                {t('check.meteor.review')}
              </Button>
            }
          />
        )}
      </SimpleGrid>
    </ScrollArea>
  );
}

function previewUrl(
  step: StepInfo,
  name: string,
  live: { url: string; seq: number } | undefined,
): string | null {
  if (live) return withToken(`${live.url}?v=${live.seq}`);
  const saved = step.previews.find((p) => p.name === name);
  return saved ? withToken(saved.url) : null;
}

interface CheckCardProps {
  icon: ReactNode;
  title: string;
  step: StepInfo | undefined;
  status: StepStatus;
  lowConfidence: boolean;
  image: string | null;
  facts: (string | false | undefined | null)[];
  actions: ReactNode;
}

function CheckCard({
  icon,
  title,
  step,
  status,
  lowConfidence,
  image,
  facts,
  actions,
}: CheckCardProps) {
  const { t } = useTranslation();
  const finished = status === 'done' || status === 'cached';
  const verdict =
    status === 'needs_review'
      ? { color: 'yellow', label: t('check.needsReview') }
      : status === 'failed'
        ? { color: 'red', label: t('status.failed') }
        : finished
          ? lowConfidence
            ? { color: 'orange', label: t('check.checkIt') }
            : { color: 'teal', label: t('check.ok') }
          : { color: 'gray', label: t(`status.${status}`) };
  return (
    <Card
      withBorder
      padding="sm"
      style={
        status === 'needs_review'
          ? { borderColor: 'var(--mantine-color-yellow-6)', borderWidth: 2 }
          : undefined
      }
    >
      <Group gap="xs" mb="xs" wrap="nowrap">
        {icon}
        <Text fw={600} size="sm">
          {title}
        </Text>
        <Badge size="sm" color={verdict.color} variant="light" ml="auto">
          {verdict.label}
        </Badge>
      </Group>
      {image ? (
        <Image src={image} alt={title} h={170} fit="contain" radius="sm" bg="dark.9" />
      ) : (
        <Text size="sm" c="dimmed" h={60}>
          {t('check.notYet', { step: step?.title ?? title })}
        </Text>
      )}
      {step?.review_reason && (
        <Text size="xs" c="yellow" mt="xs">
          {step.review_reason}
        </Text>
      )}
      <Stack gap={2} mt="xs">
        {facts.filter(Boolean).map((fact) => (
          <Text key={String(fact)} size="xs" c="dimmed">
            {fact}
          </Text>
        ))}
      </Stack>
      <Group gap="xs" mt="sm">
        {actions}
      </Group>
    </Card>
  );
}
