import { ActionIcon, Badge, Button, Group, Menu, Text, Title, Tooltip } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import {
  IconArrowLeft,
  IconCheck,
  IconPlayerPause,
  IconPlayerPlay,
  IconRefresh,
} from '@tabler/icons-react';
import { Fragment, useEffect, useEffectEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate } from 'react-router';

import { useRunJob, useSetReviewPolicy, useSetTemplate, useTemplates } from '@/api/queries';
import type { ProjectSummary, ReviewPolicy } from '@/api/types';
import { errorMessage } from '@/i18n';
import { type ConnectionState, useEventStore } from '@/stores/eventStore';

import { CacheButton } from './CacheButton';
import { PresetPicker } from './PresetPicker';

const STAGES = ['import', 'check', 'compose', 'export'] as const;
const POLICIES: readonly ReviewPolicy[] = ['smart', 'always', 'never'];
const CONNECTION_COLOR: Record<ConnectionState, string> = {
  open: 'teal',
  connecting: 'yellow',
  closed: 'red',
};

interface ProjectHeaderProps {
  summary: ProjectSummary;
  running: boolean;
  selectedStep: string | null;
}

export function ProjectHeader({ summary, running, selectedStep }: ProjectHeaderProps) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const connection = useEventStore((s) => s.connection);
  const run = useRunJob(summary.id);
  const needsReview = summary.steps.some((step) => step.status === 'needs_review');
  const notify = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  const start = (force: boolean) =>
    run.mutate({ target: force ? selectedStep : null, force }, { onError: notify });

  // Ctrl+Enter：一键处理（product.md §11）
  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (
      (e.ctrlKey || e.metaKey) &&
      e.key === 'Enter' &&
      !running &&
      !needsReview &&
      !run.isPending
    ) {
      e.preventDefault();
      start(false);
    }
  });
  useEffect(() => {
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <Group justify="space-between" wrap="nowrap" h="100%" px="sm">
      <Group gap="sm" wrap="nowrap">
        <Tooltip label={t('project.backHome')}>
          <ActionIcon
            variant="subtle"
            onClick={() => void navigate('/')}
            aria-label={t('project.backHome')}
          >
            <IconArrowLeft size={18} />
          </ActionIcon>
        </Tooltip>
        <Title order={4}>{summary.name}</Title>
        <TemplateMenu summary={summary} disabled={running} />
        <PresetPicker summary={summary} disabled={running} />
      </Group>

      <Tooltip label={t('stages.comingSoon')}>
        <Group gap={6} wrap="nowrap" c="dimmed" visibleFrom="lg">
          {STAGES.map((stage, i) => (
            <Fragment key={stage}>
              {i > 0 && <Text size="sm">─</Text>}
              <Text size="sm">
                {i + 1} {t(`stages.${stage}`)}
              </Text>
            </Fragment>
          ))}
        </Group>
      </Tooltip>

      <Group gap="sm" wrap="nowrap">
        <Group gap={6} wrap="nowrap">
          <Badge size="xs" circle color={CONNECTION_COLOR[connection]} />
          <Text size="xs" c="dimmed">
            {t(`project.connection.${connection}`)}
          </Text>
        </Group>
        <CacheButton projectId={summary.id} running={running} />
        <ReviewPolicyMenu summary={summary} disabled={running} />
        <Tooltip label={t('project.rerun')}>
          <ActionIcon
            variant="default"
            size="lg"
            disabled={running || !selectedStep}
            onClick={() => start(true)}
            aria-label={t('project.rerun')}
          >
            <IconRefresh size={16} />
          </ActionIcon>
        </Tooltip>
        <Tooltip label={t('project.oneClickHint')}>
          <Button
            leftSection={<IconPlayerPlay size={16} />}
            onClick={() => start(false)}
            disabled={running || needsReview}
            loading={run.isPending}
          >
            {t('project.oneClick')}
          </Button>
        </Tooltip>
      </Group>
    </Group>
  );
}

/** 场景模板（固定机位 / 赤道仪跟踪）：点击徽标切换，预设换成新模板的默认预设。 */
function TemplateMenu({ summary, disabled }: { summary: ProjectSummary; disabled: boolean }) {
  const { t } = useTranslation();
  const templates = useTemplates();
  const setTemplate = useSetTemplate(summary.id);
  const options = (templates.data ?? []).filter((tpl) => tpl.id !== 'demo');
  return (
    <Menu position="bottom-start" width={300} disabled={disabled || options.length < 2}>
      <Menu.Target>
        <Badge
          variant="light"
          color="gray"
          component="button"
          style={{ cursor: disabled ? undefined : 'pointer' }}
          aria-label={t('project.switchTemplate')}
        >
          {t('project.template', { name: summary.template.title })}
        </Badge>
      </Menu.Target>
      <Menu.Dropdown>
        <Menu.Label>{t('project.switchTemplate')}</Menu.Label>
        {options.map((tpl) => (
          <Menu.Item
            key={tpl.id}
            leftSection={
              tpl.id === summary.template.id ? (
                <IconCheck size={14} />
              ) : (
                <span style={{ width: 14 }} />
              )
            }
            onClick={() =>
              tpl.id !== summary.template.id &&
              setTemplate.mutate(tpl.id, {
                onError: (error) =>
                  notifications.show({ color: 'red', message: errorMessage(t, error) }),
              })
            }
          >
            <Text size="sm">{tpl.title}</Text>
            <Text size="xs" c="dimmed">
              {tpl.description}
            </Text>
          </Menu.Item>
        ))}
      </Menu.Dropdown>
    </Menu>
  );
}

/** 一键处理的暂停策略（审核检查点，product.md §6）。 */
function ReviewPolicyMenu({ summary, disabled }: { summary: ProjectSummary; disabled: boolean }) {
  const { t } = useTranslation();
  const setPolicy = useSetReviewPolicy(summary.id);
  const policy = summary.review_policy ?? 'always';
  return (
    <Menu position="bottom-end" width={280} disabled={disabled}>
      <Menu.Target>
        <Tooltip label={`${t('review.policy')}：${t(`review.policies.${policy}`)}`}>
          <Button
            variant="default"
            leftSection={<IconPlayerPause size={16} />}
            aria-label={t('review.policy')}
          >
            {t(`review.policies.${policy}`)}
          </Button>
        </Tooltip>
      </Menu.Target>
      <Menu.Dropdown>
        <Menu.Label>{t('review.policy')}</Menu.Label>
        {POLICIES.map((p) => (
          <Menu.Item
            key={p}
            leftSection={p === policy ? <IconCheck size={14} /> : <span style={{ width: 14 }} />}
            onClick={() =>
              setPolicy.mutate(p, {
                onError: (error) =>
                  notifications.show({ color: 'red', message: errorMessage(t, error) }),
              })
            }
          >
            <Text size="sm">{t(`review.policies.${p}`)}</Text>
            <Text size="xs" c="dimmed">
              {t(`review.descriptions.${p}`)}
            </Text>
          </Menu.Item>
        ))}
      </Menu.Dropdown>
    </Menu>
  );
}
