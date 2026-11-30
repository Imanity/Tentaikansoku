import {
  ActionIcon,
  Badge,
  Button,
  Group,
  Menu,
  Select,
  Text,
  Title,
  Tooltip,
} from '@mantine/core';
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

import { usePresets, useRunJob, useSetPreset, useSetReviewPolicy } from '@/api/queries';
import type { ProjectSummary, ReviewPolicy } from '@/api/types';
import { errorMessage } from '@/i18n';
import { formatNumber } from '@/lib/format';
import { type ConnectionState, useEventStore } from '@/stores/eventStore';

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
  const notify = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  const start = (force: boolean) =>
    run.mutate({ target: force ? selectedStep : null, force }, { onError: notify });

  // Ctrl+Enter：一键处理（product.md §11）
  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !running && !run.isPending) {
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
        <Badge variant="light" color="gray">
          {t('project.template', { name: summary.template.title })}
        </Badge>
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
        <ReviewPolicyMenu summary={summary} />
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
            disabled={running}
            loading={run.isPending}
          >
            {t('project.oneClick')}
          </Button>
        </Tooltip>
      </Group>
    </Group>
  );
}

/** 预设选择：按焦距自动推荐，手动选择后覆盖全部步骤参数。 */
function PresetPicker({ summary, disabled }: { summary: ProjectSummary; disabled: boolean }) {
  const { t } = useTranslation();
  const presets = usePresets();
  const setPreset = useSetPreset(summary.id);
  const options = (presets.data ?? []).filter((p) => p.template === summary.template.id);
  if (options.length === 0) return null;
  const current = options.find((p) => p.id === summary.preset);
  const focal = summary.preset_focal_35mm;
  const auto = summary.preset_auto ?? false;

  return (
    <Group gap={6} wrap="nowrap">
      <Tooltip label={current?.description ?? ''} disabled={!current} multiline w={320}>
        <Select
          size="xs"
          w={150}
          aria-label={t('preset.label')}
          data={options.map((p) => ({ value: p.id, label: p.title }))}
          value={summary.preset ?? null}
          allowDeselect={false}
          disabled={disabled || setPreset.isPending}
          onChange={(value) =>
            value &&
            value !== summary.preset &&
            setPreset.mutate(value, {
              onError: (error) =>
                notifications.show({ color: 'red', message: errorMessage(t, error) }),
            })
          }
        />
      </Tooltip>
      {auto && (
        <Text size="xs" c="dimmed" style={{ whiteSpace: 'nowrap' }}>
          {focal != null
            ? t('preset.autoFocal', { focal: formatNumber(focal) })
            : t('preset.autoDefault')}
        </Text>
      )}
    </Group>
  );
}

/** 一键处理的暂停策略（审核检查点，product.md §6）。 */
function ReviewPolicyMenu({ summary }: { summary: ProjectSummary }) {
  const { t } = useTranslation();
  const setPolicy = useSetReviewPolicy(summary.id);
  const policy = summary.review_policy ?? 'smart';
  return (
    <Menu position="bottom-end" width={280}>
      <Menu.Target>
        <Tooltip label={`${t('review.policy')}：${t(`review.policies.${policy}`)}`}>
          <ActionIcon variant="default" size="lg" aria-label={t('review.policy')}>
            <IconPlayerPause size={16} />
          </ActionIcon>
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
