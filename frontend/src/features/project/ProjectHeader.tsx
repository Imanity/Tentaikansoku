import { ActionIcon, Badge, Button, Group, Text, Title, Tooltip } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconArrowLeft, IconPlayerPlay, IconRefresh } from '@tabler/icons-react';
import { Fragment } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate } from 'react-router';

import { useRunJob } from '@/api/queries';
import type { ProjectSummary } from '@/api/types';
import { errorMessage } from '@/i18n';
import { type ConnectionState, useEventStore } from '@/stores/eventStore';

const STAGES = ['import', 'check', 'compose', 'export'] as const;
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

  const start = (force: boolean) =>
    run.mutate(
      { target: force ? selectedStep : null, force },
      { onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }) },
    );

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
      </Group>

      <Tooltip label={t('stages.comingSoon')}>
        <Group gap={6} wrap="nowrap" c="dimmed">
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
        <Button
          leftSection={<IconPlayerPlay size={16} />}
          onClick={() => start(false)}
          disabled={running}
          loading={run.isPending}
        >
          {t('project.run')}
        </Button>
      </Group>
    </Group>
  );
}
