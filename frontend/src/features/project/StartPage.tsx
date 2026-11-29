import {
  Badge,
  Button,
  Container,
  Group,
  Paper,
  Stack,
  Text,
  Title,
  UnstyledButton,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconFolderOpen, IconPlus, IconTelescope } from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate } from 'react-router';

import { useOpenProject, useRecentProjects } from '@/api/queries';
import type { RecentProject } from '@/api/types';
import { FilePickerModal } from '@/features/fs/FilePickerModal';
import { errorMessage } from '@/i18n';
import { formatDateTime } from '@/lib/format';

import { NewProjectModal } from './NewProjectModal';

export function StartPage() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const recent = useRecentProjects();
  const open = useOpenProject();
  const [creating, setCreating] = useState(false);
  const [picking, setPicking] = useState(false);

  const openPath = (path: string) => {
    open.mutate(path, {
      onSuccess: (project) => void navigate(`/project/${project.id}`),
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });
  };

  return (
    <Container size="sm" py={64}>
      <Stack gap="xl">
        <Group gap="md">
          <IconTelescope size={44} stroke={1.4} color="var(--mantine-primary-color-filled)" />
          <div>
            <Title order={1}>{t('app.title')}</Title>
            <Text c="dimmed">{t('app.subtitle')}</Text>
          </div>
        </Group>

        <Group>
          <Button size="md" leftSection={<IconPlus size={18} />} onClick={() => setCreating(true)}>
            {t('start.newProject')}
          </Button>
          <Button
            size="md"
            variant="default"
            leftSection={<IconFolderOpen size={18} />}
            onClick={() => setPicking(true)}
            loading={open.isPending}
          >
            {t('start.openProject')}
          </Button>
        </Group>

        <Stack gap="xs">
          <Text fw={600}>{t('start.recent')}</Text>
          {recent.data?.length === 0 && (
            <Text c="dimmed" size="sm">
              {t('start.noRecent')}
            </Text>
          )}
          {recent.data?.map((p) => (
            <RecentItem key={p.path} project={p} onOpen={() => openPath(p.path)} />
          ))}
        </Stack>
      </Stack>

      <NewProjectModal opened={creating} onClose={() => setCreating(false)} />
      <FilePickerModal
        opened={picking}
        mode="project"
        onClose={() => setPicking(false)}
        onPick={(path) => {
          setPicking(false);
          openPath(path);
        }}
      />
    </Container>
  );
}

function RecentItem({ project, onOpen }: { project: RecentProject; onOpen: () => void }) {
  const { t } = useTranslation();
  return (
    <UnstyledButton onClick={onOpen} disabled={!project.exists}>
      <Paper withBorder p="sm" style={{ opacity: project.exists ? 1 : 0.5 }}>
        <Group justify="space-between" wrap="nowrap">
          <div style={{ minWidth: 0 }}>
            <Text fw={500} truncate>
              {project.name}
            </Text>
            <Text size="xs" c="dimmed" ff="monospace" truncate>
              {project.path}
            </Text>
          </div>
          <Stack gap={2} align="flex-end">
            <Text size="xs" c="dimmed" style={{ whiteSpace: 'nowrap' }}>
              {formatDateTime(project.opened_at)}
            </Text>
            {!project.exists && (
              <Badge size="xs" color="gray">
                {t('start.missing')}
              </Badge>
            )}
          </Stack>
        </Group>
      </Paper>
    </UnstyledButton>
  );
}
