import { Alert, Button, Group, Modal, Stack, Text, TextInput } from '@mantine/core';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate } from 'react-router';

import { useCreateProject } from '@/api/queries';
import { FilePickerModal } from '@/features/fs/FilePickerModal';
import { errorMessage } from '@/i18n';
import { readLocal, writeLocal } from '@/lib/storage';

const LAST_PARENT_KEY = 'tks.newProject.parent';

interface NewProjectModalProps {
  opened: boolean;
  onClose: () => void;
}

export function NewProjectModal({ opened, onClose }: NewProjectModalProps) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const create = useCreateProject();
  const [name, setName] = useState('');
  const [parent, setParent] = useState(() => readLocal(LAST_PARENT_KEY) ?? '');
  const [picking, setPicking] = useState(false);

  const sep = parent.includes('/') && !parent.includes('\\') ? '/' : '\\';
  const target =
    parent && name.trim() ? `${parent.replace(/[\\/]+$/, '')}${sep}${name.trim()}.tkproj` : '';

  const submit = () => {
    create.mutate(
      { parent_dir: parent, name: name.trim() },
      {
        onSuccess: (project) => {
          writeLocal(LAST_PARENT_KEY, parent);
          onClose();
          void navigate(`/project/${project.id}`);
        },
      },
    );
  };

  return (
    <>
      <Modal opened={opened && !picking} onClose={onClose} title={t('newProject.title')}>
        <Stack gap="md">
          <TextInput
            label={t('newProject.name')}
            placeholder={t('newProject.namePlaceholder')}
            value={name}
            onChange={(e) => setName(e.currentTarget.value)}
            data-autofocus
          />
          <Group gap="xs" align="flex-end" wrap="nowrap">
            <TextInput
              label={t('newProject.location')}
              value={parent}
              onChange={(e) => setParent(e.currentTarget.value)}
              style={{ flex: 1 }}
              ff="monospace"
            />
            <Button variant="default" onClick={() => setPicking(true)}>
              {t('newProject.choose')}
            </Button>
          </Group>
          {target && (
            <Text size="xs" c="dimmed" ff="monospace" style={{ wordBreak: 'break-all' }}>
              {t('newProject.hint', { path: target })}
            </Text>
          )}
          {create.isError && (
            <Alert color="red" style={{ wordBreak: 'break-all' }}>
              {errorMessage(t, create.error)}
            </Alert>
          )}
          <Group justify="flex-end">
            <Button onClick={submit} disabled={!target} loading={create.isPending}>
              {t('newProject.create')}
            </Button>
          </Group>
        </Stack>
      </Modal>
      <FilePickerModal
        opened={picking}
        mode="directory"
        onClose={() => setPicking(false)}
        onPick={(path) => {
          setParent(path);
          setPicking(false);
        }}
      />
    </>
  );
}
