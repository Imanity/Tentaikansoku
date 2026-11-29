import {
  ActionIcon,
  Button,
  Group,
  Loader,
  Modal,
  ScrollArea,
  Select,
  Stack,
  Text,
  TextInput,
  Tooltip,
  UnstyledButton,
} from '@mantine/core';
import { IconArrowUp, IconFolder, IconStarFilled } from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useFsList, useFsRoots } from '@/api/queries';
import type { FsEntry } from '@/api/types';
import { errorMessage } from '@/i18n';
import { readLocal, writeLocal } from '@/lib/storage';

import classes from './FilePickerModal.module.css';

const LAST_DIR_KEY = 'tks.picker.lastDir';

interface FilePickerModalProps {
  opened: boolean;
  onClose: () => void;
  /** directory：选择任意文件夹；project：选择 .tkproj 项目文件夹。 */
  mode: 'directory' | 'project';
  onPick: (path: string) => void;
}

/** 后端文件浏览对话框（浏览器拿不到真实路径，见 ADR-0002）。 */
export function FilePickerModal({ opened, onClose, mode, onPick }: FilePickerModalProps) {
  const { t } = useTranslation();
  return (
    <Modal
      opened={opened}
      onClose={onClose}
      size="lg"
      title={mode === 'project' ? t('picker.titleProject') : t('picker.titleDirectory')}
    >
      {opened && <PickerBody mode={mode} onPick={onPick} />}
    </Modal>
  );
}

function PickerBody({ mode, onPick }: Pick<FilePickerModalProps, 'mode' | 'onPick'>) {
  const { t } = useTranslation();
  const roots = useFsRoots();
  const [path, setPath] = useState<string | null>(() => readLocal(LAST_DIR_KEY));
  const current = path ?? roots.data?.[0]?.path ?? null;
  const listing = useFsList(current, true);
  const [typed, setTyped] = useState('');

  const pick = (target: string) => {
    writeLocal(LAST_DIR_KEY, mode === 'project' ? (parentOf(target) ?? target) : target);
    onPick(target);
  };

  const enter = (entry: FsEntry) => {
    if (mode === 'project' && entry.is_project) pick(entry.path);
    else setPath(entry.path);
  };

  const currentIsProject = listing.data?.path.toLowerCase().endsWith('.tkproj') ?? false;

  return (
    <Stack gap="sm">
      <Group gap="xs" wrap="nowrap">
        <Select
          w={140}
          data={(roots.data ?? []).map((r) => ({ value: r.path, label: r.name }))}
          value={null}
          placeholder="…"
          onChange={(v) => v && setPath(v)}
          aria-label="roots"
        />
        <Tooltip label={t('picker.up')}>
          <ActionIcon
            variant="default"
            size="lg"
            disabled={!listing.data?.parent}
            onClick={() => listing.data?.parent && setPath(listing.data.parent)}
            aria-label={t('picker.up')}
          >
            <IconArrowUp size={16} />
          </ActionIcon>
        </Tooltip>
        <TextInput
          style={{ flex: 1 }}
          placeholder={t('picker.pathPlaceholder')}
          value={typed || current || ''}
          onChange={(e) => setTyped(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && typed) {
              setPath(typed);
              setTyped('');
            }
          }}
          ff="monospace"
        />
      </Group>

      <ScrollArea h={360} type="auto" className={classes.list}>
        {listing.isPending && current ? (
          <Loader size="sm" m="md" />
        ) : listing.isError ? (
          <Text c="red" size="sm" p="sm">
            {errorMessage(t, listing.error)}
          </Text>
        ) : listing.data?.entries.length === 0 ? (
          <Text c="dimmed" size="sm" p="sm">
            {(listing.data.photo_count ?? 0) > 0 ? t('picker.noSubfolders') : t('picker.empty')}
          </Text>
        ) : (
          listing.data?.entries.map((entry) => (
            <UnstyledButton key={entry.path} onClick={() => enter(entry)} className={classes.entry}>
              <Group gap="xs" wrap="nowrap">
                {entry.is_project ? (
                  <IconStarFilled size={16} color="var(--mantine-color-yellow-5)" />
                ) : (
                  <IconFolder size={16} color="var(--mantine-color-dimmed)" />
                )}
                <Text size="sm" truncate>
                  {entry.name}
                </Text>
              </Group>
            </UnstyledButton>
          ))
        )}
      </ScrollArea>

      <Group justify="space-between">
        <Text size="xs" c="dimmed">
          {mode === 'project'
            ? t('picker.projectHint')
            : listing.data && (listing.data.photo_count ?? 0) > 0
              ? t('picker.photoCount', {
                  count: listing.data.photo_count,
                  raw: listing.data.raw_count,
                })
              : ''}
        </Text>
        {mode === 'directory' ? (
          <Button disabled={!listing.data} onClick={() => listing.data && pick(listing.data.path)}>
            {t('picker.chooseThis')}
          </Button>
        ) : (
          <Button
            disabled={!currentIsProject}
            onClick={() => listing.data && pick(listing.data.path)}
          >
            {t('picker.open')}
          </Button>
        )}
      </Group>
    </Stack>
  );
}

function parentOf(path: string): string | null {
  const trimmed = path.replace(/[\\/]+$/, '');
  const idx = Math.max(trimmed.lastIndexOf('\\'), trimmed.lastIndexOf('/'));
  return idx > 0 ? trimmed.slice(0, idx) : null;
}
