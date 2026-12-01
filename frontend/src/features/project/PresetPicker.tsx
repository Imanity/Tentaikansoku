import {
  ActionIcon,
  Button,
  Group,
  Menu,
  Modal,
  Select,
  Stack,
  Text,
  Textarea,
  TextInput,
  Tooltip,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import {
  IconDeviceFloppy,
  IconDots,
  IconDownload,
  IconTrash,
  IconUpload,
} from '@tabler/icons-react';
import { type ChangeEvent, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  fetchPresetExport,
  useDeletePreset,
  useImportPreset,
  usePresets,
  useSavePreset,
  useSetPreset,
} from '@/api/queries';
import type { PresetExport, ProjectSummary } from '@/api/types';
import { errorMessage } from '@/i18n';
import { formatNumber } from '@/lib/format';

/** 预设选择（CFG-01 / CFG-04）：按焦距自动推荐，手动选择后覆盖全部步骤参数；可保存、导入、导出、删除自定义预设。 */
export function PresetPicker({
  summary,
  disabled,
}: {
  summary: ProjectSummary;
  disabled: boolean;
}) {
  const { t } = useTranslation();
  const presets = usePresets();
  const setPreset = useSetPreset(summary.id);
  const deletePreset = useDeletePreset();
  const importPreset = useImportPreset();
  const [saving, setSaving] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const options = (presets.data ?? []).filter((p) => p.template === summary.template.id);
  if (options.length === 0) return null;
  const current = options.find((p) => p.id === summary.preset);
  const focal = summary.preset_focal_35mm;
  const auto = summary.preset_auto ?? false;
  const builtin = options.filter((p) => p.builtin !== false);
  const mine = options.filter((p) => p.builtin === false);
  const notifyError = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  const onExport = async () => {
    if (!current) return;
    try {
      const data = await fetchPresetExport(current.id);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = `${current.title}.tkpreset.json`;
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (error) {
      notifyError(error);
    }
  };

  const onImportFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    let data: PresetExport;
    try {
      data = JSON.parse(await file.text()) as PresetExport;
    } catch {
      notifications.show({ color: 'red', message: t('preset.invalidFile') });
      return;
    }
    importPreset.mutate(data, {
      onSuccess: (preset) =>
        notifications.show({ message: t('preset.imported', { title: preset.title }) }),
      onError: notifyError,
    });
  };

  const onDelete = () => {
    if (!current || current.builtin !== false) return;
    deletePreset.mutate(current.id, {
      onSuccess: () =>
        notifications.show({ message: t('preset.deleted', { title: current.title }) }),
      onError: notifyError,
    });
  };

  return (
    <Group gap={4} wrap="nowrap">
      <Tooltip
        label={current?.description ?? ''}
        disabled={!current?.description}
        multiline
        w={320}
      >
        <Select
          size="xs"
          w={160}
          aria-label={t('preset.label')}
          data={[
            {
              group: t('preset.builtin'),
              items: builtin.map((p) => ({ value: p.id, label: p.title })),
            },
            ...(mine.length
              ? [
                  {
                    group: t('preset.mine'),
                    items: mine.map((p) => ({ value: p.id, label: p.title })),
                  },
                ]
              : []),
          ]}
          value={current ? current.id : null}
          allowDeselect={false}
          disabled={disabled || setPreset.isPending}
          onChange={(value) =>
            value && value !== summary.preset && setPreset.mutate(value, { onError: notifyError })
          }
        />
      </Tooltip>
      <Menu position="bottom-start" width={220}>
        <Menu.Target>
          <ActionIcon variant="subtle" size="sm" aria-label={t('preset.actions')}>
            <IconDots size={16} />
          </ActionIcon>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item leftSection={<IconDeviceFloppy size={14} />} onClick={() => setSaving(true)}>
            {t('preset.save')}
          </Menu.Item>
          <Menu.Item
            leftSection={<IconUpload size={14} />}
            onClick={() => fileRef.current?.click()}
          >
            {t('preset.import')}
          </Menu.Item>
          <Menu.Item
            leftSection={<IconDownload size={14} />}
            disabled={!current}
            onClick={() => void onExport()}
          >
            {t('preset.export')}
          </Menu.Item>
          <Menu.Item
            color="red"
            leftSection={<IconTrash size={14} />}
            disabled={!current || current.builtin !== false}
            onClick={onDelete}
          >
            {t('preset.delete')}
          </Menu.Item>
        </Menu.Dropdown>
      </Menu>
      <input
        ref={fileRef}
        type="file"
        accept=".json,application/json"
        hidden
        data-testid="preset-import"
        onChange={(e) => void onImportFile(e)}
      />
      {auto && (
        <Text size="xs" c="dimmed" style={{ whiteSpace: 'nowrap' }}>
          {focal != null
            ? t('preset.autoFocal', { focal: formatNumber(focal) })
            : t('preset.autoDefault')}
        </Text>
      )}
      <SavePresetModal projectId={summary.id} opened={saving} onClose={() => setSaving(false)} />
    </Group>
  );
}

function SavePresetModal({
  projectId,
  opened,
  onClose,
}: {
  projectId: string;
  opened: boolean;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const save = useSavePreset(projectId);
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const submit = () =>
    save.mutate(
      { title: title.trim(), description: description.trim() },
      {
        onSuccess: (preset) => {
          notifications.show({ message: t('preset.saved', { title: preset.title }) });
          setTitle('');
          setDescription('');
          onClose();
        },
        onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
      },
    );
  return (
    <Modal opened={opened} onClose={onClose} title={t('preset.saveTitle')} size="md">
      <Stack gap="sm">
        <Text size="sm" c="dimmed">
          {t('preset.saveHint')}
        </Text>
        <TextInput
          label={t('preset.name')}
          value={title}
          maxLength={60}
          data-autofocus
          onChange={(e) => setTitle(e.currentTarget.value)}
        />
        <Textarea
          label={t('preset.description')}
          value={description}
          maxLength={500}
          rows={3}
          onChange={(e) => setDescription(e.currentTarget.value)}
        />
        <Group justify="flex-end" gap="xs">
          <Button variant="default" onClick={onClose}>
            {t('preset.cancel')}
          </Button>
          <Button onClick={submit} loading={save.isPending} disabled={!title.trim()}>
            {t('preset.confirm')}
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
