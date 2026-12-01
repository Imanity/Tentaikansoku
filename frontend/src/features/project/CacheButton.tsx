import { ActionIcon, Button, Group, Modal, Stack, Table, Text, Tooltip } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconDatabase } from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useCacheUsage, useCleanCache } from '@/api/queries';
import type { CacheScope } from '@/api/types';
import { errorMessage } from '@/i18n';
import { formatBytes } from '@/lib/format';

/** 缓存占用与清理（PRJ-06）：顶栏按钮，打开对话框查看并清理。 */
export function CacheButton({ projectId, running }: { projectId: string; running: boolean }) {
  const { t } = useTranslation();
  const [opened, setOpened] = useState(false);
  return (
    <>
      <Tooltip label={t('cache.title')}>
        <ActionIcon
          variant="default"
          size="lg"
          onClick={() => setOpened(true)}
          aria-label={t('cache.title')}
        >
          <IconDatabase size={16} />
        </ActionIcon>
      </Tooltip>
      <Modal opened={opened} onClose={() => setOpened(false)} title={t('cache.title')} size="md">
        {opened && <CacheDetails projectId={projectId} running={running} />}
      </Modal>
    </>
  );
}

function CacheDetails({ projectId, running }: { projectId: string; running: boolean }) {
  const { t } = useTranslation();
  const usage = useCacheUsage(projectId);
  const clean = useCleanCache(projectId);
  const [confirmAll, setConfirmAll] = useState(false);
  const data = usage.data;
  const run = (scope: CacheScope) =>
    clean.mutate(scope, {
      onSuccess: (after) => {
        setConfirmAll(false);
        notifications.show({
          message: t('cache.cleaned', { size: formatBytes(after.total_bytes) }),
        });
      },
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });
  const rows: [string, number | undefined, string][] = [
    [t('cache.inUse'), data?.in_use_bytes, t('cache.inUseHint')],
    [
      t('cache.unused'),
      data?.unused_bytes,
      t('cache.unusedHint', { count: data?.unused_artifacts ?? 0 }),
    ],
    [t('cache.tiles'), data?.tiles_bytes, t('cache.tilesHint')],
    [t('cache.temp'), data?.temp_bytes, t('cache.tempHint')],
  ];
  return (
    <Stack gap="sm">
      <Table>
        <Table.Tbody>
          {rows.map(([label, bytes, hint]) => (
            <Table.Tr key={label}>
              <Table.Td>
                <Text size="sm">{label}</Text>
                <Text size="xs" c="dimmed">
                  {hint}
                </Text>
              </Table.Td>
              <Table.Td ta="right" style={{ whiteSpace: 'nowrap' }}>
                {bytes === undefined ? '—' : formatBytes(bytes)}
              </Table.Td>
            </Table.Tr>
          ))}
          <Table.Tr>
            <Table.Td fw={600}>{t('cache.total')}</Table.Td>
            <Table.Td ta="right" fw={600}>
              {data ? formatBytes(data.total_bytes) : '—'}
            </Table.Td>
          </Table.Tr>
        </Table.Tbody>
      </Table>
      {running && (
        <Text size="xs" c="yellow">
          {t('cache.running')}
        </Text>
      )}
      <Group gap="xs" justify="flex-end">
        <Button
          variant="default"
          size="xs"
          disabled={running || !data || data.tiles_bytes === 0}
          loading={clean.isPending && clean.variables === 'tiles'}
          onClick={() => run('tiles')}
        >
          {t('cache.cleanTiles')}
        </Button>
        <Button
          size="xs"
          disabled={running || !data || data.unused_bytes + data.temp_bytes === 0}
          loading={clean.isPending && clean.variables === 'unused'}
          onClick={() => run('unused')}
        >
          {t('cache.cleanUnused')}
        </Button>
        <Button
          size="xs"
          color="red"
          variant={confirmAll ? 'filled' : 'light'}
          disabled={running || !data || data.total_bytes === 0}
          loading={clean.isPending && clean.variables === 'all'}
          onClick={() => (confirmAll ? run('all') : setConfirmAll(true))}
        >
          {confirmAll ? t('cache.confirmAll') : t('cache.cleanAll')}
        </Button>
      </Group>
    </Stack>
  );
}
