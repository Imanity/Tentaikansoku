import { Badge, Button, Group, Modal, Stack, Table, Text } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useCalibration, useSetCalibration } from '@/api/queries';
import type { CalibrationInfo } from '@/api/types';
import { FilePickerModal } from '@/features/fs/FilePickerModal';
import { errorMessage } from '@/i18n';
import { formatBytes } from '@/lib/format';

type CalibrationKind = 'darks' | 'flats' | 'biases';
const KINDS: readonly CalibrationKind[] = ['darks', 'flats', 'biases'];

/** 校准帧（IMP-07）：选择暗场 / 平场 / 偏置所在的文件夹（只收 RAW），校准步骤及其下游随之过期。 */
export function CalibrationButton({ projectId, running }: { projectId: string; running: boolean }) {
  const { t } = useTranslation();
  const [opened, setOpened] = useState(false);
  const calibration = useCalibration(projectId);
  const count = KINDS.reduce((n, k) => n + (calibration.data?.[k]?.length ?? 0), 0);
  return (
    <>
      <Button
        size="compact-xs"
        variant="subtle"
        onClick={() => setOpened(true)}
        rightSection={
          count > 0 ? (
            <Badge size="xs" variant="light">
              {count}
            </Badge>
          ) : undefined
        }
      >
        {t('calibration.button')}
      </Button>
      <Modal
        opened={opened}
        onClose={() => setOpened(false)}
        title={t('calibration.title')}
        size="lg"
      >
        {calibration.data && (
          <CalibrationEditor projectId={projectId} info={calibration.data} running={running} />
        )}
      </Modal>
    </>
  );
}

function CalibrationEditor({
  projectId,
  info,
  running,
}: {
  projectId: string;
  info: CalibrationInfo;
  running: boolean;
}) {
  const { t } = useTranslation();
  const setCalibration = useSetCalibration(projectId);
  const [picking, setPicking] = useState<CalibrationKind | null>(null);
  const paths = (kind: CalibrationKind) => (info[kind] ?? []).map((f) => f.path);
  const update = (kind: CalibrationKind, value: string[]) =>
    setCalibration.mutate(
      {
        darks: kind === 'darks' ? value : paths('darks'),
        flats: kind === 'flats' ? value : paths('flats'),
        biases: kind === 'biases' ? value : paths('biases'),
      },
      {
        onSuccess: (result) => {
          if (value.length > 0 && (result[kind] ?? []).length === 0) {
            notifications.show({ color: 'yellow', message: t('calibration.noRaw') });
          }
        },
        onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
      },
    );
  return (
    <Stack gap="sm">
      <Text size="sm" c="dimmed">
        {t('calibration.hint')}
      </Text>
      <Table>
        <Table.Tbody>
          {KINDS.map((kind) => {
            const files = info[kind] ?? [];
            const size = files.reduce((n, f) => n + f.size, 0);
            return (
              <Table.Tr key={kind}>
                <Table.Td>
                  <Text size="sm" fw={500}>
                    {t(`calibration.kinds.${kind}`)}
                  </Text>
                  <Text size="xs" c="dimmed">
                    {t(`calibration.hints.${kind}`)}
                  </Text>
                </Table.Td>
                <Table.Td style={{ whiteSpace: 'nowrap' }}>
                  <Text size="sm">
                    {files.length > 0
                      ? t('calibration.count', { count: files.length, size: formatBytes(size) })
                      : t('calibration.none')}
                  </Text>
                </Table.Td>
                <Table.Td>
                  <Group gap={4} wrap="nowrap" justify="flex-end">
                    <Button
                      size="compact-xs"
                      variant="default"
                      disabled={running}
                      loading={setCalibration.isPending && picking === kind}
                      onClick={() => setPicking(kind)}
                    >
                      {t('calibration.choose')}
                    </Button>
                    <Button
                      size="compact-xs"
                      variant="subtle"
                      color="red"
                      disabled={running || files.length === 0}
                      onClick={() => update(kind, [])}
                    >
                      {t('calibration.clear')}
                    </Button>
                  </Group>
                </Table.Td>
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
      <FilePickerModal
        opened={picking !== null}
        onClose={() => setPicking(null)}
        mode="directory"
        onPick={(path) => {
          if (picking) update(picking, [path]);
          setPicking(null);
        }}
      />
    </Stack>
  );
}
