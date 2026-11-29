import { Badge, Button, Group, Loader, Stack, Table, Tabs, Text, Title } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconRestore } from '@tabler/icons-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useOperators, useSetStepParams, useStepParams } from '@/api/queries';
import type { StepInfo, StepStatus } from '@/api/types';
import { asObjectSchema } from '@/features/params/schema';
import { SchemaForm } from '@/features/params/SchemaForm';
import { statusMeta } from '@/features/pipeline/statusMeta';
import { errorMessage } from '@/i18n';
import { formatNumber } from '@/lib/format';
import { useEventStore } from '@/stores/eventStore';

const SAVE_DEBOUNCE_MS = 400;

interface StepPanelProps {
  projectId: string;
  step: StepInfo;
  status: StepStatus;
}

/** 右侧面板：当前步骤的参数（自动保存）与指标。父组件以 key={step.id} 重置内部状态。 */
export function StepPanel({ projectId, step, status }: StepPanelProps) {
  const { t } = useTranslation();
  const meta = statusMeta(status);
  return (
    <Stack gap="sm" h="100%">
      <Group justify="space-between" wrap="nowrap">
        <Title order={5}>{step.title}</Title>
        <Badge color={meta.color} variant="light">
          {t(`status.${status}`)}
        </Badge>
      </Group>
      {step.error && (
        <Text size="xs" c="red">
          {step.error}
        </Text>
      )}
      <Tabs defaultValue="params" keepMounted={false}>
        <Tabs.List>
          <Tabs.Tab value="params">{t('panel.params')}</Tabs.Tab>
          <Tabs.Tab value="metrics">{t('panel.metrics')}</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="params" pt="sm">
          <ParamsTab projectId={projectId} step={step} />
        </Tabs.Panel>
        <Tabs.Panel value="metrics" pt="sm">
          <MetricsTab stepId={step.id} />
        </Tabs.Panel>
      </Tabs>
    </Stack>
  );
}

function ParamsTab({ projectId, step }: { projectId: string; step: StepInfo }) {
  const { t } = useTranslation();
  const operators = useOperators();
  const params = useStepParams(projectId, step.id);
  const save = useSetStepParams(projectId, step.id);
  const [draft, setDraft] = useState<Record<string, unknown> | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  useEffect(() => () => clearTimeout(timer.current), []);

  const operator = operators.data?.find((op) => op.id === step.operator);
  if (!operator || !params.data) return <Loader size="sm" />;

  const values = draft ?? params.data.values;
  const modified = Object.keys(params.data.overrides).length > 0;

  const commit = (next: Record<string, unknown>) => {
    save.mutate(next, {
      onError: (error) => {
        setDraft(null);
        notifications.show({ color: 'red', message: errorMessage(t, error) });
      },
    });
  };

  const handleChange = (name: string, value: unknown) => {
    const next = { ...values, [name]: value };
    setDraft(next);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => commit(next), SAVE_DEBOUNCE_MS);
  };

  const reset = () => {
    clearTimeout(timer.current);
    setDraft(null);
    commit({});
  };

  return (
    <Stack gap="sm">
      <Group gap="xs" h={22}>
        {modified && (
          <>
            <Badge size="sm" variant="outline">
              {t('panel.modified')}
            </Badge>
            <Button
              size="compact-xs"
              variant="subtle"
              leftSection={<IconRestore size={14} />}
              onClick={reset}
            >
              {t('panel.reset')}
            </Button>
          </>
        )}
        {save.isPending && <Loader size="xs" />}
      </Group>
      <SchemaForm
        schema={asObjectSchema(operator.params_schema)}
        values={values}
        onChange={handleChange}
      />
    </Stack>
  );
}

function MetricsTab({ stepId }: { stepId: string }) {
  const { t } = useTranslation();
  const metrics = useEventStore((s) => s.metrics[stepId]);
  const entries = Object.entries(metrics ?? {});
  if (entries.length === 0) {
    return (
      <Text size="sm" c="dimmed">
        {t('panel.noMetrics')}
      </Text>
    );
  }
  return (
    <Table striped withTableBorder fz="sm">
      <Table.Tbody>
        {entries.map(([name, value]) => (
          <Table.Tr key={name}>
            <Table.Td ff="monospace">{name}</Table.Td>
            <Table.Td ta="right" ff="monospace">
              {formatNumber(value)}
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}
