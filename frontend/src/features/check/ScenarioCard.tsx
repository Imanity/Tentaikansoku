import { Badge, Button, Card, Group, Stack, Text } from '@mantine/core';
import { IconCompass } from '@tabler/icons-react';
import { useTranslation } from 'react-i18next';

import type { ScenarioInfo } from '@/api/types';

interface ScenarioCardProps {
  scenario: ScenarioInfo;
  groundFrames: number;
  switching: boolean;
  onSwitchTemplate: (template: string) => void;
}

/** 场景识别卡（PRE-09）：识别结果、理由，推荐模板与当前不同时一键切换。 */
export function ScenarioCard({
  scenario,
  groundFrames,
  switching,
  onSwitchTemplate,
}: ScenarioCardProps) {
  const { t } = useTranslation();
  const recommended = scenario.recommended_template ?? null;
  const mismatch = recommended !== null && recommended !== scenario.current_template;
  const confidence = Math.round((scenario.confidence ?? 0) * 100);
  return (
    <Card
      withBorder
      padding="sm"
      style={mismatch ? { borderColor: 'var(--mantine-color-orange-6)' } : undefined}
    >
      <Group gap="xs" mb="xs" wrap="nowrap">
        <IconCompass size={18} />
        <Text fw={600} size="sm">
          {t('scenario.title')}
        </Text>
        <Badge size="sm" variant="light" ml="auto" color={mismatch ? 'orange' : 'teal'}>
          {mismatch ? t('check.checkIt') : t('check.ok')}
        </Badge>
      </Group>
      <Stack gap={2}>
        <Text size="sm">
          {t('scenario.result', {
            scene: t(`scenario.scenes.${scenario.scene ?? 'unknown'}`),
            confidence,
          })}
        </Text>
        {(scenario.reasons ?? []).map((reason) => (
          <Text key={reason} size="xs" c="dimmed">
            {reason}
          </Text>
        ))}
        {scenario.scene === 'panorama' && (
          <Text size="xs" c="yellow">
            {t('scenario.panoramaLater')}
          </Text>
        )}
        {mismatch && (
          <Text size="xs" c="orange" mt={4}>
            {t('scenario.mismatch', {
              current: t(`scenario.templates.${scenario.current_template}`),
              recommended: t(`scenario.templates.${recommended}`),
            })}
          </Text>
        )}
        {scenario.current_template === 'tracking' && groundFrames === 0 && (
          <Text size="xs" c="yellow" mt={4}>
            {t('scenario.needGround')}
          </Text>
        )}
      </Stack>
      {mismatch && (
        <Group gap="xs" mt="sm">
          <Button
            size="compact-sm"
            loading={switching}
            onClick={() => onSwitchTemplate(recommended)}
          >
            {t('scenario.switch', { template: t(`scenario.templates.${recommended}`) })}
          </Button>
        </Group>
      )}
    </Card>
  );
}
