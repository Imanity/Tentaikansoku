import {
  Group,
  Input,
  NumberInput,
  SegmentedControl,
  Select,
  Slider,
  Stack,
  Switch,
  Text,
  TextInput,
  UnstyledButton,
} from '@mantine/core';
import { IconChevronDown, IconChevronRight } from '@tabler/icons-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  type Field,
  fieldKind,
  lowerBound,
  numberStep,
  type ObjectSchema,
  type PropertySchema,
  splitFields,
  upperBound,
} from './schema';

interface SchemaFormProps {
  schema: ObjectSchema;
  values: Record<string, unknown>;
  onChange: (name: string, value: unknown) => void;
  disabled?: boolean;
}

/** 由后端 JSON Schema 自动生成的参数表单：基础参数直接展示，其余收进「高级」。 */
export function SchemaForm({ schema, values, onChange, disabled = false }: SchemaFormProps) {
  const { t } = useTranslation();
  const [showAdvanced, setShowAdvanced] = useState(false);
  const { basic, advanced } = splitFields(schema);

  if (basic.length + advanced.length === 0) {
    return (
      <Text c="dimmed" size="sm">
        {t('panel.noParams')}
      </Text>
    );
  }

  const renderField = ([name, prop]: Field) => (
    <SchemaField
      key={name}
      name={name}
      prop={prop}
      value={values[name] ?? prop.default}
      onChange={(value) => onChange(name, value)}
      disabled={disabled}
    />
  );

  return (
    <Stack gap="md">
      {basic.map(renderField)}
      {advanced.length > 0 && (
        <>
          <UnstyledButton onClick={() => setShowAdvanced((v) => !v)} aria-expanded={showAdvanced}>
            <Group gap={4}>
              {showAdvanced ? <IconChevronDown size={16} /> : <IconChevronRight size={16} />}
              <Text size="sm" fw={500}>
                {t('panel.advanced')} ({advanced.length})
              </Text>
            </Group>
          </UnstyledButton>
          {showAdvanced && <Stack gap="md">{advanced.map(renderField)}</Stack>}
        </>
      )}
    </Stack>
  );
}

interface SchemaFieldProps {
  name: string;
  prop: PropertySchema;
  value: unknown;
  onChange: (value: unknown) => void;
  disabled: boolean;
}

function SchemaField({ name, prop, value, onChange, disabled }: SchemaFieldProps) {
  const label = prop.title ?? name;
  const description = prop.description;

  switch (fieldKind(prop)) {
    case 'enum': {
      const options = (prop.enum ?? []).map((v) => ({
        value: String(v),
        label: prop['x-ui']?.labels?.[String(v)] ?? String(v),
      }));
      if (prop['x-ui']?.widget === 'segmented') {
        return (
          <Input.Wrapper label={label} description={description}>
            <SegmentedControl
              fullWidth
              data={options}
              value={String(value)}
              onChange={onChange}
              disabled={disabled}
            />
          </Input.Wrapper>
        );
      }
      return (
        <Select
          label={label}
          description={description}
          data={options}
          value={value === undefined ? null : String(value)}
          onChange={(v) => v !== null && onChange(v)}
          allowDeselect={false}
          disabled={disabled}
        />
      );
    }
    case 'boolean':
      return (
        <Switch
          label={label}
          description={description}
          checked={Boolean(value)}
          onChange={(e) => onChange(e.currentTarget.checked)}
          disabled={disabled}
        />
      );
    case 'slider': {
      const numeric = typeof value === 'number' ? value : Number(value ?? 0);
      return (
        <Input.Wrapper label={label} description={description}>
          <Group gap="sm" wrap="nowrap" mt={4}>
            <Slider
              style={{ flex: 1 }}
              min={lowerBound(prop)}
              max={upperBound(prop)}
              step={numberStep(prop)}
              value={numeric}
              onChange={onChange}
              disabled={disabled}
              thumbLabel={label}
            />
            <Text size="sm" w={52} ta="right" ff="monospace">
              {numeric}
            </Text>
          </Group>
        </Input.Wrapper>
      );
    }
    case 'number':
      return (
        <NumberInput
          label={label}
          description={description}
          min={lowerBound(prop)}
          max={upperBound(prop)}
          step={numberStep(prop)}
          allowDecimal={prop.type === 'number'}
          value={typeof value === 'number' ? value : ''}
          onChange={(v) => typeof v === 'number' && onChange(v)}
          disabled={disabled}
        />
      );
    case 'text':
      return (
        <TextInput
          label={label}
          description={description}
          value={typeof value === 'string' ? value : ''}
          onChange={(e) => onChange(e.currentTarget.value)}
          disabled={disabled}
        />
      );
    case 'unsupported':
      return (
        <TextInput label={label} description={description} value={JSON.stringify(value)} disabled />
      );
  }
}
