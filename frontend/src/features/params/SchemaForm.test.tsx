import { fireEvent, screen } from '@testing-library/react';

import { renderWithProviders } from '@/test/render';

import { fieldKind, numberStep, type ObjectSchema, splitFields } from './schema';
import { SchemaForm } from './SchemaForm';

const schema: ObjectSchema = {
  type: 'object',
  properties: {
    frames: {
      type: 'integer',
      title: '帧数',
      minimum: 2,
      maximum: 64,
      default: 12,
      'x-ui': { basic: true, widget: 'slider' },
    },
    method: {
      type: 'string',
      title: '合并方式',
      enum: ['mean', 'median', 'max'],
      default: 'mean',
      'x-ui': { basic: true, widget: 'select' },
    },
    seed: { type: 'integer', title: '随机种子', default: 42 },
    enabled: { type: 'boolean', title: '启用', default: true },
  },
};

describe('schema helpers', () => {
  const prop = (name: string) => {
    const p = schema.properties?.[name];
    if (!p) throw new Error(`missing ${name}`);
    return p;
  };

  it('derives widget kinds from schema and x-ui hints', () => {
    expect(fieldKind(prop('frames'))).toBe('slider');
    expect(fieldKind(prop('method'))).toBe('enum');
    expect(fieldKind(prop('seed'))).toBe('number');
    expect(fieldKind(prop('enabled'))).toBe('boolean');
    expect(fieldKind({ type: 'number', 'x-ui': { widget: 'slider' } })).toBe('number'); // 无界不能用滑块
  });

  it('splits basic and advanced fields in declaration order', () => {
    const { basic, advanced } = splitFields(schema);
    expect(basic.map(([n]) => n)).toEqual(['frames', 'method']);
    expect(advanced.map(([n]) => n)).toEqual(['seed', 'enabled']);
  });

  it('computes number steps', () => {
    expect(numberStep({ type: 'integer' })).toBe(1);
    expect(numberStep({ type: 'number', minimum: 0, maximum: 2 })).toBeCloseTo(0.02);
    expect(numberStep({ type: 'number', 'x-ui': { step: 0.05 } })).toBe(0.05);
  });
});

describe('SchemaForm', () => {
  it('shows translated enum labels while submitting stable API values', async () => {
    const onChange = vi.fn();
    renderWithProviders(
      <SchemaForm
        schema={{
          properties: {
            method: {
              type: 'string',
              title: '分割算法',
              enum: ['auto', 'classic'],
              'x-ui': {
                basic: true,
                widget: 'select',
                labels: { auto: '自动（优先 AI）', classic: '经典分割' },
              },
            },
          },
        }}
        values={{ method: 'auto' }}
        onChange={onChange}
      />,
    );
    expect(screen.getByDisplayValue('自动（优先 AI）')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('combobox', { name: '分割算法' }));
    fireEvent.click(await screen.findByRole('option', { name: '经典分割' }));
    expect(onChange).toHaveBeenCalledWith('method', 'classic');
  });
  it('shows basic fields and hides advanced ones until expanded', () => {
    renderWithProviders(
      <SchemaForm schema={schema} values={{ frames: 12, method: 'mean' }} onChange={() => {}} />,
    );
    expect(screen.getByText('帧数')).toBeInTheDocument();
    expect(screen.getByText('合并方式')).toBeInTheDocument();
    expect(screen.queryByLabelText('随机种子')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /高级/ }));
    expect(screen.getByLabelText('随机种子')).toBeInTheDocument();
  });

  it('reports changes with the field name', () => {
    const onChange = vi.fn();
    renderWithProviders(
      <SchemaForm schema={schema} values={{ enabled: true }} onChange={onChange} />,
    );
    fireEvent.click(screen.getByRole('button', { name: /高级/ }));
    fireEvent.click(screen.getByLabelText('启用'));
    expect(onChange).toHaveBeenCalledWith('enabled', false);
  });

  it('renders an empty state for schemas without properties', () => {
    renderWithProviders(<SchemaForm schema={{ type: 'object' }} values={{}} onChange={() => {}} />);
    expect(screen.getByText('此步骤没有参数')).toBeInTheDocument();
  });
});
