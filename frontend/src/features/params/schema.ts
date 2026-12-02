// 后端算子参数 JSON Schema（Pydantic 生成）的最小类型描述与辅助函数。
// x-ui 扩展约定见 docs/design/product.md §5。

export type Widget = 'slider' | 'select' | 'segmented' | 'switch' | 'number' | 'text';

export interface UiHints {
  basic?: boolean;
  widget?: Widget;
  step?: number;
  group?: string;
  labels?: Record<string, string>;
}

export interface PropertySchema {
  type?: 'integer' | 'number' | 'string' | 'boolean' | 'array' | 'object' | 'null';
  title?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  enum?: (string | number)[];
  'x-ui'?: UiHints;
}

export interface ObjectSchema {
  type?: 'object';
  title?: string;
  properties?: Record<string, PropertySchema>;
  required?: string[];
}

export type FieldKind = 'enum' | 'boolean' | 'slider' | 'number' | 'text' | 'unsupported';

export type Field = readonly [name: string, schema: PropertySchema];

export function fieldKind(prop: PropertySchema): FieldKind {
  if (prop.enum && prop.enum.length > 0) return 'enum';
  switch (prop.type) {
    case 'boolean':
      return 'boolean';
    case 'integer':
    case 'number': {
      const bounded = lowerBound(prop) !== undefined && upperBound(prop) !== undefined;
      return prop['x-ui']?.widget === 'slider' && bounded ? 'slider' : 'number';
    }
    case 'string':
      return 'text';
    default:
      return 'unsupported';
  }
}

export function lowerBound(prop: PropertySchema): number | undefined {
  return prop.minimum ?? prop.exclusiveMinimum;
}

export function upperBound(prop: PropertySchema): number | undefined {
  return prop.maximum ?? prop.exclusiveMaximum;
}

/** 数值步长：显式 x-ui.step；整数为 1；浮点为范围的 1/100。 */
export function numberStep(prop: PropertySchema): number {
  const explicit = prop['x-ui']?.step;
  if (explicit !== undefined) return explicit;
  if (prop.type === 'integer') return 1;
  const lo = lowerBound(prop);
  const hi = upperBound(prop);
  return lo !== undefined && hi !== undefined ? (hi - lo) / 100 : 0.01;
}

/** 按 x-ui.basic 拆分为基础 / 高级字段，保持声明顺序。 */
export function splitFields(schema: ObjectSchema): { basic: Field[]; advanced: Field[] } {
  const basic: Field[] = [];
  const advanced: Field[] = [];
  for (const [name, prop] of Object.entries(schema.properties ?? {})) {
    (prop['x-ui']?.basic ? basic : advanced).push([name, prop]);
  }
  return { basic, advanced };
}

export function asObjectSchema(raw: Record<string, unknown>): ObjectSchema {
  return raw as ObjectSchema;
}
