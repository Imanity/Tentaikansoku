import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { PresetInfo, ProjectSummary } from '@/api/types';
import { renderWithProviders } from '@/test/render';

import { PresetPicker } from './PresetPicker';

const save = vi.fn();
const remove = vi.fn();
let presets: PresetInfo[] = [];

vi.mock('@/api/queries', () => ({
  usePresets: () => ({ data: presets }),
  useSetPreset: () => ({ isPending: false, mutate: vi.fn() }),
  useSavePreset: () => ({ isPending: false, mutate: save }),
  useDeletePreset: () => ({ isPending: false, mutate: remove }),
  useImportPreset: () => ({ isPending: false, mutate: vi.fn() }),
  fetchPresetExport: vi.fn(),
}));

const preset = (id: string, title: string, builtin: boolean): PresetInfo => ({
  id,
  template: 'fixed',
  title,
  description: '',
  params: {},
  builtin,
});

const summary = (selected: string): ProjectSummary =>
  ({
    id: 'p1',
    template: { id: 'fixed', title: '固定机位', description: '' },
    preset: selected,
    preset_auto: false,
  }) as unknown as ProjectSummary;

describe('PresetPicker', () => {
  beforeEach(() => {
    save.mockClear();
    remove.mockClear();
    presets = [preset('fixed_wide', '固定机位·广角', true), preset('user_abc', '我的银河', false)];
  });

  it('saves the current parameters as a preset', async () => {
    renderWithProviders(<PresetPicker summary={summary('fixed_wide')} disabled={false} />);
    await userEvent.click(screen.getByRole('button', { name: '预设操作' }));
    expect(screen.getByRole('menuitem', { name: '删除当前预设' })).toBeDisabled();
    await userEvent.click(screen.getByRole('menuitem', { name: '把当前参数存为预设…' }));
    await userEvent.type(screen.getByLabelText('预设名'), '  我的设置 ');
    await userEvent.click(screen.getByRole('button', { name: '保存' }));
    expect(save).toHaveBeenCalledWith({ title: '我的设置', description: '' }, expect.anything());
  });

  it('deletes a user preset', async () => {
    renderWithProviders(<PresetPicker summary={summary('user_abc')} disabled={false} />);
    expect(screen.getByDisplayValue('我的银河')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '预设操作' }));
    await userEvent.click(screen.getByRole('menuitem', { name: '删除当前预设' }));
    expect(remove).toHaveBeenCalledWith('user_abc', expect.anything());
  });
});
