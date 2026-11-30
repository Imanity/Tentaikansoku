import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { useMaskEditStore } from '@/stores/maskEditStore';
import { renderWithProviders } from '@/test/render';

import { MaskEditToolbar } from './MaskEditToolbar';

function setup(overrides: Partial<Parameters<typeof MaskEditToolbar>[0]> = {}) {
  const props = {
    strokeCount: 2,
    dirty: true,
    saving: false,
    running: false,
    maskFresh: true,
    onUndo: vi.fn(),
    onClear: vi.fn(),
    onDiscard: vi.fn(),
    onApply: vi.fn(),
    ...overrides,
  };
  renderWithProviders(<MaskEditToolbar {...props} />);
  return props;
}

describe('MaskEditToolbar', () => {
  beforeEach(() => useMaskEditStore.setState({ tool: 'sky', radius: 0.01, draft: null }));

  it('switches tools and applies unsaved strokes', async () => {
    const props = setup();
    await userEvent.click(screen.getByText('加地景'));
    expect(useMaskEditStore.getState().tool).toBe('ground');
    await userEvent.click(screen.getByRole('button', { name: '应用并重新分割' }));
    expect(props.onApply).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/有未保存的修改/)).toBeInTheDocument();
  });

  it('supports undo and brush size shortcuts', async () => {
    const props = setup();
    await userEvent.keyboard('{Control>}z{/Control}');
    expect(props.onUndo).toHaveBeenCalledTimes(1);
    await userEvent.keyboard(']');
    expect(useMaskEditStore.getState().radius).toBeCloseTo(0.0125, 4);
  });

  it('disables apply without changes or while a job runs', () => {
    setup({ dirty: false, strokeCount: 0 });
    expect(screen.getByRole('button', { name: '应用并重新分割' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '放弃修改' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '撤销' })).toBeDisabled();
    expect(screen.getByText(/已保存 0 笔/)).toBeInTheDocument();
  });

  it('tells the user when saved strokes are not yet applied', () => {
    setup({ dirty: false, maskFresh: false, running: true });
    expect(screen.getByRole('button', { name: '应用并重新分割' })).toBeDisabled();
    expect(screen.getByText(/正在运行/)).toBeInTheDocument();
  });
});
