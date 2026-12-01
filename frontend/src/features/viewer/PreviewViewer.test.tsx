import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { StepInfo } from '@/api/types';
import { useEventStore } from '@/stores/eventStore';
import { useExclusionEditStore, useMaskEditStore } from '@/stores/maskEditStore';
import { renderWithProviders } from '@/test/render';

import { PreviewViewer } from './PreviewViewer';

vi.mock('@/features/gradient/ExclusionEditor', () => ({
  default: ({ imageUrl }: { imageUrl: string }) => <div>editor {imageUrl}</div>,
}));

const step = (operator: string): StepInfo => ({
  id: 'gradient',
  operator,
  title: '去除背景梯度',
  status: 'done',
  cache_key: 'k',
  depends_on: [],
  previews: [
    { name: 'result', url: '/p/result.png' },
    { name: 'samples', url: '/p/samples.png' },
  ],
});

describe('PreviewViewer', () => {
  beforeEach(() => {
    useEventStore.getState().reset('p');
    useExclusionEditStore.setState({ active: false, draft: null, tool: 'exclude' });
  });

  it('draws gradient exclusions on the samples preview', async () => {
    renderWithProviders(<PreviewViewer step={step('gradient_remove')} projectId="p" />);
    expect(screen.getByRole('img')).toHaveAttribute('src', expect.stringContaining('samples'));
    await userEvent.click(screen.getByRole('button', { name: '排除区域' }));
    expect(useExclusionEditStore.getState().active).toBe(true);
    expect(await screen.findByText(/editor \/p\/samples\.png/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '排除区域' }));
    expect(screen.queryByText(/editor/)).not.toBeInTheDocument();
  });

  it('offers exclusions only for gradient removal', () => {
    renderWithProviders(<PreviewViewer step={step('star_reduce')} projectId="p" />);
    expect(screen.queryByRole('button', { name: '排除区域' })).not.toBeInTheDocument();
  });
});

describe('stroke edit stores', () => {
  it('keep mask and exclusion drafts apart', () => {
    useMaskEditStore.setState({ draft: null, tool: 'sky' });
    useExclusionEditStore.setState({ draft: null, tool: 'exclude' });
    useExclusionEditStore
      .getState()
      .add({ label: 'exclude', radius: 0.02, points: [[0.5, 0.5]] }, []);
    expect(useExclusionEditStore.getState().draft).toHaveLength(1);
    expect(useMaskEditStore.getState().draft).toBeNull();
    expect(useMaskEditStore.getState().tool).toBe('sky');
  });
});
