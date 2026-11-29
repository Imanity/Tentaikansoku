import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { FrameEntry } from '@/api/types';
import { renderWithProviders } from '@/test/render';

import { FrameTile } from './FramesPanel';

const base: FrameEntry = {
  id: '0123456789abcdef',
  index: 4,
  name: 'DSC05358.ARW',
  source: 'E:/photos/DSC05358.ARW',
  kind: 'raw',
  width: 7008,
  height: 4672,
  metadata: {},
  thumbnail_url: '/api/projects/p/frames/0123456789abcdef/thumbnail?key=k',
  excluded: false,
};

describe('FrameTile', () => {
  it('shows index, thumbnail with token and selection state', async () => {
    const onSelect = vi.fn();
    renderWithProviders(<FrameTile frame={base} selected reference={null} onSelect={onSelect} />);
    const tile = screen.getByRole('option', { name: 'DSC05358.ARW' });
    expect(tile).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByText('5')).toBeInTheDocument();
    expect(tile.querySelector('img')?.getAttribute('src')).toContain('&token=');
    await userEvent.click(tile);
    expect(onSelect).toHaveBeenCalledWith(base.id);
  });

  it('marks excluded, reference and suspicious frames', () => {
    const frame: FrameEntry = {
      ...base,
      excluded: true,
      quality: {
        star_count: 10,
        fwhm: 6,
        eccentricity: 0.3,
        background: 0.02,
        noise: 0.001,
        score: -5,
        flags: ['blurry'],
      },
    };
    renderWithProviders(
      <FrameTile
        frame={frame}
        selected={false}
        reference={{ id: base.id, manual: true }}
        onSelect={() => undefined}
      />,
    );
    const tile = screen.getByRole('option');
    expect(tile).toHaveAttribute('data-excluded');
    expect(screen.getByLabelText('已剔除')).toBeInTheDocument();
    expect(screen.getByLabelText('基准帧')).toBeInTheDocument();
    expect(screen.getByLabelText('模糊（失焦 / 抖动）')).toBeInTheDocument();
  });
});
