import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import type { ScenarioInfo } from '@/api/types';
import { toggleGround } from '@/features/frames/frameModel';
import { renderWithProviders } from '@/test/render';

import { ScenarioCard } from './ScenarioCard';

const scenario = (extra: Partial<ScenarioInfo>): ScenarioInfo => ({
  scene: 'tracking',
  confidence: 0.9,
  reasons: ['相邻帧星点位移 0.2 像素'],
  recommended_template: 'tracking',
  current_template: 'fixed',
  fresh: true,
  ...extra,
});

describe('ScenarioCard', () => {
  it('offers to switch to the recommended template', async () => {
    const onSwitch = vi.fn();
    renderWithProviders(
      <ScenarioCard
        scenario={scenario({})}
        groundFrames={0}
        switching={false}
        onSwitchTemplate={onSwitch}
      />,
    );
    expect(screen.getByText('识别为：赤道仪跟踪（置信度 90%）')).toBeInTheDocument();
    expect(
      screen.getByText('当前模板为「固定机位」，建议切换到「赤道仪跟踪」'),
    ).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: '切换到赤道仪跟踪' }));
    expect(onSwitch).toHaveBeenCalledWith('tracking');
  });

  it('asks for ground frames once on the tracking template', () => {
    renderWithProviders(
      <ScenarioCard
        scenario={scenario({ current_template: 'tracking' })}
        groundFrames={0}
        switching={false}
        onSwitchTemplate={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
    expect(screen.getByText(/按 G/)).toBeInTheDocument();
  });
});

describe('toggleGround', () => {
  it('adds and removes a frame', () => {
    expect(toggleGround(['b'], 'a')).toEqual(['a', 'b']);
    expect(toggleGround(['a', 'b'], 'a')).toEqual(['b']);
  });
});
