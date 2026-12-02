import { screen } from '@testing-library/react';

import type { StepInfo } from '@/api/types';
import { renderWithProviders } from '@/test/render';

import { JobProgress } from './JobProgress';
import { PipelineBar } from './PipelineBar';

const step: StepInfo = {
  id: 'meteors',
  operator: 'meteor_detect',
  title: '流星识别',
  status: 'running',
  cache_key: 'k',
  depends_on: [],
  previews: [],
};

it('keeps a completed frame stage below 100% until the entire step finishes', () => {
  renderWithProviders(
    <PipelineBar
      steps={[step]}
      statusOf={(s) => s.status}
      progress={{
        meteors: { current: 8, total: 8, message: '检测线状目标', etaS: null, fraction: 0.85 },
      }}
      selected={null}
      onSelect={() => undefined}
    />,
  );
  expect(screen.getByText('85%')).toBeInTheDocument();
  expect(screen.queryByText('100%')).not.toBeInTheDocument();
});

it('uses the phase fraction for overall progress even when there are no candidates', () => {
  renderWithProviders(
    <JobProgress
      job={{ id: 'j', plan: ['meteors'] }}
      steps={[step]}
      statusOf={(s) => s.status}
      progress={{
        meteors: { current: 0, total: 0, message: '生成审核图', etaS: null, fraction: 0.9 },
      }}
      onCancel={() => undefined}
      cancelling={false}
    />,
  );
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '90');
});
