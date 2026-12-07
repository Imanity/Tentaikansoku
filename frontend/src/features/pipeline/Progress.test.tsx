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

it('shows transient preview progress without adding steps to the formal pipeline', () => {
  renderWithProviders(
    <JobProgress
      job={{ id: 'j', plan: ['result_stats', 'result_preview'] }}
      steps={[]}
      statusOf={(s) => s.status}
      progress={{
        result_preview: {
          current: 1,
          total: 2,
          message: '缩星局部预览',
          etaS: null,
          fraction: 0.5,
        },
      }}
      onCancel={() => undefined}
      cancelling={false}
    />,
  );
  expect(screen.getByText(/^100% 局部预览/)).toBeInTheDocument();
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '75');
});

it('accounts for every Hα draft stage without showing local-preview labels', () => {
  renderWithProviders(
    <JobProgress
      job={{
        id: 'ha',
        plan: [
          'ha_draft_source',
          'ha_draft_solve',
          'ha_draft_project',
          'ha_draft_layer',
          'ha_draft_apply',
          'ha_preview',
        ],
      }}
      steps={[]}
      statusOf={(s) => s.status}
      progress={{
        ha_draft_solve: { current: 20, total: 20, message: '匹配星表', etaS: null },
        ha_draft_project: { current: 5, total: 10, message: '投影巡天', etaS: null, fraction: 0.5 },
      }}
      onCancel={() => undefined}
      cancelling={false}
    />,
  );
  expect(Number(screen.getByRole('progressbar').getAttribute('aria-valuenow'))).toBeCloseTo(
    (100 * 2.5) / 6,
  );
  expect(screen.getByText(/^预览 Hα 底图/)).toBeInTheDocument();
});
