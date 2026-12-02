import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { renderWithProviders } from '@/test/render';

import { FramesPanel } from './FramesPanel';

const { run, setSources } = vi.hoisted(() => ({ run: vi.fn(), setSources: vi.fn() }));

vi.mock('@/api/queries', () => ({
  useSources: () => ({ data: { files: [], total_size: 0 } }),
  useRunJob: () => ({ mutate: run }),
  useSetSources: () => ({ mutate: setSources, isPending: false }),
}));
vi.mock('./CalibrationButton', () => ({ CalibrationButton: () => null }));
vi.mock('@/features/fs/FilePickerModal', () => ({
  FilePickerModal: ({ opened, onPick }: { opened: boolean; onPick: (path: string) => void }) =>
    opened ? <button onClick={() => onPick('/photos')}>选择测试文件夹</button> : null,
}));

it('registers photos without starting processing', async () => {
  run.mockClear();
  setSources.mockImplementation(
    (_input: unknown, options: { onSuccess: (info: { files: object[] }) => void }) =>
      options.onSuccess({ files: [{ name: 'sky.jpg' }] }),
  );
  renderWithProviders(
    <FramesPanel
      projectId="p1"
      frames={undefined}
      loading={false}
      selected={null}
      onSelect={() => undefined}
      running={false}
    />,
  );
  await userEvent.click(screen.getByRole('button', { name: '选择照片文件夹' }));
  await userEvent.click(screen.getByRole('button', { name: '选择测试文件夹' }));
  expect(setSources).toHaveBeenCalledWith(
    { paths: ['/photos'], prefer_raw: true },
    expect.any(Object),
  );
  expect(run).not.toHaveBeenCalled();
});
