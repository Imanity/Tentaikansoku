import { expect, test, type APIRequestContext } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { E2E } from './env';

const headers = { 'X-TKS-Token': E2E.token };

async function run(request: APIRequestContext, pid: string, target: string) {
  const response = await request.post(`/api/projects/${pid}/jobs`, { headers, data: { target } });
  expect(response.status()).toBe(202);
  const job = (await response.json()) as { id: string };
  await expect
    .poll(
      async () => {
        const response = await request.get(`/api/projects/${pid}/jobs/${job.id}`, { headers });
        return ((await response.json()) as { status: string }).status;
      },
      { timeout: 120_000, intervals: [500] },
    )
    .toBe('done');
}

test('天空全景：单源拼接、时间轴取景、独立地景和透明导出', async ({ page, request }) => {
  page.setDefaultTimeout(20_000);
  const response = await request.post('/api/projects', {
    headers,
    data: { parent_dir: E2E.projects, name: '天空全景验收', template: 'fixed' },
  });
  expect(response.status()).toBe(201);
  const project = (await response.json()) as { id: string };
  const pid = project.id;
  await request.put(`/api/projects/${pid}/review-policy`, { headers, data: { policy: 'never' } });
  await request.put(`/api/projects/${pid}/sources`, { headers, data: { paths: [E2E.photos] } });
  await run(request, pid, 'scenario');
  await run(request, pid, 'segment');
  await page.goto(`/project/${pid}?token=${E2E.token}`);
  await page.getByText('天空全景', { exact: true }).click();
  await expect(page.getByLabel('每处最多帧数')).toHaveValue('1');
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  await expect(page.getByRole('img', { name: '天空全景预览' })).toBeVisible();
  const before = await request.get(`/api/projects/${pid}/panorama`, { headers });
  const atlas = (await before.json()) as {
    atlas_key: string;
    frames: { id: string; name: string }[];
  };
  await page.getByLabel('输出宽度').fill('1600');
  await page.getByLabel('输出高度').fill('900');
  const capture = process.env.TKS_CAPTURE_ACCEPTANCE;
  const screenshot = async (name: string) => {
    if (capture) {
      await mkdir(capture, { recursive: true });
      await page.screenshot({ path: join(capture, name), type: 'jpeg', quality: 85 });
    }
  };
  await screenshot('01-sky-panorama.jpg');
  const slider = page.getByRole('slider', { name: '星空运动时间轴' });
  await slider.focus();
  await slider.press('End');
  await expect(page.getByRole('button', { name: '更新代理预览' })).toBeEnabled({ timeout: 30_000 });
  await page.getByRole('combobox', { name: '基准地景', exact: true }).click();
  await page
    .getByRole('listbox', { name: '基准地景', exact: true })
    .getByRole('option', { name: atlas.frames[2].name, exact: true })
    .click();
  await page.getByRole('button', { name: '更新代理预览' }).click();
  await expect(page.getByText(/当前取景有效覆盖/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole('button', { name: '更新代理预览' })).toBeEnabled();
  await screenshot('02-time-and-ground.jpg');
  await page.getByRole('button', { name: '生成全尺寸导出' }).click();
  const download = page.getByRole('link', {
    name: '下载 sky_panorama_linear_16bit.png',
    exact: true,
  });
  await expect(download).toBeVisible({ timeout: 60_000 });
  const [saved] = await Promise.all([page.waitForEvent('download'), download.click()]);
  expect(saved.suggestedFilename()).toBe('sky_panorama_linear_16bit.png');
  const after = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as { atlas_key: string };
  expect(after.atlas_key).toBe(atlas.atlas_key);
  await screenshot('03-transparent-export.jpg');
  if (capture) {
    const response = await request.get(`/api/projects/${pid}/events`, { headers });
    const events = (await response.json()) as {
      type: string;
      step?: string;
      payload: Record<string, unknown>;
    }[];
    const measurements = events
      .filter(
        (event) =>
          event.step?.startsWith('pano_') &&
          (event.type === 'metric' ||
            (event.type === 'step.status' && event.payload.status === 'done')),
      )
      .map(({ type, step, payload }) => ({ type, step, payload }));
    await writeFile(
      join(capture, 'metrics.json'),
      JSON.stringify(
        {
          input: { frames: E2E.frames, width: 640, height: 420, interval_seconds: 180 },
          measurements,
        },
        null,
        2,
      ),
    );
  }
});
