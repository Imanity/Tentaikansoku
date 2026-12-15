import { expect, test, type APIRequestContext } from '@playwright/test';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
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
  const sourceFile = process.env.TKS_PANORAMA_SOURCES_JSON;
  const sourcePaths: string[] = sourceFile
    ? (JSON.parse(await readFile(sourceFile, 'utf8')) as string[])
    : [E2E.photos];
  if (!Array.isArray(sourcePaths) || !sourcePaths.every((value) => typeof value === 'string'))
    throw new Error('Invalid panorama source list');
  await request.put(`/api/projects/${pid}/review-policy`, { headers, data: { policy: 'never' } });
  await request.put(`/api/projects/${pid}/sources`, { headers, data: { paths: sourcePaths } });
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
  const background = page.getByRole('combobox', { name: '天空背景匹配' });
  await expect(background).toHaveValue('按重叠天区匹配RGB背景');
  await background.click();
  await page.getByRole('option', { name: '保留原始背景', exact: true }).click();
  await expect(page.getByRole('button', { name: '更新代理预览' })).toBeDisabled();
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  const unmatched = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as { atlas_key: string };
  expect(unmatched.atlas_key).not.toBe(atlas.atlas_key);
  await background.click();
  await page.getByRole('option', { name: '按重叠天区匹配RGB背景', exact: true }).click();
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  const restored = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as { atlas_key: string };
  expect(restored.atlas_key).toBe(atlas.atlas_key);
  await background.click();
  await page.getByRole('option', { name: '二维渐变匹配（实验）', exact: true }).click();
  await expect(page.getByRole('button', { name: '生成全尺寸导出' })).toBeDisabled();
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  const spatial = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as {
    atlas_key: string;
    settings: { photometric: string };
    photometry_model: string;
    photometry_spatial_fallback: boolean;
  };
  expect(spatial.settings.photometric).toBe('quadratic');
  expect(spatial.atlas_key).not.toBe(atlas.atlas_key);
  expect(spatial.photometry_spatial_fallback).toBe(spatial.photometry_model !== 'quadratic');
  await background.click();
  await page.getByRole('option', { name: '共享背景场（实验）', exact: true }).click();
  await expect(page.getByRole('button', { name: '生成全尺寸导出' })).toBeDisabled();
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  const shared = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as {
    atlas_key: string;
    photometry_model: string;
    photometry_shared_fallback: boolean;
    photometry_regional_preview_url?: string | null;
  };
  expect(shared.atlas_key).not.toBe(atlas.atlas_key);
  expect(shared.photometry_shared_fallback).toBe(shared.photometry_model !== 'shared');
  await expect(
    page.getByText(
      shared.photometry_model === 'constant_headroom'
        ? '同样采样的常量匹配更合适，已采用共同黑位常量修正；未应用空间场。'
        : shared.photometry_shared_fallback
          ? '共享背景验证不足，已回退常量；常量不通过则保留原始背景。'
          : '共享背景已通过空间留出验证，优于常量匹配。',
      { exact: true },
    ),
  ).toBeVisible();
  const sharedCapture = process.env.TKS_CAPTURE_ACCEPTANCE;
  if (shared.photometry_regional_preview_url) {
    await page.getByText('查看候选的区域验证', { exact: true }).click();
    await expect(page.getByRole('img', { name: '背景候选区域验证图' })).toBeVisible();
    if (sharedCapture) {
      await mkdir(sharedCapture, { recursive: true });
      await page.getByRole('img', { name: '背景候选区域验证图' }).scrollIntoViewIfNeeded();
      await page.screenshot({
        path: join(sharedCapture, 'panorama-regional.jpg'),
        type: 'jpeg',
        quality: 88,
      });
    }
  }
  if (sharedCapture) {
    await mkdir(sharedCapture, { recursive: true });
    await page.screenshot({
      path: join(sharedCapture, 'panorama-shared.jpg'),
      type: 'jpeg',
      quality: 88,
    });
    await page
      .getByText(/共享背景已通过|共享背景验证不足|同样采样的常量匹配更合适/)
      .scrollIntoViewIfNeeded();
    await page.screenshot({
      path: join(sharedCapture, 'panorama-shared-status.jpg'),
      type: 'jpeg',
      quality: 88,
    });
  }
  await background.click();
  await page.getByRole('option', { name: '按重叠天区匹配RGB背景', exact: true }).click();
  await page.getByRole('combobox', { name: '拼接融合' }).click();
  await page.getByRole('option', { name: '图割接缝（实验·单源）', exact: true }).click();
  await expect(page.getByLabel('每处最多帧数')).toHaveValue('1');
  await expect(page.getByLabel('每处最多帧数')).toBeDisabled();
  await page.getByRole('button', { name: '生成天空全景', exact: true }).click();
  await expect(page.getByRole('button', { name: '重新生成天空全景' })).toBeEnabled({
    timeout: 120_000,
  });
  const graph = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as {
    atlas_key: string;
    settings: { fusion: string; max_frames: number };
    seam_changed_fraction: number;
  };
  expect(graph.settings.fusion).toBe('graph_cut');
  expect(graph.settings.max_frames).toBe(1);
  expect(graph.seam_changed_fraction).toBeGreaterThanOrEqual(0);
  expect(graph.atlas_key).not.toBe(atlas.atlas_key);
  await page.getByRole('button', { name: '诊断恒星通量', exact: true }).click();
  await expect(page.getByText('恒星通量诊断（未应用）', { exact: true })).toBeVisible({
    timeout: 120_000,
  });
  await expect(page.getByRole('button', { name: '诊断恒星通量', exact: true })).toBeEnabled();
  const diagnosed = (await (
    await request.get(`/api/projects/${pid}/panorama`, { headers })
  ).json()) as {
    atlas_key: string;
    gain_diagnostic: { applied: boolean };
  };
  expect(diagnosed.atlas_key).toBe(graph.atlas_key);
  expect(diagnosed.gain_diagnostic.applied).toBe(false);
  const capture = process.env.TKS_CAPTURE_ACCEPTANCE;
  const screenshot = async (name: string) => {
    if (capture) {
      await mkdir(capture, { recursive: true });
      await page.screenshot({ path: join(capture, name), type: 'jpeg', quality: 85 });
    }
  };
  if (capture) {
    await page.getByText('恒星通量诊断（未应用）', { exact: true }).scrollIntoViewIfNeeded();
    await page.getByText(/颗星超过旧固定跨度但与测量噪声相容/).scrollIntoViewIfNeeded();
    await screenshot('00-stellar-gain-diagnostic.jpg');
    await page
      .getByText('在质量允许的重叠区移动接缝并避开亮星；每处选用1张原片，不混合颜色。')
      .scrollIntoViewIfNeeded();
    await screenshot('00-graph-cut-settings.jpg');
    await page
      .getByText(
        /已通过留出验证并匹配背景|背景无需修正或验证不足|二维背景已通过空间留出验证|二维背景验证不足/,
      )
      .scrollIntoViewIfNeeded();
    await screenshot('00-background-matching.jpg');
  }
  await page.getByLabel('输出宽度').fill('1600');
  await page.getByLabel('输出高度').fill('900');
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
  expect(after.atlas_key).toBe(graph.atlas_key);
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
          input: {
            frames: sourceFile ? sourcePaths.length : E2E.frames,
            width: sourceFile ? null : 640,
            height: sourceFile ? null : 420,
            interval_seconds: sourceFile ? null : 180,
            real_sample: Boolean(sourceFile),
          },
          measurements,
        },
        null,
        2,
      ),
    );
  }
});
