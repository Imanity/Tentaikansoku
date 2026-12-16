// S1 端到端（M3 验收）：固定机位合成序列，从新建项目到下载导出结果。
// - 四个阶段：① 导入（选文件夹、按焦距推荐预设）② 检查（检查卡）③ 合成（一键处理）④ 导出（下载）；
// - NFR-01：导入不自动运行，显式启动，四个检查点逐一批准；
// - 流星（M4）：合成照片中有一颗流星，检查卡与「流星」视图中可见，按 R 否决只让贴回与导出过期；
// - 修改合成参数后再一键处理，只重算合成与导出（上游全部命中缓存）。
import { type APIRequestContext, expect, type Locator, test } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';

import { E2E } from './env';

const HEADERS = { 'X-TKS-Token': E2E.token };

interface StepState {
  id: string;
  status: string;
}

async function steps(request: APIRequestContext, pid: string): Promise<StepState[]> {
  const resp = await request.get(`/api/projects/${pid}`, { headers: HEADERS });
  expect(resp.ok()).toBeTruthy();
  return ((await resp.json()) as { steps: StepState[] }).steps;
}

async function waitAllDone(request: APIRequestContext, pid: string): Promise<void> {
  await expect
    .poll(async () => (await steps(request, pid)).every((s) => s.status === 'done'), {
      timeout: 240_000,
      intervals: [1000],
    })
    .toBe(true);
}

test('S1：手动开始 → 四个审核检查点 → 导出，改合成参数只重算下游', async ({ page, request }) => {
  let clicks = 0;
  const click = async (target: Locator) => {
    clicks += 1;
    await target.click();
  };

  // ① 导入
  await page.goto(`/?token=${E2E.token}`);
  await click(page.getByRole('button', { name: '新建项目' }));
  await page.getByLabel('项目名').fill('e2e');
  await page.getByLabel('保存位置').fill(E2E.projects);
  await click(page.getByRole('button', { name: '创建' }));
  await expect(page).toHaveURL(/\/project\/[0-9a-f]{32}/);
  const pid = /project\/([0-9a-f]{32})/.exec(page.url())?.[1] ?? '';

  await click(page.getByRole('button', { name: '选择照片文件夹' }));
  // 选择文件本身不计入点击数（NFR-01）
  const pathInput = page.getByPlaceholder('输入或粘贴路径');
  // 等初始目录加载完成，避免根目录异步回填与输入绝对路径竞争。
  await expect(page.getByRole('button', { name: '选择当前文件夹' })).toBeEnabled();
  await pathInput.fill(E2E.photos);
  await expect(pathInput).toHaveValue(E2E.photos);
  await pathInput.press('Enter');
  await expect(page.getByText(`此文件夹有 ${E2E.frames} 张照片`)).toBeVisible();
  await page.getByRole('button', { name: '选择当前文件夹' }).click();
  await expect(page.getByText('按 14mm 自动推荐')).toBeVisible();

  // 导入只登记源文件，必须等用户显式启动。
  await expect(
    page.getByText('照片已添加，尚未开始处理。准备好后点击顶部「开始处理」。'),
  ).toBeVisible();
  const beforeStart = await request.get(`/api/projects/${pid}/events`, { headers: HEADERS });
  expect(
    ((await beforeStart.json()) as { type: string }[]).some((e) => e.type === 'job.started'),
  ).toBe(false);
  expect((await steps(request, pid)).every((s) => s.status === 'idle')).toBe(true);
  const captureDir = process.env.TKS_CAPTURE_WORKFLOW;
  if (captureDir) {
    await mkdir(captureDir, { recursive: true });
    await expect(page.getByText(/^已添加 \d+ 个文件/)).toBeHidden({ timeout: 10_000 });
    await page.screenshot({
      path: resolve(captureDir, 'workflow_ready.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await click(page.getByRole('button', { name: '开始处理', exact: true }));
  for (const [step, next] of [
    ['scenario', 'segment'],
    ['segment', 'align'],
    ['align', 'meteors'],
    ['meteors', 'atlas'],
  ]) {
    await expect
      .poll(async () => (await steps(request, pid)).find((s) => s.id === step)?.status, {
        timeout: 240_000,
      })
      .toBe('needs_review');
    // 审核事件先于任务收尾发布；等到任务释放资源后再检查下游保持未运行。
    await expect
      .poll(async () => (await steps(request, pid)).find((s) => s.id === next)?.status)
      .toBe('idle');
    await expect(page.getByRole('button', { name: '开始处理', exact: true })).toBeDisabled();
    if (step === 'meteors') {
      await expect(page.getByRole('listbox', { name: '流星候选' })).toBeVisible();
    }
    if (captureDir && (step === 'segment' || step === 'meteors')) {
      await page.waitForLoadState('networkidle');
      await page.screenshot({
        path: resolve(captureDir, `workflow_${step}.jpg`),
        type: 'jpeg',
        quality: 85,
      });
    }
    await click(page.getByRole('button', { name: '看起来没问题，继续' }));
  }
  await waitAllDone(request, pid);

  // 完整处理结束后直接打开最终合成，不需要再点结果页。
  await expect(page.getByRole('radio', { name: '堆栈结果', exact: true })).toBeChecked();
  await expect(page.getByRole('radio', { name: '合成', exact: true })).toBeChecked();
  if (captureDir) {
    await page.waitForLoadState('networkidle');
    await page.screenshot({
      path: resolve(captureDir, 'workflow_final.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }

  await expect(page.getByText(/^天空实际堆栈：\d+ 帧$/)).toBeVisible();
  await expect(page.getByText(/^地景实际堆栈：\d+ 帧$/)).toBeVisible();

  // ④ 导出：主路径无需额外切换视图。
  const download = page.waitForEvent('download');
  await click(page.getByRole('link', { name: 'JPEG' }));
  expect((await download).suggestedFilename()).toBe('result.jpg');
  expect(clicks).toBeLessThanOrEqual(9);

  // ② 检查：检查卡显示自动结果（可选步骤，不计入主路径点击）
  await page.getByText('检查', { exact: true }).click();
  await expect(page.getByText('天空蒙版')).toBeVisible();
  await expect(page.getByText(/^分割评分 \d+%/)).toBeVisible();
  await expect(page.getByText(/^识别为：固定机位/)).toBeVisible(); // 场景识别（PRE-09）
  await expect(page.getByText(/基准帧：第 \d+ 帧/)).toBeVisible();
  await expect(page.getByText(/^流星 1 · /)).toBeVisible();

  // 流星审核：键盘 R 否决唯一的候选，只有贴回与导出过期
  await page.getByRole('button', { name: '审核流星' }).click();
  const tile = page.getByRole('listbox', { name: '流星候选' }).getByRole('option');
  await expect(tile).toHaveCount(1);
  await expect(tile).toContainText('自动接受');
  const autoBackground = await tile.evaluate(
    (el) => el.ownerDocument.defaultView?.getComputedStyle(el).backgroundColor,
  );
  await page.getByRole('button', { name: '接受（A）' }).click();
  await expect(tile).toContainText('已接受');
  const acceptedBackground = await tile.evaluate(
    (el) => el.ownerDocument.defaultView?.getComputedStyle(el).backgroundColor,
  );
  expect(acceptedBackground).not.toBe(autoBackground);
  if (captureDir) {
    await page.screenshot({
      path: resolve(captureDir, 'workflow_meteors_accepted.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await page.keyboard.press('r');
  await expect(tile).toContainText('已否决');
  expect(
    await tile.evaluate((el) => el.ownerDocument.defaultView?.getComputedStyle(el).backgroundColor),
  ).not.toBe(acceptedBackground);
  await expect(tile.locator('img').locator('..')).toHaveCSS('opacity', '1');
  if (captureDir) {
    await page.screenshot({
      path: resolve(captureDir, 'workflow_meteors_rejected.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await expect
    .poll(async () =>
      (await steps(request, pid)).filter((s) => s.status !== 'done').map((s) => s.id),
    )
    .toEqual(['extract', 'paste', 'export']);
  const review = await request.get(`/api/projects/${pid}/inputs/meteor-review`, {
    headers: HEADERS,
  });
  expect(Object.values(((await review.json()) as { decisions: object }).decisions)).toEqual([
    'reject',
  ]);

  // 修改合成参数只重算下游：上游步骤全部命中缓存
  const params = await request.get(`/api/projects/${pid}/steps/compose/params`, {
    headers: HEADERS,
  });
  const values = ((await params.json()) as { values: Record<string, unknown> }).values;
  const put = await request.put(`/api/projects/${pid}/steps/compose/params`, {
    headers: HEADERS,
    data: { ...values, edge_shift_px: 2 },
  });
  expect(put.ok()).toBeTruthy();
  await page.getByText('堆栈结果', { exact: true }).click();
  await page.getByText('天空', { exact: true }).click();
  await expect(page.getByRole('radio', { name: '天空', exact: true })).toBeChecked();
  await page.getByRole('button', { name: '开始处理', exact: true }).click();
  await waitAllDone(request, pid);
  await expect(page.getByRole('radio', { name: '合成', exact: true })).toBeChecked();
  await page.getByRole('main').getByText('帧', { exact: true }).click();
  await expect(page.getByRole('radio', { name: '帧', exact: true })).toBeChecked();

  const events = (await (
    await request.get(`/api/projects/${pid}/events`, { headers: HEADERS })
  ).json()) as {
    type: string;
    job_id: string | null;
    step: string | null;
    payload: { status?: string };
  }[];
  const lastJob = events.filter((e) => e.type === 'job.started').at(-1)?.job_id;
  const final = new Map<string, string>();
  for (const e of events) {
    if (e.type === 'step.status' && e.job_id === lastJob && e.step && e.payload.status) {
      final.set(e.step, e.payload.status);
    }
  }
  const upstream = [
    'ingest',
    'calibrate',
    'decode',
    'analyze',
    'scenario',
    'segment',
    'align',
    'meteors',
    'atlas',
    'view',
    'stack',
    'ground',
  ];
  for (const step of upstream) expect(final.get(step)).toBe('cached');
  // 重新打开时从持久化事件恢复真实计数，而不是把已选帧数当作堆栈数。
  await page.reload();
  await expect(page.getByText(/^天空实际堆栈：\d+ 帧$/)).toBeVisible();
  await expect(page.getByText(/^地景实际堆栈：\d+ 帧$/)).toBeVisible();
  expect(final.get('compose')).toBe('done');
  expect(final.get('gradient')).toBe('done');
  expect(final.get('stars')).toBe('done');
  expect(final.get('paste')).toBe('done');
  expect(final.get('export')).toBe('done');

  // 天空 / 地景分别配置择优上限，自动保存并只重算堆栈及下游。
  // 天空默认全部帧（0），地景默认择优 1 张（ADR-0022）。
  for (const [step, title, initial, count] of [
    ['stack', '天空堆栈', '0', 4],
    ['ground', '地景堆栈', '1', 2],
  ] as const) {
    await page.getByRole('button', { name: new RegExp(`^${title}`) }).click();
    const limit = page.getByLabel('最多堆栈帧数', { exact: true });
    await expect(limit).toBeVisible();
    await expect(limit).toHaveValue(initial);
    await limit.fill(String(count));
    await expect
      .poll(async () => {
        const response = await request.get(`/api/projects/${pid}/steps/${step}/params`, {
          headers: HEADERS,
        });
        return ((await response.json()) as { values: { max_frames: number } }).values.max_frames;
      })
      .toBe(count);
    const selectionCapture = process.env.TKS_CAPTURE_SELECTION;
    if (selectionCapture) {
      await mkdir(selectionCapture, { recursive: true });
      await page.screenshot({
        path: resolve(selectionCapture, `ui_${step}_limit.jpg`),
        type: 'jpeg',
        quality: 85,
      });
    }
  }
  await page.getByRole('button', { name: '开始处理', exact: true }).click();
  await waitAllDone(request, pid);
  await expect(page.getByText('天空实际堆栈：4 帧', { exact: true })).toBeVisible();
  await expect(page.getByText('地景实际堆栈：2 帧', { exact: true })).toBeVisible();
  await expect(page.getByRole('radio', { name: '合成', exact: true })).toBeChecked();
  const candidates = await request.get(`/api/projects/${pid}/meteors`, { headers: HEADERS });
  expect(((await candidates.json()) as { frames_checked: number }).frames_checked).toBe(E2E.frames);
  await page.getByRole('button', { name: /^去除背景梯度/ }).click();
  await page.getByText(/^高级 \(/).click();
  const edgeProtection = page.getByRole('switch', { name: /^边界色彩保护/ });
  await expect(edgeProtection).toBeChecked();
  const seamCapture = process.env.TKS_CAPTURE_SEAM;
  if (seamCapture) {
    await mkdir(seamCapture, { recursive: true });
    await edgeProtection.scrollIntoViewIfNeeded();
    await page.screenshot({
      path: resolve(seamCapture, 'ui_boundary_protection.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  // 结果精修独立于识别审核：先恢复候选，再从成片中隐藏 / 恢复，不重跑流星提取。
  await request.put(`/api/projects/${pid}/inputs/meteor-review`, {
    headers: HEADERS,
    data: { decisions: {} },
  });
  await page.getByRole('button', { name: '开始处理', exact: true }).click();
  await waitAllDone(request, pid);
  await page.getByRole('button', { name: '流星与精修', exact: true }).click();
  const keep = page.getByRole('switch', { name: '保留当前流星' });
  await expect(keep).toBeChecked();
  const beforeRefine = await request.get(`/api/projects/${pid}/results`, { headers: HEADERS });
  const extracted = (await beforeRefine.json()) as { meteors: { candidate: string }[] };
  expect(extracted.meteors.length).toBeGreaterThan(0);
  await page.getByRole('listbox', { name: '已提取流星' }).getByRole('option').first().click();
  const refineCapture = process.env.TKS_CAPTURE_REFINEMENT;
  if (refineCapture) {
    await mkdir(refineCapture, { recursive: true });
    await page.waitForLoadState('networkidle');
    await page.screenshot({
      path: resolve(refineCapture, 'ui_refinement.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await keep.click();
  await expect(keep).not.toBeChecked();
  await page.getByRole('button', { name: '撤销', exact: true }).click();
  await expect(keep).toBeChecked();
  await keep.click();
  const savedBeforePreview = (await (
    await request.get(`/api/projects/${pid}/results`, { headers: HEADERS })
  ).json()) as { image: { key: string; width: number }; exports_fresh: boolean };
  const inputsBeforePreview = await (
    await request.get(`/api/projects/${pid}/inputs/meteor-refinement`, { headers: HEADERS })
  ).json();
  await page.getByRole('button', { name: '100% 局部预览', exact: true }).click();
  const previewDialog = page.getByRole('dialog', { name: '100% 局部预览' });
  const comparison = previewDialog.getByRole('slider', { name: '局部草稿前后对比' });
  await expect(comparison).toBeVisible();
  await expect(previewDialog.getByText('已保存结果', { exact: true })).toBeVisible();
  await expect(previewDialog.getByText('本次草稿', { exact: true })).toBeVisible();
  await comparison.focus();
  await page.keyboard.press('ArrowRight');
  await expect(comparison).toHaveAttribute('aria-valuenow', '55');
  await previewDialog.getByRole('button', { name: '原始像素 1:1' }).click();
  await expect
    .poll(async () =>
      Math.round(
        (await previewDialog.locator('img[src*="/before.png"]').boundingBox())?.width ?? 0,
      ),
    )
    // 局部区域最长 640 像素，不超过结果宽度（默认全景视角下结果宽度随投影变化）
    .toBe(Math.min(640, savedBeforePreview.image.width));
  const previewCapture = process.env.TKS_CAPTURE_PREVIEW;
  if (previewCapture) {
    await mkdir(previewCapture, { recursive: true });
    await page.waitForLoadState('networkidle');
    await page.screenshot({
      path: resolve(previewCapture, 'ui_draft_preview.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await previewDialog.getByRole('button', { name: '返回精修' }).click();
  await expect(keep).not.toBeChecked();
  await page.getByText('天空中央', { exact: true }).click();
  const skyRequest = page.waitForRequest(
    (r) => r.method() === 'POST' && r.url().endsWith('/result-previews'),
  );
  await page.getByRole('button', { name: '100% 局部预览', exact: true }).click();
  expect((await skyRequest).postDataJSON().candidate).toBeNull();
  await expect(previewDialog.getByRole('slider', { name: '局部草稿前后对比' })).toBeVisible();
  await previewDialog.getByRole('button', { name: '返回精修' }).click();
  const unchangedResult = (await (
    await request.get(`/api/projects/${pid}/results`, { headers: HEADERS })
  ).json()) as typeof savedBeforePreview;
  expect(unchangedResult.image.key).toBe(savedBeforePreview.image.key);
  expect(unchangedResult.exports_fresh).toBe(true);
  expect(
    await (
      await request.get(`/api/projects/${pid}/inputs/meteor-refinement`, { headers: HEADERS })
    ).json(),
  ).toEqual(inputsBeforePreview);
  await page.getByRole('button', { name: '应用并更新结果与导出' }).click();
  await waitAllDone(request, pid);
  await expect(page.getByRole('button', { name: '应用并更新结果与导出' })).toBeDisabled();
  const allEvents = (await (
    await request.get(`/api/projects/${pid}/events`, { headers: HEADERS })
  ).json()) as { type: string; job_id?: string; step?: string; payload: { status?: string } }[];
  const refineJob = allEvents.filter((e) => e.type === 'job.started').at(-1)?.job_id;
  const recomputed = allEvents
    .filter(
      (e) => e.job_id === refineJob && e.type === 'step.status' && e.payload.status === 'done',
    )
    .map((e) => e.step);
  expect(recomputed).toEqual(['paste', 'export']);
  const stored = (await (
    await request.get(`/api/projects/${pid}/inputs/meteor-refinement`, { headers: HEADERS })
  ).json()) as { edits: Record<string, { enabled: boolean }> };
  expect(stored.edits[extracted.meteors[0]?.candidate ?? '']?.enabled).toBe(false);
  if (refineCapture) {
    await page.screenshot({
      path: resolve(refineCapture, 'ui_hidden.jpg'),
      type: 'jpeg',
      quality: 85,
    });
  }
  await page.reload();
  await page.getByText('堆栈结果', { exact: true }).click();
  await page.getByRole('button', { name: '流星与精修', exact: true }).click();
  await expect(page.getByRole('switch', { name: '保留当前流星' })).not.toBeChecked();
  await page.getByRole('button', { name: '恢复当前流星' }).click();
  await page.getByRole('button', { name: '应用并更新结果与导出' }).click();
  await waitAllDone(request, pid);
  await expect(page.getByRole('switch', { name: '保留当前流星' })).toBeChecked();
  await page.getByLabel('全部流星亮度', { exact: true }).fill('0.8');
  await page.getByLabel('缩星强度', { exact: true }).fill('0.6');
  await page.getByRole('button', { name: '应用并更新结果与导出' }).click();
  await waitAllDone(request, pid);
  await expect(page.getByRole('button', { name: '应用并更新结果与导出' })).toBeDisabled();
  const tuningEvents = (await (
    await request.get(`/api/projects/${pid}/events`, { headers: HEADERS })
  ).json()) as typeof allEvents;
  const tuningJob = tuningEvents.filter((e) => e.type === 'job.started').at(-1)?.job_id;
  expect(
    tuningEvents
      .filter(
        (e) => e.job_id === tuningJob && e.type === 'step.status' && e.payload.status === 'done',
      )
      .map((e) => e.step),
  ).toEqual(['stars', 'paste', 'export']);
});
