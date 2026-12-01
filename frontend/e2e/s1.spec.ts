// S1 端到端（M3 验收）：固定机位合成序列，从新建项目到下载导出结果。
// - 四个阶段：① 导入（选文件夹、按焦距推荐预设）② 检查（检查卡）③ 合成（一键处理）④ 导出（下载）；
// - NFR-01：主路径点击 ≤ 5 次（选择文件的操作不计）；
// - 流星（M4）：合成照片中有一颗流星，检查卡与「流星」视图中可见，按 R 否决只让贴回与导出过期；
// - 修改合成参数后再一键处理，只重算合成与导出（上游全部命中缓存）。
import { type APIRequestContext, expect, type Locator, test } from '@playwright/test';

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

test('S1：选择文件夹 → 一键处理 → 导出（≤ 5 次点击），改合成参数只重算下游', async ({
  page,
  request,
}) => {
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
  await pathInput.fill(E2E.photos);
  await pathInput.press('Enter');
  await expect(page.getByText(`此文件夹有 ${E2E.frames} 张照片`)).toBeVisible();
  await page.getByRole('button', { name: '选择当前文件夹' }).click();
  await expect(page.getByText('按 14mm 自动推荐')).toBeVisible();

  // ③ 合成：选好文件夹即自动一键处理到导出
  await waitAllDone(request, pid);

  // ② 检查：检查卡显示自动结果（可选步骤，不计入主路径点击）
  await page.getByText('检查', { exact: true }).click();
  await expect(page.getByText('天空蒙版')).toBeVisible();
  await expect(page.getByText(/^置信度 \d+%/)).toBeVisible();
  await expect(page.getByText(/^识别为：固定机位/)).toBeVisible(); // 场景识别（PRE-09）
  await expect(page.getByText(/基准帧：第 \d+ 帧/)).toBeVisible();
  await expect(page.getByText(/^流星 1 · /)).toBeVisible();

  // ④ 导出
  await click(page.getByText('堆栈结果', { exact: true }));
  const download = page.waitForEvent('download');
  await click(page.getByRole('link', { name: 'JPEG' }));
  expect((await download).suggestedFilename()).toBe('result.jpg');
  expect(clicks).toBeLessThanOrEqual(5);

  // 流星审核：键盘 R 否决唯一的候选，只有贴回与导出过期
  await page.getByText('检查', { exact: true }).click();
  await page.getByRole('button', { name: '审核流星' }).click();
  const tile = page.getByRole('listbox', { name: '流星候选' }).getByRole('option');
  await expect(tile).toHaveCount(1);
  await expect(tile).toContainText('自动接受');
  await page.keyboard.press('r');
  await expect(tile).toContainText('否决');
  await expect
    .poll(async () =>
      (await steps(request, pid)).filter((s) => s.status !== 'done').map((s) => s.id),
    )
    .toEqual(['paste', 'export']);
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
  await page.getByRole('button', { name: '一键处理' }).click();
  await waitAllDone(request, pid);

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
    'stack',
    'ground',
  ];
  for (const step of upstream) expect(final.get(step)).toBe('cached');
  expect(final.get('compose')).toBe('done');
  expect(final.get('gradient')).toBe('done');
  expect(final.get('stars')).toBe('done');
  expect(final.get('paste')).toBe('done');
  expect(final.get('export')).toBe('done');
});
