// 端到端测试（Playwright）：启动后端与前端开发服务，用合成照片跑通「导入 → 检查 → 合成 → 导出」。
// 本机可用 PW_CHANNEL=chrome / msedge 使用已安装的浏览器；CI 中先执行 playwright install chromium。
import { defineConfig, devices } from '@playwright/test';

import { BACKEND_DIR, E2E, uvCommand } from './e2e/env';

const quote = (s: string) => (s.includes(' ') ? `"${s}"` : s);
const uv = uvCommand().map(quote).join(' ');

export default defineConfig({
  testDir: './e2e',
  timeout: 300_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  globalSetup: './e2e/global-setup.ts',
  use: {
    baseURL: `http://127.0.0.1:${E2E.uiPort}`,
    viewport: { width: 1440, height: 900 },
    locale: 'zh-CN',
    trace: 'retain-on-failure',
    acceptDownloads: true,
    ...(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}),
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: [
    {
      command: `${uv} run tks serve`,
      cwd: BACKEND_DIR,
      url: `http://127.0.0.1:${E2E.apiPort}/api/system/health`,
      env: {
        TKS_TOKEN: E2E.token,
        TKS_PORT: String(E2E.apiPort),
        TKS_DATA_DIR: E2E.data,
        // 开发模式：允许来自 Vite 开发服务（e2e 端口）的请求来源
        TKS_DEV: '1',
        TKS_DEV_FRONTEND_PORT: String(E2E.uiPort),
        TKS_MAX_WORKERS: '2',
        PYTHONUTF8: '1',
      },
      timeout: 120_000,
      reuseExistingServer: false,
    },
    {
      // --bypass-lock：允许与本机正在运行的开发服务（5173）同时存在
      command: `pnpm exec vite --port ${E2E.uiPort} --strictPort --bypass-lock`,
      url: `http://127.0.0.1:${E2E.uiPort}`,
      env: { TKS_PORT: String(E2E.apiPort) },
      timeout: 120_000,
      reuseExistingServer: false,
    },
  ],
});
