/// <reference types="vitest/config" />
import { fileURLToPath, URL } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const apiPort = process.env.TKS_PORT ?? '8765';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  // 只在懒加载模块（结果页编辑器）里用到的依赖：预构建，避免开发服务在首次打开时
  // 发现新依赖、重新优化并整页刷新（页面状态丢失）
  optimizeDeps: { include: ['@mantine/hooks'] },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      // changeOrigin 使后端看到的 Host 为 127.0.0.1:<apiPort>，通过 Host 白名单校验
      '/api': { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true, ws: true },
    },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
