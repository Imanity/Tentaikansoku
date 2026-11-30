// 端到端测试的共享设置：临时目录、端口、令牌，以及找到 uv 的方式（与 scripts/gen-api.mjs 一致）。
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(tmpdir(), 'tks-e2e');

export const E2E = {
  token: 'e2e-token',
  apiPort: 8766,
  uiPort: 5174,
  /** 合成照片（global-setup 生成）。 */
  photos: join(root, 'photos'),
  /** 新建项目的保存位置。 */
  projects: join(root, 'projects'),
  /** 后端的用户数据目录（最近项目等），与本机正常使用隔离。 */
  data: join(root, 'data'),
  frames: 7,
};

export const BACKEND_DIR = resolve(fileURLToPath(new URL('../../backend', import.meta.url)));

/** uv 可执行文件（PATH 中没有时用 Windows 下的默认安装位置，或 python -m uv）。 */
export function uvCommand(): string[] {
  const probe = spawnSync('uv', ['--version'], { stdio: 'ignore' });
  if (probe.status === 0) return ['uv'];
  const appdata = process.env.APPDATA;
  if (appdata) {
    const candidate = join(appdata, 'Python', 'Python312', 'Scripts', 'uv.exe');
    if (existsSync(candidate)) return [candidate];
  }
  return ['python', '-m', 'uv'];
}
