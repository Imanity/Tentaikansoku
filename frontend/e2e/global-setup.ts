import { spawnSync } from 'node:child_process';
import { mkdirSync, rmSync } from 'node:fs';

import { BACKEND_DIR, E2E, uvCommand } from './env';

/** 生成合成照片，清空项目保存位置（后端在此之前已由 webServer 启动）。 */
export default function globalSetup(): void {
  rmSync(E2E.projects, { recursive: true, force: true });
  mkdirSync(E2E.projects, { recursive: true });
  const [uv, ...prefix] = uvCommand();
  const result = spawnSync(
    uv,
    [
      ...prefix,
      'run',
      'python',
      'scripts/make_synthetic_photos.py',
      '--out',
      E2E.photos,
      '--frames',
      String(E2E.frames),
    ],
    { cwd: BACKEND_DIR, stdio: 'inherit' },
  );
  if (result.status !== 0) throw new Error('生成合成照片失败');
}
