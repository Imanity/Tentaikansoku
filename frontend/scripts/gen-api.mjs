// 从后端导出 OpenAPI 并生成前端类型：src/api/generated/{openapi.json,schema.ts}
// 用法：pnpm gen:api（需要已在 backend/ 执行过 uv sync）
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const frontend = resolve(fileURLToPath(new URL('..', import.meta.url)));
const backend = resolve(frontend, '../backend');
const outDir = join(frontend, 'src/api/generated');
const openapi = join(outDir, 'openapi.json');
const schema = join(outDir, 'schema.ts');

function findUv() {
  const probe = spawnSync('uv', ['--version'], { stdio: 'ignore', shell: false });
  if (probe.status === 0) return ['uv'];
  const appdata = process.env.APPDATA;
  if (appdata) {
    const candidate = join(appdata, 'Python', 'Python312', 'Scripts', 'uv.exe');
    if (existsSync(candidate)) return [candidate];
  }
  return ['python', '-m', 'uv'];
}

function run(cmd, args, cwd) {
  const result = spawnSync(cmd, args, { cwd, stdio: 'inherit', shell: false });
  if (result.status !== 0) {
    console.error(`命令失败：${cmd} ${args.join(' ')}`);
    process.exit(result.status ?? 1);
  }
}

const [uv, ...uvPrefix] = findUv();
run(uv, [...uvPrefix, 'run', 'tks', 'export-openapi', openapi], backend);
// --default-non-nullable false：带默认值的请求字段保持可选
// （Pydantic 在序列化模式下会把响应字段列入 required，不受影响）
const cli = join(frontend, 'node_modules/openapi-typescript/bin/cli.js');
run(process.execPath, [cli, openapi, '-o', schema, '--default-non-nullable', 'false'], frontend);
