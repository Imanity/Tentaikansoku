# 进度

> **每次工作收尾必须更新本文件**（规则见 AGENTS.md §9）。工作日志最新在上。

## 当前状态

| 项 | 状态 |
|---|---|
| 阶段 | M0 工程骨架完成（CI 工作流待首次运行验证），准备进入 M1 |
| 当前分支 | `feat/m0-skeleton`（尚未合并到 `main`） |
| 可运行内容 | `./scripts/dev.ps1` → 新建项目 → 运行演示管线（合成星场生成 → 叠加），实时进度 / 日志 / 预览 / 缓存 / 取消 |
| 测试 | 后端 51 个（含 WebSocket 与真实进程池）、前端 14 个，全部通过；mypy strict、import-linter、eslint、tsc 均通过 |
| 阻塞 | 无硬阻塞；M1 依赖 D4（真实样例数据） |

## 下一步

1. **推送分支并观察 CI 首次运行**，修复可能的平台差异（Linux 进程池、路径）。
2. **准备样例数据**（D4）：放在仓库外，建议目录结构：
   ```
   <样例根目录>/
   ├── s1_fixed_14mm_<相机>/     # 固定机位银河序列（10–50 张）
   ├── s2_meteor_<相机>/         # 含流星的序列
   ├── s4_pano_<相机>/           # 全景（多面板）
   └── raw_compat/<品牌>/        # 各品牌单张样片，用于兼容性测试
   ```
   通过环境变量 `TKS_SAMPLE_DATA` 指向该根目录。
3. **启动 M1**（[roadmap.md › M1](roadmap.md#m1-导入与浏览)），建议顺序：
   1. Spike S1：rawpy / LibRaw 对各品牌（含 CR3、新压缩 ARW、RAF）的解码兼容矩阵 + EXIF 库选型 → ADR
   2. Spike S3（存储）：zarr vs `.npy` memmap → ADR
   3. `ingest` / `decode` 算子与 `fixed` 模板雏形；源文件管理 API（`/sources`、`/frames`）
   4. 帧列表 UI、OpenSeadragon 大图查看器 + DZI 瓦片
   5. `analyze` 算子（sep 星点检测、质量指标、基准帧推荐）与质量图表（ECharts）

## 待决策

| ID | 问题 | 默认方案（未回复则按此执行） | 状态 |
|---|---|---|---|
| D1 | 交付形态：浏览器访问的本地 Web 服务，还是桌面应用外壳（Tauri / Electron）？ | 先做本地 Web 服务；M8 再评估 Tauri 外壳 | 按默认执行中 |
| D2 | 目标硬件：是否需要 GPU 加速？常用机器配置？ | CPU 优先；GPU 列为 P2 | 待确认 |
| D3 | 典型数据规模：单序列张数、单张像素、全景最大输出尺寸 | 单序列 ≤ 300 张 × 60MP；全景 ≤ 1 GP | 待确认 |
| D4 | 能否提供真实样例数据（各品牌 RAW、固定机位、流星、全景）？ | 必需，M1 前到位；放仓库外 | **待确认（M1 依赖）** |
| D5 | 是否开源？许可证？ | 按「闭源也可行」选型：只用 MIT/BSD/Apache/LGPL 依赖，避免直接链接 GPL | 待确认 |
| D6 | AI：仅本地模型，还是允许云端 LLM（如 Claude API）？ | 本地模型为主；云端 LLM 为可选功能，用户自备 API Key，默认关闭 | 待确认 |
| D7 | 界面语言 | 中文优先，i18n 预留英文（M0 已提供中英两套文案） | 按默认执行中 |
| D8 | 包管理工具 | Python 用 uv，前端用 pnpm | ✅ 已执行（M0） |

## 里程碑进度

| 里程碑 | 状态 | 备注 |
|---|---|---|
| M0 工程骨架 | ✅（CI 待验证） | 分支 `feat/m0-skeleton` |
| M1 导入与浏览 | ⏳ | 依赖 D4（样例数据） |
| M2 对齐与天空堆栈 | ⏳ | |
| M3 天地分离与合成（MVP） | ⏳ | |
| M4 流星 | ⏳ | |
| M5 后处理增强 | ⏳ | |
| M6 全景 | ⏳ | |
| M7 AI 介入 | ⏳ | 依赖 D6 |
| M8 打包发布 | ⏳ | 依赖 D1 |

## 风险登记

| 风险 | 影响 | 应对 |
|---|---|---|
| rawpy 绑定的 LibRaw 对新机型支持滞后 | 部分用户无法导入 | S1 实测；必要时自行编译 LibRaw / 提供 DNG 转换提示 |
| 广角对齐精度（畸变、大气折射） | 四角 / 地平线星点拖尾，核心体验受损 | S2 尽早验证；`rotation3d + 残差网格` 方案 |
| 天地分离在复杂地景（树枝、城市灯光、水面倒影）上效果差 | 需大量人工修正 | 约束式笔刷精修；M7 引入 AI 分割 |
| 大序列 / 全景的内存与磁盘占用 | 崩溃或极慢 | 分块执行、uint16 缓存、可关闭解码缓存 |
| 本地 Web 服务被其他网页调用 | 本地文件泄露 | 令牌 + Host / Origin 校验（M0 已实现并有测试） |
| 依赖版本很新（React 19、Mantine 9、Router 8、TS 7 已发布） | 旧经验失效、生态不兼容 | 写代码前核对类型定义；TS 固定 5.9 直到 typescript-eslint / openapi-typescript 支持 TS 7 |
| Starlette 建议测试客户端改用 `httpx2` | 未来版本可能移除 httpx 支持 | 该包未核实来源，暂保留 httpx 并过滤警告；升级 Starlette 时复查 |
| CI 工作流尚未实际运行 | 平台差异未暴露 | 推送后第一时间查看并修复 |
| 前端单包 760KB（gzip 240KB） | 本地应用影响很小 | M1 引入 OpenSeadragon / ECharts 时按路由拆包 |

## 工作日志

### 2026-11-29（三）CI 首次运行修复

- PR #1 的 CI：Linux 后端与前端通过；Windows 后端失败——Runner 控制台为 cp1252，import-linter 打印中文契约名时 `UnicodeEncodeError`。本地以 `PYTHONIOENCODING=cp1252` 复现，同时发现 `tks export-openapi` 也会因打印中文而崩溃。
- 修复：契约名改为 ASCII（中文说明移到注释）；新增 `logs.ensure_safe_stdio()`（stdout/stderr 遇到无法编码字符时转义），在 `cli.main` 与 `configure_logging` 中调用；CI 设置 `PYTHONUTF8=1`；新增回归测试；AGENTS.md 补充约定。

### 2026-11-29（二）M0 工程骨架

- **后端**（`backend/`）：
  - 管线框架：`Operator`（Pydantic 参数 + 声明式输入输出）、`Graph`（模板实例化、静态缓存键）、内容寻址 `ArtifactCache`（原子提交）、`Executor`（缓存命中、失败、取消）、`StepContext`（进度节流 + ETA、指标、预览、`map()` 串行 / 进程池并行、工作进程日志回传）。
  - 服务层：`EventBus`（SQLite 持久化 + 按 seq 有序推送）、`JobManager`（每项目单任务、spawn 进程池、job.finished 发布后才对外显示结束）、`ProjectService`（新建 / 打开 / 最近项目、参数覆盖、步骤状态推导）、只读文件浏览。
  - API：REST + WebSocket（`since` 补发、4403 / 4404 关闭码）、统一错误体（`message_key` 供前端翻译）、本地防护中间件（Host / Origin / 令牌）。
  - 演示算子 `demo_generate` / `demo_stack` 与合成星场生成器 v0（`tentaikansoku.testing.synthetic`）。
  - 工具链：uv、ruff（行尾 LF）、mypy strict、import-linter（分层 + core 禁止依赖）、pytest 51 个测试。
- **前端**（`frontend/`）：Vite + React 19 + TS 5.9 strict、Mantine 9 深色主题、React Router 8、TanStack Query、zustand、react-i18next（中 / 英）；起始页、新建 / 打开项目、后端文件选择对话框、项目页三栏 + 底部管线条 / 总进度 / 日志面板（过滤、搜索、自动滚动、导出）、`SchemaForm`（JSON Schema + x-ui 自动表单，参数修改防抖自动保存）、预览查看；OpenAPI → TS 类型生成；Vitest 14 个测试。
- **其他**：`scripts/dev.ps1`（含 `-NoBrowser`）、GitHub Actions CI、`.gitattributes`（统一 LF）、`.claude/launch.json`。
- **浏览器端到端实测**：新建项目 → 运行（进度、ETA、实时日志、预览）→ 重跑全部缓存命中 → 改参数只重算下游（「已过期」→「完成」）→ 星轨演示 → 取消 → 刷新页面日志完整回放；控制台无错误。
- **过程中修复的问题**：工作函数修改共享 kwargs 导致串行模式第二帧失败；`job.finished` 与 `finished_at` 的可见性顺序；WebSocket 错误令牌测试被默认请求头掩盖；openapi-typescript 默认把带默认值的请求字段当必填；Mantine 9 `Collapse` 在 jsdom 中不挂载内容（改为条件渲染）；滑块缺少可访问名称（`thumbLabel`）。
- **文档**：AGENTS.md（实际目录与命令、算子 / API / 前端专项约定）、roadmap（M0 勾选与验收记录）、architecture/overview（项目目录、事件、API 列表、安全实现）、ADR-0001 修订（sqlite3、版本锁定、TS 5.9）、algorithms §14（生成器位置）、README 快速开始。

### 2026-11-29（一）规划

- 需求分析与整体规划完成，建立文档体系：
  - `AGENTS.md`（AI 协作说明）、`CLAUDE.md`、`README.md`
  - `docs/requirements.md`、`docs/design/product.md`、`docs/design/algorithms.md`
  - `docs/architecture/overview.md` 与 ADR 0001–0004
  - `docs/roadmap.md`（M0–M8）、`docs/progress.md`、`docs/glossary.md`
- 关键决策：Python/FastAPI + React/TS（ADR-0001）；本地优先（ADR-0002）；算子化管线 + 内容寻址缓存（ADR-0003）；进程内调度 + 进程池 + 事件总线（ADR-0004）。
- 环境：Windows 11，Python 3.12.10，Node 24.17.0。
- 用户要求：与用户交流一律使用中文，已写入 AGENTS.md §0。
