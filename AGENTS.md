# AGENTS.md — AI 协作说明

本文件写给在本仓库工作的 **AI 编码代理**（Claude Code、Codex 等），也适用于新加入的开发者。
`CLAUDE.md` 通过 `@AGENTS.md` 引用本文件；如需修改协作规则，只改这里。

---

## 0. 沟通语言

- **与用户的一切交流使用中文**：回答、提问、计划、进度汇报、总结、确认请求。
- 文档以中文为主（技术名词可保留英文）；代码标识符用英文（见 §7）。
- 提交信息：`type(scope)` 前缀保持英文（Conventional Commits），描述用中文。

## 1. 项目一句话

**Tentaikansoku（天体観測）**：本地运行的**广域星野 / 星空风光照片处理工具**。
Python 后端（处理引擎 + HTTP/WebSocket API）+ React Web UI，前后端分离。
核心流程：RAW 导入 → 质量分析 → 天地分离 → 星点对齐 → 流星识别 → 天空/地景分别堆栈 → 缩星等后处理 → 合成与流星贴回 → 导出；另支持全景拼接。

## 2. 每次会话的起手式（必读顺序）

1. `docs/progress.md` —— 当前状态、下一步、待决策问题、最近工作日志
2. `docs/roadmap.md` —— 当前里程碑的任务清单与验收标准
3. 按任务性质再读：
   - 架构 / 模块边界 / API → `docs/architecture/overview.md` 与 `docs/architecture/adr/`
   - 算法 / 处理步骤 → `docs/design/algorithms.md`
   - 界面 / 交互 → `docs/design/product.md`
   - 需求与优先级 → `docs/requirements.md`（每个任务都应能对应到需求 ID，如 `STK-02`）
   - 术语 → `docs/glossary.md`
4. 开工前确认：要做的事是否在当前里程碑内？是否触及「架构铁律」？是否有待决策项会影响它？

## 3. 仓库地图

> 标注 `[Mx]` 的目录尚未创建，将在对应里程碑建立。建立后请删除标注。

```
Tentaikansoku/
├── AGENTS.md                  # 本文件
├── CLAUDE.md                  # 引用 AGENTS.md
├── README.md                  # 面向人的简介
├── .github/workflows/ci.yml   # CI：后端（Windows + Linux）与前端全套检查
├── .claude/launch.json        # Claude 桌面端预览配置（前端 dev server）
├── docs/                      # 全部文档，索引见 docs/README.md
│   ├── requirements.md        # 需求规格（带需求 ID 与优先级）
│   ├── roadmap.md             # 里程碑与验收标准
│   ├── progress.md            # 进度、待决策、工作日志 ← 每次收尾必更新
│   ├── glossary.md            # 术语表
│   ├── acceptance/            # 里程碑验收报告与关键步骤截图（<Mx>.md + <Mx>/）
│   ├── design/
│   │   ├── product.md         # 产品与交互设计
│   │   └── algorithms.md      # 处理管线与算法设计
│   └── architecture/
│       ├── overview.md        # 系统架构
│       └── adr/               # 架构决策记录
├── backend/                   # Python 处理引擎 + API（uv 项目）
│   ├── pyproject.toml         # 依赖与 ruff / mypy / pytest / import-linter 配置
│   ├── src/tentaikansoku/
│   │   ├── core/              # 纯算法：numpy 进 numpy 出
│   │   │   ├── io/            # 源文件读取：RAW（rawpy）/ 常规图像 / FITS、EXIF、方向、帧指纹、JPEG 编码
│   │   │   ├── stars/         # 星点检测（sep）；photometry：局部背景面与相关噪声的孔径误差传播
│   │   │   ├── align/         # 相机模型、星点匹配、变换模型拟合（rotation3d 联合优化）、变换与相对变换；天极模型与按时间预测配对（pole）；地景平移估计（translation）；留出验证的局部残差网格（residual）
│   │   │   ├── stack/         # 重采样（粗网格逆映射 + remap）、逐像素合并（σ 裁剪等）、地景质量评分
│   │   │   ├── segment.py     # 天地分离（时间活动度 + 剪影判据 + 地平线 DP + 导向滤波）；笔刷约束的局部图割精修
│   │   │   ├── sky_model.py   # 天空 U²-Net 的纯数组前后处理（显示拉伸、RGB 归一化、概率校验）
│   │   │   ├── panorama.py    # 固定机位天空全景：重叠星点约束、天极 / 镜头拟合、球面范围与取景投影
│   │   │   ├── panorama_gain.py # 共同恒星ROI测光、独立留出与径向响应诊断
│   │   │   ├── panorama_photometry.py # 共同天区的稳健RGB背景匹配、留出验证与暗部约束
│   │   │   ├── panorama_background.py # 可选二维背景差分：稀疏稳健拟合、天球宏块留出与区域退化拒绝
│   │   │   ├── panorama_shared.py # 可选共享相机场：差分可辨识性、连续域幅度约束与统一输出余量
│   │   │   ├── panorama_validation.py # 同留出点背景 / 色差、宏块与重叠边缘的支持 / 持续退化验证
│   │   │   ├── panorama_sampling.py # 宏块均衡候选、安全天空足迹、双相机间距与采样审计
│   │   │   ├── panorama_seam.py # 单源图割接缝：质量约束、亮星代价、八邻域最小割与节点预算
│   │   │   ├── meteors.py     # 流星识别：时间中值残差、局部噪声、线段提取与合并、跨帧关联、规则分类
│   │   │   ├── background.py  # 背景梯度：网格取样、剔除亮结构、多项式 / RBF 背景模型
│   │   │   ├── star_reduce.py # 缩星：白顶帽星点蒙版、灰度腐蚀（不低于背景面）、asinh / 线性工作域
│   │   │   ├── halpha.py     # 外部 Hα 研究原型：绝对天球拟合、全天 CAR 采样与线性融合
│   │   │   ├── hotpixels.py   # 热像素 / 坏点：多帧平均分数检测、去马赛克前同色中值修复
│   │   │   ├── calibration.py # 主校准帧：合并、平场归一化、暗场热像素、CFA 域校准；暗角增益相乘
│   │   │   ├── lens.py        # lensfun 镜头校正：查找镜头（新机身退回同画幅）、暗角增益图、畸变换算为 k1 / k2
│   │   │   ├── scenario.py    # 场景识别：星点运动（互为最近邻）、规则分类（固定 / 跟踪 / 全景）
│   │   │   ├── quality.py     # 帧质量指标、异常标记、基准帧推荐
│   │   │   ├── tiles.py       # DZI 金字塔切片
│   │   │   ├── acceleration.py # 自动设备选择；Apple Silicon → Metal，其他平台 → CUDA
│   │   │   ├── gpu.py         # 可选 CuPy CUDA 时间中值与分块合并
│   │   │   ├── metal.py       # 可选 MLX / Metal 时间中值与分块合并
│   │   │   └── display.py  stats.py  errors.py
│   │   ├── pipeline/          # 算子框架：operator / artifacts / graph / cache / executor / context / workers；pool（空闲回收）、resources（可用 RAM 软预算）
│   │   │   ├── frames.py      # 帧相关产物：SourceList / GroundFramesInput（项目输入）、FrameIndex、ProxyFrames、FrameAnalysis、ScenarioResult
│   │   │   ├── panorama.py    # 天空全景快照、天球几何、局部覆盖与独立取景产物
│   │   │   ├── panorama_sampling.py # 全景与接缝共用的相机采样、有效天空和几何质量
│   │   │   ├── panorama_gain.py # 独立恒星通量诊断产物，不接入天空合成依赖
│   │   │   ├── halpha.py     # 外部 Hα 结构化来源 / 区域与无强度增强层
│   │   │   ├── calibration.py # 校准产物：CalibrationInput（项目输入）、MasterFrames（主校准帧 + 镜头校正）
│   │   │   ├── background.py  # 梯度排除区域：GradientExclusionsInput（项目输入）
│   │   │   ├── alignment.py   # 对齐产物：FrameSelectionInput（项目输入）、TransformSet / TransformSpec
│   │   │   ├── segmentation.py # 天地分离产物：MaskStrokesInput（项目输入）、天空蒙版 SkyMask
│   │   │   ├── stacking.py     # 局部择优堆栈、实际入栈帧集合与覆盖元数据
│   │   │   ├── meteors.py     # 流星产物：MeteorCandidates、MeteorReviewInput / MeteorRefinementInput（项目输入）、MeteorLayer
│   │   │   ├── operators/     # 各算子：ingest / calibrate / decode / analyze / scenario / segment / align / meteor_detect / stack_sky / stack_ground / compose / gradient_remove / star_reduce / meteor_extract / meteor_paste / export；panorama（几何 / 背景 / 天空 / 取景 / 导出，panorama_spatial为代理采样辅助）；result_stats / result_preview（局部草稿）；halpha（按需接入的定位 / 投影 / 增强层 / 应用 / 导出和草稿）；halpha_prototype（S7脚本）；demo
│   │   │   ├── result_preview.py # 局部草稿的只读缓存快照输入、共享缩星统计与区域产物
│   │   │   ├── presets.py     # 内置预设（跨步骤参数覆盖，按焦距推荐；各模板的默认预设）
│   │   │   ├── review.py      # 审核检查点：审核请求（review.json）与暂停判定（ADR-0008）
│   │   │   ├── models.py      # 本地模型资产：固定权重下载 / 校验、安装状态输入、有界 ONNX 会话（ADR-0013）
│   │   │   └── templates.py   # 场景模板：fixed、tracking（由 fixed 派生，另接地景帧）、demo
│   │   ├── services/          # Hα设置 / 草稿、项目服务（含崩溃恢复）、帧服务（含校准帧 / 地景帧 / 场景识别 / 排除区域）、结果服务（DZI / 导出）、流星服务、预设服务（自定义预设）、缓存服务、产物读取、任务管理、事件总线、文件浏览
│   │   ├── storage/           # 项目目录布局、project.json、项目 SQLite、最近项目、自定义预设（user_presets.json）
│   │   ├── api/               # FastAPI 应用工厂、安全中间件、路由、错误映射
│   │   ├── testing/           # 合成星场生成器（含流星 / 飞机 / 卫星等瞬态目标）、带 EXIF 的合成 JPEG 等测试 / 演示工具（core 不得依赖）
│   │   ├── ai/                # [M7] 模型注册表、Agent 工具适配
│   │   ├── config.py  logs.py  cli.py
│   ├── scripts/               # 开发 / 验收脚本（prototype_halpha.py：独立 Hα 研究原型；capture_acceptance.py：步骤 / 全景背景 / 接缝验收；capture_panorama_gain.py：独立测光和同表对照；summarize_photometry_validation.py：提取合成噪声指标；make_synthetic_photos.py：含流星的合成照片）
│   └── tests/                 # unit/（按包镜像）integration/（API、WebSocket、进程池）
├── frontend/                  # React + TypeScript Web UI（pnpm 项目）
│   ├── scripts/gen-api.mjs    # 导出后端 OpenAPI 并生成 TS 类型
│   ├── e2e/                   # Playwright 端到端测试（启动后端 8766 与 Vite 5174，用合成照片跑 S1）
│   └── src/
│       ├── app/               # 入口组件、路由、主题
│       ├── api/               # generated/（禁止手改）、client、queries（TanStack Query）、events（WebSocket）、token
│       ├── features/          # 按业务切片：project/ pipeline/ params/ logs/ viewer/ fs/ frames/ results/ check/ meteors/ gradient/
│       ├── stores/            # zustand 客户端状态（eventStore：实时事件归约；maskEditStore：笔刷草稿，蒙版修正与梯度排除区域各一份；logFilterStore：日志过滤）
│       ├── lib/  i18n/  test/
└── scripts/dev.ps1            # 一键启动前后端（开发模式）
```

## 4. 常用命令

```powershell
# 一键启动前后端（开发模式）：生成会话令牌、启动 API 与 Vite、自动打开浏览器
./scripts/dev.ps1

# 后端（backend/ 下）
uv sync                        # 安装依赖（可选 CUDA 时间背景 / 堆栈：uv sync --extra cuda）
uv sync --extra halpha          # 可选：外部 Hα 定位 / 科学 FITS（Mac可叠加 metal / ai；Windows保留 cuda / ai）
uv sync --extra cuda --extra ai # 可选：CUDA 时间背景 / 堆栈 + 本地天空模型运行库
uv sync --extra metal --extra ai # Mac Apple Silicon：Metal 时间背景 / 堆栈 + 天空模型运行库
uv run tks models install skyseg-u2net # 下载 / 校验固定版本天空模型（约 176 MB）
uv run tks serve --reload      # API: http://127.0.0.1:8765（单独启动时需设置 TKS_TOKEN 或看日志里的令牌）
uv run pytest                  # 测试（含真实进程池用例，本机 Windows 全量约 3 分钟）
uv run ruff check . ; uv run ruff format . ; uv run mypy src ; uv run lint-imports

# 前端（frontend/ 下）
pnpm install
pnpm dev                       # UI: http://127.0.0.1:5173（/api 代理到 8765，含 WebSocket）
pnpm gen:api                   # 后端 schema 变化后必须执行，生成 src/api/generated/
pnpm test ; pnpm lint ; pnpm typecheck ; pnpm format ; pnpm build
pnpm e2e                       # Playwright 端到端（本机约 30 秒）；本机可设 PW_CHANNEL=chrome 用已安装的浏览器，
                               # 否则先执行 pnpm exec playwright install chromium
```

环境备注（Windows）：
- 若 `uv` 不在 PATH，可用 `%APPDATA%\Python\Python312\Scripts\uv.exe` 或 `python -m uv`；`dev.ps1` 与 `gen-api.mjs` 已自动兜底。
- 控制台是 GBK 代码页时，Python 输出的中文会显示乱码，数据本身是 UTF-8；需要时设置 `PYTHONIOENCODING=utf-8`。
- 控制台可能不是 UTF-8（GitHub Actions 的 Windows 是 cp1252）：会被**第三方工具打印**的名字（如 import-linter 契约名）一律用 ASCII；我们自己的入口（`cli.main`、`configure_logging`）已调用 `ensure_safe_stdio()`，打印中文不会崩溃。
- 开发服务的环境变量：`TKS_PORT`、`TKS_TOKEN`、`TKS_DEV`、`TKS_DEV_FRONTEND_PORT`、`TKS_DATA_DIR`、`TKS_MAX_WORKERS`、`TKS_MEMORY_LIMIT_GB`、`TKS_LOG_LEVEL`（见 `config.py`）。
- Vite 8 不允许同一项目同时跑两个开发服务；端到端测试的 Vite 用 `--bypass-lock`，可与本机正在运行的 5173 并存。
- 运行中的 `tks serve` 会占用 `.venv/Scripts/tks.exe`：此时改 `pyproject.toml` 再执行 `uv run` 会因无法重装本包而失败，先停服务。

## 5. 架构铁律（要违反，先写 ADR 并获得用户同意）

1. **分层单向依赖**：`api → services → pipeline → core`；`storage` 是供 `services` / `pipeline` 使用的持久化层。`core` 不得 import FastAPI、数据库、项目目录、全局配置；只接收参数与数组，返回结果。完整规则见 architecture/overview.md §2，由 import-linter 强制。
2. **一切处理能力都是 Operator**：有 `id`、`version`、Pydantic 参数模型、声明式输入/输出产物类型。UI 与 AI 走同一套 API，**不允许“只有前端能做”的业务逻辑**。
3. **原片只读**：任何情况下不修改、不移动、不删除用户源文件。产物只写入项目目录。
4. **改了算子的计算行为就 bump `Operator.version`**，让旧缓存自动失效。纯重构不改结果则不 bump。
5. **长任务只在 JobManager 中执行**，必须上报进度、定期调用 `ctx.check_cancelled()`，日志走 `ctx.log`，不 `print`。
6. **前端 API 类型只从 OpenAPI 生成**；`frontend/src/api/generated/` 禁止手写手改。后端改了 schema → 重新 `pnpm gen:api`。
7. **不假设序列能整体载入内存**：大于单帧的数据一律分块（tile）/ memmap 处理；遵守配置的内存上限。
8. **交互预览走代理分辨率**，全分辨率只用于最终渲染。
9. **API 只绑定 127.0.0.1**，并校验会话令牌与 Host 头（见 architecture/overview.md §10）。

## 6. 数据约定

| 对象 | 约定 |
|---|---|
| 图像数组 | `numpy.float32`，形状 `(H, W, 3)` RGB 或 `(H, W)` 单通道；**线性光**，通常在 `[0, 1]`，处理中允许 >1，导出前裁剪 |
| 缓存中的帧 | `uint16` 线性（无损承载 14bit RAW），分块存储 |
| 蒙版 | `float32 (H, W)`，`1.0 = 天空`，`0.0 = 地景`，中间值为过渡带 |
| 坐标 | 像素中心为整数坐标，原点左上，书写顺序 `(x, y)`（与 OpenCV 一致）；**numpy 索引是 `[y, x]`**，注意别搞反 |
| 几何变换 | 统一用 `TransformSpec` 序列化（见 algorithms.md §6.5），不要在模块间传裸矩阵 |
| 时间 | 内部 UTC ISO 8601；EXIF 本地时间保留原值，时区可得时记录 |
| ID | 帧 ID = 源文件**采样**内容哈希（BLAKE2b：大小 ‖ 首尾各 1 MiB ‖ 中间 4 段 64 KiB）前 16 位十六进制，与路径无关；产物 ID = 缓存键 |
| 单位 | 角度内部用弧度；面向用户显示用度；焦距用 mm 并区分「实际」与「35mm 等效」 |

## 7. 代码风格

**通用**
- 标识符一律英文；注释、docstring、文档可用中文。面向用户的文案走 i18n，不在代码里写死。
- 小函数、单一职责；先写清楚再写快。性能优化需有基准数据支撑。
- 不留注释掉的代码、不留无主 TODO（TODO 需写明原因与对应需求/里程碑，如 `# TODO(M5, POST-03): ...`）。

**Python（3.12）**
- `ruff` 负责 lint 与格式化（行宽 100）；`mypy` 对 `core/` 与 `pipeline/` 启用 strict。
- 全量类型注解；公共函数写 Google 风格 docstring，注明数组形状与 dtype（如 `image: (H, W, 3) float32 linear`）。
- 数据结构优先 `dataclass(frozen=True)` / Pydantic v2 模型；不用裸 dict 跨模块传递结构化数据。
- 日志用 `structlog`，结构化字段（`step=`, `frame_id=`）而非拼接字符串。
- 异常：`core` 抛领域异常（`tentaikansoku.core.errors`），由 pipeline 层转为步骤失败事件。

**算子（Operator）专项**
- 参数模型的**每个字段都必须有默认值**，并写 `title`（中文显示名）与 `description`；需要在基础区显示的加 `json_schema_extra={"x-ui": {"basic": True, ...}}`（每步 ≤ 3 个）。
- 交给 `ctx.map()` 的工作函数必须是**模块级函数**，参数与返回值可 pickle，大数组经文件传递。
- 工作函数**不得修改传入的 kwargs**：串行模式下所有条目共享同一个 kwargs 对象（M0 曾因 `dict.pop` 踩坑）。
- 工作函数内用 `pipeline.workers.log()` 记日志；算子主体内用 `ctx.log`。
- 用户提供的结构化数据（源文件、剔除 / 基准帧、笔刷……）作为**项目输入**接入：模板中写 `inputs={"x": "project.<名称>"}`，由 `services.project_service.project_inputs()` 从 project.json 构造产物对象。**不要**塞进算子参数。
- 单帧坏文件不应让整步失败：捕获 `core.errors` 中的领域异常，记录为跳过并写日志（参见 `ingest`）。
- 单个任务内存大（如全分辨率解码）时，用 `ctx.map(..., max_parallel=k)` 并按 `ctx.memory_budget` / `ctx.parallelism` 计算 k 与分块大小（参见 `stack_sky`）。临时大文件写在 `ctx.workdir` 下，并在返回前删除，避免进入缓存。

**API 专项**
- 服务层抛 `services.errors` 中的异常（带 `message_key`），由 API 层统一映射为 HTTP 状态码与错误体；新增 `message_key` 时同步前端 `i18n/locales/*`。
- 改动 Pydantic 模型 / 路由后执行 `pnpm gen:api`，CI 会检查生成文件是否最新。

**TypeScript / React**
- `strict: true`，禁止 `any`（确需时 `unknown` + 收窄）。ESLint + Prettier。
- 函数组件 + hooks；服务端状态用 TanStack Query，客户端 UI 状态用 zustand，不混用。
- 按 `features/` 切片组织；跨 feature 复用的才放 `components/`。
- 组件只做展示与交互，处理逻辑一律调用后端。
- 访问后端只通过 `api/queries.ts` 的 hooks 与 `api/client.ts`；`<img>`、下载链接、WebSocket 需用 `withToken()` 附加令牌。
- 依赖版本较新（React 19、Mantine 9、React Router 8），写组件前先核对 `node_modules` 中的类型定义，不要凭旧版本记忆（例：Mantine 9 的 `Collapse` 用 `expanded` 而非 `in`）。
- TypeScript 固定在 5.9.x：typescript-eslint 与 openapi-typescript 尚不支持 TS 7（原生实现）。
- eslint 的 React Compiler 规则禁止在渲染期间读写 `ref.current`：事件监听 / 第三方库回调里要用最新的 props 时，用 `useEffectEvent`（参见 `useFrameShortcuts`、`QualityChart`）。
- 生成类型使用 `--default-non-nullable false`：后端带默认值的响应字段在 TS 中是可选的（如 `photo_count?`），读取时用 `?? 默认值`。
- 体积大的第三方库（OpenSeadragon、ECharts）放在 `React.lazy` 加载的组件里，不进主包。

## 8. 测试要求

- `core/` 的每个算法都要有基于**合成数据**的单元测试，断言**精度指标**（如对齐 RMS ≤ 0.3px、分割 IoU ≥ 0.95），不要逐像素比对。
- 真实样例数据**不进仓库**；集成测试通过环境变量 `TKS_SAMPLE_DATA` 定位，缺失时 `pytest.skip`（见 `tests/integration/test_sample_data.py`，每个文件夹只取 2 张）。调试时只挑几张样张，不要把整个大目录交给导入。
- 修 bug 先写能复现的测试。
- 合成数据生成器在 `tentaikansoku.testing.synthetic`，带真值；新算法优先扩展它而不是依赖真实照片。需要「文件」时用 `tentaikansoku.testing.files.write_synthetic_jpeg`（可附 EXIF）。
- API / WebSocket 集成测试用 `tests/conftest.py` 的 `client` 夹具（串行模式、带令牌）；需要真实进程池的放进 `test_process_pool.py`。
- 前端：关键交互用 Vitest + Testing Library，渲染用 `src/test/render.tsx`（`MantineProvider env="test"` 关闭过渡，带 QueryClient）。openapi-fetch 在创建客户端时就取走了 `fetch`，组件测试要模拟后端时 mock `@/api/queries` 的 hooks，不要 spy 全局 `fetch`。
- 端到端：`frontend/e2e/`（Playwright），覆盖 S1 四阶段、显式开始、四个默认审核点、≤ 10 次点击与「只重算下游」；CI 中单独一个 job。界面文案固定为中文，测试直接用中文定位。
- 提交前本地跑通 lint + typecheck + test。
- **里程碑验收必须对关键步骤截图**，与验收结果一并提交（做法见 `docs/acceptance/README.md`）：
  - 用 `backend/scripts/capture_acceptance.py` 在运行中的服务上跑一遍管线，保存各步骤预览与指标；
  - 在浏览器中截取里程碑涉及的关键界面；
  - 写 `docs/acceptance/<Mx>.md` 验收报告（指标 + 截图 + 结论），与代码、`roadmap.md` 的验收记录放在同一个提交。
  - 截图为长边 ≤ 1600 的 JPEG，不得出现本机路径、用户名、令牌。

## 9. 文档维护规则（重要）

- **每次任务收尾**更新 `docs/progress.md`：做了什么、当前状态、下一步、新发现的问题/风险。
- 完成里程碑任务 → 在 `docs/roadmap.md` 勾选。
- 改变架构或技术选型 → 新增 ADR（`docs/architecture/adr/NNNN-标题.md`），不要静默修改 overview。
- 改变处理行为或算法 → 同步 `docs/design/algorithms.md`；改变交互 → 同步 `docs/design/product.md`。
- 新增 / 调整需求 → 改 `docs/requirements.md` 并在其变更记录里登记；需求 ID 不复用。
- 新术语 → `docs/glossary.md`。
- **文档与代码同一个提交**，保证任何一个提交点都是自洽的。
- 本文件中的命令、目录与实际不符时，立即修正本文件。

## 10. Git 约定

- Conventional Commits，带范围，描述用中文：`feat(backend): 新增对齐算子`、`fix(frontend): ...`、`docs: ...`、`test(core): ...`、`chore: ...`。
- **直接在 `main` 上提交并推送**，不建功能分支、不开 PR（2026-11-30 起；M0–M3 早期用过 `feat/*` 分支 + PR #1–#5）。推送 `main` 会触发 CI，推送后确认 CI 通过，失败要立即修复。
- 不提交：样例 RAW、项目缓存、模型权重、`.env`、任何本地路径配置。
- 仅在用户要求时提交 / 推送。

## 11. 为 AI 介入预留（写代码时始终记得）

未来 AI 会作为「参数顾问」与「流程代理」介入（见 architecture/overview.md §9）。为此：

- 每个算子参数都写 `description`（会直接成为 AI 工具说明与 UI 提示）。
- 算子通过 `ctx.metric()` 输出机器可读指标，通过 `ctx.preview()` 输出预览图——AI 靠它们“看见”结果。
- 用户的人工操作（蒙版笔刷、流星审核、指定基准帧）都作为**结构化用户输入**持久化，而不是只存在于前端状态。
- 事件与日志中保留 `actor` 字段（`user` / `auto` / `agent`），便于审计。
