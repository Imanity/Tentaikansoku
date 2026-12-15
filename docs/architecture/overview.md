# 系统架构

> v0.2 · 2026-12-01（M5：§3.1 可选输入与新产物、§4 用户预设、§6 API 按实现更新）。v0.1 · 2026-11-29。决策理由见 [adr/](adr/)。算法细节见 [design/algorithms.md](../design/algorithms.md)。

## 1. 总览

```
┌──────────────────────── 浏览器：React SPA ────────────────────────┐
│ features/*  ──  TanStack Query  ──  API client（OpenAPI 生成类型）   │
│      └──────── WebSocket 事件流（状态 / 进度 / 日志 / 预览就绪）      │
└──────────────▲──────────────────────────────▲─────────────────────┘
        REST: JSON / 图像 / 瓦片          WS: /api/projects/{id}/events
┌──────────────┴──────────────────────────────┴─────────────────────┐
│ Python 后端（单进程服务 + 进程池），仅监听 127.0.0.1                  │
│                                                                    │
│  api/       FastAPI 路由、DTO、WebSocket、鉴权中间件                  │
│     ↓                                                              │
│  services/  ProjectService · JobManager · EventBus · PreviewService  │
│             FsService（文件浏览）· PresetService                      │
│     ↓                                                              │
│  pipeline/  Operator · Registry · Graph · ArtifactCache · Executor   │
│             operators/（各算子：薄封装 core）                          │
│     ↓                                                              │
│  core/      纯算法：io · stars · align · segment · meteor · stack    │
│             compose · enhance · panorama                            │
│                                                                    │
│  storage/   项目目录布局 · SQLite（元数据 / 指标 / 任务 / 事件）       │
│  ai/        [M7] ModelRegistry（ONNX）· Agent 工具层（MCP）           │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ ProcessPoolExecutor（逐帧 / 分块计算）
                     Worker 进程：只 import core + pipeline
```

## 2. 分层与依赖规则

| 层 | 职责 | 可以依赖 | 禁止 |
|---|---|---|---|
| `core` | 纯算法，numpy 进 numpy 出；`core/io` 负责文件读写 | numpy、opencv、rawpy、sep、scipy 等第三方库 | 任何内部上层模块、FastAPI、数据库、全局配置 |
| `pipeline` | 算子框架与算子实现；缓存、调度、执行上下文 | `core`、`storage`（产物读写） | `api`、`services` |
| `services` | 用例编排：项目、任务、事件、预览 | `pipeline`、`storage`、`core`（只读工具） | `api` |
| `api` | HTTP/WS 协议适配：校验、DTO 转换、错误映射 | `services` | 直接调用 `core` / `pipeline` 做计算 |
| `ai` | 模型推理适配、Agent 工具 | `services`（Agent 工具）、`core`（模型算子） | 绕过 services 修改项目状态 |

AI-02 首个模型按 ADR-0013 提前接入：资产下载 / 校验和 ONNX 会话位于 `pipeline/models.py`，纯数组前后处理位于 `core/sky_model.py`，不让 pipeline 反向依赖未来的 Agent 层。服务从模型安装目录构造 `project.sky_model` 运行环境输入：固定模型身份与安装状态参与缓存键，本机路径只绑定在内存中，不写入项目文件。默认推理不联网；模型安装是独立 CLI 管理操作。

用 `import-linter` 在 CI 中强制这些规则（M0 配置）。

## 3. 管线引擎

### 3.1 核心抽象

| 抽象 | 说明 |
|---|---|
| `Operator[P]` | 处理单元。类属性：`id`、`version`、`Params`（Pydantic 模型）、`inputs` / `outputs`（产物类型声明）、`optional_inputs`（M5：模板可以不接的输入，算子用 `get_optional_input()` 读取；建图时要求「必需 ⊆ 给出 ⊆ 声明」）。方法：`run(ctx, inputs, params) -> outputs` |
| `Artifact` | 有类型的产物：`FrameIndex`、`ProxyFrames`、`FrameAnalysis`（M1）、`SkyMask`、`TransformSet`、`MeteorCandidates` 与 `MeteorLayer`（M4）、`MasterFrames`（主校准帧与镜头校正）与 `ScenarioResult`（M5）、`ImageLayer`、`Panorama`… 元数据写入缓存目录的 `manifest.json`，数据文件放在同一产物目录 |
| 项目输入 | 用户提供的结构化输入：源文件列表、剔除列表与基准帧、（M3 起）蒙版笔刷、流星审核、（M5）校准帧、地景帧、梯度排除区域、面板分组。持久化在 project.json / `inputs/`。模板中以 `project.<名称>` 引用（已有 `project.sources`、`project.calibration`、`project.ground_frames`、`project.selection`、`project.mask_strokes`、`project.gradient_exclusions`、`project.meteor_review`、`project.meteor_refinement`），以内存产物对象传给算子，**内容哈希参与缓存键**：内容一变，下游即失效 |
| `PipelineTemplate` | 场景模板（fixed / tracking 已实现；panorama / startrail 规划中）：定义步骤节点与连线 |
| `Graph` | 项目实例化后的 DAG：模板 + 每步参数覆盖 + 项目输入。`plan(None)` 表示运行全部步骤（「运行」按钮的默认行为；同级分支如 decode 与 analyze 都会执行） |
| `ArtifactCache` | 内容寻址缓存：`key = sha256(op.id, op.version, canonical_json(params), 输入引用（上游 key/输出名，或 project/名称/内容哈希）, 分辨率级别)` |
| `Executor` | 按拓扑序执行到目标节点；命中缓存即跳过；推送状态事件 |
| `OpContext` | 算子运行时能力：`log`、`progress()`、`metric()`、`preview()`、`check_cancelled()`、`map()`（进程池并行）、`release_workers()`（请求空闲回收）、`memory_budget`（可用 RAM 软预算）、`scale`（代理 / 全分辨率） |

### 3.2 算子示意

几何产物仍统一通过 `TransformSpec` 传递。局部残差网格作为可空字段随变换持久化，由 `to_core()` 提供统一的正逆映射，检测、重采样与贴回共用；旧产物无网格时保持全局变换。约束与验证见 [ADR-0015](adr/0015-validated-local-alignment.md)。

共享计算池在资源边界通过 `ctx.release_workers()` 回收空闲工作进程，其他项目忙时延后；内存预算结合整机可用 RAM，CUDA 合并可有界预取一个后续块。具体约束与不改变缓存计算语义的验证见 [ADR-0016](adr/0016-worker-lifetime-and-prefetch.md)。

```python
class AlignParams(BaseModel):
    model: Literal["auto", "similarity", "homography", "rotation3d"] = Field(
        "auto",
        description="变换模型。auto 按 35mm 等效焦距选择：广角用 rotation3d。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    max_stars: int = Field(500, ge=50, le=5000, description="每帧参与匹配的最亮星点数。")


class AlignOperator(Operator[AlignParams]):
    id = "align"
    version = 1                        # 改变计算结果时 +1
    inputs = {"frames": DecodedFrames, "analysis": FrameAnalysis, "mask": SkyMask}
    outputs = {"transforms": TransformSet}

    def run(self, ctx: OpContext, inputs: Inputs, params: AlignParams) -> Outputs:
        ref = inputs["analysis"].reference_frame_id
        results = ctx.map(align_one_frame, inputs["frames"].ids, ref=ref, params=params,
                          label="对齐")          # 进程池并行，自动上报进度、检查取消
        for r in results:
            ctx.metric("rms_px", r.rms_px, frame_id=r.frame_id)
        ctx.preview("vectors", render_vector_field(results))
        return {"transforms": TransformSet.from_results(results)}
```

`align_one_frame` 位于 `core/align/`，是不依赖框架的纯函数。

### 3.3 失效与重算

- 改参数 / 改用户输入 → 该节点缓存键变化 → 它及所有下游节点状态置为 `stale`。
- 执行到目标节点时只重算 `stale` 的部分；未变的上游直接命中缓存（`cached`）。
- 算子 `version` 变化 → 全部相关缓存自然失效。

流星贴回自 POST-10 起拆成 `meteor_extract` 与 `meteor_paste` 两个 Operator：前者缓存与底图无关的正残差图像块，后者读取结构化逐颗精修输入作加性合成，输出保持自包含。识别审核改变提取集合，结果页显隐 / 亮度只影响最终合成与导出；缩星、梯度等底图改变也不再重新解码流星原片。旧项目与预设的提取参数自动迁移，理由见 [ADR-0017](adr/0017-meteor-extraction-and-refinement.md)。

### 3.4 代理与全分辨率

结果页草稿采用独立的只读快照临时图：`result_stats` 复用正式缩星的全图取样统计，`result_preview` 仅生成原像素局部对比，仍由 JobManager 执行和取消。来源缓存键参与身份，输出自包含；不保存正式设置或覆盖正式步骤，详见 [ADR-0018](adr/0018-isolated-detail-preview-jobs.md)。完整场景模板的全图代理渲染仍是后续目标。

`OpContext.scale ∈ {proxy, full}`，参与缓存键。交互预览在 `proxy` 级跑一遍下游链路（≤ 1 秒目标），用户确认或导出时在 `full` 级后台渲染。

POST-11 首版按 [ADR-0021](adr/0021-optional-halpha-result-layer.md)动态扩展 fixed / tracking 的结果后处理图：只有启用且强度>0才插入定位 / 科学投影 / 无强度增强层 / 应用，关闭图保持原缓存身份。来源文件、晴空范围、排除笔迹和强度是结构化持久化输入；源文件只读引用。天文库延迟加载，CUDA / Metal 主路径不变。Hα 全图草稿是独立代理快照，已有真实像素局部精修复用正式无强度增强层；导出另附来源 JSON 与增强层 TIFF。

### 3.5 步骤状态

`idle → queued → running → done | cached | needs_review | failed | cancelled`，参数变动后 `→ stale`。

`needs_review`（ADR-0008）：可审核步骤（帧与场景、天地分离、对齐、流星）的结果请求了审核（产物目录中的 `review.json`），或暂停策略为「总是」（默认），且这份结果（缓存键）尚未被批准。任务以 `paused` 结束（`job.finished` 带 `review_step`），批准后重新提交任务，从缓存继续。添加源文件不启动任务。

## 4. 项目与存储

### 4.1 项目目录

```
银河0815.tkproj/
├── project.json        # 格式版本、模板、参数覆盖、源文件（绝对路径 + 大小 + mtime_ns）、校准帧、地景帧、帧选择（剔除 / 基准帧）、蒙版笔刷与梯度排除区域（归一化坐标的矢量笔迹）、流星审核、预设（用户预设时含参数快照）与暂停策略、审核通过的结果（缓存键）—— 人可读、可 diff
├── project.db          # SQLite（标准库 sqlite3，WAL）：事件日志、步骤状态、任务记录（帧元数据与质量指标在产物中）
├── inputs/             # 用户输入的大体积部分（预留；M3 的蒙版笔刷是矢量，体积小，直接存在 project.json）—— 权威数据，非缓存
├── cache/
│   ├── artifacts/<key>/   # 内容寻址产物（manifest.json 最后写入，作为完成标志）
│   ├── artifacts/.tmp/    # 运行中的工作目录，成功后整体改名为 <key>
│   ├── previews/<key>/    # 按缓存键存放的预览 PNG
│   └── tiles/<key>_<输出>/ # 全分辨率 DZI 瓦片（首次查看时生成）
└── exports/            # 默认导出位置
```

日志不单独落文件：日志是事件的一种，存于 `project.db` 的 `events` 表，可通过 `/logs/export` 导出为 JSON Lines。

步骤状态推导（无需额外存储）：当前参数的缓存键在缓存中存在 → `done`；`step_state` 记录了同键的失败 / 取消 → `failed` / `cancelled`；曾运行过但键已变 → `stale`；否则 `idle`。任务进行中以实时状态覆盖。

- 源文件**只引用不复制**；大小 / mtime 在添加时记录并参与缓存键。打开项目时自动校验文件变化尚未实现（需重新添加源文件夹）。
- `cache/` 可安全清空（M5：「缓存」对话框按类清理，见 `services/cache_service.py`）；`project.json` + `project.db` + `inputs/` 足以完整复现。
- **崩溃恢复**（M5，PRJ-05）：打开项目时，把 `project.db` 中残留的未结束任务标为失败并发布说明，删除 `cache/artifacts/.tmp/` 中未提交的工作目录。产物提交是原子的，已完成的步骤重新运行时直接命中缓存。
- `project.json` 带 `format_version`，加载时按版本迁移。

### 4.2 全局配置

用户配置目录（Windows：`%APPDATA%/Tentaikansoku/`）：`settings.json`（内存上限、并行度、默认缓存位置、语言、主题）、最近项目列表、自定义预设（M5：`user_presets.json`，`storage/user_presets.py`）、（M7）模型缓存。

## 5. 任务执行与事件

```
API 请求 "运行到 X"
   └─▶ JobManager.submit(project, target)        # 每项目同时只有一个活动任务
         └─▶ 调度线程：Executor 按拓扑序执行
               ├─ 算子内 ctx.map() → ProcessPoolExecutor（大数组经磁盘 / memmap 传递，不 pickle）
               ├─ Worker 日志/进度 → multiprocessing.Queue → EventBus
               └─ 状态变化 → EventBus
EventBus ─┬─▶ SQLite events 表（持久化，单调递增 seq）
          └─▶ 订阅该项目的 WebSocket 连接
```

- **取消**：`DELETE /jobs/{id}` 设置取消标志；`ctx.check_cancelled()` 与 `ctx.map()` 响应，未开始的子任务丢弃。
- **GPU 堆栈**：`ctx.map(in_process=True)` 在 JobManager 任务线程中逐块合并，共用一个 CUDA context，保留取消 / 进度 / 日志；CPU 解码与重采样继续使用进程池。分块预算与回退见 [ADR-0014](adr/0014-cuda-stack-execution.md)。
- **工作进程取消**：JobManager 管理共享取消标记（标准库 Manager），`workers.check_cancelled()` 节流查询；流星合并与线特征支持中途退出。串行路径直接查询同一线程事件。进程池在途队列数量有界。
- **阶段进度**：`step.progress.fraction` 可选表示整个步骤比例，`current / total` 保留当前阶段计数；前端优先采用 fraction。等待工作结果时定期重报，计数不变则清除过时 ETA；产物提交成功后才报告完成。CUDA 试验后端见 ADR-0012。
- **断线重连**：客户端带上最后收到的 `seq` 重新订阅，服务端先补发再推送实时事件。
- **崩溃恢复**（P1）：已写入缓存的产物有完整性标记，重启后直接复用。

### 5.1 事件模型

```jsonc
{ "seq": 1042, "ts": "2026-11-29T13:03:11Z", "project_id": "…", "job_id": "…",
  "type": "step.progress", "step": "align", "actor": "auto",
  "payload": { "current": 17, "total": 40, "eta_s": 80, "message": "对齐 17/40" } }
```

| type | payload 要点 |
|---|---|
| `job.started` | 目标步骤（`null` 表示全部步骤）、执行计划、分辨率级别 |
| `job.finished` | `status`（done / failed / cancelled）、耗时、错误摘要。服务端保证该事件发布后任务才对外显示为结束 |
| `step.status` | `status`、`cache_key`、`duration_s`、`error` |
| `step.progress` | `current`、`total`、`eta_s`、`message` |
| `log` | `level`、`msg`、`frame_id?`、`data{}` |
| `metric` | `name`、`value`、`frame_id?` |
| `preview.ready` | `name`、`cache_key`、`url` |
| `user.input` | `kind`（sources / selection）、`summary`；`actor` 为 `user`。用于审计，并提示前端刷新概要与帧列表 |
| `review.required`（M3） | `step`、`reason`、`confidence` |

事件 schema 定义为 Pydantic 判别联合（`services/events.py`）并纳入 OpenAPI，前端类型自动生成。前端以 `seq` 去重，批量归约进 `eventStore`。

## 6. API 概要

前缀 `/api`。REST 负责命令与查询，WebSocket 负责推送。

已实现（M0–M1）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/system/health` | 存活检查（免令牌） |
| GET | `/system/info` | 版本、开发模式、计算进程数、数据目录 |
| GET | `/fs/roots`、`/fs/list?path=&dirs_only=&extensions=` | 本地文件浏览（只读）；列表带本目录可导入照片数 `photo_count` / `raw_count` |
| GET | `/projects/recent` | 最近项目 |
| POST | `/projects`、`/projects/open` | 新建 / 按路径打开项目，返回项目概要 |
| GET | `/projects/{pid}` | 项目概要（模板、步骤状态、预览、活动任务、最新 `seq`） |
| GET | `/operators`、`/templates` | 全部算子的参数 JSON Schema（前端表单与 AI 工具共用）、场景模板 |
| GET / PUT | `/projects/{pid}/steps/{step}/params` | 读取 / 替换步骤参数（只持久化与默认值不同的项） |
| POST | `/projects/{pid}/jobs` | 运行（`{target, scale, force}`；`target` 为空表示全部步骤），每项目同时一个任务（冲突返回 409） |
| GET / DELETE | `/projects/{pid}/jobs/{jid}` | 查询 / 请求取消任务 |
| GET | `/projects/{pid}/events?since=&limit=&job_id=` | 事件历史 |
| GET | `/projects/{pid}/logs/export?job_id=` | 日志导出（JSON Lines） |
| GET | `/projects/{pid}/previews/{key}/{name}.png` | 预览图（按缓存键，可长期缓存） |
| WS | `/projects/{pid}/ws?since=&token=` | 事件流：先补发 `since` 之后的历史，再实时推送；令牌无效关闭码 4403，项目未打开 4404 |
| GET / PUT | `/projects/{pid}/sources` | 源文件（M1）。PUT `{paths, prefer_raw}` 以文件 / 文件夹（不递归）替换列表；`prefer_raw` 时同名 RAW+JPG 只留 RAW |
| GET | `/projects/{pid}/frames` | 帧列表（M1）：导入信息 + 缩略图 / 显示图 / 星表 URL + 质量指标 + 选择状态 + 推荐基准帧。当前参数下无结果时退回上次结果并标 `ingested=false` |
| PUT | `/projects/{pid}/selection` | 剔除列表与基准帧（`{excluded, reference}`），作为用户输入持久化并发布 `user.input` 事件 |
| GET | `/projects/{pid}/frames/{fid}/thumbnail`、`/view`、`/stars?key=&limit=` | 缩略图 / 显示图（JPEG，按产物缓存键长期缓存）、星表（全分辨率坐标） |
| GET | `/projects/{pid}/results` | 结果：最终图（有合成时为合成，否则为天空堆栈）、可单独查看的各层（compose / sky / ground）、导出文件列表 |
| GET | `/presets` | 内置预设（M3）：每个预设绑定模板，是一组跨步骤的参数覆盖；`max_focal_35mm` 为推荐条件 |
| PUT | `/projects/{pid}/preset` | 选择预设：覆盖全部步骤参数（清空手动修改），此后不再按焦距自动推荐；生效参数 = 默认值 ← 预设 ← 用户覆盖项 |
| PUT | `/projects/{pid}/review-policy` | 一键处理的暂停策略：smart / always / never（ADR-0008） |
| POST | `/projects/{pid}/steps/{step}/approve` | 审核通过该步骤当前的结果（缓存键）；之后一键处理不再在此暂停 |
| GET / PUT | `/projects/{pid}/inputs/mask-strokes` | 蒙版笔刷（M3）：`{strokes: [{label: sky / ground / erase, radius, points}]}`，坐标归一化到 0–1、半径为宽度的比例；PUT 整体替换，发布 `user.input` 事件，天地分离及其下游随之过期 |
| GET | `/projects/{pid}/mask/overlay.png?key=` | 天空蒙版叠加图（M3，地景着色的 RGBA PNG，与帧显示图同尺寸）；帧列表给出地址 |
| GET | `/projects/{pid}/images/{key}/{output}.dzi`、`…/{output}_files/{level}/{col}_{row}.jpg` | 全分辨率 DZI（自动拉伸显示）。首次请求时按条带生成全部瓦片，存于 `cache/tiles/` |
| GET | `/projects/{pid}/exports/{key}/{name}` | 下载导出文件 |
| GET | `/projects/{pid}/meteors` | 流星候选（M4）：分类、置信度、几何（全分辨率基准帧坐标）、裁剪图地址、人工审核结果与生效的接受状态；`fresh` 表示是否为当前参数下的识别结果 |
| GET | `/projects/{pid}/meteors/{key}/crops/{id}.jpg` | 候选裁剪图（按产物缓存键长期缓存） |
| GET / PUT | `/projects/{pid}/inputs/meteor-review` | 流星审核（M4）：`{decisions: {候选 ID: accept / reject}}`；PUT 整体替换，发布 `user.input` 事件，只让流星贴回与导出过期 |
| POST | `/projects/{pid}/presets` | 把项目当前的生效参数存为用户预设（M5，CFG-04）：`{title, description}` |
| DELETE | `/presets/{id}` | 删除用户预设（内置预设返回 400 `errors.preset_builtin`） |
| GET / POST | `/presets/{id}/export`、`/presets/import` | 导出 / 导入预设 JSON（`format = tentaikansoku.preset`，按各算子参数模型校验） |
| PUT | `/projects/{pid}/template` | 切换场景模板（M5）：同时换用该模板的默认预设 |
| GET | `/projects/{pid}/scenario` | 场景识别结果（M5，PRE-09）：场景、置信度、理由、推荐模板、当前模板、是否为当前参数下的结果 |
| GET / PUT | `/projects/{pid}/inputs/calibration` | 校准帧（M5，IMP-07）：`{darks, flats, biases}` 为文件或文件夹路径，只收 RAW；返回各类文件列表与大小 |
| PUT | `/projects/{pid}/inputs/ground-frames` | 地景帧（M5，STK-11）：`{frames: [帧 ID]}`；当前值在帧列表的 `ground_frames` |
| GET / PUT | `/projects/{pid}/inputs/gradient-exclusions` | 梯度排除区域（M5）：`{strokes: [{label: exclude / erase, radius, points}]}`，形式同蒙版笔刷；只让梯度去除及下游过期 |
| GET / POST | `/projects/{pid}/cache`、`/projects/{pid}/cache/clean` | 缓存占用（在用 / 不再使用 / 瓦片 / 临时文件）与清理（M5，PRJ-06）：`{scope: unused / tiles / all}`；有任务运行时 409 |

规划中：

| 方法 | 路径 | 说明 | 里程碑 |
|---|---|---|---|
| GET | `/projects/{pid}/images/{aid}/histogram`、`/pixel` | 直方图、像素探针 | M1 收尾 / P1 |
| GET / PUT | `/projects/{pid}/inputs/{kind}` | 其余用户输入（面板分组…），形式同 `inputs/mask-strokes` | M6 |
| GET | `/settings` | 全局设置（内存上限、并行度、缓存位置） | M5 |

约定：JSON 字段 `snake_case`；错误统一 `{ "error": { "code", "message_key", "params", "detail" } }`，前端按 `message_key` 翻译。

## 7. 前端架构

- **技术**：React + TypeScript（strict）+ Vite；Mantine（组件与深色主题）；TanStack Query（服务端状态）；zustand（UI 状态、日志环形缓冲、实时进度）；OpenSeadragon（大图）+ Canvas 叠加层（蒙版笔刷、矢量、框）；ECharts（指标图表）；react-i18next。
- **API 类型**：`pnpm gen:api` 由后端导出的 `openapi.json` 生成 `src/api/generated/`（openapi-typescript + openapi-fetch）。
- **数据流**：
  ```
  REST ──TanStack Query──▶ 组件
  WS 事件 ──▶ eventStore(zustand)：日志、进度、步骤状态
          └─▶ 步骤终态 / 任务起止 / user.input 时 invalidate 项目概要与帧列表
  ```
- **参数表单**：通用 `SchemaForm` 组件按 JSON Schema + `x-ui` 渲染（见 product.md §5），新增算子参数无需改前端。
- **目录**：见 AGENTS.md §3。`features/*` 内部自含组件、hooks、查询；跨 feature 只通过公开导出交互。

## 8. 预览与大图

- 线性数据不能直接显示 → 服务端生成显示图时应用 STF 类自动拉伸。M1：`decode` 为每帧输出代理分辨率（长边 2048）的拉伸 JPEG，步骤预览为 PNG。
- 前端用 OpenSeadragon 查看单张显示图（`type: image`，客户端建金字塔），切换帧时保持视口，便于逐帧闪烁比较；放大时关闭插值以看清星点像素。
- 更大的图（全分辨率结果，M6 起全景）走 DZI 金字塔瓦片：拉伸参数取自缩小图（忽略值为 0 的无数据区），按条带应用到全图后切成 256 px 瓦片，按产物缓存键存放、长期缓存。瓦片的显示方式改变时递增版本号；版本号同时进入目录名和 DZI 地址，避免浏览器继续用旧瓦片。
- 叠加层以 JSON 坐标下发（星表为全分辨率坐标），前端按显示图比例换算后用 SVG 绘制，随视口变换，可独立开关（快捷键 S）。

## 9. AI 集成

为未来 AI 介入，从 M0 起就遵守的约束（AI-01）：所有能力经 API 可达、参数有 schema 与描述、产物带指标与预览、用户输入结构化、事件带 `actor`。

在此基础上分三层接入（M7）：

| 层 | 形态 | 实现要点 |
|---|---|---|
| L1 模型算子 | AI 作为某个算子的一种方法（分割、流星分类、去星） | `ai/models`：ModelRegistry（名称、版本、下载地址、sha256、输入规格），ONNX Runtime 推理；算子参数 `method: classical \| ai`，经典方法始终可回退 |
| L2 顾问 | 读取项目摘要 / 指标 / 日志 / 预览，给出诊断与参数建议 | 建议以参数 patch 形式返回，用户确认后经正常 API 应用 |
| L3 代理 | 通过工具驱动完整流程 | `ai/agent`：由 Operator Registry 的 JSON Schema 自动生成工具定义，加上项目查询工具（概要、指标、预览、日志）；以 MCP 服务对外，或由应用内助手调用 LLM API |

**护栏**：Agent 只能经 services 层操作；不能删除源文件或项目；审核检查点仍需人确认（可配置）；所有操作记 `actor=agent` 可审计、可撤销。云端 LLM 默认关闭，图像外发需用户逐次或全局明确同意（NFR-07）。

## 10. 安全

本地 Web 服务的主要威胁是**用户浏览器里的其他网页**调用 `localhost` API（CSRF、DNS rebinding）读取本地文件。措施：

1. 只监听 `127.0.0.1`。
2. 启动时生成随机会话令牌，启动器以 URL 参数传给前端，之后存于 `sessionStorage`，所有 REST / WS 请求携带；缺失或错误即拒绝。
3. 校验 `Host` 头只允许 `127.0.0.1:<port>` / `localhost:<port>`；请求带 `Origin` 头时只允许本应用来源（开发模式额外允许 Vite 端口）。不开启 CORS：开发时经 Vite 代理同源访问，发布时由后端直接提供前端。
   实现见 `api/security.py`（纯 ASGI 中间件，HTTP 与 WebSocket 共用）。
4. 文件浏览 API 只读；写操作仅限项目目录与用户选定的导出目录。

## 11. 性能与内存

- 处理一律 `float32`；缓存 `uint16`；重采样结果只在堆栈步骤内暂存（临时 zarr），不进入缓存。
- 内存上限 `TKS_MEMORY_LIMIT_GB`（默认 8）经 `ctx.memory_budget` 传给算子，用于反推分块大小（NFR-03）；`ctx.map(..., max_parallel=k)` 限制同时在途的大任务数（如全分辨率解码）。
- 计算进程内的 OpenCV / OpenMP / blosc 线程数设为 1，由进程池提供并行，避免过度订阅。
- 沿帧轴的统计（σ 裁剪）现用 numpy 向量化（排序取中值）；需要时再引入 numba。
- GPU（CuPy / OpenCV CUDA）为 P2：届时在 core 中引入数组后端抽象，现阶段不做过度设计。

## 12. 测试策略

| 层 | 方式 |
|---|---|
| core | 合成数据单元测试（带真值，断言精度指标）；性能基准（pytest-benchmark） |
| pipeline | 用小尺寸合成数据跑完整模板：缓存命中、失效传播、取消、失败处理 |
| services / api | FastAPI TestClient；WebSocket 事件序列与断线补发 |
| 回归 | 真实样例数据（`TKS_SAMPLE_DATA`，仓库外）跑全流程，比较关键指标而非像素 |
| frontend | Vitest + Testing Library；M3 起 Playwright 端到端（对接合成数据后端） |

CI（GitHub Actions，Windows + Linux）：ruff、mypy、import-linter、pytest（不含真实样例）、eslint、tsc、vitest、OpenAPI 类型是否最新。

## 13. 运行与发布

- **开发**：`scripts/dev.ps1` 同时启动 `uvicorn --reload`（8765）与 Vite（5173，`/api` 代理到 8765），打开浏览器。
- **发布**（M8）：前端构建产物由 FastAPI 以静态文件提供；启动器拉起后端并打开浏览器（带会话令牌）；PyInstaller 打包 + Windows 安装程序。是否套桌面壳（Tauri）在 M8 评估（见 progress.md D1）。

## 14. 扩展点

固定机位天空全景通过独立任务图接入，复用主流程的不可变输入快照；天空缓存与时间轴 / 地景 / 导出取景分别寻址，见[ADR-0022](adr/0022-time-sequence-sky-panorama.md)。全部计算仍经Operator与JobManager，前端请求代理视图；`project.json.panorama`保存选源与取景输入。

共同天区背景匹配作为几何与天空拼接之间的独立算子，保存每源RGB常量偏移、留出诊断与暗部限制；可关闭且复用几何，见[ADR-0023](adr/0023-panorama-background-matching.md)。

可选二维模式在同一背景算子内联合拟合每源低阶加性差分，并以共同天球宏块留出、暗部网格和重叠对退化检查决定是否回退常量。正式天空按块计算源像素背景场，见[ADR-0024](adr/0024-spatial-panorama-background.md)。

可选单源图割在`sky_panorama`内部优化有界代理来源计划，保留质量 / 覆盖和单帧语义，再按原流程读RAW；处理预算和未优化接缝显式记录。共享几何采样位于`pipeline/panorama_sampling.py`，见[ADR-0025](adr/0025-single-source-panorama-seams.md)。

恒星通量诊断通过独立`pano_geometry → pano_gain`任务图复用几何和冻结快照；`PanoramaGainDiagnostic`保存测光表、独立验证与拒绝原因，缓存不参与天空或取景的依赖，不修改项目设置。主流程仍可复用，见[ADR-0026](adr/0026-stellar-panorama-gain-diagnostic.md)。

诊断的局部背景面、相关噪声传播与嵌套孔径影响核位于纯数组`core/stars/photometry.py`，由独立诊断算子读取原生ROI并接入；噪声一致性与精度权重见[ADR-0027](adr/0027-noise-aware-stellar-photometry.md)，不进入天空缓存依赖。

| 想做的事 | 怎么扩展 |
|---|---|
| 新处理步骤 | `core/` 写纯函数 → `pipeline/operators/` 写算子并注册 → 加入模板 → 前端表单自动出现 |
| 新文件格式 | `core/io/` 新增 reader，注册扩展名 |
| 新对齐模型 | `core/align/models.py` 新增模型并扩展 `TransformSpec` 联合类型 |
| 新拼接投影 / 融合 | `core/panorama/` 中注册 |
| AI 方法 | `ai/models` 注册模型 → 在对应算子参数中增加 `method` 选项 |
| 新预设 | 预设定义文件（数据，不是代码） |
