# 里程碑验收记录

每个里程碑验收时，除 [roadmap.md](../roadmap.md) 中的指标外，还要**对关键步骤截图**，与验收结果一并提交（规则见 [AGENTS.md §8](../../AGENTS.md#8-测试要求)）。

| 里程碑 | 报告 | 截图目录 |
|---|---|---|
| 天球区域支持与另一时段验证 | [sky-panorama-regional-2026-12-16.md](sky-panorama-regional-2026-12-16.md) | [sky-panorama-regional-2026-12-16/](sky-panorama-regional-2026-12-16/) |
| 同条件背景比较与颜色退化验证 | [sky-panorama-color-validation-2026-12-16.md](sky-panorama-color-validation-2026-12-16.md) | [sky-panorama-color-validation-2026-12-16/](sky-panorama-color-validation-2026-12-16/) |
| 共享相机背景场与统一输出余量 | [sky-panorama-shared-2026-12-15.md](sky-panorama-shared-2026-12-15.md) | [sky-panorama-shared-2026-12-15/](sky-panorama-shared-2026-12-15/) |
| 天空测光相关噪声与重复性修正 | [sky-panorama-photometry-noise-2026-12-15.md](sky-panorama-photometry-noise-2026-12-15.md) | [sky-panorama-photometry-noise-2026-12-15/](sky-panorama-photometry-noise-2026-12-15/) |
| 独立恒星通量诊断与增益证据 | [sky-panorama-gain-2026-12-15.md](sky-panorama-gain-2026-12-15.md) | [sky-panorama-gain-2026-12-15/](sky-panorama-gain-2026-12-15/) |
| 单源图割接缝实验模式 | [sky-panorama-seam-2026-12-15.md](sky-panorama-seam-2026-12-15.md) | [sky-panorama-seam-2026-12-15/](sky-panorama-seam-2026-12-15/) |
| 二维天空背景实验模式与自动回退 | [sky-panorama-spatial-2026-12-15.md](sky-panorama-spatial-2026-12-15.md) | [sky-panorama-spatial-2026-12-15/](sky-panorama-spatial-2026-12-15/) |
| 全景背景匹配、暗部保护与7张RAW实拍 | [sky-panorama-background-2026-12-15.md](sky-panorama-background-2026-12-15.md) | [sky-panorama-background-2026-12-15/](sky-panorama-background-2026-12-15/) |
| 固定机位天空全景与时间轴取景首版 | [sky-panorama-2026-12-15.md](sky-panorama-2026-12-15.md) | [sky-panorama-2026-12-15/](sky-panorama-2026-12-15/) |
| 双实拍原尺寸数量 / 缩星 / Hα验证：250张 | [dark_250-2026-12-07.md](dark_250-2026-12-07.md) | [轻量对照图与说明](datasets-2026-12-07/README.md)；按用户要求原尺寸结果只保留本地 |
| 双实拍原尺寸数量 / 缩星 / Hα验证：200张 | [dark_200-2026-12-07.md](dark_200-2026-12-07.md) | [轻量对照图与说明](datasets-2026-12-07/README.md)；按用户要求原尺寸结果只保留本地 |
| 外部 Hα 结果页首版 | [halpha-result-2026-12-05.md](halpha-result-2026-12-05.md) | [halpha-result-2026-12-05/](halpha-result-2026-12-05/) |
| 外部 Hα 离线实拍研究原型（POST-11 / S7） | [halpha-2026-12-05.md](halpha-2026-12-05.md) | 实拍巡天衍生图在仓库外；正式 UI 尚未接入 |
| Apple Silicon / Metal 加速与 CUDA 保护 | [metal-2026-12-05.md](metal-2026-12-05.md) | [metal-2026-12-05/](metal-2026-12-05/) |
| macOS / Apple M3 兼容性与 250 RAW 全流程耗时 | [macos-2026-12-04.md](macos-2026-12-04.md) | [macos-2026-12-04/](macos-2026-12-04/) |
| M3 天地分离与合成（核心处理链） | [M3.md](M3.md) | [M3/](M3/) |
| M4 流星识别与贴回 | [M4.md](M4.md) | [M4/](M4/) |
| M5 后处理增强 | [M5.md](M5.md) | [M5/](M5/) |
| 250 帧专项流程 / 性能 / 画质 | [dark500-2026-12-02.md](dark500-2026-12-02.md) | [dark500-2026-12-02/](dark500-2026-12-02/) |
| 250 帧 GPU 堆栈 / 后处理优化 | [dark500-optimization.md](dark500-optimization.md) | [dark500-optimization/](dark500-optimization/) |
| 流星识别：误判 / 拆段与耗时回归 | [meteor-optimization-2026-12-02.md](meteor-optimization-2026-12-02.md) | [meteor-optimization-2026-12-02/](meteor-optimization-2026-12-02/) |
| 最新成片 / 局部对齐 / 暖像素与边角质量 | [quality-2026-12-02.md](quality-2026-12-02.md) | [quality-2026-12-02/](quality-2026-12-02/) |
| 空闲进程回收 / 有界预取 / 性能与资源 | [performance-2026-12-03.md](performance-2026-12-03.md) | [performance-2026-12-03/](performance-2026-12-03/) |
| 重采样坐标插值复用 / 耗时与像素一致性 | [resampling-2026-12-03.md](resampling-2026-12-03.md) | [resampling-2026-12-03/](resampling-2026-12-03/) |
| 贴回源片复用 / 内存控制 / 剩余优化评测 | [paste-reuse-2026-12-03.md](paste-reuse-2026-12-03.md) | [paste-reuse-2026-12-03/](paste-reuse-2026-12-03/) |
| 流星审核状态 / 最终结果自动导航 | [workflow-2026-12-03.md](workflow-2026-12-03.md) | [workflow-2026-12-03/](workflow-2026-12-03/) |
| 可配置局部择优堆栈 / 实际覆盖计数 | [stack-selection-2026-12-03.md](stack-selection-2026-12-03.md) | [stack-selection-2026-12-03/](stack-selection-2026-12-03/) |
| 接缝软边界色彩保护 / 亚像素内缩 | [seam-2026-12-03.md](seam-2026-12-03.md) | [seam-2026-12-03/](seam-2026-12-03/) |
| 结果页流星精修 / 提取缓存复用 | [result-refinement-2026-12-03.md](result-refinement-2026-12-03.md) | [result-refinement-2026-12-03/](result-refinement-2026-12-03/) |
| 结果页真实像素局部草稿预览 | [result-preview-2026-12-03.md](result-preview-2026-12-03.md) | [result-preview-2026-12-03/](result-preview-2026-12-03/) |

## 截图内容

1. **步骤预览（处理结果）**：用脚本在运行中的服务上跑一遍管线，自动保存每个步骤的预览图与指标。
2. **界面截图**：在浏览器中打开该项目，截取里程碑涉及的关键界面（帧视图、叠加层、质量曲线、结果视图、管线与日志等）。

## 操作

```powershell
# 1. 启动服务（backend/ 下），令牌与第 2 步一致
$env:TKS_TOKEN = 'acceptance'; uv run tks serve

# 2. 采集步骤预览与指标（另开终端，backend/ 下）
$env:TKS_TOKEN = 'acceptance'
uv run python scripts/capture_acceptance.py --out ../docs/acceptance/M3 --sources <样张文件或文件夹>
```

3. 前端 `pnpm dev`，打开 `http://127.0.0.1:5173/?token=acceptance`，从「最近项目」进入第 2 步创建的项目，截取界面，存为 `ui_<序号>_<内容>.jpg`。
4. 在 `<里程碑>.md` 中写验收报告：样张说明、指标表、截图与结论，明确哪些通过、哪些未通过或待定。

## 要求

- 截图存为 JPEG，长边 ≤ 1600，单张一般不超过 500 KB。
- 截图与报告中**不得出现本机路径、用户名、令牌**等私人信息（文件选择框、地址栏不要入镜）。
- 样张只用少量帧（如连续 12 帧），说明取自哪段序列；RAW 原片不进仓库。
- 截图与验收结论、代码改动在同一个提交中，保证提交点自洽。
