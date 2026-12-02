# Tentaikansoku（天体観測）

本地运行的**广域星野 / 星空风光照片处理工具**：把一组相机 RAW 序列，用尽量少的操作处理成干净的星空风光成片或全景。

- 📷 **导入**：主流相机 RAW（CR2/CR3、NEF、ARW、RAF、ORF、RW2、PEF、DNG）及 TIFF/JPEG/PNG/FITS
- 🌌 **预处理**：帧质量分析、天空/地景自动分离、流星识别与审核
- ✨ **堆栈**：自动选基准帧、广角畸变感知的星点对齐、天空与地景分别堆栈
- 🎨 **后处理**：天地重新合成、流星贴回、缩星、去梯度
- 🗺️ **全景**：面板分组、多种拼接模式与投影
- 👀 **全程可视化**：管线状态、进度、实时日志、中间结果叠加显示
- 🤖 **为 AI 介入设计**：所有能力均可经由带 schema 的 API 调用

## 状态

🚧 **M5 主体完成，AI 天空分割已接入**：支持固定机位 / 赤道仪跟踪、整夜流星识别与贴回、天地分别堆栈和后处理。添加照片后由用户点击「开始处理」，默认依次审核帧与场景、蒙版、对齐和流星，再合成导出。全景与其他 AI 能力后续推进。进度见 [docs/progress.md](docs/progress.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | 文档索引与维护规则 |
| [docs/requirements.md](docs/requirements.md) | 需求规格 |
| [docs/design/product.md](docs/design/product.md) | 产品与交互设计 |
| [docs/design/algorithms.md](docs/design/algorithms.md) | 处理管线与算法设计 |
| [docs/architecture/overview.md](docs/architecture/overview.md) | 系统架构 |
| [docs/roadmap.md](docs/roadmap.md) | 里程碑计划 |
| [docs/progress.md](docs/progress.md) | 当前进度与待决策事项 |
| [AGENTS.md](AGENTS.md) | AI 代理与开发者协作说明 |

## 技术栈（规划）

- 后端：Python 3.12 · FastAPI · NumPy · OpenCV · rawpy(LibRaw) · sep · SQLite
- 前端：React · TypeScript · Vite · Mantine · TanStack Query · zustand · OpenSeadragon · ECharts

## 快速开始

环境：Windows 10/11（macOS / Linux 亦可开发）、Python 3.12、Node.js 24、[uv](https://docs.astral.sh/uv/)、pnpm。

```powershell
python -m pip install --user uv     # 若尚未安装 uv
npm install -g pnpm                 # 若尚未安装 pnpm
cd backend; uv sync; cd ..
cd frontend; pnpm install; cd ..
./scripts/dev.ps1                   # 启动前后端并打开浏览器
```

打开后：新建项目 → 添加照片 → 设置预设 / 校准帧 → 点击「开始处理」→ 按提示逐步审核 → 合成与导出。

流星时间背景、天空 / 地景堆栈合并默认优先使用 GPU（`cuda`）。CUDA 依赖仍按需安装：在后端执行 `uv sync --extra cuda`，安装后无需额外切换参数；未安装、设备或显存不可用时自动回退 CPU，也可在高级参数中显式选择 `cpu`。已有缓存的指定帧可用 `python scripts/benchmark_meteors.py --project <项目目录> --cuda` 做只读对照；`python scripts/benchmark_stack.py` 对照单个合成块的合并耗时与误差。RAW 解码和星点重采样仍在 CPU 执行。

天空分割默认「自动（优先 AI）」。启用本地模型时，在后端执行 `uv sync --extra cuda --extra ai`，然后 `uv run tks models install skyseg-u2net`（约 176 MB，校验后保存在用户数据目录，不上传照片）。已安装时每项目至多推理三张代理图，默认 GPU、不可用用 CPU 模型；未安装时继续经典分割，也可在参数中显式选择。安装状态与权重版本会令分割及下游缓存失效。首次实拍对照见 [S6 初步评测](docs/acceptance/S6-sky.md)，广泛夜景精度仍待验证。

新版流星识别保存数值特征后，可用 `python scripts/benchmark_meteors.py --project <项目目录> --replay` 只读复测跨帧关联与分类，不重新读图；这不替代完整图像检测计时。实拍误判 / 拆段改进与限制见 [流星优化回归](docs/acceptance/meteor-optimization-2026-12-02.md)。

开发命令、目录结构与约定见 [AGENTS.md](AGENTS.md)。
