# Tentaikansoku（天体観測）

本地运行的**广域星野 / 星空风光照片处理工具**：把一组相机 RAW 序列，用尽量少的操作处理成干净的星空风光成片或全景。

- 📷 **导入**：主流相机 RAW（CR2/CR3、NEF、ARW、RAF、ORF、RW2、PEF、DNG）及 TIFF/JPEG/PNG/FITS
- 🌌 **预处理**：帧质量分析、天空/地景自动分离、流星识别与审核
- ✨ **堆栈**：自动选基准帧、广角畸变感知的星点对齐；天空与地景均默认单帧，可按需分别增加堆栈数量
- 🎨 **后处理**：天地重新合成、流星贴回、缩星、去梯度、可选外部 Hα 观测融合
- 🗺️ **天空全景**：固定机位时间序列扩天空、时间轴取景、三种投影与透明导出；多面板拼接后续推进
- 👀 **全程可视化**：管线状态、进度、实时日志、中间结果叠加显示
- 🤖 **为 AI 介入设计**：所有能力均可经由带 schema 的 API 调用

## 状态

🚧 **M5 主体完成，AI 天空分割已接入**：支持固定机位 / 赤道仪跟踪、整夜流星识别与贴回、天地分别堆栈和后处理。添加照片后由用户点击「开始处理」，默认依次审核帧与场景、蒙版、对齐和流星，再合成导出。全景与其他 AI 能力后续推进。进度见 [docs/progress.md](docs/progress.md)。

## 外部 Hα 观测增强（可选）

已完成固定机位 / 跟踪项目后，在「堆栈结果 → 外部 Hα」中选择本地巡天目录，设置强度 / 上部晴空范围，并用画笔排除云雾。先预览草稿，再点「应用并更新成片」。关闭、强度或范围为0时恢复原处理图与缓存；调强度不重算定位、投影或 RAW 堆栈。流星与缩星精修可继续使用。

天文组件单独安装，启动时也须保留相应 extra；例如 Apple Silicon：

```sh
cd backend
uv sync --locked --extra ai --extra metal --extra halpha
TKS_DEV=1 uv run --extra ai --extra metal --extra halpha tks serve
# Windows 的原 CUDA 配置可继续使用 --extra cuda --extra ai，另加 --extra halpha。
```

从 [NASA LAMBDA 下载页](https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_get.html)保存 **CAR** 的 `Halpha_map.fits`、`Halpha_error.fits`、`Halpha_mask.fits` 到同一个目录。首版核对固定版本 SHA256，不接受仅同名的其他图。6′ 数据用于大尺度发射结构增强，效果属于「RGB + 外部观测」合成；软件不自动下载或分发素材，来源 / 校验记录随导出提供。[使用说明与致谢](https://amundsen.swarthmore.edu/ack.html)中的商业限制仍需遵守。验证与限制见[结果页报告](docs/acceptance/halpha-result-2026-12-05.md)。

## 文档

固定机位项目完成照片分析与天空蒙版审核后，可打开中央视图“天空全景”：合并整段拍摄实际覆盖的天空，每处默认1张、可配置多帧；通过时间轴选择星空方向，独立选择地景或纯天空输出。支持三种取景投影、自定义输出尺寸与16-bit透明PNG / BigTIFF。首版尚待真实长序列接缝与曝光差异验证，不等同已完成主动转动相机的多面板全景。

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

macOS 可分别在两个终端启动；`scripts/dev.ps1` 是 Windows PowerShell 启动脚本：

```sh
# 终端 1：后端（在仓库根目录执行）
cd backend
uv sync --locked --extra ai --extra metal
# 可选：安装本地天空分割模型，约 176 MB
uv run --extra ai --extra metal tks models install skyseg-u2net
TKS_DEV=1 uv run --extra ai --extra metal tks serve

# 终端 2：前端（在仓库根目录执行）
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 `http://127.0.0.1:5173/?token=<后端启动日志中的令牌>`。若 `uv` 安装后未在 PATH 中，
将其安装目录加入 PATH（例如 `export PATH="$HOME/.local/bin:$PATH"`）。
部分 python.org 安装的 Python 缺少 CA 证书配置，模型下载若报 `CERTIFICATE_VERIFY_FAILED`，
可在后端终端执行 `export SSL_CERT_FILE="$(uv run --extra ai --extra metal python -m certifi)"` 后重试，仍保持 HTTPS 证书验证。
Apple Silicon 可选安装 `metal` 组，在自动模式下用 MLX / Metal 加速天空 / 地景合并与流星时间中值；
未安装或设备 / 内存不可用时回退 CPU。RAW 解码、重采样和流星提取仍在 CPU；天空模型仍用原 ONNX CUDA / CPU 路径。

流星时间背景、天空 / 地景堆栈合并默认设备为 `auto`：Apple Silicon 选 Metal，其他平台沿用 CUDA。Windows / Linux 的 CUDA 依赖仍按需安装：在后端执行 `uv sync --extra cuda`，安装后自动使用原 CuPy CUDA 实现。未安装、设备或内存不可用时自动回退 CPU，也可显式选择 `cpu` / `cuda` / `metal`；手动保存过 `cuda` 的 Mac 项目需改为自动或 Metal。已有缓存的指定帧可用 `python scripts/benchmark_meteors.py --project <项目目录> --cuda`（Mac 用 `--metal`）做只读对照；`python scripts/benchmark_stack.py --device metal` 对照单个合成块的合并耗时与误差。单块速度不能直接外推全流程。

天空分割默认「自动（优先 AI）」。启用本地模型时，在后端执行 `uv sync --extra cuda --extra ai`，然后 `uv run tks models install skyseg-u2net`（约 176 MB，校验后保存在用户数据目录，不上传照片）。已安装时每项目至多推理三张代理图，默认 GPU、不可用用 CPU 模型；未安装时继续经典分割，也可在参数中显式选择。安装状态与权重版本会令分割及下游缓存失效。首次实拍对照见 [S6 初步评测](docs/acceptance/S6-sky.md)，广泛夜景精度仍待验证。

新版流星识别保存数值特征后，可用 `python scripts/benchmark_meteors.py --project <项目目录> --replay` 只读复测跨帧关联与分类，不重新读图；这不替代完整图像检测计时。实拍误判 / 拆段改进与限制见 [流星优化回归](docs/acceptance/meteor-optimization-2026-12-02.md)。

开发命令、目录结构与约定见 [AGENTS.md](AGENTS.md)。
