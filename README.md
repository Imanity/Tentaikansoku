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

🚧 **M1 导入与浏览（主体完成）**：选择照片文件夹即可自动导入 RAW / JPEG，看缩略图、大图（星点叠加）和逐帧质量曲线，并剔除坏帧、指定基准帧。下一步是 M2：星点对齐与天空堆栈。进度见 [docs/progress.md](docs/progress.md)。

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

打开后：新建项目 → 点「运行」，即可看到演示管线（生成合成星场 → 叠加）的进度、日志与预览。

开发命令、目录结构与约定见 [AGENTS.md](AGENTS.md)。
