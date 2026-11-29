# 0001. 技术栈：Python 后端 + React/TypeScript 前端

- 状态：已采纳
- 日期：2026-11-29

## 背景

需求要求前后端分离、前端用 React，后端语言不限。后端的主体是图像处理：RAW 解码、星点检测、几何变换、统计堆栈、全景拼接，未来还要接入 AI 模型。

## 决策

**后端**：Python 3.12

| 用途 | 选型 |
|---|---|
| Web 框架 | FastAPI + Pydantic v2 + uvicorn |
| 数组与图像 | NumPy、OpenCV（opencv-python-headless）、scikit-image、SciPy |
| RAW 解码 | rawpy（LibRaw） |
| 其他格式 | tifffile、Pillow、astropy（FITS） |
| 星点检测 / 匹配 | sep、astroalign（或其思路的自研实现） |
| 镜头数据 | lensfunpy（可选依赖） |
| 加速 | numba |
| 存储 | SQLite（SQLAlchemy / SQLModel） |
| 日志 | structlog |
| AI（M7） | onnxruntime |
| 工具链 | uv、ruff、mypy、pytest、import-linter |

**前端**：React + TypeScript + Vite；Mantine、TanStack Query、zustand、OpenSeadragon、ECharts、react-i18next；openapi-typescript + openapi-fetch；ESLint + Prettier + Vitest；包管理 pnpm。

## 备选方案

- **Rust / C++ 后端**：性能最好，但天文 / 图像生态（LibRaw 绑定、sep、astroalign、OpenCV 拼接、ONNX）在 Python 中最成熟，开发效率与 AI 生态差距大。性能瓶颈可在热点处用 numba，必要时再以扩展模块替换。
- **Node.js 后端**：图像与科学计算生态薄弱。
- **前端组件库 shadcn/ui + Tailwind**：灵活，但需要自行组装大量桌面级控件；Mantine 开箱即有滑块、数字输入、抽屉、通知与深色主题，更快出活。
- **pip / poetry**：uv 更快，锁文件与 Python 版本管理一体化。

## 后果

- 纯 Python 部分受 GIL 限制 → 重计算依赖 OpenCV / NumPy（释放 GIL）与进程池（见 ADR-0004）。
- 打包分发体积较大（OpenCV、NumPy 等）；在 M8 处理。
- 需要关注依赖许可证：LibRaw（LGPL/CDDL）、sep（LGPL）、lensfun（LGPL，数据 CC-BY-SA）以动态方式使用；避免直接依赖 GPL 组件（见 progress.md D5）。
- 具体版本在 M0 锁定（见下方修订记录）。

## 修订记录

**2026-11-29（M0 落地）**

- SQLite 访问改用**标准库 sqlite3**（WAL、单连接 + 锁、`PRAGMA user_version` 迁移），不引入 SQLAlchemy / SQLModel：当前表很少，直接 SQL 更简单透明；表结构变复杂时再评估。
- 锁定的主要版本：Python 3.12、FastAPI 0.165、Starlette 1.10、Pydantic 2.14、NumPy 2.5、OpenCV 5.1（headless）；React 19、Mantine 9、React Router 8、TanStack Query 5、Vite 8、Vitest 5。精确版本以 `backend/uv.lock`、`frontend/pnpm-lock.yaml` 为准。
- **TypeScript 固定为 5.9.x**：TS 7（原生实现）不提供 typescript-eslint 与 openapi-typescript 依赖的 JS 编译器 API，两者的 peer 依赖均要求 < 6.1。待生态支持后再升级。
- Starlette 已提示测试客户端将从 `httpx` 迁移到 `httpx2`；该包尚未核实来源，暂保留 `httpx` 并在 pytest 中过滤这条弃用警告（见 progress.md 风险登记）。
