# 文档索引

| 文档 | 用途 | 何时更新 |
|---|---|---|
| [requirements.md](requirements.md) | 需求规格：场景、功能需求（带 ID 与优先级）、非功能需求、非目标 | 需求增删改时；登记变更记录 |
| [design/product.md](design/product.md) | 产品与交互设计：原则、主流程、界面布局、可视化与日志、审核机制 | 交互或界面行为变化时 |
| [design/algorithms.md](design/algorithms.md) | 处理管线与各步骤算法：方案、参数、指标、风险、待验证项 | 算法或处理行为变化时 |
| [design/sky-panorama-evaluation.md](design/sky-panorama-evaluation.md) | 时间序列天空全景、逐天区选帧与时间轴取景的原始可行性评估；首版已实现，现状见progress与验收报告 | 评估结论或提案范围变化时 |
| [architecture/overview.md](architecture/overview.md) | 系统架构：分层、管线引擎、任务与事件、存储、API、前端、AI 集成 | 架构变化时（同时新增 ADR） |
| [architecture/adr/](architecture/adr/) | 架构决策记录：为什么这么选 | 每个重要技术决策一篇 |
| [roadmap.md](roadmap.md) | 里程碑、任务清单、验收标准 | 完成任务时勾选；计划调整时 |
| [progress.md](progress.md) | 当前状态、下一步、待决策、工作日志 | **每次工作收尾** |
| [glossary.md](glossary.md) | 中英术语对照 | 出现新术语时 |
| [acceptance/](acceptance/) | 里程碑验收报告与关键步骤截图 | 每次里程碑（或阶段）验收时 |

## 阅读路径

- **接手工作**：progress → roadmap（当前里程碑）→ 与任务相关的设计/架构文档
- **了解产品**：requirements → design/product
- **了解实现**：architecture/overview → design/algorithms → adr

## 维护规则

完整规则见仓库根目录 [AGENTS.md](../AGENTS.md) §9。要点：

1. 文档与代码同一提交，任何提交点都自洽。
2. 架构 / 选型变化写 ADR，不静默改文档。
3. 需求 ID（`IMP-01` 等）与 ADR 编号一经分配不复用；废弃的标注「已废弃」并保留。
4. 文档写「是什么、为什么」，不复制代码里已有的细节（会过时）。

## 文档约定

- 语言：中文为主，技术名词保留英文（首次出现给出中文）。
- 日期：`YYYY-MM-DD`。
- 需求优先级：P0（MVP 必须）、P1（首个完整版本）、P2（增强 / 未来）。
- 状态标记：✅ 完成 · 🚧 进行中 · ⏳ 未开始 · ⛔ 阻塞 · ❌ 取消。
