# 架构决策记录（ADR）

记录「为什么这么选」。每个重要的架构或技术选型决策一篇，编号递增、不复用。

| 编号 | 标题 | 状态 | 日期 |
|---|---|---|---|
| [0001](0001-tech-stack.md) | 技术栈：Python 后端 + React/TypeScript 前端 | 已采纳 | 2026-11-29 |
| [0002](0002-local-first.md) | 本地优先：后端直接读取本地路径 | 已采纳 | 2026-11-29 |
| [0003](0003-operator-pipeline-cache.md) | 管线算子化 + 内容寻址缓存 | 已采纳 | 2026-11-29 |
| [0004](0004-job-execution-events.md) | 任务执行：进程内调度 + 进程池 + 事件总线 / WebSocket | 已采纳 | 2026-11-29 |
| [0005](0005-raw-decode-metadata.md) | RAW 解码与元数据：rawpy（LibRaw）+ exifread | 已采纳 | 2026-11-29 |
| [0006](0006-frame-storage.md) | 帧数据存储：不缓存全分辨率解码帧，代理图 .npy，分块中间结果 zarr | 已采纳 | 2026-11-29 |
| [0007](0007-alignment-model.md) | 广角对齐模型：三维旋转 + 全序列联合估计焦距与径向畸变 | 已采纳 | 2026-11-30 |
| [0008](0008-presets-review-checkpoints.md) | 预设与审核检查点：参数分层、结果级审核与一键处理暂停 | 已采纳 | 2026-11-30 |
| [0009](0009-lens-correction-lensfun.md) | 镜头校正：lensfunpy，暗角在解码时校正，畸变交给对齐 | 已采纳 | 2026-12-01 |
| [0010](0010-optional-inputs-tracking.md) | 算子的可选输入：跟踪模板与固定机位共用算子 | 已采纳 | 2026-12-01 |
| [0011](0011-whole-night-meteors.md) | 整夜流星合成：按时间预测对齐、堆栈与流星分开选帧、在各帧坐标中检测流星 | 已采纳 | 2026-12-01 |
| [0012](0012-optional-cuda-meteor-background.md) | 流星时间背景的可选 CUDA 后端、显存预算与 CPU 回退 | 已采纳（试验） | 2026-12-02 |
| [0013](0013-local-ai-sky-segmentation.md) | 本地天空模型、时序融合、默认 GPU / CPU 回退及模型缓存身份 | 已采纳（初步评测） | 2026-12-02 |
| [0014](0014-cuda-stack-execution.md) | 分块堆栈复用单一 CUDA context、显存预算与 CPU 回退 | 已采纳 | 2026-12-02 |
| [0015](0015-validated-local-alignment.md) | 带留出验证与约束的局部残差网格对齐 | 已采纳 | 2026-12-02 |
| [0016](0016-worker-lifetime-and-prefetch.md) | 空闲工作进程回收与有界堆栈预取 | 已采纳 | 2026-12-02 |
| [0017](0017-meteor-extraction-and-refinement.md) | 流星提取缓存与最终精修合成分离 | 已采纳 | 2026-12-03 |
| [0018](0018-isolated-detail-preview-jobs.md) | 只读缓存快照上的局部草稿预览任务 | 已采纳 | 2026-12-03 |
| [0019](0019-optional-apple-metal.md) | Apple Silicon 的可选 Metal 统计后端与 CUDA 隔离 | 已采纳 | 2026-12-05 |
| [0020](0020-external-halpha-prototype.md) | 外部 Hα 的离线天球投影与隔离原型 | 已采纳（研究原型） | 2026-12-05 |
| [0021](0021-optional-halpha-result-layer.md) | 按需启用的 Hα 结果图层与共享增强缓存 | 已采纳 | 2026-12-05 |
| [0022](0022-time-sequence-sky-panorama.md) | 固定机位时间序列天空全景与独立取景 | 已采纳 | 2026-12-15 |
| [0023](0023-panorama-background-matching.md) | 共同天区RGB常量背景匹配与暗部保护 | 已采纳 | 2026-12-15 |
| [0024](0024-spatial-panorama-background.md) | 二维背景实验、空间留出与回退 | 已采纳 | 2026-12-15 |
| [0025](0025-single-source-panorama-seams.md) | 质量约束的单源图割接缝 | 已采纳 | 2026-12-15 |
| [0026](0026-stellar-panorama-gain-diagnostic.md) | 独立恒星通量诊断先于增益应用 | 已采纳 | 2026-12-15 |
| [0027](0027-noise-aware-stellar-photometry.md) | 背景相关噪声与恒星孔径一致性 | 已采纳 | 2026-12-15 |
| [0028](0028-shared-panorama-background.md) | 共享相机坐标背景场与统一输出余量 | 已采纳 | 2026-12-15 |
| [0029](0029-comparable-panorama-background-validation.md) | 同采样背景参照与颜色退化拒绝 | 已采纳 | 2026-12-16 |
| [0030](0030-regional-panorama-validation.md) | 天球宏块的局部支持与持续退化拒绝 | 已采纳 | 2026-12-16 |

状态取值：提议 · 已采纳 · 已废弃 · 被 NNNN 取代。

## 模板

```markdown
# NNNN. 标题

- 状态：提议 | 已采纳 | 已废弃 | 被 NNNN 取代
- 日期：YYYY-MM-DD

## 背景
要解决什么问题，有哪些约束。

## 决策
我们决定……

## 备选方案
- 方案 A：……（为什么不选）

## 后果
正面、负面、需要后续跟进的事。
```
