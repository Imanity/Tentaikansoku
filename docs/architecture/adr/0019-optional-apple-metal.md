# 0019. Apple Silicon 的可选 Metal 统计后端

- 状态：已采纳
- 日期：2026-12-05
- 需求：CFG-05、STK-07、NFR-02/03/05/06

## 背景

Mac M3 的 250 RAW CPU 基线为 992.24s，天空堆栈、流星检测和提取占约 73%。已有 CUDA 路径需要保留，不能为了 Mac 更换 Windows 的 CuPy 内核或运行库。用户已要求优化 Mac 并评估 GPU 加速。

## 决策

1. 新增 `core/metal.py`，延迟加载 MLX，在 Metal 上执行时间邻域 NaN 中值，以及堆栈中值、三轮 κσ / winsorized σ 裁剪和加权平均。复用 CPU 的裁剪常数与方法解析，不改变阈值、帧选择或拒绝掩膜。保持 float32，不通过 float16 换速度。MLX 按其 [NumPy 互操作](https://ml-explore.github.io/mlx/build/html/usage/numpy.html)返回 NumPy 数组；输入只读，输出在同步求值后复制，不保留设备数组。
2. MLX 属于 `metal` 可选依赖，且限定 `darwin + arm64`。Windows / Linux 的 CUDA 依赖和 `core/gpu.py` 原实现保持不变，普通 CPU 安装也不加载 MLX。MLX 使用 Apple 的 [统一内存模型](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)。
3. 天空 / 地景的 `device` 和流星的 `background_device` 新增 `auto` / `metal`，默认 `auto`：Apple Silicon 优先 Metal，其他平台继续 CUDA。显式 `cuda` / `cpu` 的意义保留，不把旧项目手动保存的 CUDA 偷换为 Metal；Mac 要使用新后端可选择自动或 Metal。CUDA 不可用的行为不变，仍回退 CPU，不串联其他后端。
4. Metal 堆栈沿用 ADR-0016 的任务线程 GPU 执行、有界单块预取、取消 / 清理和 memmap 输出；不把大数组交给新进程。GPU 合并前释放空闲解码进程。统一内存按主机输入、设备统计及预取合计十倍输入保守选择块大小，块边长不超过 512；核心函数额外拒绝超过八倍输入预算的块。时间中值按每 worker 的预算分条带，不上传整夜序列。
5. 同进程以锁保护 MLX 的全局配额和执行流，每次同步完成后清理数组缓存，并在创建配额、执行或同步失败时恢复原配额。参考 [MLX 内存限制](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html)：运行库配额仍是指导值，不声称实现总 RSS 硬上限。设备 / 依赖 / 内存失败转为领域异常，由 Operator 回退 CPU。进度、取消和日志仍经 JobManager。
6. 实际设备以 `merge_metal`、`metal_tiles` 与原 `merge_cuda`、`cuda_tiles`、`cpu_tiles` 指标记录；流星 worker 对实际启用 / 回退限频记日志。CPU / Metal 归约顺序可能改变极少数临界裁剪样本，回归检验误差和覆盖数比例，不承诺逐位一致。时间中值只排序取位，应与 CPU 精确一致。
7. 天空 / 地景 / 流星分别升级算子版本至 10 / 8 / 6。默认参数与设备参与缓存键，旧产物按正常版本失效规则重算；Windows 的 CUDA 计算内核没有改变，但这些算子的旧缓存同样会失效。前端类型重新从 OpenAPI 生成。

## 未采用的方案

- 用 PyTorch MPS 替换全部计算：依赖更重，且需要另外处理 NaN 统计与后端支持，不替换已经验证的 CUDA 路径。
- 自写 Metal 排序内核：先使用 MLX 数组操作，已有单块收益时避免引入额外内核维护和排序边界风险。
- 默认启用 Core ML 天空模型：初测热推理更快，但本项目每次仅三张代理图，首次编译 / 推理抵消了收益；本轮保留原 ONNX CUDA / CPU 选择。Core ML 的编译缓存与设备选项见 [官方文档](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)。

## 验证

不同平台的自动选择、显式 CUDA、缺依赖 / 低预算 / 运行中失败、配额恢复、NaN、权重、无效像素、不同帧数和有界预取均有测试。Mac 实际设备进行数值与同输入 CPU / Metal 管线对照；无 NVIDIA 硬件的 Mac 不冒充真实 CUDA 性能回归。RAW 解码、星点重采样及流星正残差提取仍在 CPU。
