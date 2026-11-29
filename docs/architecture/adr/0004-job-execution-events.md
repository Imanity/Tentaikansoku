# 0004. 任务执行：进程内调度 + 进程池 + 事件总线 / WebSocket

- 状态：已采纳
- 日期：2026-11-29

## 背景

- 处理任务是 CPU 密集、长时间（分钟级）的，必须不阻塞 API、可取消、可实时上报进度与日志。
- 单用户本地应用，不希望用户额外安装 Redis 等服务。
- Python 有 GIL；Windows 上多进程使用 spawn 方式启动。

## 决策

1. **JobManager**（服务进程内）：每个项目同时最多一个活动任务；调度线程按 DAG 执行算子。
2. **计算并行**：算子通过 `ctx.map()` 把逐帧 / 分块任务分发到全局 `ProcessPoolExecutor`；大数组通过磁盘产物或 memmap 传递，不经 pickle。
3. **事件**：Worker 的日志与进度经 `multiprocessing.Queue` 汇入进程内 **EventBus**；EventBus 将事件写入 SQLite（单调 `seq`）并推送给 WebSocket 订阅者。
4. **WebSocket 重连**：客户端携带最后的 `seq`，服务端先补发再实时推送，保证日志不丢不重。
5. 对外以 `JobRunner` 接口封装，日后如需远程 / 分布式执行可替换实现。

## 备选方案

- **Celery / RQ + Redis**：成熟，但对本地桌面应用引入额外服务，部署复杂。
- **纯线程**：OpenCV / NumPy 多数操作释放 GIL，但纯 Python 部分（星点匹配、规则分类）会互相阻塞；进程隔离也能避免单帧崩溃拖垮服务。
- **服务端推送用 SSE**：单向足够，但 WebSocket 便于未来双向交互（如实时笔刷预览）。

## 后果

- Windows spawn 启动开销 → 进程池常驻复用，Worker 只 import `core` 与 `pipeline`，避免拉起 FastAPI。
- 进程间只传路径与小对象，算子需按此设计接口。
- 事件表会增长 → 按任务归档 / 定期清理（保留最近 N 个任务的详细日志）。
