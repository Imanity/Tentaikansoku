"""管线框架：算子（Operator）、产物（Artifact）、DAG、内容寻址缓存与执行器。

设计见 docs/architecture/overview.md §3 与 ADR-0003。
注意：本包会被计算进程导入，保持 ``__init__`` 轻量，不要在此做重量级导入。
"""
