---
id: perf-094
title: Python 结算瘦身与惰性原生视图优化
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 3 轮规格](../specs/v9-perf-round3-20261219.md) S1，压缩采集期 Python 结算（基线 `696.93 ms/千决策`，其中场景布局与目标编码视图 `203.49 ms`）。

## 验收条件

1. 定位并消除 `lane.settle`、`recipe_collection.py:commit`、`native_frame.py`、`native_scene.py`、`native_routes.py` 中的热路径冗余对象构造与拷贝，尽量保持惰性/紧凑原生列视图。
2. 保持原生帧只读所有权与生命周期安全，本地单测与 L4 `--debug-validation` 行为审计全绿。
3. L4 采集探针显示 Python 结算每千决策 CPU 耗时显著下降，且带动端到端采集耗时下降。

## 验证证据

1. 原生帧按需展开整帧 CSR。结算直接借用连续性两列，场景关系延迟解码，复用路由空项及历史分片。撤回可见行独立数组的额外处理，避免在下轮开局前阻塞主线程。
2. [帧生命周期](../tests/autospire/test_native_frame.py) 与 [原生结算对拍](../tests/autospire/test_native_settle.py) 通过。L4 调试运行的最大 logP 误差 0.000351。
3. 第 74 轮 Python 结算从 696.93 降到 595.29 ms/千决策，其中场景与目标视图从 203.49 降到 165.88。正式窗口采集从 223.43 降到 216.65 ms/千决策。

见 [L4 验收报告](../reports/v9-perf-round3-20261219.md) 和 [逐轮数据及对照](../reports/v9-perf-round3-20261219.json)。
