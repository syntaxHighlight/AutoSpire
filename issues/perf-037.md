---
id: perf-037
title: 接入原生采集池并复测单卡有效吞吐
status: done
depends_on: [perf-035, perf-036]
---

已发布，承接 [Phase 2 规格 D、E](../specs/native-collection-pool-20261213.md)。验证入口和共同口径见规格的测试与验收。

将 B 的数组与 C 的调度接入生产采集、训练和评估。移除旧路径前核对同机对照证据，缺失时先留样。

- [x] 按 D 在 Metal 和 CUDA 验证训练、评估、恢复与 Lag 0/1，覆盖异常及重试拒绝，更新当前入口文档。
- [x] 按 E 使用 autospire.benchmark 复测，报告端到端、分段、资源、失败及盲区。将调参收益和固定设置下的变化分开。

Metal 和第二台 L4 的 Lag 0/1、恢复和五角色评估通过，性能按有效提交计，带重试的实验单独列出。详见[验收报告](../reports/native-collection-pool-20261213.md)。
