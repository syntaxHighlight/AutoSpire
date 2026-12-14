---
id: perf-038
title: 在架构重构前定位单卡规模与采集瓶颈
status: done
depends_on: [perf-037]
---

对应[性能路线 Phase 2.5](../specs/training-performance-20261212.md)。放大采集前先核对 [Silent 目标缺失](perf-033.md)。

- [x] 独立测量裸模拟、训练编码供给和固定输入推理。
- [x] 分离冻结采集的稳态和轮末，分别改变实例数与推理批宽。
- [x] 对照独立更新、Lag 0/1 与主机设备时间线，保留失败及资源边界。
- [x] 给出 Phase 3 的优先级和证据限制。

四组实验均已完成，记录 Metal 与 L4 的资源、时间线、吞吐和未测项。建议下一步先测根前向与批间等待。见[规模验收报告](../reports/training-scale-20261213.md)。
