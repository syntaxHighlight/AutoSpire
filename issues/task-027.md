---
id: task-027
title: 减少仪表盘重复对象读取
status: done
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 减少仪表盘重复对象读取

页面轮询实验列表时 Worker 每次重新读取所有元数据，曲线点数限制未生效。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 对象未变时复用已解析元数据，有变更、删除或不同前缀时正确刷新，按当前时间更新活跃状态。
- [x] 在远端曲线读取路径遵守现有点数请求且保留端点和关键统计，保持完整导出与权限边界。

## 验证

Worker 和仪表盘现有测试及离线对象存储替身。

`node --test deploy/dashboard-worker/test/index.test.mjs` 15 项通过，覆盖元数据命中、刷新、并发和曲线限制。导出测试覆盖请求失败与等待时改变选择。Python 仪表盘 19 项通过。Worker 全部测试 25 项通过，另 1 项翻译断言在基线上同样失败，涉及 `dashboard.json` 标签，与本次改动无关。未部署或访问真实对象存储。
