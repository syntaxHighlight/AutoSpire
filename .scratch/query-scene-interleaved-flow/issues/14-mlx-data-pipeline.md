# 14: MLX Data 保序数据管线

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的MLX Data 保序数据管线，复用用户已确认的测试边界。

**Blocked by:** 13 — 模型无关纯数组准备

**Status:** ready-for-agent

- [ ] 以官方 MLX Data 替代适用的私有预取调度，锁定依赖与兼容配置。
- [ ] 后台完成纯 CPU 准备，有界保序，模型和 Flow RNG 留在消费线程。
- [ ] 复用采样与已提交恢复位置，退出和失败释放预取；验证恢复下一更新及缓存一致性。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。
