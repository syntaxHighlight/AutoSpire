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

2026-10-29：已实现跨更新的有界保序 CPU Host 准备，复用现有计划、认证与 derived cache；Flow RNG、MLX 转换和成功更新游标仍由消费线程提交。删除仅服务旧加载路径的进程池与 `training.loader.backend`，旧配置给出删除字段的迁移信息。检查点比较只排除 backend／workers／prefetch，JIT 和训练语义继续参与兼容身份。更新计时从消费等待前开始，另记录数据等待和 CPU 准备耗时。

MLX Data 0.2.0 已按固定官方源码正常 CMake／Ninja 构建（77 目标），未依赖 wheel 内部库作为生产构建。16 条现存 derived-v2 NPZ 的纯数组读取共解压 347.5 MB，其中原有 metadata 200.2 MB：NumPy 首轮 0.476 秒；MLX Data Python 回调单／双线程 0.599／0.510 秒；系统 libarchive＋官方 NPY 读取同步 1.077–1.104 秒、双线程 1.173–1.191 秒。该窄测量不包含当前 Host packing、领域重建或 GPU 更新，不能据此判断 C++ 整体性能；但未证明引入此读取边界有收益。C++ Sample 同样只接受数组字典，为运送 Host 元数据增建昂贵 codec 或共享对象侧表不符合本轮范围，因此保留语言无关 Host 契约，采用标准线程池，不新增依赖或永久后端矩阵。临时包、编译与大数组产物已清理；精简指标和复现源码暂存 `/private/tmp/autospire-data-candidate-evidence/`，供集成验收留存。

已验证：CPU 加载／JIT／配置 70 项通过；恢复身份纯元数据用例红→绿；7 个改动源文件 strict mypy 通过。既有三阶段恢复测试已扩展为同步基线与双线程预取恢复对照；GPU 恢复、失败和真实完整更新证据等待集成串行窗口，本票暂不标完成。
