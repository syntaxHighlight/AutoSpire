# 14: MLX Data 保序数据管线

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的MLX Data 保序数据管线，复用用户已确认的测试边界。

**Blocked by:** 13 — 模型无关纯数组准备

**Status:** ready-for-agent

- [x] 核实官方 MLX Data 与原生读取接入成本，按证据选择管线并记录依赖取舍。
- [x] 后台完成纯 CPU 准备，有界保序，模型和 Flow RNG 留在消费线程。
- [x] 复用采样与已提交恢复位置，退出和失败释放预取；验证恢复下一更新及缓存一致性。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。

2026-10-29：已实现跨更新的有界保序 CPU Host 准备，复用现有计划、认证与 derived cache；Flow RNG、MLX 转换和成功更新游标仍由消费线程提交。删除仅服务旧加载路径的进程池与 `training.loader.backend`，旧配置给出删除字段的迁移信息。检查点比较只排除 backend／workers／prefetch，JIT 和训练语义继续参与兼容身份。更新计时从消费等待前开始，另记录数据等待和 CPU 准备耗时。

MLX Data 0.2.0 已按固定官方源码正常 CMake／Ninja 构建（77 目标），未依赖 wheel 内部库作为生产构建。16 条现存 derived-v2 NPZ 的纯数组读取共解压 347.5 MB，其中原有 metadata 200.2 MB：NumPy 首轮 0.476 秒；MLX Data Python 回调单／双线程 0.599／0.510 秒；系统 libarchive＋官方 NPY 读取同步 1.077–1.104 秒、双线程 1.173–1.191 秒。该窄测量不包含当前 Host packing、领域重建或 GPU 更新，不能据此判断 C++ 整体性能；但未证明引入此读取边界有收益。C++ Sample 同样只接受数组字典，为运送 Host 元数据增建昂贵 codec 或共享对象侧表不符合本轮范围，因此保留语言无关 Host 契约，采用标准线程池，不新增依赖或永久后端矩阵。临时包、编译与大数组产物已清理；精简指标和复现源码暂存 `/private/tmp/autospire-data-candidate-evidence/`，供集成验收留存。

已验证：CPU 加载／JIT／配置 70 项通过；恢复身份纯元数据用例红→绿；7 个改动源文件 strict mypy 通过。既有三阶段恢复测试已扩展为同步基线与双线程预取恢复对照；GPU 恢复、失败和真实完整更新证据等待集成串行窗口，本票暂不标完成。

2026-10-29：真实并发回归定位确认，Host 准备的 Python 布局会与主线程反复进入原生调用之间的调度争用 GIL。固定 d1394 的旧夹具没有 `cached_map`，但 1394 项均有源身份匹配的 `prepared_map`；现在仅在 source 身份、完整合法引用和实际前序 MapVersion 都匹配时复用，切片／换源／合法引用变化仍回退。CPU 数值树与直接准备一致，地图／Host 契约 13 项、strict mypy／Ruff 通过。d1394 准备由约 0.96 降至 0.66 秒；profile 中重复地图转换约 0.30 秒被消除，剩余主要是 owner layout 0.387 秒和字段 packing 0.163 秒。未新增缓存格式。

同一最终 Scene 修复 `04caf1d`、同一 Host 修复、原四条轨迹连续 3 passes 的完整 BC 对照：线程 12.189 秒，spawn 进程准备＋可信同机 pickle bytes＋消费时恢复 13.116 秒。进程使 b55 暖态中位数从 0.773 降至 0.229 秒，但 d1394 等待与传输代价使完整管线更慢，因此不采用该候选，也不保留进程实现或后端选项。完整 Host 约 57.5 MB／13.8 万个 NumPy 数组，普通进程往返新增约 0.6 秒；该结论仅针对当前 Host 对象传输，不代表 C++ 整体性能。生产保留有界保序线程准备，短轨迹仍可能受后续长轨迹准备的 GIL 争用；`workers=0` 可关闭预取。

两次 GPU 对照初始全状态 hash 一致，均完成 4650 决策／12 更新，优化器计数 `[12, 12]`、weight_version 12、最终 Flow key `[4125166022, 2325564694]` 及编译 trace 90 一致；逐叶 CPU 对照确认四条轨迹的进程传输数组与元数据精确一致。BF16 完整训练最终 hash 不同，flow loss 最大绝对差 2.08e-4（相对 0.0392%），grad norm 最大绝对差 0.00351（相对 0.341%），不宣称逐位等价。原始结果 `/private/tmp/autospire-data-pipeline-validation/gil-thread-bc.json`、`gil-process-bc.json`；精简 CPU profile、IPC 探针及取舍归档在 `/private/tmp/autospire-data-candidate-evidence/`。进程候选未采纳，未采集 child 峰值，故不据父进程 RSS 声称资源改善。最终恢复／失败与增长验收由集成分支统一记录。

2026-10-29 完成：采用不增加依赖的有界保序线程管线；未采用 MLX Data／C++读取及进程字节传输候选，原因和局限按上述实测记录，不宣称 Python 普遍更快。预取计划按 epoch 创建与关闭，避免一次展开全部剩余轮次；已有 prepared_map 在 source、required_refs、previous 均匹配时复用。CPU 地图／Host 契约 13 项通过；恢复补查 8 项通过，覆盖同步／双线程失败、资源中止与第二轮中途续训。集成完整回归 2938 项通过，最终性能与编译增长证据由任务 16 统一归档。历史临时路径不是生产或测试依赖。
