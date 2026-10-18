# 10 集成同初始化绑定回退复用

**What to build:** 将搜索快照接入调度器，仅在binding_backtrack且身份一致时省去确定前缀重放；解锁配置重试继续从开局执行。

**Blocked by:** 09 搜索快照能力与双侧状态所有权

**Status:** ready-for-agent

规格：[路径重放器后续性能优化与搜索回退复用](../spec.md)

## 实施范围

- 调整尝试结束时无条件关闭执行器的所有权流程，失败边界保持原分类。
- 候选选择顺序和search/reload逻辑扣次不变，捕获/恢复时间计入原deadline。
- 物理跳过的旧前缀来源恢复保留对照逻辑计费；搜索恢复本身不是来源restore。
- 跳过前缀前按原顺序预检查逻辑恢复扣次；余额不足或不能证明足够时走原有重建，不能恢复更远快照后才扣费失败。
- 完整单路径IR不携带搜索快照依赖；最终独立复播从开局执行。

## 验收标准

- [x] 至少一个真实晚期绑定案例非零复用、重复原生动作减少，最终路径与fresh重建逐步等价。
- [x] 解锁或其他初始化参数改变时零复用；无安全点从头重建。
- [x] 源恢复后回退、多恢复点、嵌套选择、最佳前缀、失败启动/恢复、crash分类通过。
- [x] 相同候选计划的逻辑预算一致，总deadline不重置；时间内新增覆盖单列。
- [x] 前缀含多次来源恢复、余额仅够其中一部分时，预算耗尽位置、最佳前缀和停止分类与原重建相同。
- [x] fresh隔离复播不读取来源、搜索器或任何构建缓存。

## Comments

- 2026-10-17 完成验收：真实原生派生来源 generated-scroll 在 6186 的后续攻击自然产生目标绑定冲突，关联 6170:target:59，回退后推进到 6187 录制退出。冻结 candidate-v1 的 off/on 都为搜索尝试35、绑定回退1、逻辑来源恢复34、627动作/14战斗；开启后真实导入1次、跳过620动作，原生动作请求1253→633、实际来源恢复请求34→18。完整程序仅原有 bitmap 秒数元数据不同。两包通过现有禁止来源/搜索模块读取的 fresh 隔离审计，661条规范化逐记录摘要完全相同。外部 reuse=True host 组合也通过；本例旧进程因非可复用结束位置正常退役，新PID导入，未将其描述为idle显式退役的真实覆盖。证据：`../evidence/search-reuse/native-pair.json`，来源差异与原生生成说明位于 `.local/replay-performance-next/search-case/generated-scroll/`。单次冻结计时10.46→8.50秒仅作局部结果，不外推总体收益；默认继续关闭。64项相关边界测试及strict mypy/ruff结果见下文。最终整合与启用验收仍属11。

- 2026-10-17：09 已通过能力及生命周期验收，开始实施10。配置新增严格布尔 `search_reuse`，默认 false，批次选项透传并进入既有编译身份；构建包和报告保留有界复用计量。配置测试先红后绿；配置/批次/worker 非原生相关测试 70 passed、3 integration deselected，生产四文件 strict mypy 与 ruff 通过。配置测试文件整体 strict mypy 仍有原有 PyYAML stub 缺失和四处未注解测试，不通过放宽配置掩盖。核心调度接入与真实非零绑定回退仍在实施，未达到完成标准。

- 2026-10-17：依据用户要求建立，测试边界已由用户确认。尚未实施；领取前核对阻塞任务的完成记录，完成时补验证结果与日期。


- 2026-10-17 编译调度垂直切片（未勾完成）：显式 `search_reuse=False` 默认；BuildPlan 携带 reason/divergence_index，只在同初始化 binding_backtrack 选择分歧点之前的配对快照。SourceCompiler 在完整来源事件之间捕获，按 checkpoint id/epoch/continuity 去重，不按每动作重复探测；恢复从保存 cursor 继续。原 deadline、共享预算不变；预算不足跳过完整前缀时走原重建，初始化重试清缓存，命中先退役闲置 host 再 fresh import；finally 释放缓存和任务内 host。新 search_reuse.py 输出有界版本化计量，payload 不进入 IR/包；CODE/audit 禁止边界由主代理接入。
- 2026-10-17 外部协议进程先红后绿：`test_search_reuse_skips_prefix_but_preserves_ir_digest_and_budget` 从缺少参数失败到复用成功，晚期绑定切换前跳过 1 个物理动作，完整 program/digest/逻辑预算与 full rebuild 相同，verify=True 独立从头复播；同一真实 result 通过 make_package→source_report 保留计量且 IR 无 payload。另覆盖 capability/no-safe-point fallback、导入身份故障不继续候选、导入后 deadline 到期保留旧 best。`test_reuse_preserves_source_restore_budget_and_partial_prefix_exhaustion[4,6]` 用 SourceRecovery 真实消费两个独立 room/remap 恢复，limit=4 只余一次恢复预算时零复用、耗尽位置/best/停止分类与重建相同；limit=6 命中且逻辑 reload 计数不变。`test_initialization_change_discards_captured_prefix_before_binding_reuse` 在已有快照后切换 locked_epochs，三次尝试恢复计数为 [0,0,1]，仅第三次同初始化绑定重试复用。search_v5/search_state/search_executor 共 64 项通过（6.65s）；改动 5 个 Python 文件 strict mypy 和 ruff 通过。测试文件存量未注解函数补齐注解以支持整文件 strict 检查。尚未声称真实引擎收益，待主代理真实自然回退及外部 reusable host 组合验收。
