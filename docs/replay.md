# 回放管线

历史引擎与旧 replay 产物已移出活动目录；旧版本删除范围见[运行时清理记录](validation/replay-runtime-cleanup.md)。
当前固定 40 集配置为 `configs/replays/ir-regression.yaml`，产物目录 `.local/data/replay/current`。

当前唯一维护入口为 `python -m autospire.cli.replay`，实现位于 `replay_next`。
`replay` 保留来源采集、准入、语法解释、配置和快照，旧执行器及逐效果恢复链已退役。

## 契约与职责

来源日志 → 懒绑定与有界搜索 → 确定 IR → 原生复播记录 → 独立结果验收。
本轮规范为 [.scratch/replay-ir-execution/spec.md](../.scratch/replay-ir-execution/spec.md)。

- `SourcePreparation` 解释来源动作、父操作和后续选择的关联；`SourceAlignment` 管理一次提交与确认。
- `SourceRecovery` 解释来源恢复的访问归属；来源恢复写入 IR，搜索回退不写入 IR。
- `compilation` 仅在动作消费对象时绑定类型、升级、目标及当前分支的一对一关系。
  开局位置、生成顺序和来源选项索引可用于固定候选排序，不能证明历史身份，也不作为全量校验。
- 来源敌人 `slot` 等明确字段先解析目标；没有这些字段且目标仍不唯一时，才登记 fallback 选择点。
- `compiler.py` 只回退对象冲突关联的歧义绑定；原生拒绝只尝试当前输入的备选。
  错误事件、终局及唯一动作的执行条件失败，不触发无关历史搜索。来源结构错误、传输和协议故障也不排除候选。
  无任意快照时从启动重新执行；次数、来源动作距离和总时间共同限制搜索，来源恢复预算不重置。
- `ir.py` 定义可序列化的判别联合和 JSON Schema。装载时检查结构与逻辑保存点生命周期。
- `execution.py` 只派发确定命令，记录原生执行/完成回执、父操作和连续性；不导入来源、搜索、自动策略或模型。
- `verification.py` 在执行器外围规范化原始公开 wire 数据并比较跨会话轨迹，不使用模型图或 token。
- 原生引擎执行规则和存档加载；保存内容身份、epoch、阶段及加载回执属于执行完整性，不比较来源状态。

来源 HP、金币、全牌组、全敌人及胜负快照不控制发布。成功执行到完整操作位置即可保留
可执行前缀；选牌等父操作未完成时，前缀停在此前完整位置。最终选择单一路径整段独立复播，
不拼接分支，不因候选同名就合并，不用来源 EOF 代替原生终局。

## 版本与产物

IR 为 `autospire-replay-ir-v5`，包为 `autospire-verified-ir-v2`，记录为
`autospire-replay-records-v3`。指令只有 `action`、`capture`、`restore`。
来源位置与动作来源放在非执行 `metadata` 中；自动确认在构建阶段展开为普通显式命令。
复播不再运行 `advance` 政策、动作 guard、来源检查点或监督判定。
旧 v1 包和 v4 IR 使用各自冻结运行时；当前执行入口明确拒绝旧版本，不原地修改旧产物。

`run` 发布前在独立会话复播相同 IR，比较命令、原生完成回执、公开结果和连续性。
比较失败拒绝发布。`run.json` 固定配置、来源与快照，`status.json` 保存逐来源结果，
`packages/` 保存通过验收的包。编译、复播兼容和未来导出身份分开计算；模型代码不参与 IR 缓存。

`audit` 再启动隔离 Python/native 进程，禁止来源读取和构建模块导入；v5 额外禁止自动策略及模型依赖。
旧冻结包仍能使用其绑定运行时接受审计。`--initial` 可比较旧批次覆盖与成本；
v5 不做历史训练样本的逐动作状态等价验收。结果写入 `regression.json`。

`replay --records PATH` 导出命令、顺序、前后玩家观察、执行/完成回执、父操作、连续性、
恢复及废弃标记，不输出 `supervised`。观察可关闭保留，也可通过 `Observer` 接入独立消费者。
`actions` 是实际成功命令数（包括来源恢复后被废弃的命令），不能当作训练样本数；
`completed_combats` 按原生完成回执统计保留路径，`native_result` 取实际引擎终局。
状态选择、tokenize、序列组织及模型接入留给独立导出器，现有训练入口与数据未改造。

配置 `search_limit` 限制额外候选尝试和原生恢复总次数；首次顺序选择不扣重试次数，仍受总时间限制。`reload_limit` 限制来源恢复次数，
`backtrack_limit` 限制回退的来源动作距离，`worker_timeout` 包含构建及独立验收。
批处理将总时限的 75% 分给构建，余量用于独立验收与发布；仍受外层硬时限约束。
原生恢复成功后，搜索移除该存档之后已废弃的选择点。包中的 `search_failures`
保留触发回退的位置与原因，`reload_attempts` 区分恢复成本；这些诊断不参与 IR 执行。
这些预算与旧状态验证器的同名设置并非相同成本，比较结果时必须保留具体配置。

## 来源与当前覆盖

固定游戏为 `v0.111.0` / build `24724944`，当前编译仅支持完整、单人、环境明确且无控制台命令的 v7。
v6 原始数据和旧产物保留，当前编译会明确拒绝，后续价值评估属于 08。

重新下载后，胜利集合固定为 `.local/data/replay-regression-victories-v2/manifest.json` 的 399 条：
下述为旧状态验证契约的历史结果，不代表 v5 覆盖：2026-10-12 全量发布 318 包，其中 131 条原生胜利、187 条前缀、81 条无产物，共 5,346 场战斗。
此集合不同于历史 135 条，不能直接拿胜利总数计算代码提升。详细失败分层见
[历史全量分析](../.scratch/replay-rewrite/victories-v2-full-analysis.md)。

水晶球恢复、开局解锁状态猜测不作为当前追齐目标。事件存档、奖励绑定、结算与未知异常
继续由 [05](../.scratch/replay-rewrite/issues/05-victory-regression.md) 修复；扩大覆盖不阻塞管线迁移。

2026-10-14 新契约固定 40 集：21 条原生胜利、19 条前缀、779 场成功结算，
40 包内置独立验证及额外隔离复播全部通过。原 8 条胜利保留，原 32 前缀中 13 条推进到胜利；
3 条来源覆盖下降及剩余停止点见[来源优先与受限搜索报告](validation/replay-prefix-fixes.md)。
搜索预算/worker 超时停止均为 0，未提高预算。重回归不叠加运行，总并发上限 8。

## 测试与维护

保留 IR 构建/执行、来源拒绝、懒对象绑定、可执行前缀、恢复隔离、原子发布和缓存身份等契约测试。
旧逐效果消费者、恢复策略链和旧批处理内部测试随其实现删除；仍有用途的原生适配、
来源语法、观察投影、采集和训练读取测试保留。没有用永久 skip 代替迁移。

运行 `uv run --project . pytest tests/replay_next tests/replay tests/architecture -m 'not integration'`。
真实引擎验证须设置 `AUTOSPIRE_ENGINE`、`AUTOSPIRE_DOTNET`；带本地来源的检查还需固定 manifest。
当来源不可用时，不能用空集合或虚构结果替代验收。

旧逐轮报告已合并到本说明与当前任务；迁移前工作副本保存在
`.local/migrations/ticket07/pre-cleanup.tar.gz`，原始数据、已发布包和冻结运行时未删除。

独立验收也比较保存内容和恢复协议；仅规范化存档根层的 save_time、start_time、run_time
时间元数据，隐藏 RNG 和其他游戏内容仍参与摘要，不进入玩家观察。包发布拒绝未完成操作的尾部。
