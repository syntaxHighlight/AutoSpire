# 09 搜索快照能力与双侧状态所有权

**What to build:** 交付同初始化搜索回退使用的安全检查点及配对Python状态能力，明确保留、移交、恢复、失败退役和释放所有权。

**Blocked by:** 01 冻结基线与分解真实成本；03 增量前缀统计与相邻编码缓存

**Status:** ready-for-agent

规格：[路径重放器后续性能优化与搜索回退复用](../spec.md)

## 实施范围

- 仅在分歧之前原生可证明安全的完整操作位置捕获；允许较早检查点+短后缀。
- 原生隐藏状态/RNG与Python绑定、alignment、consumed、choices、书签、Transcript、统计一致恢复。
- 最佳前缀不可被分支修改；快照有内存/数量上限，保持非idle迁移和任务隔离。
- 若现有原生能力不足，先设计并验证有限场景的扩展，不用任意深拷贝冒充快照。

## 验收标准

- [x] 至少一个真实可恢复位置证明游戏状态与从头重建等价，非仅fake或空实现。
- [x] 同名对象/公开状态相同不作为资格；初始化/来源/环境/前缀身份不一致明确拒绝。
- [x] 嵌套父操作与无安全点支持原路径fallback；协议故障仍报故障。
- [x] 失败、取消、超时、重复使用、淘汰和跨会话不会污染best或泄漏资源。

## Comments

- 2026-10-17 完成验收：原生 6 项证明真实入口、整场战斗后缀、严格存档及身份等价；配对测试进一步覆盖 full/compact_v1 与相邻编码缓存，2 passed（8.21s）。Python 状态 4 项覆盖重复分支/最佳前缀隔离、书签选择与废弃计划、逻辑预算预检、数量/字节淘汰；搜索执行器生命周期 18 项覆盖正常 miss、协议 fault、父操作、释放后跨会话调用、超时、截止时间及传输中取消。生命周期测试发现并修复 `last_search_restore` 跨新 run 残留：start/end/close 清空回执，先红后绿。相关 strict mypy/ruff 通过。此项完成限于能力与所有权；调度接入、真实非零绑定回退及最终整合仍由 10/11 验收，不能据此宣告整个规格完成。

- 2026-10-17 主代理配对验收：`tests/game/engine/test_search_checkpoint_state.py` 使用当前有效原生构建通过（1 项，3.85s）。真实战斗入口的原生快照与 BranchState 配对，在两个 fresh 进程中独立恢复；追加同一真实出牌后完整 IR 和 Transcript 摘要均等于未恢复分支，逻辑动作计数由 2 到 3，共享 search/reload 预算保持 0。该证据证明双侧状态配对，不代替任务 10 的真实绑定回退及物理动作节省验收。生命周期边界继续核实，暂不勾选完成。

- 2026-10-17 独立审查修复：真实 ChoiceRequired 异常对象不能直接 deepcopy；快照现在将当前选择和书签选择转为不可变数据，恢复时重建选择对象并保留别名。候选选择回归先红后绿。新增非空跨进程引用映射验证，缺失映射拒绝；回放会话的搜索请求也经过原有独占/失败/截止时间检查。执行器搜索导入校验身份回执与一对一引用映射，BranchState 校验完整操作及累计战斗位置。相关37项测试和定向strict mypy通过。真实原生存档加载差异仍在调查，尚未完成09。

- 2026-10-17 Python 侧已建立 BranchState：只复制显式列举的 compiler/alignment/combat/executor/Transcript 数据，保留新分支计划、进程、共享预算和搜索器所有权；恢复前检查初始化、来源/运行身份及规范化观察。原生返回的位置映射只更新活动绑定，不改历史 IR 或摘要。重复恢复隔离测试通过：原分支最佳前缀与动作计数不变，两个恢复分支仍消耗同一预算。strict mypy/ruff通过；尚未接入原生捕获、预算预检及调度，不能据此判定09完成。

- 2026-10-17 原生恢复核实：现有 ReconstructionTransfer 导入会调用 RestoreReconstruction，增加 epoch、restore_count 与 NumReloads，因此不能直接充当搜索恢复。当前游戏 RunManager.SetUpSavedSingleplayer 在 InitializeShared 之前调用 SaveManager.IncrementNumReloads，后者的计数参与初始化，不能在 load 完成后简单减一。搜索入口必须独立，并在该副作用发生前明确保留逻辑 reload 语义；普通来源恢复保持现状。初步安全范围为真实 pre_room 保存及对应入口，不承诺任意战斗中状态可保存。还需证明持久对象引用、原生描述符/书签及完整初始化身份恢复；尚未交付搜索复用能力。

- 2026-10-17：依据用户要求建立，测试边界已由用户确认。尚未实施；领取前核对阻塞任务的完成记录，完成时补验证结果与日期。


- 2026-10-17 搜索恢复实际首轮发现原生保存往返缺陷：`SerializableMapPoint.CanBeModified` 构造器 IL 为 `ldc.i4.1`；该属性 JsonIgnore.Condition 元数据为 2（WhenWritingDefault）。因此实际 false 写出时省略，读取缺失字段却变 true。真实首战 fresh load 有 11 个地图点翻转；reload 抑制确实命中一次且计数保持 0。受限修正在搜索专用加载 JSON 中仅为缺失 `saved_map.points[].can_modify` 补 false，保留显式 true；原始书签、摘要和普通来源 reload 不变。限定 IL 证据见 `../evidence/search-checkpoint/native-map-default.il`，继续要求完整 LiveSave 强校验，尚未完成真实后缀验收。

- 2026-10-17 原生垂直切片已通过 `tests/game/engine/test_search_checkpoint.py` 全 6 项（12.43s）：真实普通战斗入口捕获/重复捕获、动作后正常 miss、两个 fresh 进程导入及重复捕获，全原生 LiveSave 同值，逐动作后缀完成整场战斗并比较规范化观察与操作回执。source/prefix/execution/full-start 错配及 payload 摘要损坏明确 fault；原生 reload 与 source restore 均保持 0。48 个显式 true 和 11 个省略 false 地图位均保持。证据见 `../evidence/search-checkpoint/`。仍待主代理的配对 Python 状态恢复验收，未勾选完成。

- 2026-10-17 主代理回传配对验收：`tests/game/engine/test_search_checkpoint_state.py` 1 passed（3.85s），同一真实入口两次 fresh import 后，完整 IR/Transcript 与原路径相同，动作计数 2→3、共享 budget 不变。原生与 Python 配对已成立；四项验收最终勾选由主代理结合取消/超时/淘汰/父操作测试统一确认。

- 2026-10-17 独立生命周期验证：`tests/replay/compilation/test_search_executor.py` 全 18 项通过（2.48s），strict mypy/ruff 通过。外部 Python 协议进程验证 capture/import 响应超时、截止时间已过不发请求、协议故障退役、已释放会话不得触及下一会话、嵌套父操作捕获仅本地 miss、取消上下文及阻塞请求期间真实信号中断后 PID 已退出，随后会话使用新进程；未运行原生。跨会话测试先红：成功 import 后复用进程的新会话残留旧 last_search_restore；主代理修复合法 start/end 发送前及 close 清空回执后全绿，独立复核清理不改变搜索身份校验。超时仅缩短已启动会话请求时限，避免进程启动耗时导致假失败。此前 search_state 4 项覆盖已废弃选择计划隔离、书签选择别名和两次恢复隔离、字节限额连续淘汰两项及清空。该证据仅证明 Python 传输/所有权边界；原生状态等价与最终验收由主代理结合真实引擎测试确认，未勾选完成。
