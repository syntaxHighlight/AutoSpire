# 配套变体测量（2026-10-16）

相邻缓存只持有当前 frame 与其规范化结果。核查 replay_next 的 Executor、SourceCompiler、候选绑定与 Transcript：消费者只读响应，公开投影由 visible 深拷贝；没有把缓存交给绑定器。restore 前后清空，每次创建新 Transcript 隔离会话。

858 动作冻结轨迹（ab86d673b028db0f）三轮交错计量开/关：`core-cache-858.jsonl` 每次逐指令摘要均与 frozen full 一致，wire 为 96,753,995 字节，较基线 278,383,635 降低 65.24%，未达到 70% 实验目标。规范化 859 次，基线 1,716 次。墙钟 4.08–4.70 秒，基线 8.34–8.67 秒；这不是完整批次收益。计时分别记录 ready、start、request、canonical、observe 与关闭，重叠项不能相加。

## core_v1 字段清单

| 字段组 | 当前消费者及处理 |
| --- | --- |
| execution、completion、checkpoint/reconstruction、保存投影 | Executor/Transcript 接收回执并验收完整保存内容；原样保留 |
| selections | candidates.py 绑定已发生的原生选择；保留 |
| combat ref/current side、opening_draw_order、generated_cards、opening_enemies | compilation/combat.py、candidates.py、automatic.py 绑定与行动排序；保留 |
| reward_offers、treasure_receipt | compilation/actions.py 奖励与宝箱确认；保留 |
| crystal_sphere、potion_uses | crystal.py 和奖励/药水绑定；保留版本和内容 |
| energy_changes、creature_events、turn_end_card_events、blocked_auto_events | 当前 replay_next 不读取完整列表；旧 replay 诊断及冻结消费者仍用 full。core 在 Snapshot 的 ToArray 前跳过列表，保留 combat、cursor、pending 数据 |
| player_damage_received、player_hp_changes、gold_changes、card_departures、hand_flushes、spawned_enemies、played_cards、drawn_cards、healing | 当前 replay_next 无完整历史消费者；core 在 LINQ 投影前跳过。原生 hook、历史记录和健康/归属检查仍运行，full 行为保留 |

参数进入握手能力、原生重建/奖励启动白名单、Python 校验、IR start 与有效源码/DLL 身份。缺省 full；请求 core 时能力不支持则明确拒绝。复播读取包内 start，不更改历史包。恢复继承同一会话 profile。

探测缓存仅保存带内容摘要的原生行，键含协议版本、有效引擎/运行时身份和所有生成输入；来源过滤、历史排序及逻辑预算仍逐次执行。原子临时文件通过 replace 发布，并发相同键允许重复计算但不会读取半写入文件；残留临时文件不会命中。损坏记录按 miss 重算。

最终固定集合、消融、缓存冷暖、退役分类与被拒绝的候选排序实验，见 [最终报告](../../../../docs/validation/replay-process-reuse.md) 及其机器可读记录。原始大包位于 `.local/data/replay/process-reuse-final-counted{40,24}-2026-10-16`；实验结果为 `process-reuse-order24-2026-10-16`。fresh24 的启动数未采样，不能把缺失值当成零。
