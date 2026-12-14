---
id: perf-033
title: 定位 Silent 的 AnyEnemy 出牌目标缺失
status: done
depends_on: []
---

[基准证据](../reports/training-performance-20261212.md)中，训练种子 346016 的首轮第 8 组（CHARACTER.SILENT，GRP-547A0-1-8）候选 0 和 2 分别触发 PLAY_CARD requires one enemy target。原始记录在本机 .local/phase1/retry_evidence.tgz 内 results/lag0/rollouts/attempt-1/group-8/summary.json。

[动作生成](../vendor/spire-sim/spire_native/src/sim/training_actions.rs)根据原始 play 命令的 target 生成至多一个目标，[训练编码](../vendor/spire-sim/spire_native/src/training/frame.rs)要求 AnyEnemy 恰有一个目标。现有失败摘要缺少当时的牌和原始命令，尚不能确定哪个环节有误。

- [x] 最小复现并对照实例牌面、合法命令与目标索引，保留原有非法动作保护。
- [x] 添加回归并验证无重试对照。

[Phase 2 复测](../reports/native-collection-pool-20261213.md)中，旧版 L4 的 GRP-45DE02D-2-3 和新版的 GRP-45DE030-2-3 均触发同一错误。后者由修订 173 推进 1 步后在候选 1 触发。本机最终构建 GRP-97730-3-2 从修订 30 推进 1 步后在候选 3 触发，摘要位于 `.local/phase2/current/width/rollouts/attempt-3/group-2/summary.json`。优先在失败位置记录手牌实例、有效目标类型与原始命令，避免重跑整套训练。不能据此归因于池调度。

用原种子的双牌简化战斗复现 Fan of Knives 改变 Shiv 目标后公开牌面滞后。公开牌面现使用引擎的 shiv_hits_all_enemies，保留 AnyEnemy 非法目标保护。原生回归与两端各 3072 局冻结扫参通过，历史失败的完整动作序列不可恢复。见[规模验收报告](../reports/training-scale-20261213.md)。
