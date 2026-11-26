# 怪物与 Power 的 TestMode 分支

[逐点表](combat-models.tsv) 覆盖固定原版 [sites.tsv](sites.tsv) 中尚无入口形状和逐点判断的 33 个直接调用。26 个属怪物方法，7 个属 Power。逐个核对两侧执行，其中 25 个只抑制本地呈现，7 个还省去了呈现等待，1 个直接改变了战斗伤害触发方式。呈现分类只针对该分支自身。省去等待后的排队或 UI 驱动机制组合仍需各自对照。

`RollingBoulderPower.AfterPlayerTurnStart` 在 TestMode 把 `HittableEnemies` 交给同一个 `CreatureCmd.Damage`。原版 `NRollingBoulderVfx.PlayAnim` 在每帧达到敌方节点的视觉边界时发出 `HitCreature`，每次单独启动一个伤害命令，等 `Finished` 后汇合。命中顺序取决于各节点的可见边界以及帧内遍历顺序。敌方节点缺席时原版跳过它的伤害。原版批量 `CreatureCmd.Damage` 在处理各目标扣血后才运行相应伤害 Hook，最后批量 `Kill`。因此，命令合并能改变各目标之间的状态与回调。

在原版 `KaiserCrabBoss` 场景中，两爪 Crusher 和 Rocket 都从 `AfterAddedToRoom` 获得 `CrabRagePower`。两者各有 1 HP、零格挡时，Normal 速度的一次 1 点落石先杀死 Crusher。847 ms 后 Rocket 被命中，已获得的 99 格挡降至 98，仍有 1 HP。TestMode 在任一死亡 Hook 前已经给两爪扣血，同样初值会导致两者死亡。固定版的节点、碰撞信号与 HP 回调均已记录，其他帧调度仍需各自的依据。[原版事件和复算](rolling-boulder/README.md)

可用本目录原有的 `TestModeSites` 从 [README](README.md#重算) 生成 `--il` 输出，传入表格的十六进制 token。`branch_on_test_mode` 列列出 getter 后实际执行的第一个分支目标或指令。用 ILSpy 解析各目标方法，以及 `RollingBoulderPower`、`NRollingBoulderVfx`、`CreatureCmd`、`KaiserCrabBoss` 与 `CrabRagePower` 的方法体，可复查保留执行和跨目标条件。
