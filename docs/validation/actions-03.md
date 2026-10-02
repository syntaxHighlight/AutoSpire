# 03：分步动作与真实执行

验证日期：2026-10-02。

## 结果

固定 build 24724944、sts2-cli commit 084d1aa3d8e118ca7ce8d8774ad16d6be9c92367，应用当前项目观察与执行补丁后，真实引擎集成测试通过：

- Defend 无目标出牌：格挡 0→5，能量 3→2。
- 拒绝前一观察 revision 提交的结束回合动作。
- Fire Potion 指定敌人后，敌人死亡且药水从物品栏消失。
- Block Potion 无目标使用后增加格挡。
- 结束回合后回合数增加 1。
- Attack Potion 产生独立卡牌选择提示，提示未解决时不能结束回合。

药水由测试专用 set_player 注入，明确属于受控场景构造，不是自然获得的轨迹，也不是策略动作。

## 合法性依据

卡牌候选使用引擎 CanPlayTargeting 检查每个实际目标及无目标情况；药水检查 Usage、IsQueued、CanUseOrRemovePotions、PassesCustomUsabilityCheck 和 IsValidTarget。当前仅在 combat_play 的玩家出牌阶段构建战斗候选。

动作协议将完整合法动作映射为动作类型、来源实例、目标实例的前缀树视图。每步选项由合法完成序列推导；不允许无法完成的前缀。提交时使用当前观察生成的 ActionSpace 并校验 revision，拒绝旧引用、非法参数和不完整前缀。opaque revision 不进入模型实体特征。

上游异常药水路径可能自动丢弃药水。项目补丁取消这一行为，改为在来源处返回错误；补充单人 AnyPlayer 药水的自身目标映射。传输层遇到错误或超时关闭会话，避免继续使用可能部分改变的状态。

## 复现

```sh
uv run --project . pytest tests/test_actions.py -q
AUTOSPIRE_ENGINE=.local/wuhao21-sts2-cli-084d1aa \
  uv run --project . pytest tests/test_engine_integration.py -q
```

这证明受控场景的协议路径，不代表所有药水与角色机制已穷尽验证。跨阶段提示和更多机制由后续任务覆盖。
