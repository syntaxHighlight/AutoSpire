# 任务 05：身份、选择与恢复接口收敛

日期：2026-10-11。承接[第四轮](regression-v4.md)。本轮按用户确认的三个职责修改，继续只做定向验证，不运行 135 条全量或全套测试。

## 实现

- 新增一个 `replay_next/candidates.py`，集中普通选牌、整包选牌的实例约束，药水槽位与原生合法动作过滤，以及候选唯一性/等价性/歧义结果。复用既有 `equivalent_gold_rewards`、`equivalent_potion_choices` 的严格适用条件；金币领取后仍检查仅移除选中实例。没有新增第三方依赖或候选注册框架。
- 编译器的 `select_cards`、`prepare_selection` 接替原分散分支，按当前原生 prompt 处理选择、整包选择和父动作进入。休息完成记录的查找限制在当前房间和重载片段。已绑定实例不得被同名卡替代，选牌不得重复来源实例，仍存在的引用在选择后保留绑定。
- 歧义分支在现有共享预算内联合尝试。内层未解决不能排除外层候选；多个组合通过同一关底仍中止，不据此推定等价。来源规则、搜索仍只在编译侧，发布 IR 中没有未决选择。
- 执行器集中提供 `can_capture(room, mode)` 与原有 capture/restore 执行，编译器不再读取原生 checkpoint descriptor。恢复后废弃较晚书签，编译器同步清理对应映射、身份和可回退前缀；书签名称包含来源尝试号。没有新增首层或事件房间的原生恢复能力。
- 更长回放暴露 `c323ab6941984e44` 在 s2570 的 TRIAL 事件原生观察不稳定：一次诊断中 `entrantnumber` 编译为 829、独立复播为 305。保持完整观察 guard；复播失败时只允许退回当前来源路径此前通过的源关底，再次独立执行截短 IR 并核对编译摘要。无有效前缀仍失败，普通 IR 播放仍严格抛错。

## 定向验证

最终运行目录：`.local/data/replay-ir-runs/victories-05-iteration5-verified`。沿用第四轮同一 20 条清单，不能把本轮结果当作新的全量 135 条结论。

- 20/20 发布 IR 通过编译后独立验证，1 条完整原生胜利、19 条已验证前缀；战斗 198→215。
- 额外隔离复播 **20/20 通过**，禁止来源读取、旧执行核心、编译器和搜索导入。可监督完整动作 **5,385→5,852**，逐来源战斗/动作均无下降；3 条增加战斗覆盖，17 条不变。
- `414733154b599551` 从 16→20 场，后续仍有无法区分的药水候选；`9ae83a01bed459d8` 从 9→11 场，后续缺少合法匹配药水；`c323ab6941984e44` 从 6→17 场，保留 TRIAL 不稳定观察之前可独立复播的前缀。
- 与这 20 条来源的旧 9,132 个样本相比，4,749 项动作和规范化观察相同，0 项对齐差异；1,103 项 IR 动作及 4,383 项旧样本未对齐，不将其视为已经等价。
- 另用固定来源 `113856ac98d52e2d` 的首房间片段验证整包选牌，以及来源卡 ID 已绑定其他实例、重复卡 ID 两个反例。此片段不计入上述 20 条覆盖。
- 定向测试覆盖错误药水槽位、金币金额冲突、取消回执归属、room/reward 重载、错误恢复位置、废弃书签拒绝、搜索预算耗尽和来源不可访问的冻结运行/缓存复播。
- 恢复后复播失败的专门反例使用固定首战片段：首次胜利并领奖退出后恢复该房间，再执行同一战斗；向独立复播的恢复后动作注入错误 guard，必须失败，不能退回已经废弃的首次胜利。
- 25 项缓存与复用金币证据快速检查通过；相关真实引擎测试通过。新管线 10 个文件 mypy、相关 ruff、diff 检查通过。
- Standards 审查指出测试依赖内部书签字段，已改为公开执行记录；Spec 审查指出整包身份遗漏和恢复时可回退前缀未裁剪，均修正并补反例。最终两轴均无剩余实质发现。

冻结 compiler 身份：`da110840db57c3c646943874bba8430c418a417d61b5e55726f42cd8dd3e5f72`；与最终源码一致。额外隔离复播及旧样本对照保存到同目录 `targeted-regression.json`。

机器报告 SHA256：`f57a5a31c0974bc51139501d5557a939eec5b6a2237c8c287e6680a908c1202e`。最终批次墙钟 158.53 秒（2 worker，期间有定向测试并行，不能作为纯性能基准）；20 条累计编译 188.89 秒、首次独立验证 112.14 秒，截短重验成本计入验证时间。额外隔离复播各条耗时见机器报告。

已删除被最终冻结运行替代的两轮探查输出；保留最终 20 条运行、审计脚本与摘要，原始来源及第四轮证据未变。

## 复现

```sh
export AUTOSPIRE_ENGINE="$PWD/.local/data/replay-ir-foundation-v1/baseline/engine"
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export UV_CACHE_DIR=/private/tmp/autospire-uv-cache
uv run --project . python -m autospire.replay_next run \
  --manifest .local/data/replay-ir-runs/iteration4-targets.json \
  --output .local/data/replay-ir-runs/victories-05-iteration5-verified \
  --workers 2 --worker-timeout 240
uv run --project . python .local/data/replay-ir-runs/victories-05-iteration5-verified/audit.py
```

未恢复范围仍包括无法区分的药水候选、缺少原生提示的取消、部分延迟选择、首层/事件重载及原生非确定观察。完整胜利仍是原有 1 条；未重验其余 115 条来源，不改变任务 07 的默认入口切换门槛。
