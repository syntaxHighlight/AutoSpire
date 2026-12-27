---
id: task-050
title: 修复 Rust 公开观察、动作预览、下回合抽牌、飞靴可达性与实机控制
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **06、07、13、22、23、24、25、26、32**：修复逐张抽牌信息泄漏、让公开预览与真实结算同源、校准下回合必抽与飞靴可达性、统一原生构建/Colab 缓存/精简镜像输入身份、补齐 Bridge 入站引用类型校验与实机跨局/单步状态机。

## 独占修改范围

- `vendor/spire-sim/tools/build_campaign.py`、`scripts/prepare_colab.sh`、`Dockerfile`
- `vendor/spire-sim/campaign/patches/sts2-core/src/cards.rs.patch`
- `vendor/spire-sim/spire_native/src/sim/public_memory.rs`
- `vendor/spire-sim/spire_native/src/sim/training_actions.rs`
- `vendor/spire-sim/spire_native/src/sim/campaign/critic.rs`
- `vendor/spire-sim/spire_native/src/sim/engine.rs`、`vendor/spire-sim/spire_native/src/sim/campaign/section_cache.rs`
- `vendor/spire-sim/spire_native/src/training/static_pack.rs`、`vendor/spire-sim/spire_native/src/training/frame.rs`
- `tools/sts2-bridge/src/Sts2Bridge.Core/PublicStateExporter.cs`、`tools/sts2-bridge/src/Sts2Bridge.LiveMod/LiveModEntrypoint.cs`、`tools/sts2-bridge/src/Sts2Bridge.LiveMod/LiveModController.cs`、`tools/sts2-bridge/src/Sts2Bridge.Tests/Program.cs`
- `src/autospire/cli/play.py`、`tests/autospire/test_play_server.py`
- `tests/autospire/test_native_routes.py`、`tests/autospire/test_native_critic_contract.py`、`tests/autospire/test_sts2_bridge.py`、`tests/autospire/test_launch.py`

## 验收条件

- [ ] (**06**) 物理逐张抽顶（`pop_next_card` / The Abacus）与批量抽牌共用公开牌面判等，双世界测试验证同名牌不泄漏内部身份。
- [ ] (**07**) `END_TURN` 预览纳入 Osty 分摊等公开效果，`PLAY_CARD` 抽牌/回费预览与真实公开结算条件（空堆、满手、禁回费）对齐，无法确定字段留空；原生测试直接对照预览与后继帧实际结算。
- [ ] (**22**) `next_turn_draw` 按下回合有效效果与手牌容量计算必抽前缀，不把首回合限定遗物（如 Ring of the Snake）带入后续回合。
- [ ] (**23**) 飞靴等跨列移动纳入第一跳合法节点与剩余次数推导的可达地图集合、摘要、动态缓存键、Critic 裁剪及实机 C# 候选导出。
- [ ] (**24, 25**) `LiveModController` 跨局重绑新执行器、动作在途等待空闲并上报暂停原因；单步许可与退款严格绑定当次暂停世代（Resume 后旧许可失效），失败退款后保持控制轮询并限制重试次数。
- [ ] (**26**) 外部 Bridge JSON 入站校验动作所需的实体类型、区域与目标类型，拒绝类型错误引用，同时保留合法自指与无目标动作。
- [ ] (**13, 32**) `build_campaign.py` 单次快照同时产出构建输入身份与规则身份并在发布前复核；`prepare_colab.sh` 先暂存再原子切换；`Dockerfile` 运行层保存构建输入身份供精简镜像离线复用，补齐 `test_launch.py` 回归测试。
- [ ] `build_campaign.py --offline && --test --offline`、C# `Sts2Bridge.Tests` 及 Python 原生/实机/构建测试全部通过。
