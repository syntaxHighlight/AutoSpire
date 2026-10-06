# 本地引擎

游戏固定为 Steam public-beta build `24724944`（`v0.111.0+41cef1ea`），执行运行时固定 .NET `9.0.20`。仅使用隔离的游戏副本，不修改 Steam 安装，不提交或分发游戏 DLL。早期 .NET 10 实验存在 Harmony 补丁失败，不能作为有效运行配置。

## 构建与执行

引擎唯一源码位于 `vendor/sts2-cli` submodule；不再维护 `integrations/sts2-cli` 副本或字符串替换安装器。先按子仓库 `setup.sh` 准备本地依赖，再从项目根执行：

```sh
DOTNET_CLI_HOME="$PWD/.local/runtime/dotnet-home" NUGET_PACKAGES="$PWD/.local/cache/nuget" \
  dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj
export AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
UV_CACHE_DIR=.local/cache/uv uv run --project . python scripts/maintenance/probe_environment.py \
  --engine vendor/sts2-cli --output .local/diagnostics/probe.jsonl
```

原游戏 DLL 的首次验证 SHA256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`；上游 setup 处理后的隔离副本为 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。最新实际引擎与 DLL 指纹以 [V1 验收](validation/replay-v1-100.md) 为准；首次真实出牌证据保存在 `tests/fixtures/protocol/combat-roundtrip.json`。

## 源码边界

`autospire-observation-v2` 的 `autospire.state` 是 Python 观察与动作解析的共同决策快照。v2 缺失快照时明确失败，不回退混用 CLI 顶层字段；v1 历史夹具仍可读取。`AutoSpireOperations.cs` 统一等待决策、挂起操作、选择后续执行及错误传播，奖励、事件、商店通过原生游戏操作执行。

无头兼容层只补齐实际需要的方法签名和表现层调用，不重新实现游戏规则。已修复的 `Node.GetIndex(bool)`、`Callable.From<T>(Func<T>)` 行为由子仓库 `tests/GodotStubs.Smoke` 和主仓库 `tests/test_godot_compatibility.py` 约束。特殊卡牌奖励使用原生领取流程；读取私有 `_card` 字段的适配边界需要在升级游戏版本时重新验证。

删牌奖励以 `card_removal` 暴露，沿用原生领取与选牌流程；新建词表包含此类别，已有冻结词表不会自动扩展。重放器按遗物奖励的选择开始记录提交动作，并用同房间的完成记录核对嵌套效果。卡包选择要求卡牌与升级等级完整匹配，适配层在恢复原生操作前记录选择证据。Amalgamator 与 PunchOff 的兼容补丁仅在测试运行时缺少游戏节点时省略屏幕震动，保留删牌、加牌、奖励和事件完成逻辑。这些行为由 `tests/test_replay_reward_recovery.py` 的真实引擎测试覆盖。

采集脚本记录实际提交、dirty 状态和源码哈希。`.local/`、子仓库 `lib/` 和构建输出不进入版本控制；长期最小测试输入位于 `tests/fixtures`。

2026-10-06：修复 Burst 重复施放 Survivor 时丢失第二次弃牌选择的问题。
选择完成的任务回调可同步创建下一个选择，因此必须先清理旧选择，再完成任务；取消选择复用相同逻辑。
此前会错误返回 combat_play，下一次出牌触发引擎内部 10 秒超时，提高 Python engine_timeout 无法修复。
`tests/test_replay_reward_recovery.py::test_burst_survivor_preserves_second_discard_selection`
覆盖两次弃牌及后续攻击，相关测试共 12 项通过。本地引擎已重新构建。

2026-10-06：补齐 Godot.Vector2I.One 的静态属性 ABI（值为 (1,1)），并完整接入
CrystalSphere 小游戏。仅补该属性仍会在 NCrystalSphereScreen.ShowScreen 空引用；
现在只替换显示层，工具及格子通过协议选择，原生 CellClicked、PlayMinigame、奖励同步器
继续负责揭格、诅咒、金币、药水、选牌和事件完成。强化学习可用可见信息控制器托管揭格；
付款分支和奖励领取仍由模型决定。

协议复用 event_choice / choose_option，choice context 为 EVENT.CRYSTAL_SPHERE:minigame，
kind 为 crystal_sphere_small / crystal_sphere_big。index=2*(y*11+x)+tool（Small=0，Big=1）。
242 个选择记录包含两种工具及全部格子的可见状态，只有未揭格合法；一次动作同时确定工具
和格子，避免工具切换空循环。隐藏格绝不读取 Item 或输出奖励类型，已揭格只输出可见奖励
类别及稀有度，不泄露隐藏布局、物品占地范围。两种付款分支及原生奖励/选牌续接均有真实测试。

新增 18 个目录类别值，不改变张量布局或动作符号。启用托管时网格不会送入模型，旧词表无需扩容；
仅直接用模型选格需要迁移。配置见 [强化学习说明](validation/rl.md#crystalsphere-托管)。
GodotStubs.Smoke 同时验证 One 属性签名和值；用本地 .NET 9 执行其编译产物。

## 本地源码迁移

定制源码已发布到私有仓库 [syntaxHighlight/sts2-cli](https://github.com/syntaxHighlight/sts2-cli)，
`.gitmodules` 指向该仓库，`autospire` 为默认分支，保留上游 Git 历史。
上游为公开仓库，GitHub 不支持将其原生 fork 设为私有，因此使用独立私有副本；
本地子仓库的 `upstream` 远端指向 `wuhao21/sts2-cli`，`origin` 指向私有副本。
取得私有仓库访问权限并配置 GitHub 认证后，新工作区可直接执行：

```sh
git submodule update --init vendor/sts2-cli
```

无法访问私有仓库时，仍可使用下方 bundle 方式迁移。
旧 bundle 和重复源码备份已删除；需要迁移时重新生成 bundle，以包含当前主仓库
gitlink 对应的提交。bundle 不包含未提交修改、游戏 DLL 或构建产物。

需要迁移时，先保存所需源码修改为本地提交，再生成并校验 bundle：

```sh
mkdir -p .local/diagnostics
git -C vendor/sts2-cli bundle create "$PWD/.local/diagnostics/sts2-cli-autospire.bundle" autospire
git -C vendor/sts2-cli bundle verify "$PWD/.local/diagnostics/sts2-cli-autospire.bundle"
```

在已取得匹配主仓库 gitlink、且 `vendor/sts2-cli` 尚不存在的新工作副本中，传入 bundle 后执行：

```sh
git submodule init
git clone -b autospire /absolute/path/sts2-cli-autospire.bundle vendor/sts2-cli
git submodule absorbgitdirs vendor/sts2-cli
git submodule update --no-fetch vendor/sts2-cli
```

游戏依赖和运行时仍需单独准备。当前验收不是仅凭一个 Git 提交即可复现的已发布发行版。

旧本地引擎副本中两份未提交源码的差异保存在 `.local/diagnostics/legacy-engine.patch`，
基于 `084d1aa`。该补丁仅作历史保留，不自动应用到当前引擎。
