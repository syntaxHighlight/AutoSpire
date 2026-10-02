# 06：卡牌提示与原生奖励

固定游戏 build 24724944、sts2-cli commit 084d1aa3d8e118ca7ce8d8774ad16d6be9c92367。

## 接入与证据

- `card-selection.json`：Gambler's Brew 的多选；两张同种不同实例按引用选中并弃置，随后返回战斗。提示期间保留手牌、能量、敌人、回合等可见状态。
- `card-rewards.json`：受控注入 Driftwood、Prayer Wheel 和 Fire Potion，实际结束战斗；重抽产生新候选且移除重抽选项；选牌加入牌组后进入第二份奖励；跳过返回地图。
- `card-bundles.json`：Neow 后通过仅测试使用的 `autospire_debug_obtain_relic` 原生获得 Scroll Boxes，暂停为卡包提示，选中包的全部卡牌加入牌组。该命令被默认 EngineClient 禁止。

以上均为真实引擎受控样本，不是自然策略轨迹。相邻状态共享实例引用；每个响应具有新 revision。来源及扩展哈希保留在夹具 provenance。复现脚本分别为 `scripts/capture_prompts.py`、`capture_rewards.py`、`capture_bundles.py`，参数统一为 `--engine <path> --output <path>`。

## 协议

提示实体包含类型、发起动作来源、最少/最多数量。来源指导致本次决策链的可见动作或模型 ID，不声称是嵌套效果的精确归因。候选以 `candidate_for` 连接；卡包成员以 `member_of` 连接。

多选采用 `select_cards → 实例引用… → finish`。候选随前缀移除已选实例；满足下限才能结束，达到上限不能继续选择。最大数量按实际候选数约束，未枚举选择组合。空候选仅在允许零选时可完成。普通奖励及替代项、卡包为单选动作。每次实际执行后重新读观察与合法动作；旧 revision 被拒绝。

普通战后奖励改用原生 `SelectUnsynchronized`，保留获得奖励钩子及后续提示；修复多份奖励只处理第一份的问题。Headless selector 返回原生替代项对象，并抑制已使用的重抽项（原生无界面循环缓存旧替代项列表）。不再用手工加牌替代奖励流程。

## 运行时修正

本轮发现 .NET 10.0.12 下 Harmony 报 `CoreCLR version ... is not supported`，Scroll Boxes 会自动选第一包。已使用[微软安装脚本](https://learn.microsoft.com/en-us/dotnet/core/tools/dotnet-install-script)在 `.local/dotnet-runtime` 安装 .NET 9.0.20；系统安装不变。EngineClient 使用 `AUTOSPIRE_DOTNET` 指定宿主并限制 `LatestPatch`；扩展检查主版本与卡包补丁存在性，缺失时明确失败。

运行复现脚本或真实测试前设置：

```sh
export AUTOSPIRE_DOTNET="$PWD/.local/dotnet-runtime/dotnet"
export AUTOSPIRE_ENGINE="$PWD/.local/wuhao21-sts2-cli-084d1aa"
```

历史 net10 捕获保留其真实来源，不倒填运行时信息。奖励与卡包验证已在 net9 完成；之前的卡牌、药水、结束回合与 Winged Boots 场景在新的运行时重新回归。最终全套模型验证和代码评审仍属于后续工作。
