# 单人档案开局的 Neow 对白

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

本页保留原版行为与当时的验证记录。相关展示桥接及专项入口已退役。

固定 Steam build 24724944，原版 `sts2.dll.original` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`。适用范围为每局新启的单人 `native_profile`，本局确实开启 Neow，且进入可提交祝福的初始页。

## 选句与前进顺序

`RunManager.SetStartedWithNeowFlag` 先查本局 `NeowEpoch`。未揭示时原版改用初始地图。普通 `NEventRoom.SetupLayout` 只在 Ancient 的未预完成房间选择开场对白。它从当地档案读取这个 Ancient 的总访问次数和当前角色访问次数，再将角色、两类次数与 Any-character 黑名单交给 `AncientDialogueSet.GetValidDialogues`。零总访问时优先唯一首访；之后先检查当前角色的访问编号，再查允许的通用编号，最后建立当时可用的重复对白池。最后一步只调用一次 `Rng.Chaotic.NextItem`。该流与种子派生的选幕、房间、玩家和事件 RNG 分开，固定运行 seed 不能确定重复对白会抽到哪一项。

`NEventRoom` 给选中行加当前 `Act1Name`；`NAncientDialogueLine._Ready` 补角色详情和当前事件 DynamicVars，再按行的 Ancient／Character 枚举使用不同角色图标与说话方向。`AncientDialogue.PopulateLines` 通过实际 `.ancient`／`.char` 和 `r` 后缀判定说话者与重复候选。固定英文、简中各有 21 段 Neow 对白、33 条对应正文、12 个中间按钮词，键与从 PCK 验证的官方表匹配。CLI 在这一原生调用点按固定本地化表检查真实键存在，修正了通用缺键兜底造成的歧义。

`NAncientEventLayout` 从第零行开始显示。中间段的 `FakeNextButtonLabel` 读该行 `NextButtonText`，例如 Continue、Respond，是 UI 按钮标题。`DialogueHitbox` 是晚于内容节点的全屏节点，普通鼠标和 Confirm 都只令行号加一。`DefaultFocusedControl` 在中间行为空，选项焦点也关闭。末行隐藏并禁用命中区，释放礼物的正常提交入口。玩家可以立即点击推进一行，从而跳过当前的剩余动画。固定布局检查未发现从中间行直接挑礼物的普通输入路径。[Ancient 布局资源身份](../../ancient-completion.md)

## CLI 事实范围

原版 TestMode 不创建该 NEventRoom。实际新局在初始 Neow 礼物决策前执行同一个候选查询与一次原生 `Chaotic` 选取，整理顺序后随首响应发布。英文、简中两种受支持语言只发选择出的讲话和其非末行继续标签，不带访问次数、未选版本或 SFX。继续只依原版必经前进，到礼物出现时可查已经过的行。批次表示游戏呈现的先后顺序，无法据此判断人是否实际读完。

`opening_dialogue` 在有效 `start_run` 返回的顶层，与该原生 revision 绑定。`scope: native_profile_neow_opening_v1`、Neow 身份、语言及 `lines` 随普通或紧凑响应发一次。行包含独立 `speaker_id`、`text`，只有确实显示按钮的中间行带 `continue_text`。JS 将行用于首决策历史，继续文字保留独立字段。既有礼物继续由原生选项提交，复查状态、后续执行及存档恢复不重发批次。原生直接打开地图或事件已预完成时没有开场对白。旧生产入口（`vendor/sts2-cli/src/Sts2Headless/AutoSpireNeowDialogue.cs`） · 消费校验（`src/schema/cli-publication.mjs`）

## 定向验收

- `Observation.Checks.dll <fork 目录> neow_opening_dialogue` 的历史原生检查使用真实已启动 Neow 和多候选档案，以复制的原生 Chaotic 状态核对实际选中的正文与结果状态恰好前进一次。检查该调用前后的运行、玩家 RNG、礼物候选和档案访问次数保持一致。预完成房间既无发布也不调用这次随机。原版未解锁 Neow 的新局直接回地图。
- 原生公开短链覆盖首次访问的一句、英文铁甲战士第五次访问的三句、简中故障机器人第五次访问的角色插话与两处不同按钮词、Neow 未开启的初始地图。普通与紧凑 `get_state` 在同 revision 回读同一决策，首响应独有字段消失。简中样本随后执行了一个实际祝福。
- 历史用例 `tests/schema/native-dialogue.mjs` 通过 `AUTOSPIRE_NEOW_OPENING_FIXTURE` 读取短链捕获，检查两种原生发布经消费与首历史接入，以及错误来源、修订和按钮位置。验证复用了固定原版资产，范围为开局至首个礼物动作。
