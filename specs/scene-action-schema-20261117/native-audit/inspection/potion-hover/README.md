# 持有药水的附加悬停提示

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定原版 Steam build 24724944，游戏 DLL SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。普通单人战斗稳定出牌页可以免费查阅自己的药水。原 V4 持有槽只有药水主说明及其数值。Pot of Ghouls 的主说明出现 Soul 的名字，附加卡面还给出确切费用、抽牌量和关键字。Cunning Potion 的主说明提到升级 Shiv，附加卡面明确显示升级后零费和 6 点标准伤害。这些差异会影响药水消耗、出牌顺序和当回合手牌规划。[消费路径 IL](sites.tsv)

## 原版来源和范围

`NPotionContainer.Initialize` 只用 `LocalContext.GetMe(runState)`，按 `MaxPotionCount` 建槽，从实际持有集合映射回原生槽位。稳定页的 `NPotionHolder.OnFocus` 把当前持有实例的 `HoverTips` 交给 `NHoverTipSet`，已展开 popup 时由 `NPotionPopup._Ready` 显示同一 getter。`PotionModel.HoverTips` 按主说明、附加提示拼接。`NHoverTipSet.Init` 先按提示身份去重，再分别呈现文字和卡面。卡面用 `NHoverTipCardContainer.Add` 的 `PileType.Deck` 和 `CardPreviewMode.Normal`。原版 focus 还可能为药水音效消耗 Chaotic RNG，GUI 提示集合可以标记卡/遗物/药水已见，桥接只读取这条原生 getter 的附加提示并格式化分离卡面。[提示位置](sites.tsv)

66 个注册药水中，33 项使用 `PotionModel.get_ExtraHoverTips` 的已证空实现，另外 33 项有 38 个直接工厂调用。33 个覆盖的调用及字段操作数中，仅 Bone Brew 的 `SummonDynamic` 读取 held 实例 `DynamicVars.Summon`。该调用创建本地 `LocString`，英中模板仅插入数值。其他覆盖构造固定关键字、Power、Orb、Energy 或牌面。Energy 的原生图标辅助访问本机角色与资产，公开说明没有未显示的动态输入。Forge 从同一工厂构造原生说明、Sovereign Blade 和它的附加提示。两种直接牌提示分别从升级 Shiv 和基础 Soul 创建，升级仅作用在分离的模型副本。66 项包括注册的兼容药水和测试药水，药水册独立的可见集合为 64 项。这里的分母不能推断奖励池或玩家是否已经持有。[注册虚槽](../relic-potion-members.tsv) · [38 个工厂调用](../../compendium/inventory/potion-extra-tips.tsv) · [药水册显示条件](../../compendium/inventory/README.md)

## 发布与验证

战斗路径在固定原版 MVID 且为稳定单人本机 `combat_play` 时，实际已发布的 held potion 行附带 `holder_hover_tips:{complete,items}`。已排队的槽、恢复输出和选牌叠层留空；稳定地图另按下文条件发布。缺译文或不能安全投影的提示用 `complete:false`，原生无附加提示明确 `complete:true,items:[]`。普通与紧凑均从同一权威槽读取。B 用该槽的已发布对象键建立 `potion_holder_hover`，绑到当前槽位，并保留牌面和文字次序。提示里的牌不添加候选、对象身份和动作。遗物、商店、持有瓶的主说明、空药水槽和图标纹理各有独立的读出范围。奖励页从实际待领的瓶取得提示。药水册继续通过分离模型和其原有遮蔽门读取同一 formatter。[原生读出](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePotionHover.cs) · 公开观察（`src/schema/cli-observation.mjs`）

用 `Operations.Checks` 的 `potion_holder_hover` 与 `potion_holder_hover_zh` 运行一次短战斗夹具，分别使用英语普通和中文紧凑发布。实际消耗 Cunning Potion 后，只有该槽离开发布，另一槽的对象键与原生槽位持续有效，手牌真实获得三张 Shiv+。两次都比对固定注册分母的 40 个已去重附加提示，核对有序文字、卡牌定义和等级。重复观察后运行 RNG、Chaotic RNG、档案已见、药水数值、玩家生命、能量和手牌一致。测试使用受控原生战斗起点与持有物，没有操作 GUI、重跑完整局或使用真实玩家档案。

夹具由隔离 Release `2c1c582cdf5b4a406b40c67b44915111dcb2f460eb261304e7bcfd99482f1765` 生成。历史用例从 `AUTOSPIRE_POTION_HOLDER_HOVER_FIXTURES` 目录读取普通 `ordinary.json` 和紧凑 `compact.json`，核对原生帧投影、旧版缺失、错槽位与镜像拒绝、合法动作不变以及共享资产冷读。[原生专项](../../../../../vendor/sts2-cli/tests/Operations.Checks/NativePotionHolderHoverChecks.cs) · JS 专项（`tests/schema/potion-holder-hover.mjs`）

### 同一进程切换语言

原版 `HoverTipFactory.FromKeyword` 按关键字枚举跨局缓存已渲染文字。同一 CLI 进程内先完成英语局，再从 `start_run` 复用进程开中文局，旧读者仍向 Stable Serum 和 King’s Courage 发布英文 Retain。现从已配对的原生标题键和说明键读取当前资源，无法确认的条目标成部分可用。原版 Forge 的其余说明、Sovereign Blade 牌面和 Energy 等非关键字继续按各自来源渲染。真实 JSON 行在持有槽和药水册两个入口均读到切换后的“保留”；历史普通和紧凑样本另覆盖损坏的召唤模板、缺少关键词翻译及键不配对。可用游戏和动作继续发布。运行 `Operations.Checks potion_hover_locale_reuse` 复验跨局切换。 [原生检查的构建与运行](../../../../../docs/engine.md#原生检查)

持有药水的卡牌提示首次实际公开后，桥接访问该牌原版定义的 `Pool`。后续克隆继承原版已找到的牌池，省去再次遍历所有牌池。每一帧继续由原版根据当前语言和当步数值产生牌面。图鉴和排队中的药水均不会触发这次预热。[局部耗时与分配](../../../../../issues/schema-015.md#持有药水的重复牌池查找)

### 稳定地图上的药水栏

普通可选地图位于顶栏下方。药槽的焦点处理在查看时读取当前实例的附加提示，地图上的战斗专用药水照样可查。本机单人正常地图须有实际目的地且操作已结束。首次地图和首次获得药水的教学会先在进度中置位，再等待玩家确认。因此从进局前的已验证档案读取这两个条件，教学已禁用时也可开放；只在当局新置位时保留未知。恢复帧、调试地图和普通事件未纳入该窗口。

复用同一份输出结构 `holder_hover_tips`。普通英语与紧凑简中实帧都能查看 Cunning Potion 的 Shiv+、Energy Potion 的附加文字，以及 Fruit Juice 的已知空附加提示。地图允许使用的只有 Fruit Juice。公开、禁用教程、默认档及只完成一种教学的样本在 `.local/bridge-20261118/native-observation/potion-holder-hover-map/`，历史用例通过 `AUTOSPIRE_MAP_HOLDER_FIXTURES` 读回这组原生实帧（`tests/schema/potion-holder-hover.mjs`）。
