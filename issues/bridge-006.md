---
id: bridge-006
title: 补齐地图、事件与水晶球公开观察
status: done
category: bug
triage: needs-triage
depends_on: []
---

按 [桥接规格](../specs/sts2-cli-bridge-20261118.md) 发布同一决策时能看到或免费查阅的地图、事件和水晶球事实。动作与续行走 [bridge-004](bridge-004.md)。

**已定位的生产端问题。** fork v4 地图附加第二 Boss 节点并在首个 Boss 后提供路线。节点投影只发类别和拓扑，旧 `get_map` 的独立 Boss 块只读首个遭遇。旧实测证明 A10 首战后回到地图，第二 Boss 的身份和公开时点仍需核对。已访节点仅发访问标记。事件扩展发布页面与选项键及筛出的变量，默认展示提供本地化模板，实际渲染后的当前正文和选项文本缺少统一读出。水晶球已区分隐藏和已揭空格，当前任一揭露格关联到物件时会直接读取物件类别、金币大小或稀有度，单格揭露不足以证明这些属性已公开。

[地图路线与投影入口](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs#L75) · [旧地图 Boss 块](../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.MapState.cs#L146) · [事件条目](../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs#L163) · [晶球导出](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs#L95) · [既有运行证据](../reports/rebuild-evidence.md#公开接口覆盖与缺口)

**需要核实的发布能力。** 地图历史核对 `NMapPoint.OnFocus` 和 `NMapPointHistoryHoverTip`，事件文本核对当前原生页面的本地化与变量替换，晶球部分图案核对 `NCrystalSphereMask`。按来源列出 CLI 可直接发布、仍缺原生证据及需要 schema 表达的内容。地图历史、已揭但不可辨的物件与遮罩片段按现有契约保留各自的可用状态。 [空间与遮罩契约](../specs/scene-action-schema-20261117/reference.md#6-空间规则)

- [x] 用一个 A10 双 Boss 地图分别核对两节点、公开身份、路线及首战后状态。用已访节点、当前节点和未访的问号节点核对可查历史的内容与公开范围，地图读出前后仍是同一决策。
- [x] 用多页事件及含动态参数的选项，对照当前原生页面和选项文本。核对改页、重复标题、文本替换和选项身份，一并验证隐藏后继页及引擎私有变量未披露。
- [x] 用跨格物件仅揭一格、完全揭示和已揭空格三类晶球场景核对可辨信息。同样公开、私有布局不同的输入应有相同的公开内容。可辨的遮罩片段应保留，完整物件及仍隐藏的结构不能外泄。

**实施与定向验收**

- 同 build 的 `NMapScreen.SetMap` 为两个 Boss 节点都创建展示，`NBossMapPoint._Ready` 各自载入遭遇的专属图标。v4 节点新增 `encounter_id`，`get_map` 增加 `second_boss`。原生的 `NMapPoint.OnFocus` 只在非当前已访节点显示历史，`map_history` 据此发布筛选后的本地玩家条目。A10 定向检查进入原生第三幕、直达首 Boss、重开地图并提交唯一公开地图命令，实际进入第二 Boss。检查也核对了起始节点历史、当前节点、未访问问号和重复查图决策一致。该样本跳过首 Boss 的交战过程。 [原生检查](../vendor/sts2-cli/tests/Observation.Checks/NativePublicObservationChecks.cs)
- 正式帧新增 `autospire.event_page` 和结构化选项的 `title`、`description`。按 `NEventRoom.SetDescription` 和 `NEventOptionButton._Ready` 的独立覆盖顺序构建副本，调用原生 SmartFormat，保留现有终端模板字段。定向检查覆盖 Neow 的真实 Lost Coffer 遗物选项、Slippery Bridge 同标题翻页和动态 HP 变化，并确认读出未改写原生变量。实际 JSON 行分别检查默认英文翻页与 `policy_wire` v1 中文 Wongos 的 0 金场景，三项同名锁定选项各有文本与价格且无合法命令，只有离开可提交。古人初始对话使用独立对话层，未并入 `event_page`。
- `NCrystalSphereMask.UpdateMat` 以 `11 × y + x` 为索引逐格打开遮罩，`NCrystalSphereScreen._Ready` 把按格缩放的物件层放在遮罩下。当前仅在同件物品覆盖格全公开后填写类别、稀有度或金币大小。原生检查覆盖全揭物件、揭开的空格和仅露一格的不同私有布局，完整属性未提前公布。 [晶球投影](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs)
- 用隔离的同 build 原版程序按 `crystal_sphere_screen.tscn` 和 `crystal_sphere_item.tscn` 的相对布局，用原版 `scry_reveal.gdshader` 比较中央 2×1 大金币与空位的稳态。以 57 px 格内像素差分计，两格隐藏为 0／0，仅左格揭开为 1603／0，两格揭开为 1717／1354。邻格状态会改变已揭格的可见边缘。固定变体的合法位置对照还发现 2 px 的物件层偏移可令占用格全遮蔽的卡牌在已揭邻格露出边缘，因此按着色器的真实透过率判断暴露。
- 本地提取器使用实际 PCK、原版场景和材质，覆盖 21 个物件外观（含五角色 × 三稀有度卡牌），分别渲染揭露前及全揭后 42 个稳定态。九张周期遮罩和原版坐标图组合后，三个原生对照各 393,129 像素的 alpha 差异均为 0。包含原版前景 Border 后，中央部分露出大金币与空位的全图 RGBA 差异为 1,603 像素，增添完全遮住的邻接遗物差异为 0，角落边框下增添被遮蔽卡牌差异为 0。本地缓存校对打包目录、生成器和各条目摘要。 [生成、复用与未配置行为](../docs/engine.md#水晶球格子可见性)
- 固定种子 `PAYMENT_PLAN` 开盘原有 126 个仅通过遮罩的候选像素，复核发现全部被原版不透明边框覆盖。修正后的真实首屏外观为 `not_applicable`，`(2,0)` 可证实为空。同一局使用大工具选择中心（联合动作 `option_index=121`）后，公开图层有 10,928 个非透明像素，Base64 33,836 B，默认 JSON 整行 248,273 B。八次同盘观察得到完全一致的压缩图。所有隐藏格与零 alpha 像素的通道均为零。无匹配缓存时，未能独立证明内容的已揭格一律为未知。同公开画面只改背后占用的定向反例输出一致。
- 在 .NET 9.0.20 arm64 Release 上对同一中心揭露帧测量 `AddCrystalSphereObservation`，中位数为热复用 14.39 µs／67,956 B，强制使缓存失效后重算为 2,190.92 µs／194,299 B。两者包含 121 格记录，耗时与分配排除动作域、JSON 序列化和 IPC。445,043 B 的本机缓存接受内容相同的重打包，并在前景条目缺少时拒绝复用。

Release 引擎及 `Observation.Checks public` 使用 .NET `9.0.20`。其余原版历史事件／奖励行、多页事件例外与平台渲染差异仍待覆盖。
