# 历史 sts2-cli v4 发布清单

现行训练使用唯一的 v5 决策帧及统一的组归档。 [现行协议](../../docs/engine.md#在线策略与采集)

基点为 fork `ee61633d6602c1e534aa20189be144253132bed1`，Steam build `24724944`，`.NET 9.0.20`。发布身份包括 fork、运行产物、游戏 DLL、语言、JSON 模式和是否调用 `advance`。基点表记录历史生产出口，当前改动及现行 `advance` v2 单独记录。源码位置以相应版本的同名文件和符号为准。

旧发布样本中的图鉴、地图历史、终局徽章、晶球原始图层、Neow 开场对白和展示副文案均为历史记录。当前入口及训练范围见[引擎文档](../../docs/engine.md)与[首版观察](../../issues/schema-017.md)。

## 入口、响应和消费

下表按固定基点 `ee61633` 记录协议。现行扩展的归属另见[当前决策、历史和训练回执](#当前决策历史和训练回执)。

| 实际入口或响应 | 触发与载荷 | 消费用途 |
| --- | --- | --- |
| 启动 `ready` | `version=0.2.0`，另广告 `run_reuse_version=1`、`automatic_advance_version=1`、`policy_wire_version=1` | 协议能力，不入观察 |
| `configure_policy_wire` → `policy_wire_configured` | 首次开局或读档前，命令只带 `cmd,version=1`，每进程只协商一次 | 冻结模式，配置响应直接写出 |
| `start_run`、`load_save`、`action` → `decision` 或 `error` | `start_run` 带 `character,ascension,seed,lang` 及可选 `reuse_completed_run`。读档接 `path` 或 `json` 及 `lang`。普通动作带 `action,args` | 开局、旧续局与执行后继。旧动作缺决策 revision、请求 ID 和幂等性 |
| 历史 `advance` v1 → `decision` 或 `error` | 基点要求 `version=1`、当前已发布的 `revision` 和 1–32 的 `max_steps` | 旧响应顺序保存 `automatic.steps[].{command,before,after,executed,completed}`，仅作固定基点证据。 [现行格式](#当前-advance-v2) |
| `get_map` → `map` | 运行中可查 `context,rows,boss,current_coord`。行内节点有 `row,col,type,children,visited,current`。Boss 条目按当前幕第一 Boss 提供 `id,name` | 同一步地图查阅，保持已发布决策。地图连边用于展示，当步目的地取合法行 |
| `autospire_catalog` → `catalog` | `autospire-catalog-v1`，`game_build,categories,model_ids,localization_sha256,scope` | 静态类别与定义词义。出现在目录里只能证明有该定义 |
| `autospire_static_catalog` → `static_catalog` | `autospire-native-static-catalog-v1`，`game_build,profiles,runtime_identity`。静态已知值、canonical 参数及来源，路径和程序集身份属于来源资料 | 解释已发布事实，路径和 MVID 留审计 |
| `write_continue_save` → `save_result`；`quit` → `quit_result` 或 `save_error` | 可写原生检查点。退出保存失败保留进程 | 运维与交互续档。不能作为独立可采训练后继或终局 |
| `autospire_debug_obtain_relic`、`autospire_debug_special_card_reward`、`autospire_debug_rewards`、`set_player`、`enter_room`、`set_draw_order` | 测试注入；前五项可重新发布决策；`set_draw_order` 回 `ok` 及牌数和牌名。均可能报错 | 仅用于受控样本。可包含当前策略不可读的事实 |
| `error` | `message,error_kind`，异常可带 `stack_trace`。明确前置拒绝用 `rejection`，其余默认 `fault`。任一错误清空已发布决策并取消进程复用资格 | 调用上下文诊断。只有绑定到首次提交并证实原生未执行时才映射 `rejected`。超时、故障或缺失后继保留中断 |
| 无协议响应 | 空行跳过，EOF 终止循环，另有标准流日志和未捕获故障 | 缺失响应不可冒充一次成功或一次明确拒绝 |

源码入口为 `Program.Main/HandleCommand/ReadRunReuseRequest`、`Utf8JsonLineWriter.Write` 和 `AdvanceAutomatically`。终端 `play.py` 按普通帧顶层取展示，调用 `get_map`，以及用 `load_save` 与 `write_continue_save` 续档；`play_full_run.py` 的战后奖励分支直接消费 `autospire.legal_actions[].command`。终端、诊断脚本和旧 HTTP 桥的存在不证明使用 `policy_wire` 或 `advance` 的外部客户端。 [CLI 分发](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [终端](../../vendor/sts2-cli/python/play.py) · [整局诊断](../../vendor/sts2-cli/python/play_full_run.py) · [HTTP 桥](../../vendor/sts2-cli/agent/sts2_bridge.py)

## 普通及 policy wire 发布

两种模式均使用 UTF-8 JSON 行。普通输出保留决策顶层展示。两者的 `autospire.state` 从当步顶层条件复制 `type,decision,player,context,hand,enemies,energy,max_energy,round,victory,can_skip,crystal_context,crystal_cells`。普通帧用两处一致的字段只消费一份。协商后从外层移除这份副本，顶层 `type` 保留，添加 `policy_wire.version=1`。其它顶层条目仍可包含本步信息，`get_map` 等非决策响应也可能附上 `policy_wire`。基点旧响应的 `before/after` 是外层裁剪未作用的快照；当前 v2 的 `after` 按已协商模式编码。

现行 `Main` 首先保存标准输出流，把托管日志导向 stderr，再进入独立的 `RunProtocol`。因此加载原版时的初始化日志保持可查，协议 writer 仍按原顺序向 stdout 写 `ready`、配置、错误及命令响应。此搬迁只改变写入位置和日志流，当时的 Roslyn 表随之更新。 [输出入口](../../vendor/sts2-cli/src/Sts2Headless/Program.cs)

策略投影还裁掉若干名称、正文、升级对比及 `hand[].damage_by_target`，并递归去掉指定名称的空展示占位。省略的值只能在另一个经过证明等价的当步发布面读取。消失的 `after_upgrade` 与 Dismantle 对 Vulnerable 额外一击是反例，不能用定义数据或旧帧补出。它也没有统一删掉所有本地化文本，例如 `RunSimulator.Decisions.cs` 的嵌套选牌和卡包仍构造标题及描述。 [协商与裁剪](../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePolicyWire.cs) · [战斗牌面](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.CombatState.cs) · [玩家面板](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs) · [待决展示](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs)

## 决策和观察字段

下表列出固定基点 `ee61633` 的决策字段族。

| 发布位置 | 条件、字段族及 schema 用途 |
| --- | --- |
| `autospire.{schema,action_ir_schema,revision,state,character}` | 版本为 `autospire-observation-v4`、`autospire-action-ir-v2`。revision 是新生成的不透明十六进制标识。版本及身份只用于消费校验，当前决策的 `state` 参与事实映射 |
| `state.context,player` 和地图、终局的顶层幕层别名 | 幕层、进阶、房间、当前幕 Boss 提示，HP、格挡、金币、药水容量、遗物、药水、永久牌组和展示牌面。按各列表的对象、索引和可用状态映射；原地未知值、兜底零或可疑内部血量须保留缺口。地图 `Unknown` 是已知问号类型 |
| `autospire.cards`，`state.hand`，`player.deck`，顶层候选及升级对比 | `ref,kind,zone,index,upgrade,cost,cost_kind,star_cost,star_cost_kind,card_type,rarity,target_type,can_play,stats,keywords`，以及临时保留、虚无及附魔字段。所有决策有 deck；活跃战斗有 hand/draw/discard/exhaust/play；候选加入 offer。按 `ref` 或同一类的已校验实例索引连到公开面板。draw 按随机引用排序，不能据此发布抽牌顺序。多个公开状态相同的实例可分组计数；路由目标保留不同引用 |
| `*.stats` 和展示 preview | 结构参数绑定 `field_key,namespace,native_type,scope,availability,value,source_ref,target_ref,preview_kind,binding,metadata`。数值串保留精确值，未公开和不适用按来源标识；canonical 归定义。普通手牌展示 `damage_by_target[]` 含 `target_index,damage,repeat,total_damage` 条件字段，index 连当前活敌。升级面板条件提供 `cost,stats,description,added_keywords,removed_keywords` |
| `autospire.enemies,effects,pets,orbs,potions,relics` 与 `state.enemies` | 敌人索引、引用、定义和站位连接同帧展示的 HP、格挡、意图和 `intends_attack`。意图按原序，`damage` 每击，`hits,total_damage` 条件发布。效果含 owner、原生种类、显示计数和参数。宠物、球、遗物、药水有实例标识和各自槽位、数量、可用条件或公开数值。展示数值的可见性独立于序列化缺值 |
| `state.hand,enemies,round,energy,max_energy`、`autospire.orb_slots,stars,player_turn` 和兼容面板 | 只有活跃战斗的相关决策有资源和牌区；选牌、卡奖、卡包期间由同一步战斗展示重新读出背景。顶层牌堆数量和资源摘要与实卡区分别验证。禁止复制上一步补齐战后决策 |
| `autospire.map` | 当前幕拓扑，`ref,kind,row,col,visited,current,children`，包括单独起点、主 Boss 与可能的第二 Boss。固定基点节点上无逐 Boss 定义；`context.boss` 只是该幕第一 Boss，不能复制给两个节点。已访节点的原版悬浮历史仍待桥接 |
| `autospire.choices`，普通事件 `options,event_name,description`，商店和休息处展示条目 | 原始结构条目含 `ref,kind,action,context,event_id,page_key,option_key,offer_kind,definition_id,argument,index,enabled,price,card,stats`，按条件可空。事件按页面、选项键及本步实例绑定，包含公开模板和结构变量。商店与休息处保留条件禁用、条目角色和价格；有无货、金币、药水槽、可删牌及原生选项启用条件分别作用。假商人库存可呈现为 shop，room_type 仍为事件 |
| `autospire.rewards`，`autospire.prompt`；顶层 `cards,bundles,can_skip,min_select,max_select` | 奖励额外发布当前 `ref,index,kind,model_id,reward_type,amount,enabled,card`。金币、遗物、药水、普通卡奖、特殊单卡和删牌分别解释。待决提示的候选对象顺序和约束见下表 |
| `state.crystal_context,crystal_cells`，`minigame=crystal_sphere` 和对应 `choices` | `event_choice` 的特化。棋盘宽高、剩余次数，格点按行和列输出 `ref,x,y,hidden,visible_item_kind,visible_rarity,visible_big_gold`。隐藏格的物品属性为 null，已揭无物为 `empty`。基点从揭开格所在物体读类别和属性，部分显露是否足以辨认、以及裁切图像未由本发布路径证明 |
| `game_over` 与 `victory` | 有原生 outcome 时附胜负和最终 HP；基点另有读取 `IsDead` 和管理器 `IsGameOver` 的兜底。bool 单独不足以生成 schema 的 `outcome_source`，也不能区分原生确认的主动弃局 |
| `unknown` 和未发布场景 | `DetectDecisionPoint` 有 `unknown` 诊断分支，可能因缺 `player` 在发布扩展时先抛错。基点宝箱内部结算跳过真实取弃，`treasure` 尚无发布。独立图鉴、通用 Inspection 查询、完整逐动作披露和带请求身份的正常回执未发布 |

共 11 个字面决策标签。普通可用分支为 `combat_play,map_select,event_choice,rest_site,shop,reward_screen,card_reward,card_select,bundle_select,game_over`，另有诊断 `unknown`；`event_choice` 内水晶球独立归一为 crystal。以下按原样保留未解析条件：事件纯文本是当前页的兼容展示，未能证明所有文本均已按动态变量渲染；图鉴、遮蔽血条、A10 双 Boss、宝箱及部分揭示由原版对照裁决。 [观察生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [事件和商店](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [奖励](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) · [水晶球](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs)

## 可执行分支和选择约束

每个有限行有 `tokens,command,parameters`，`command={cmd:"action",action,args}`。旧 token 包含操作和引用，模型端重新按公开动作语义编码。绑定检查发生在同一原始 snapshot 内，显式角色和值优先与命令路由交叉核对。

| 发布行 | 条件及命令参数 | Schema 映射 |
| --- | --- | --- |
| `play_card`、`end_turn` | 稳定的玩家行动阶段，按当前手牌和活敌调用原生可玩检查。`card_index`，可选 `target_index`；结束回合无参数 | `use` 和 `end_turn`；每行只开放其目标组合 |
| `use_potion`、`discard_potion` | 在战可用性和可丢弃性不同。非战斗分支发布药水来源时，使用需 `AnyTime` 与可用性检查。使用的 `potion_index,target_index?`，丢弃的 `potion_index` | `use`/ `discard`。未提交显式目标的原生路由映射 `target:null`。基点水晶球可能发布实际会拒绝的行，相关帧禁止作为已确认完整的合法域 |
| `select_map_node` | 仅 `map_select`。无当前坐标取起点，幕尾及第二 Boss 用各特例，否则使用 `MapTravel.GetTravelablePointsFrom`；`row,col` | `travel` 的完整坐标。Winged Boots 的可达点按发布确定，不从邻接关系补或删候选 |
| `choose_option` | 普通事件未锁定项、休息处启用项，或水晶球工具与未揭格。命令为 `option_index`；水晶球 IR 还带 `choice,tool,x,y` | 普通 `choose`；水晶球按 `(tool,x,y)` 联合映射 `divine`，`option_index` 只作执行地址 |
| `buy_card,buy_relic,buy_potion,remove_card,leave_room` | 已发布并可购条目按对应 `card_index,relic_index,potion_index`，删牌服务和退出无参。休息处完成后也可能看到 `leave_room` | `buy` 和 `leave(room)`；涉及后发候选的删牌、COOK、SMITH 不能从旧行擅自形成完整带参提交 |
| `take_reward,skip_reward,leave_rewards` | 按 `reward_index` 路由当前行。可领取性、允许逐项跳过及离开条件分别判断，离开无参数 | `take_reward,skip_reward,leave(rewards)`；条件不能只看候选数 |
| `select_card_reward,select_reward_alternative,select_bundle` | `prompt.kind=card_reward` 中分别以 `card_index,alternative_index` 路由候选和替代项，后者有 `kind,after_selected`。卡包以 `bundle_index` 选整包，按候选给出引用及有序成员 | 各为按实例的单项 `choose`，卡奖 Skip、REROLL、SACRIFICE 与卡分开。卡包不展开成任选成员 |
| `prompt.kind=card_select` | 独立选择约束。发布 `source,min_select,max_select,cancelable,parameter_role,selection_order_schema,selection_ui,selection_order,allow_repeated,candidates[]`，候选有 `ref,index`。基点未生成同族有限行，执行用 `select_cards` 的逗号分隔 `indices`。同一列表须唯一且索引在范围内。只有满足基数或允许空取消时可提交 | `pending_cards` 按候选顺序构造，`maximum=min(max_select,N)`，保留合法下限。固定基点 `skip_select` 与提交空列表走同一原生空答案。下限为 0 时保留一个规范空提交；下限为正且 `cancelable` 时，空答案只走 `cancel` |

执行器另接受兼容别名 `skip_card_reward`、`skip_select`、`proceed`。前两项只按已发布等价语义路由，`proceed` 无有限行或公开参数规则授权。已有终端代码发送某命令只能证明调用习惯。 [动作入口](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs) · [原生选择约束](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs)

## 当前 advance v2

`ready.automatic_advance_version=2`。请求为 `{cmd:"advance",revision,max_steps}`，只使用当前已发布的 revision 和 1–32 的预算。附带旧 `version` 键时忽略其值。成功响应为 `{type:"advance_result",version:2,start_revision,steps,stop}`，每步有 `command,after,completed`。该动作产生的 `disclosures` 和有权威来源的 `execution_progress` 随所属步骤发送。policy wire 保留现有版本标记，各步 `after` 使用同一协商模式。`ready.run_progress_scope="per_run_v1"` 是当前引擎提供给采集端的跨局档案隔离能力，保存于进程启动证据。

以 `start_revision` 绑定客户端已有起点。每步从前一步的 `after` 得到本次起点，最后一步的 `after` 就是当前决策。空步骤保留起点。采集与回读时将原请求交给消费端。消费端按顺序检查当前强制命令、后继 revision、完成度与停止语义，并检查步数不超过原请求预算。只有用完该预算且下一步仍可强制推进才能以 budget 停止。单独读取缺少请求的存档只能检查协议上限。停止原因为 `terminal,pending,empty,external,budget,no_progress,inspection`。若一步推进使图鉴首次可查或版本改变，且仍有预算可执行下一项强制动作，`inspection` 会保留当步修订供客户端查询。发生执行故障时返回 `error`，可能已执行的部分只能按执行边界处理。执行步骤不增加策略决策，沿途披露仍须有当时的公开来源。 [生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs) · [读取与展开](../../src/schema/cli-publication.mjs)

Release `eee046c9f11fccfc3289a2ef5cdc3241e5217aacfd6585f33396e9a9876cdd35` 在普通及 policy wire 模式的 Neow 外部边界通过实测。两者广告 v2 并返回 `steps=[]`、同一 `start_revision`；附带 `version:1` 仍给出相同 v2 响应。消费者复用起点，随后 `get_state` 等于原发布帧。多步、停止原因和不合法响应另有读取器测试。 [v2 读取检查](../../tests/schema/cli-publication.mjs)

标准 Release `c357da1e…` 在同一处原生 Neow 决策连续发送五次 `advance`。依次省略 `version`、发送 `1`、`2`、`99` 和非数字字符串，均返回同一份 v2 零步回执，随后 `get_state` 仍为原修订。`revision` 和 `max_steps` 继续按执行语义校验。[实际分派](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)

## 执行披露

成功 `action` 的 `decision` 可带顶层 `disclosures`。单卡预览归于 `play_card`，事件完成页归于直接完成该页的选择，商店拒绝归于 `buy_potion`，Astrolabe 配对归于显式 `select_cards` 或 Darv 选项，耳环台词归于 `select_map_node`。在 `advance` 中，唯一地图旅行产生的耳环台词、Relic Trader 唯一 Proceed 产生的完成页，都只随已完成的对应步骤发布。后者由定向准备的空可交换库存触发，该实测未证明正常开局可到达此分支。普通响应写出后移除缓存披露，`get_state` 保持同一 revision 及观察事实。[执行入口](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs) · [直接响应与缓存](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [逐步归属](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)

二档 Battleworn Dummy 战斗按原生展示顺序把可见升级牌面写入 `event_combat_upgrade_previews_v1`。直接回地图时，`event_combat_disclosures_v2` 保留先升级、后出现事件正文的顺序。仍有额外奖励时，击杀回执只带已展示的升级；正文归到实际关闭奖励并返回地图的那一步。复读同一状态不会重放。[生产与可见条件](native-audit/run-generation/encounter-members/encounter-rules.md) · [回执与模型历史](../../tests/schema/dummy-completion.mjs)

`event_completion_page_v2` 把提交前事件、页、按钮键、引用和序号写入 `source`。签发时绑定实际的 `before_revision`、`after_revision`。消费者校验这对修订、实际命令和同幕同层地图后继，再把当时能看到的页文写入历史。常规布局可有标题和正文，Lantern Key 的 Return the Key 只显示正文。Sunken Treasury 按按钮区别两个宝箱的结果页并保留当时角色的本地化插入，Slippery Bridge 可从 Hold On 后续页再选 Overcome。把大箱披露移到同层另一个地图后继，或替换为小箱页，均无法读作该次结果。[原生显示与来源](native-audit/event-options/completion/README.md) · [实际回执及旧档](../../tests/schema/event-completions.mjs)

Self Help Book 的读书选项首先返回牌组选择。前景 `prompt.event_origin` 保存此时能看到的事件来源。只有这次选择返回的实际牌获得指定等级 2 附魔且回到同一位置，`self_help_book_selection_completion_v1` 才随 `select_cards` 回执发布。两次原生修订与所选牌引用均绑定，打开选择器的上一步不含未来正文。回到游戏后才出现的跨奖励或战后完成页另有开放条件。[原生选择与后继](native-audit/event-options/completion/README.md) · [历史与冷读](../../tests/schema/event-completions.mjs)

`card_cmd_preview_single_combat_v1` 对应当前单人战斗中、未进入结束阶段、属于本地玩家且仍在战斗牌堆的单卡 `CardCmd.Preview`，仅 HorizontalLayout 与 MessyLayout。按原生出现顺序最多保留 51 张公开牌面。当前生产者对每局图形容器的占用采取保守上限，计入其它已知能占用容器的预览。无法跟踪占用时即停止记录。每条保存定义、卡型、稀有度、目标类型、升级、费用和星费及其种类、关键词、Replay 次数、显示名称和正文。牌面只读，字段没有运行实例键、牌堆位置或选择路由。批次进入所属回执的 `card_result`，证据覆盖为 `partial`。缺少批次时覆盖为 `not_provided`。 [捕获范围及序列化](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · [读取和绑定](../../src/schema/cli-publication.mjs)

已有普通与 policy wire 实帧用 Hidden Gem 的合法出牌在 Nibbits 战斗中发布同一 `CARD.DRAIN_POWER` 牌面及 Replay 2。含保守容器占用判定的采样产物 SHA-256 为 `6f46b27a2aa66ab46e23198d827cf2523ce9199009c7d3c73ae162ab2a25db43`。回读 `get_state` 保持后继内容与 revision，披露只出现在提交响应。会话读回在两种模式生成相同 `PublicDisclosure`。合成反例将单牌披露挂在地图旅行上，用来检验接收端是否识别不可能的归属。 [实帧消费及反例](../../tests/schema/cli-session.mjs)

`event_completion_page_v1` 只收 `EVENT.SLIPPERY_BRIDGE` 的 Overcome 实际提交与 `SLIPPERY_BRIDGE.pages.OVERCOME.description`。原生事件写入完成内容后，自动完成唯一的 Proceed 并回到地图。发布器在这个后继响应上放一条 `event_id,page_key,language,title,description`，同时要求能得到标题和正文。产物 SHA-256 `9475d6846d9bb257c282562d33bcd70e8778a9a5cf7c02cf417a7ae0ac4dcdf5` 实跑了 Ironclad A0、`event-completion-page` 的普通英文与紧凑中文。真实 `choose_option` 提交后牌组从 10 张减到 9 张，分别发布 “I hate bridges.” 和“我恨桥。”。各自 `get_state` 后继和修订等同且无重复披露。旧构建同一请求只给地图。消费者保存为带页面身份和语言的 notice。其它事件页、提示、预览重载、列表和牌堆加入通知仍有范围缺口。 [完成页生产条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [原生完成与后继](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.EventState.cs) · [回执消费](../../src/schema/cli-publication.mjs)

`merchant_purchase_failure_v1` 只用于已提交的商店 `buy_potion`。原生购买 wrapper 返回 false，所选 `MerchantPotionEntry.PurchaseFailed` 报 `FailureForbidden` 或 `FailureSpace`，且直接后继仍是商店时，才发 `{scope,shop_entry,status}`。`shop_entry` 绑定提交前的有货条目，读取端核对后继货位。公开的是失败类别，原版随机商人用语未发布。产物 SHA-256 `06e0c32813569242ef0b0d06ca231d9120086914bbfea2d1427ced845ffda644` 的普通与紧凑实帧均验证 Sozu 拒绝并保留 921 金币、1 瓶持有药水及原货位。只读回同一 revision 时去掉批次，仍可继续购买及离店。对照的普通成功买药无此批次。另有原生受控 Hook 后填满槽位的 `FailureSpace` 反例，固定版自然流程仅实测 `FailureForbidden`。 [商店生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [回执验证](../../src/schema/cli-publication.mjs)

`card_cmd_transform_astrolabe_v1` 来源于固定的 Darv/Astrolabe 选项。若打开待选窗，`autospire.prompt.transform_source=RELIC.ASTROLABE` 表示按提交顺序选择三张，随机新牌在确认前未知。合格牌只有一至三张时，原生选牌器同步返回已过滤的实际牌表，批次由直接的 `choose_option` 发布，无候选则不发批次。两条路径共享单人归属、无修正项、无战斗和无既有预览占用的发布门。 [事件选项入口](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs) · [原生捕获与显式选择](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAstrolabeDisclosure.cs)

捕获点是原版非手牌 HorizontalLayout 显示门，按实际出现次序发布完整的 `pairs[].{original_ref,original,replacement}`。引用来自提交前的同一牌组，两个牌面使用单卡披露字段。Darv 原生选择完成、无待决操作、直接后继为 `map_select`，且已核实原牌移除、新牌顺序和升级未变后，才附全批次。Claws 的确认前预览继续沿用原范围，Charge 和其他变形的执行披露仍待证明。 [完成条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAstrolabeDisclosure.cs) · [执行归属校验](../../src/schema/cli-publication.mjs)

两条路径的最终实帧均经 `autospire_runtime_identity` 证实来自 Release `313be2549a22a57cb905cdc8e27f1c68d44699f4128e9affcdbd35b5eead3ae8`，加载固定原版 SHA-256 `9cb4f1ad…`，使用英语。显式选择以旧 Release `bec70cf9…` 首次核对，在最终版复验。种子 `astrolabe-native-confirm-0` 的受控 Darv 事件提交下标 `4,0,2`，两模式都按序发布 Anger → Pact’s End、Bash → Battle Trance、Defend → Feel No Pain，替换均升级一次。会话及存取从原始捕获读回三对，在同一后继的 `get_state` 无重复披露。独立原生有占用反例省略三对，正反的 Niche 与 Chaotic RNG 游标增量仍各为 3 和 7。 [原生检查](../../vendor/sts2-cli/tests/Operations.Checks/NativeAstrolabeDisclosureChecks.cs) · [双模式回执读回](../../tests/schema/astrolabe.mjs)

直接选择 Darv 选项时，普通模式的零、一、二、三张合格牌分别得到零、一、二、三对，紧凑模式实测直接三对。三张牌时选择无关事件条目的对照无批次。原生定向检查另用四张牌含一张 Eternal，只有三张合格牌发生变形。六个 CLI 后继由现行会话重放验证，`get_state` 完整保留后继而无该动作批次。 [原生候选过滤检查](../../vendor/sts2-cli/tests/Operations.Checks/NativeAstrolabeDisclosureChecks.cs) · [双模式回执验证](../../tests/schema/astrolabe.mjs)

Darv 的 Pandora’s Box 产生独立的 `pandoras_box_cards_view_v1` 回执。固定原版在 `PandorasBox.AfterObtained` 的状态机 `0x06009d31@IL_00f5` 把变形完成后的 `CardPileAddResult` 列表和 `PANDORAS_BOX.infoText` 一起交给 `NSimpleCardsViewScreen.ShowScreen`。原版图册按传入次序展示，可滚动查看，同牌定义的多个实例各占一个位置。可用的比较牌面来自原版的升级预览和单牌详情切换。前置选项与后继牌组均照常发布，图册自身仅随实际提交的回执进入公开历史。 [捕获位置](../../vendor/sts2-cli/src/Sts2Headless/AutoSpirePandorasBoxDisclosure.cs) · [运行时挂点](native-audit/runtime-patches/README.md)

回执绑定当步原生命令、来源 `event_id/option_key/relic_id` 及两份修订，成功归到原位置的同幕地图后继。双模式保留实际牌面、按原版条件可查的比较牌面及可读页脚。页脚的定位表、定位键和语言用于校验，模型接收其显示文本。读取后，整页以同一遗物来源存入一个 `card_result_batch`。空结果、范围外取得、恢复与只读轮询均无这个回执。继续按钮作为强制步骤折叠，模型仍只提交一个选项动作。 [发布归属与只读缓存](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [回执和历史](../../tests/schema/pandora-box.mjs)

隔离 Release `8ecb7ceac053896e0d3aa69375508e65f4cf0e2a36c749d88b1d66e5f3531d7d` 在原版 `9cb4f1ad…` 上用定向牌组触发实际 Darv 选择。原生零、一、34 张结果分别产生无图册、单张和完整有序图册，英文页脚随非空图册发布。每次执行的同一结果可序列化为两种协议，缓存副本均没有回执。34 张全部可查，默认打开时有 22 种此前未见的定义被记录为已见，缓冲行之后另有 7 种仍未见。原版调用恰一次，读取图册不另取 Chaotic RNG。 [原生定向验证](../../vendor/sts2-cli/tests/Operations.Checks/NativePandorasBoxDisclosureChecks.cs)

后续隔离 Release `9e3fb43c69e063539ad8207502500670cfb8849a42b9f106f3e210d32c4f323e` 的普通九张结果按原序保留四项升级比较、五项未升级比较以及 Fresnel Lens 加给实际两张牌的 Nimble 2。同一版本的两次 Bing Bong 受控 34 张结果都保留完整图册。预览容量可证时，结果中的 29 种首次出现的牌定义均记为已见。容量预先饱和时，只有打开结果屏所需的 22 种新牌可证为已见，另有 7 种牌的真实发现状态未知。该档案的后续 `get_compendium` 只把卡牌图鉴置为 `unprovided`，短期不据不完备的发现记录认定某张牌未见。全部待证定义得到独立的原生发现，或换用新档案对象后，重新按实际图鉴求值。普通和紧凑两线核对了回执、轮询以及图鉴的区段状态。 [共享预览回调](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCardDisclosures.cs) · [查询区段](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCompendium.cs) · [模型与冷存取](../../tests/schema/pandora-box.mjs)

图鉴发现证据按原版默认打开后继续的路径计算。主动滚动会让 `NCardGrid.AssignCardsToRow` 经 `NCardHolder.ReassignToCard` 把后续牌绑定到 `NCard.Model`，满足本地牌归属时也会触发原生发现。CLI 通过整页回执提供全部可查牌面，图鉴仍按经过验证的原生发现路径更新。 [挂点与默认发现窗口](native-audit/runtime-patches/README.md#回调对执行的影响)

`autospire.collection_issues` 属于采集审核。Rolling Boulder 在 TestMode 的原生 `DoDamage` 收到两个或更多快照目标时，记录该 `RunState` 已出现与原版逐碰撞调用不同的执行分支。两条线均只发固定标记 `rolling_boulder_multi_target_batch_v1`，局内后续与终局仍保留。既有游戏效果照常执行，标记不声称某次伤害一定分歧。新的运行对象不继承进程证据，裸原生存档不保存标记。模型观察和公开轨迹不含此字段，采集端把它归到执行证据，并单独汇报被排除在验证训练条件之外的运行与决策。 [原生采集标记](../../vendor/sts2-cli/src/Sts2Headless/Headless/Compatibility/RollingBoulderFidelity.cs) · [会话归属](../../src/schema/cli-session.mjs) · [采集汇总](../../tests/schema/tools/measure-online.mjs)

Rolling Boulder 的原生定向检查使用 Release `abfc4932eaa572605e333bf23533cb3e0912dff26f332029cf342a6210ae099c` 及固定原版游戏 DLL。单敌实际触发、尚未触发与新局均无标记。多敌触发的普通后继、后续原生观察、紧凑投影和受控低血量下的原生败北均保留标记。现行 CLI 读取器从夹具对照全部七帧，会话反例另检验恢复响应、重复修订和未证终局不能建立采集标记。原版碰撞顺序与伤害分歧的具体模板仍由规则审计复核。 [原生定向检查](../../vendor/sts2-cli/tests/Observation.Checks/NativeRollingBoulderFidelityChecks.cs) · [会话标记反例](../../tests/schema/cli-session.mjs)

## 当前决策、历史和训练回执

`autospire.top_bar_floor` 是稳定地图或已证前景战斗实际显示的累计楼层。它进入 `player.total_floor`，`state.context.floor` 继续按幕记数。[原版楼层来源](native-audit/inspection/top-bar-controls/README.md)

普通商店 `autospire.choices[].potion_hover_tips` 来自当步可聚焦的在售瓶，与持有瓶和待领瓶分开。消费端将主说明、附加文字及牌面绑定当前购买条目；售空后该提示离开观察，补货时从新瓶读取。[查阅窗口](native-audit/inspection/shop-potion/README.md) · [模型读回](../../tests/schema/shop-potion-inspection.mjs)

删牌服务的 `choices[].used` 取自当前库存。为真时该行禁用、`price:null`，省略 `card_argument`，展示字段 `card_removal_cost` 同步为空。为假时，按实际价格及现有候选计算购买权限。旧行若已禁用却缺少消耗标记，模型只读到其禁用状态。读已存快照时同样移除未证实的价格、候选及仅由候选产生的牌键，保留另有公开来源的引用。归档原始字节可用于复核。[成功与取消](native-audit/selectors/deck-removal/README.md#商店服务的消耗时点) · [新旧数据冷读](../../tests/schema/parasol-shop.mjs)

`rewards[].potion_hover_tips` 来自奖励行中实际待领的药水，满槽时仍可查阅。`potions[].holder_hover_tips` 来自实际持有槽，可在稳定战斗和已确认能聚焦药水栏的普通地图上发布。两者分别绑定当前奖励或持有物，购买、领取和使用权限继续从当步合法命令读取。[奖励页](../../tests/schema/reward-row-text.mjs) · [地图与战斗药水栏](../../tests/schema/potion-holder-hover.mjs)

| 生产位置 | 归属及读回 | 边界 |
| --- | --- | --- |
| `autospire.event_page.speaker_id` | The Architect 的原生当前台词更新事件页和当行选项。普通及紧凑发布中，Ironclad 首行由 `MONSTER.ARCHITECT` 发出，继续后由 `CHARACTER.IRONCLAD` 发出下一句，再继续达成胜利。schema 保存当前页、说话者和可查的正文，稳定回读保留同一句。 | 仅保存原生已经选中并发出的这一行。终局无事件页。[原生事件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireArchitect.cs) · [观察与存取](../../tests/schema/native-dialogue.mjs) |
| `disclosures.scope=whispering_earring_talk_v1` | 真实地图旅行进入普通 Monster，持有者仍存活并停在首个正常出牌决策时，批次记录实际触发的说话者、遗物来源、本地化表、键、语言和正文。直接普通英文及紧凑中文分别有 approval 和 warning；两模式还实测唯一地图旅行的已完成步骤携带 warning。 | 稳定后继及 `get_state` 都没有重复批次，零次、死亡的反例没有台词。问号随机成战斗、悬挂选择与其他房间没有这条披露证明。[原生触发条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireWhisperingEarring.cs) · [直接和自动回执](../../tests/schema/native-dialogue.mjs) |
| 普通动作顶层、自动步骤 `execution_progress` | 已证零用整数 `0`。非零用 `floors_by_act,bosses_by_act` 各三项保存。楼层取请求坐标与原生历史新增条目。Boss 取本次操作归属的真实首／第二 Boss 胜利。schema 将这两组三项作为本步进度保存。 | 初始、缓存和自动步骤内的决策不持有动作进度。缺席是未知。A10 临时死亡、重生、跨幕地图重置或调试 Boss 本身不产生胜利计数。[生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireProgress.cs) · [回执验收](../../tests/schema/native-progress.mjs) |
| `autospire.card_ref_scope=combat_decision_v1` | 活跃战斗中的非永久卡牌每个新决策取独立别名，本步目标、候选、动作和下标共用同一映射。缓存读回保持原组别名。 | 手、play 和敌人的跨步连续性分别保持未证。无标记的旧发布可能在同一动作的弃牌和重抽后泄漏旧对象身份。若旧快照含未证明作用域的战斗实例键，公共历史保留到该快照之前。自该步起，策略特征的输入源 `policyInputSource()` 持续返回 `null`，原始整局只供诊断。[原生洗牌与旧帧](native-audit/ordered-continuity.md) · [实帧读取](../../tests/schema/card-identity.mjs) · [旧轨迹历史截断](../../tests/schema/old-card-history.mjs) |
| 敌人意图及持有遗物行 | 两种线格式均用同一公开 Debuff 表示视觉相同的减益。DeathBlow 保持独立类别，schema 读回其已发布的单击伤害。持有遗物成对发布 `wax,melted`，缺席的旧行保留未提供状态。定向 `inspection_title={key,text}` 可用于库存中蜡制遗物或已分配角色的 Sea Glass，以及已显示的 Toy Box 蜡制奖励项。schema 将标题绑定持有序号或当前奖励引用，继续保留原定义身份。 | 完整意图悬停、图鉴及全部遗物或药水实例的免费详情仍有来源缺口。[战意](native-audit/intent-readout/README.md) · [遗物与药水](native-audit/inspection/relic-potion.md) |

普通商店的顶层 `relics[i].relic_inspection` 按仍有货的实例发布，`offer_ref,model_id` 应与当步扩展商品一致。可见主体有当前标题、说明、稀有度及风味文本，锁定与尚未发现使用各自的占位。已见状态另决定附加提示。除继承空提示的来源外，固定构建中已核对 28 种单个、2 种两个固定 Power 提示的遗物实现，发布前沿用原生去重。其他动态提示保持缺失。schema 以商品引用绑定查阅页的 `detail.shop_relic`，保存可见状态及条件性稀有度枚举、标签和风味。已发预览提示以 `tooltip.source=shop_relic_preview` 归属，普通货架的旧详情另存。生产者 `3f534d3b…` 加载游戏 `9cb4f1ad…`，种子 `cauldron-native-4` 的双模式实帧存于 `.local/bridge-20261118/native-observation/shop-relic-inspection/fixture.json`，用于核对 War Paint 和锁定的 Joss Paper。金币不足时仍可查，实际买下后旧详情随货位撤除，存储冷读保留两种来源。原生定向检查另覆盖 Vajra 和 Rainbow Ring 分别一个、两个固定 Power 提示。固定构建中，仅含精确 `DynamicVar` 或 `CardsVar` 的动态说明从实例直接格式化。Cauldron 的公开数值跟随当步变化，含 `EnergyVar` 的 Philosopher’s Stone 从隔离副本格式化以保护原值。药水另有独立的查阅入口。[原生生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs) · [原生提示正反例](../../vendor/sts2-cli/tests/Operations.Checks/NativeShopRelicInspectionChecks.cs) · [普通及紧凑存取](../../tests/schema/shop-relic-inspection.mjs)

假商人复用同一遗物查阅行和商品引用。顶层 `shop_relic_inspection_source="fake_merchant_inventory_v1"` 只在当前真实假商人库存至少有一个遗物在售时发布。生产者核对固定原版、单人标准局、无修正、本地存活玩家、同一个事件及库存持有者、房间未预完结、战斗未开始、操作已完成且未中断。原生自定义事件的 `IsFinished` 可能已经为真，实际售货资格取库存和战斗状态。两种传输模式保留同一顶层标记，普通商店沿用既有路径，旧假商人帧按已提供的货架资料读取。固定原版的 `FakeAnchor`、`FakeOrichalcum` 可发格挡提示，`FakeHappyFlower`、`FakeVenerableTeaSet` 可发能量提示。已见时读取当前遗物的原生悬停提示，核对 `static_hover_tips` 的准确 ID 与标题、说明两个本地化词条，再按语言及遗物类型缓存文字。提示图标留在此发布范围之外。Fake Snecko Eye 保留既有 Power 提示，图鉴继续用单实参的读取路径。原生双模式样本由 `fbe98baf…` 加载固定游戏 `9cb4f1ad…` 生成。金币为零时两线均可查六个在售遗物，实帧包含混乱、能量和格挡提示。实际买下 Fake Mango 花费 48 金币，余额 452，该槽详情和购买动作同时消失，其余五槽仍可查。样本 SHA-256 为 `c5bdfb62532d0ac524ec6bc94aa2dc84df2a40b0f21b21b5a1a921eebf252c08`。[假商人和普通货架来源](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.RoomState.cs) · [事件窗口条件](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireShopRelicInspection.cs)

## 求差和证据等级

CLI 的下列差集只衡量发布端。原版固定资源包的 1,037 个场景中，首轮静态闭包覆盖 78 个，选牌屏幕专项再补读 10 个。在首轮闭包之外登记的 959 个中有 285 个匹配直接路径常量。再对另外 674 个分析模型与加载参数，已定位 431 个路径来源，243 个仍待解释。每个可构造路径还要回到消费方，判定单人可达性及实际公开内容。[原版场景分母](native-audit/scene-closure/dynamic/README.md) · [路径来源逐项表](native-audit/scene-closure/dynamic/path-origins/README.md)

以下结果来自已退役的 CLI 全字段扫描和发布分支比对。旧检查核对观察和响应、选择规则、强制动作、披露触发及新旧发布条件。源码扫描按当时的生产形态定位字段写入和字面分支。未枚举的字段值、动态角色、运行可达性及新增构造形态需要另行复核。首版训练验收按实际读取项和动作后继推进。 [历史字段检查](cli-observation-fields.md#历史字段检查) · [训练观察清单](../../issues/schema-017.md)

历史审计在 Astrolabe、Rolling Boulder 等分支就绪时，与审阅工作树核对的六十一组均通过。工具也可以将工作树与固定基点比较。两种模式均报告超出各自参照的新增或缺失值。该次检查还核对 Astrolabe 的选择来源、成对披露、后继与占用门，以及 Rolling Boulder 的标记值和多目标生产条件。移除独立身份查询保留当前决策的许可也会被报告。

纳入普通商店的查阅页后，固定基点和审阅工作树分别通过 74 组检查。该版 Roslyn 审阅表为 351 个源码位置、951 条候选字段写入，差集为空。商店增量包括 12 个键、15 条门槛或来源表达式，以及 30 种固定 Power 提示的遗物类。此前只含逐动作进度、战斗卡别名、两类对白、意图、蜡制与熔化状态及 Sea Glass／Toy Box 标题的快照为 71 组、342 个位置和 939 条写入。更早的 61 组、325 个位置和 911 条写入亦保留其旧版含义。加入附魔确认前牌面和假商人来源后，固定基点和当时的审阅工作树均通过 135 组检查。Roslyn 为 548 个位置和 1,289 条候选字段写入，双向差集为空。逐点覆盖的是源程序写入及已核对的发布条件，运行可达性和原版公开规则另行证明。 [字段用途](cli-observation-fields.md)

实帧证据复用固定基点的同一短场景。种子 `ADVANCE-PROBE`、Ironclad A0，Neow 选 0 项，受控五张 `BLUDGEON`、空药水，首战从 `(row=1,col=0)` 进入，依次打牌、结束回合、再打牌并逐个跳过奖励。v1 的普通和策略模式 0、1、2 步只记录为旧基点的字节及回执证据。四个保存的普通帧复核状态副本逐值一致，15 个攻击摘要按当前手牌与活敌索引绑定，地图只有一条合法行且拓扑节点多于一条。Winged Boots 仍是源码条件证据。旧 55 次开局、六组水晶球及选择场景另有版本化证据，保留旧身份。 [局部数据](../../issues/bridge-008.md) · [原始基线与缺口](../../reports/rebuild-evidence.md)

并行工作树复查单独求差，新增命令 `get_state,autospire_runtime_identity`、开局参数 `act_pool`、响应 `abandon_result,advance_result,runtime_identity`、决策 `treasure`、扩展键 `event_page,map_history,crystal_appearance`、状态副本键 `osty,outcome_source,treasure_stage`、局上下文 `act_id`、水晶球上下文 `appearance_availability,cell_visibility_source`、选择条目的 `card_argument` 和有限行 `open_chest`。卡奖的 `from_event` 从固定 `true` 改为 `PendingCardRewardFromEvent`。动作生产者差集中，宝箱新增同名 `take_reward,skip_reward`，常规奖励已移除独立 `skip_reward` 行。自动推进广告由 1 改为 2，读取的请求字段移除 `version`，结果增加 `type,start_revision`，逐步字段移除 `before,executed`。现行执行字段包括可选的 `disclosures,execution_progress`。普通成功动作也可携带披露。另有逐 Boss 节点 `encounter_id`、宠物 `alive,hp_visibility`、非战斗用药与假商人条件、前置拒绝保留已发布决策、提前终局判定和协议内等价优化。它们属于不同发布身份。

新版 `autospire_runtime_identity` 可在开局前独立查询，成功返回 `type=runtime_identity` 和复用 `autospire_static_catalog` 进程缓存的 `runtime_identity.{headless,game}`。两者各有 `path,sha256,assembly_name,module_version_id`。紧凑模式只在这个回复外层追加 `policy_wire.version=1`。身份用于记录实际执行产物和拒绝不匹配的证据，全量目录已读取时直接复用其身份。 [独立查询](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [共享来源](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs)

新版 `RunContext()` 以当前原生幕提供完整 `context.act_id`，也保留原展示的 `act_name`。普通响应的顶层和 `state.context` 一致，policy wire 通过 `state.context` 保留同一身份，地图查阅也使用该生产者。静态目录已从 `ModelDb.All` 提供 `ACT.*` 定义。旧普通帧只保留实际显示过的幕名，旧 policy 帧的幕身份、名称分别按发布缺席处理。 [局上下文](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs) · [静态目录](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireStaticCatalog.cs)

固定版的选择契约按原生请求区分提交顺序、候选显示顺序与确认页可见内容。COOK 接受有序且不重复的两张永久牌。Pael’s Tooth 可附 `submission_order_normalization=definition_ordinal_v1`，对不同定义的结果排序。附魔选择发 `enchantment_selection`。原始上限为一、玩家与永久牌组候选归属一致、无战斗且候选未附魔、未带 Affliction 时，已审的 15 项单选效果可发稀疏预览。固定版的 Adroit 和 Instinct 仅用于多选。预览以同一候选 `ref` 绑定原生附魔前的可选 `before.{name,description}` 与附魔后的 `card`。附魔前文本源于同一个分离副本上在附魔前的原生显示，两种协议均保留，旧帧可缺席。多选确认仍只显示所选的原牌。战斗牌堆的底栏和手牌窗口的标题分别由 `combat_pile_instruction` 和 `hand_instruction` 传输。两者映射到同一观察字段。Punch Dagger 的原生单选样本由 `baf68743…` 加载固定游戏 `9cb4f1ad…` 生成，四个候选（含 Headbutt+ 与 Body Slam）在两线各保留原名、说明和同引用的 Momentum 结果。样本 SHA-256 为 `2c6f028dcd0effdd5cf476cc91162b9d8469eea21d2847fd20c6191eebf7ba10`。[字段与存取](cli-observation-fields.md) · [动作编码](action-encoding.md)

新版删牌、SMITH 和 COOK 通过 `choices[].card_argument` 给出 `candidates,minimum,maximum,allow_repeated,order`。实际路由用同一候选表的 `indices`，原生请求形态还在执行时复核。已知禁用的条目可独立保存展示内容。卡奖 `from_event` 取原生奖励组所属房间，或在无奖励组时取当前房间。普通和紧凑均发布权威的 `autospire.prompt.from_event`，复用已计算的布尔值并保留顶层兼容副本。读者优先使用结构字段并拒绝同帧副本冲突。只有顶层字段的旧帧需核实生产者 SHA-256 与 `card_reward_event_source` 能力后才回退。 [牌组参数来源](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireDeckArguments.cs) · [卡奖来源](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs) · [结构发布](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

下游会话接受经过验证的 `producer_id`（产物 SHA-256）和该产物已核对的能力。当前适配层包括 `crystal_top_bar_potions`、`trial_abandon_confirmation`、`current_x_cost`、`instance_upgrade_preview`、`card_reward_event_source`。在线采集只有在当前进程的发布产物通过来源核验、且其启动握手携带 `hand_x_payment="current_energy_and_stars_v1"` 时，才把手牌能量或星数 X 读成当前付款金额，包含 0。旧生产者曾发布上一次捕获的付款金额，旧档中记录的未知值保留。 [能力绑定](../../src/schema/cli-actions.mjs) · [在线来源](../../tests/schema/tools/online-engine.mjs) · [Dirge 冷读回归](../../tests/schema/online-collector.mjs)

新 `game_over.outcome_source` 随原生结果发布为 `run_ended_victory`、`run_ended_defeat` 或 `player_death_completed`，协商 policy wire 后从状态副本读取。以受信进程当前局的唯一结果作为执行证据，旧基点的 `victory` 无法补该字段。新工作树的牌级结构也提供 `damage_by_target` 和 `after_upgrade`。后者从当前实例的分离副本生成 Upgrade 预览，语义区别于旧顶层 canonical 克隆。 [终局来源](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRunOutcome.cs) · [实例预览](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs)

新版附魔以 `cards[].enchantment.{status,description_key,stats_availability,stats}` 发布启用状态和可见模板参数。已解析的无参数模板与模板欠缺分别映射已知空和未知。新版手牌 `target_highlights` 保留 Self／AllAllies 的玩家与 Osty 的活体引用，Osty 缺席时发布空列表。它只说明实际高亮对象，数值预览和合法域继续使用各自已发布字段。 [牌信息及附魔](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

新版 `autospire.cards[].replay_count` 在无待决选择的 `combat_play` 为本地手牌发布。抽牌、弃牌、消耗牌面在当步可免费查阅时也发布，包括已证 Peek 叠层。使用原生牌面和悬停提示共享的 `GetEnchantedReplayCount`，只将正整数作为可见次数，其他情况发 null。字段缺席不补为零。执行回执的 Replay 仍属于那一步的短暂牌面。 [牌面生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · [执行披露](#执行披露)

在本地常规战斗的稳定出牌决策，以及原生允许 Peek 的待决手牌、战斗堆、单牌或 SimpleGrid 选择中，`autospire.health_bar_cues_source=native_health_bar_v1` 声明本帧警示的读取条件。敌人、宠物和 `autospire.player_health` 分别保留其可见有限血条的毒／毁灭标记。玩家血量仍使用现行玩家行。隐藏条、阻挡查看的选牌、恢复诊断和过场保留缺席。[原生阈值与优先级](native-audit/inspection/health-bar/README.md) · [模型字段](cli-observation-fields.md)

同一稳定出牌决策中，`autospire.visible_queue=[]` 表示队列和执行器均已成功排空，此时没有等候出牌的牌面。当前发布者在待决选择、执行中断、恢复诊断或队列完成任务失败时省略该字段。等候队列与已开始结算的牌分别读出。[原版入队、移除及失败条件](native-audit/rule-ledger/queue-timing/README.md)

活跃战斗两模式均可发布 `autospire.combat_pile_inspection`。`available` 仅在本地稳定战斗与已验证 Peek 的选择页开放完整抽牌、弃牌、消耗牌行。已证阻挡时为 `blocked`，未证或结束中的活跃窗口为 `unknown`。非活跃场景省略字段。受限时仍保留实际合法候选，单独可见的候选使用 `offer`，数量字段仍独立。产物 SHA-256 `36e686b5aed37a4db41ebeb60adc12e879f37c87f3b0061299680fb422f7c61f` 的普通、紧凑投影验证标准战斗、自然 Droplet Peek 与受控牌组升级阻挡。受控阻挡两模式均无三个牌堆成员行，Peek 中排序并列仍不暴露抽取次序。 [读取和旧帧回退](cli-observation-fields.md#战斗牌堆查阅和星数)

`autospire.stars` 现在只从本地战斗 HUD 可见规则发数值。始终可见的原生角色据实发送，其他角色曾出现正值后归零仍会发送 0。首次可见性参考实际本玩家原生星数历史，先前对隐藏牌星费的启发式已移除。旧非 Regent 的 0、null 或缺席统一为未知，旧正值仍可使用。 [星数可见来源](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)

升级预览在两模式均保留旧兼容数字，并带 `stats_encoding=decimal_number_with_overrides_v1`。不能安全从二进制数恢复的 Decimal 由稀疏 `exact_stats` 字符串覆写。待选抽牌堆网格仅当原生排序可证明时标记 `prompt.candidate_display_order_known=true`，false 保留安全顺序而标为未证。历史帧缺标记，原抽取相对顺序只留 CPU 派发，不进入模型候选。 [升级生产者](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.PlayerState.cs) · [抽牌堆选择网格](cli-observation-fields.md#抽牌堆选择网格)

当前每个 `card_select` 都发布 `autospire-selection-order-v3`。有效最多选一为 `unordered`。手牌以及 `FromCombatPile` 的多选按提交顺序，和网格的展示顺序分别处理。固定原版 18 个战斗牌堆调用有五个可多选，Dredge、Neow’s Fury、Foregone Conclusion、可叠加 Stratagem 按所选顺序入手，Charge 按序变形并触发。原生 Dredge 用同组三实例验证正序与逆序得到不同的手牌位置。其它提供者继续使用已审阅的各自规则。旧 v2 网格多选只能证明旧协议的集合行为。 [原版选择审核](../../issues/schema-011.md#011-select-combat-pile-sequence-战斗牌堆多选) · [fork 选择契约](../../vendor/sts2-cli/docs/selection-order.md)

`FromDeckForUpgrade` 和 `FromDeckForTransformation` 打开多选时也发布 `ordered`。固定原版分别有 7 和 9 个直接调用。前者按所选实例顺序升级并形成玩家可查的地图记录。后者可逐张使用共享随机流，或按各张原牌在牌组中的实际位置决定变形次序。自动处理与单选沿用各自的原生条件。Astrolabe 的结果披露和 Claws 的确定性预览仍只属于各自的来源。[永久牌组升级](native-audit/selectors/deck-upgrade/README.md) · [永久牌组变形](native-audit/selectors/deck-transform/README.md)

奖励选牌网格 `FromSimpleGridForRewards` 同样将多选按序交给原生消费者。Room Full of Cheese 的 Gorge 从八张中选两张，Sea Glass 可以从十五张中选择任意数量，两者按返回次序逐张加入永久牌组并形成取得记录。Brain Leech 的同一入口最多选一张。普通 `FromSimpleGrid` 有单独的提交契约。[奖励网格与调用条件](native-audit/selectors/README.md) · [原生与模型的选牌契约](../../vendor/sts2-cli/docs/selection-order.md)

同一已发布的非战斗 `card_select/card_reward/bundle_select` 可在同步器进入 `NotInCombat`、原生行动队列空闲时添加当步 `use_potion/discard_potion` 行，仍使用原生药水校验。Foul Potion 所需非生物目标在该窗不授权。SMITH、COOK 和删牌能在原选择窗内提供独立药水机会时，已启用的父条目发 `card_argument.submission="open_selection"`，消费端先提交打开父选择窗，再依据真实后继提交候选。 [原始窗口](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOperations.cs) · [参数存取](cli-observation-fields.md#非战斗待选窗药水)

Claws 可独立打开单牌确认预览时，`autospire.prompt.transform_previews` 发 `source=claws_confirm_preview_v1` 和每个已发布候选的 `{ref,card}`。用固定原生预览委托生成未注册的 Maul，保留升级及可继承附魔。只有原牌带实例引用，查看期间不修改局 RNG、原牌或已注册牌。原生双模式独立测试核对附魔保留、不能继承的附魔、重复查看无变动、以及只替换实际提交的两张。产物 `829753c9f22af63dc42abec37326cbc7ff0f810aa31203f358b8f79ce823715a` 的正常 policy v1 字节夹具另验四张可点击引用与重复查询稳定。Astrolabe 的随机结果在同类选择页无预览。 [生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireTransformPreview.cs) · [原生证据](../../issues/schema-011.md#011-select-claws-确认前可查的变形预览) · [读取与存取检查](../../tests/schema/cli-observation.mjs)

商店的顶层货架行和有货商品结构在两种模式已有发布。现行消费者可保存三类货架的位置及有货关联，空位保留序号和无货状态，也没有可执行商品引用。发布端字段集合无增量。 [货架对照](cli-observation-fields.md#普通与紧凑模式)

新版 `event_page` 与事件选项给出当前公开标题和正文，加入 `event_id,page_key,language` 绑定。当时的地图入口由当前幕已访且非当前的节点逐行发布，含 `ref,floor,room_type,room_model_id` 以及该玩家记录的 `actions,rewards,skipped`。`get_map` 返回同一查阅面。`MapState.history` 保留内容、顺序、已知空数组及来源缺席。 [事件页生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs)

固定原版在 TestMode 下绕过地图历史数值更新及商店退出记录。当时的适配器在这两个原生位置恢复记录。普通和紧凑版用 `player_stats_source=native_map_history_update_v1` 证明同一条目的 `hp,max_hp,gold`，保留真实零值。商店退出完成原生库存枚举后，在该进程的历史条目发布 `merchant_stock_source=native_merchant_exit_v1`。历史帧无数值来源标记时不采信旧数值。商店读到已保存或旧版的略过子集但无完整性证明时，保存已记录子集并将完整 `skipped` 标为未知。 [字段与存取](cli-observation-fields.md#地图历史原生记录来源) · [原版 TestMode](native-audit/test-mode/README.md)

调用钟和炼药锅使用同一窄 TestMode transpiler 恢复正式奖励生成。炼药锅会改变已发药水奖励内容和消耗 RNG，复用现有 `rewards[]` 与合法行。Release `9afe03ce8405158d28ee43d703658a74ce7a3fb9a4d1a452b5d3ff10ba9a9ab8` 的双模式 CLI 捕获确认五项真实领取入口、领取后续项与稳定查阅。独立原生对照确认同一按规则生成序列和奖励 RNG 游标前进 10。原生回合末队列等待的恢复属于另外的执行来源管理，发布字段保持原形。各样本需携带实际加载的游戏程序集身份。 [原生奖励检查](../../vendor/sts2-cli/tests/Operations.Checks/NativeCauldronChecks.cs) · [磁盘 IL 对照](native-audit/assembly-diff/README.md)

地图另发原版实际显示的布尔值 `quest_marker_visible`。普通节点和非 Ancient 起点按任务列表非空显示，Ancient 专用起点和两 Boss 的专用节点为 false。决策 `autospire.map[]` 与 `get_map.rows[][]/start/boss/second_boss` 共用条件。查询新增轻量 `start` 行，旧 `rows` 形状保留。schema 单独保存真坐标集合 `MapState.quest_markers`，旧帧所有旗标缺席时保留缺席。标志变化不改变共享布局及合法路线。产物 `b1d1b341b69bbc6b211d68f3c6a77e78ffbc4760b684b4abe0ecd8aac7e42f19` 的普通与紧凑捕获在 Fur Coat 后由全 62 节点 false 变为 8 个标志，两个查询读回一致。原生检查另验证 Spoils 生成单一宝箱标志和移除后消失。未发布任务 ID 和数目。 [地图布尔投影](../../vendor/sts2-cli/src/Sts2Headless/ObservationMapProjection.cs) · [地图查阅生产者](../../vendor/sts2-cli/src/Sts2Headless/Presentation/RunSimulator.MapState.cs)

`ancient_icon_id` 仅发布当前幕已建设的 Ancient 起点的原版可区分图标。普通与紧凑模式复用同一八种值域，放在 `autospire.map[]` 当前起点和 `get_map.start`。图标身份保存在共享布局，不带标题。产物 `d980de47c26e0ad5053869599ef4b0c25a32a4e9aa696383e056bff38ef3295c` 的双模式实帧均只在 `(0,3)` 发 `EVENT.NEOW`，查询和缓存读回一致。原生定向检查另有后续两幕及非 Ancient 起点反例。 [公开图标与缺席条件](cli-observation-fields.md#当前幕古神图标) · [原生检查](../../vendor/sts2-cli/tests/Observation.Checks/NativeMapQuestChecks.cs)

水晶球默认从结构化格点发布信息。配置 `AUTOSPIRE_CRYSTAL_APPEARANCE` 时，生产者校验固定 build 对应的 `sts2-24724944-crystal-appearance-v2` 及缓存条目的校验和。投影按原生遮罩和前景边框的透射率剪裁 11×11 棋盘。在有补充图案时将 `crystal_context.appearance_availability` 设为 `known`，并发布 `autospire.crystal_appearance={cell_pixels,rgba8_zlib}`。当前每格 57 像素，base64 内为 zlib 压缩的 627×627 RGBA，消费后形成 `CrystalScene.appearance`。隐藏格和完全被边框遮住的像素四通道清零。 [缓存与栅格生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalAppearance.cs) · [可选配置](../../docs/engine.md#水晶球部分图案)

`crystal_context.cell_visibility_source=native_mask_border_clipped` 表示格子来自本机素材、原生遮罩及边框剪裁。确认无可见物件像素且无已识别物件时可发布 `empty`。投影确认没有需补充的图案时，外观字段标记 `not_applicable`。固定棋盘缺少有效缓存时发布 `fully_revealed_items`，只信任完整揭露的物件属性，其余已揭格的内容保持未知。此时外观标记 `unknown`，消费端记为 `not_provided` 及相应缺口。旧帧缺少格子来源标记，或仅有 `native_mask` 时，历史格属性按未知处理，栅格原始值只留协议诊断。 [水晶球上下文](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs) · [观察投影](../../src/schema/cli-observation.mjs)

隐私反例来自普通模式 Release `3a170365fb14f4d5c85d88a727625fbf714f0d66272bd6b00651cd604bac3ac7` 的 Ironclad A7、`public-observation-check`、`PAYMENT_PLAN` 未掷首屏。该帧发布 126 个非透明像素，虽然 97 个隐藏格四通道均为零，原版最前层不透明边框仍遮住全部 126 个像素。原始格点遮罩及 JS 字节往返只能证明传输形状与隐藏格清零。该早期帧作为泄漏反例保留。 [栅格读回](../../tests/schema/cli-observation.mjs)

修复后同种子普通模式产物 SHA-256 为 `40384a92ca0b1c35321985f6cfdb6beeb1b8735c4c1907611bdb561bdf0780df`。同一开盘格 `(2,0)` 发布 `empty`，无栅格且外观为 `not_applicable`。提交已发布的中心选项 121 后得到 `known`，88 个隐藏格全部清零，栅格含 10,928 个非透明像素，base64 为 33,836 字节，整行 248,273 字节。现行读取及存取逐字节保留该栅格。原版渲染的独立有物／无物差分在确认可见的中心产生 1,603 个变化像素，隐藏旁物与边框后的卡图均产生零差。这些样例覆盖可见与不可见两条分支，完整场景布局、其它平台及合成后的逐像素贴合仍待对照。 [栅格读回](../../tests/schema/cli-observation.mjs)

修复工作树的 Release DLL `ef633c394e8a54a9629cf2868ffd205c3a34f285654345fb164bd2490d3933eb` 在 .NET 9.0.20 用两条短场景核对 JSON。Ironclad A0、种子 `online-treasure` 的开局帧在 `get_state` 回读及无效事件索引的前置拒绝后完全一致。注入 `FRUIT_JUICE` 后进入宝箱，未开时有开箱、用药和丢药，揭示后有遗物取弃。重复开箱被拒后仍可回读原帧，放弃回到地图且有 `map_history` 数组。种子 `jester-2nd` 的 Trial 样本先拒绝、取消确认、再确认，返回 `{type:"abandon_result",outcome:"abandoned"}`，随后回读因无已发布决策而拒绝。地图历史内容、双 Boss、遮蔽、事件页全面保真及新版完整消费链仍待验。 [宝箱场景](../../vendor/sts2-cli/tests/test_treasure.py) · [事件场景](../../vendor/sts2-cli/tests/test_event_continuation.py)

开局模式控制角色与生成规则。`native_profile` 按独立初始档案开局，成功的 `start_run` 回执在顶层用 `run_start` 返回实际种子、角色 ID、进阶及模式。采集端在 CPU 账本绑定该信息，模型读取当步已公开的事实。现行源码接受可选 `start_run.act_pool`，`legacy_default` 和省略该键使用旧开局行为，`standard_unlocked` 使用原版 `act_selection` 随机流和全部解锁。规范化后的有效值随种子、解锁条件写入 `start_id` 对应的采集端来源记录。已测两条实场证据仅绑定其既有默认行为，新模式另以其版本和开局条件核对。模型观察仍取当前公开地图及当步合法域。

生命周期分项的实际开局对照使用 Ironclad A0、`ADVANCE-PROBE`。旧池复现 Overgrowth 和 `CEREMONIAL_BEAST_BOSS`，新池复现 Underdocks 和 `SOUL_FYSH_BOSS`，各配置重复结果一致。包含新开局参数和终局来源字段的 Release 构建身份为 `bbefb06d31486e6849a4953e2a457dff92114abac382d20028a6794d54b9d765`，与上述宝箱和 Trial 旧产物分别记录。 [开局与终局协议测试](../../vendor/sts2-cli/tests/test_run_protocol.py)

幕身份分项在 Release `f1d5733b4ed27c433edf35a6afd16c46ebf4fecb889d61e318a3e04e86bb02a9` 上两项通过。普通旧池及新池分别输出 `ACT.OVERGROWTH`、`ACT.UNDERDOCKS`，各自展示名保持；policy wire 的 Underdocks 在当步状态、重复查阅和地图查询均保持同一幕身份，静态目录能解析这两个定义。证据覆盖定向开局和查询。 [幕身份检查](../../vendor/sts2-cli/tests/test_run_protocol.py)

## 逐出口证据

「实帧」指经过 CLI JSON 行的发行物响应，「原生检查」直接调用 C# 生产路径，「客户端」注明真实 CLI 或模拟响应。默认和策略 v2 捕获使用同一 Release `e251c53d189f4c83a71b1638710520bc62546aa8e39a5abb059f5ffd92eefcf9`，两种模式各有 26 个普通帧。历史 v1 采集各自绑定原有产物。 [v2 采集](../../tests/schema/tools/collect-bridge-evidence.mjs) · [跨版本测量记录](../../reports/rebuild-evidence.md#桥接与消费端的分层测量)

默认模式的只读对照保留在 `.local/bridge-20261118/default-read-only.jsonl`，Release 为 `677008a9cc129d211bdf1bd95f0b71ea0c7c5585e4ce6cec783f926aaa07dded`，用前后同帧的 `get_state` 夹证两个目录与地图查询。另用策略模式 Release `da289b751f282b0f3d42a21e9a335f1492581f29c44f75052f3ff991d14d45db` 保存 `.local/bridge-20261118/policy-debug-016.jsonl`。同一 Ironclad A0、`ADVANCE-PROBE` 夹具先在空闲地图读取目录和注入 `ANCHOR`，再用九张 `BLUDGEON` 和一张 `DEFEND_IRONCLAD` 进入 `SHRINKER_BEETLE_WEAK` 战斗。确认抽牌堆内的防御卡移到顶端，结束战斗进入空闲奖励页后注入升级版 `BLUDGEON`。三个注入出口均只作调试证据。 [目录及调试分发](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [战斗夹具入口](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Debug.cs)

| 出口 | 用途、已取得的证据 | 仍待核对的子域 |
| --- | --- | --- |
| 进程启动 → `ready` | 协议入口。默认、策略 v2 的实帧捕获开始前核对广告版本 2；真实 session 读取后才启动会话。 [采集入口](../../tests/schema/tools/collect-bridge-evidence.mjs) · [真实会话](../../tests/schema/cli-session-native.mjs) | 未知模块启动异常的完整分布 |
| `configure_policy_wire` → `policy_wire_configured` | 会话配置。policy v2 实帧完成握手，默认对照直接开局；CLI 测试覆盖不支持版本和开局后协商拒绝。 [协议检查](../../vendor/sts2-cli/tests/test_run_protocol.py) | 外部客户端的使用情况 |
| `start_run` → `decision` | 生产开局。两模式采集有初始帧，旧／新幕池定向对照以及可信原生胜败后的进程复用均有证据。 [幕身份检查](../../vendor/sts2-cli/tests/test_run_protocol.py) · [原生复用](../../issues/bridge-002.md) | 每个角色、语言、进阶及幕池的交叉组合 |
| `load_save` → `decision` 或 `error` | 兼容续档。终端源码使用文件路径；定向 CLI 已读入有效文件，区分 Neow 前、已结束房间、残缺 JSON 与已挂接原生局。 [终端](../../vendor/sts2-cli/python/play.py) · [已验存档行为](../../issues/bridge-001.md) | 合法内联 `json` 的成功读入未保留等价实证 |
| `action` → `decision`、`abandon_result` 或 `error` | 生产提交。两模式实帧包含地图、事件、战斗、奖励、木雕待决选择和水晶球。真实 session 验证出牌、Discovery、放弃奖励、Trial 确认，以及原生胜败的可信后继。终端奖励菜单另外以模拟响应核对。v2 捕获中的普通战后卡奖两模式均发布 `from_event=false`。两模式另核对 Hidden Gem 单卡、Slippery Bridge 完成页、Darv 星盘配对、耳环旅行台词与 Architect 当前对白。 [桥接交接](../../issues/bridge-010.md) · [执行披露](#执行披露) · [奖励和终端](../../issues/bridge-003.md) | 全部原生动作、从每种父流程进入卡奖的 `from_event` 真值、完整临时披露 |
| `advance` → `advance_result` 或 `error` | 强制推进。实帧分别覆盖外部零步、默认两步、策略预算停在地图后再前进一步、待决零步及陈旧或超预算拒绝。真实 session 验证原生败北后的空终局响应。两种真实发布模式的唯一地图旅行在所属步骤读回耳环台词，合成反例核对自动步骤不能归入出牌或 Overcome 的披露。旧 v1 帧只保留历史证据。 [v2 证据](../../issues/bridge-008.md) · [真实会话](../../tests/schema/cli-session-native.mjs) | `empty` 和 `no_progress` 尚无实帧 |
| `get_state` → `decision` 或 `error` | 同一步查阅及拒绝复核。两模式 v2 捕获明确在拒绝后回读同一帧，定向协议已核对空闲进程、开局、宝箱及终局边界。 [获取状态测试](../../vendor/sts2-cli/tests/test_run_protocol.py) · [生产会话](../../tests/schema/cli-session-native.mjs) | 终端外部调用方的接入 |
| `get_map` → `map` | 当前地图拓扑、当前位置及 Boss 查阅，由终端和训练读端使用。实样覆盖 A10 两 Boss 和 Winged Boots 非邻接旅行。 [地图与进度检查](../../tests/schema/training-observation-native.mjs) | 各幕全部地图变体 |
| `autospire_catalog` → `catalog` | 类别和范围说明。两种模式实读 `autospire-catalog-v1`；原生公开检查另外核对目录序列化稳定。 [原生目录检查](../../vendor/sts2-cli/tests/Observation.Checks/NativePublicObservationChecks.cs) | 独立外部客户端逐字段消费 |
| `autospire_static_catalog` → `static_catalog` | 原版与已核实的旧队列补丁分别绑定其真实游戏 SHA。两者和固定参数清单的精确组合均经 1,660 项定义与原生字段校验，生成相同的静态目录身份。训练发布身份仍区分实际运行产物。在线启动复用这一次目录响应中的身份。[目录验证](../../tests/schema/cli-catalog.mjs) · [唯一 IL 差异](native-audit/assembly-diff/README.md) · [采集入口](../../tests/schema/tools/measure-online.mjs) | 各定义、参数、图鉴内容在游戏具体场景中的可达性及当次公开条件 |
| `autospire_runtime_identity` → `runtime_identity` | Release `d50cdb83c1d2b095ee2cc19e21bcc0d145abb43a4db12d6b0de1793ab1d1c7f7` 的普通及紧凑 CLI 均在开局前后查询，验证查询前后 `get_state` 完整相等。普通模式的静态目录身份与轻量回复相同。配置的 Steam 原版与两种 fallback 路径加载 SHA-256 为 `9cb4f1ad…` 的原版游戏程序集。只有旧补丁 DLL 时开局拒绝。 [命令与保留条件](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) · [加载来源](native-audit/assembly-diff/README.md) | 进程运行期间磁盘 DLL 被替换的行为 |
| `write_continue_save` → `save_result` 或 `error` | 终端检查点。终端源码使用该命令，实帧已验证写盘成功、失败响应及判断后仍保留原决策。存档不进入策略轨迹。 [终端](../../vendor/sts2-cli/python/play.py) · [存档与拒绝](../../issues/bridge-001.md) | 旧版本存档的迁移范围 |
| `quit` → `quit_result` 或 `save_error` | 兼容会话退出。普通和策略短探针已实读无需保存的 `quit_result`，存档定向 CLI 验过保存退出失败并可继续操作。 [存档与拒绝](../../issues/bridge-001.md) | 成功写入后同时退出的嵌套 `save` 载荷本轮仅查源码 |
| `autospire_debug_obtain_relic` → `decision` 或 `error` | 测试夹具。策略实帧从空闲地图注入 `ANCHOR`，读到地图后继及结构化遗物身份。 [调试分发](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) | 取得遗物触发嵌套操作的组合 |
| `autospire_debug_special_card_reward` → `decision` 或 `error` | 测试夹具。策略实帧从空闲奖励页注入升级版 `BLUDGEON`，`special_card` 关联 `offer` 区同一实例及升级级别 1。 [奖励生产者](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs) | 可选附魔和真实事件来源另行验证 |
| `autospire_debug_rewards` → `decision` 或 `error` | 测试夹具。奖励 CLI 回归实读人为注入的金币、药水和遗物，再逐项验证原生结果。 [混合奖励检查](../../vendor/sts2-cli/tests/test_card_reward.py) · [奖励验收记录](../../issues/bridge-003.md) | 注入组合以实测样本为准 |
| `set_player` | 测试夹具。两模式实帧捕获用它准备战斗和事件牌组；真实 session 用它设置初始 HP、牌组或遗物。 [采集](../../tests/schema/tools/collect-bridge-evidence.mjs) · [真实会话](../../tests/schema/cli-session-native.mjs) | 每个可写字段、类型与错误分支 |
| `enter_room` | 测试夹具。定向实帧进入原生事件、战斗和宝箱，宝箱及事件客户端测试核对真实后继。 [定向采集](../../tests/schema/tools/collect-bridge-evidence.mjs) · [宝箱验收](../../issues/bridge-003.md) | 所有房间及遭遇参数组合 |
| `set_draw_order` → `ok` 或 `error` | 测试夹具。策略实帧在战斗中把牌堆已有 `DEFEND_IRONCLAD` 放到顶端，`ok` 回报 5 张及顶牌 Defend。测试响应 `top_cards` 可能暴露策略不可读的信息。 [生产者](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Debug.cs) | 不同牌堆及异常边界以源码分类 |
| 兜底 `error`、`unknown` 及无响应 | 诊断。V2 捕获有 stale／预算的明确拒绝，现有原生检查验证异常会阻止后续命令，真实 session 对丢弃的已执行响应报未确认。未识别场景的 `unknown` 字面出口、空行、EOF 和未捕获故障取源码。 [拒绝与故障](../../issues/bridge-001.md) · [协议分发](../../vendor/sts2-cli/src/Sts2Headless/Program.cs) | `unknown` 分支能否在当前完整发布路径到达；异步退出或失败的完整分布 |

普通出牌中的单牌预览与成功入堆预览可在同一回执交错出现。工作区生产者按实际发生顺序及当次手牌、目标参数发布，多张同面牌分别保留。已证的途中事实会进入模型动作历史。地图过场中的 Stone Cracker 批预览仍有遮蔽条件，其他查阅、短暂披露和跨决策实例连续性仍有开放项。[出牌回执](../../tests/schema/card-preview-disclosures.mjs) · [原生入场条件](native-audit/card-previews/direct/README.md) · [覆盖边界](coverage.md)

当前生产者在有依据的稳定战斗状态可发 `autospire.retained_enemy_bodies`，其成员只含可见身体的实体引用、种类和槽位。合法动作继续使用当步可选的活敌。该集合允许为已知空列。奖励页的发现记录沿用图鉴自己的版本，打开卡候选前不会因为已生成该卡而让模型提前发现。[遭遇来源](native-audit/run-generation/encounter-members/README.md) · [奖励发现](native-audit/rule-ledger/rewards/README.md)
