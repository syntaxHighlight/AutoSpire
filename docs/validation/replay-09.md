# 09：Spire Codex 公开 replay 的监督数据可用性

核查日期：2026-10-02。结论是：Spire Codex 的公开 replay 可以提供若干**局部、离散决策**的监督标签，例如卡牌奖励、地图节点、事件、休息处和已记录的牌组选择；它不直接提供本项目所需的完整“决策前、仅玩家可见的状态张量 → 合法动作”样本，因此不能未经额外重放和审计直接用于完整战斗行为克隆。

## 读取与导出

官方[开发者页](https://spire-codex.com/developers)把两类资料分开：

| 资料 | 公开读取方式 | 实际内容 | 对本项目的判断 |
| --- | --- | --- | --- |
| run | `GET /api/runs/list`、`GET /api/runs/shared/{hash}`、`GET /api/exports/runs` | 每局提交的 `.run` JSON；导出中的 `map_point_history`、卡牌/遗物/药水选择和房间摘要 | 适合结果统计、奖励/商店/地图等事后研究，不是逐战斗动作 replay。 |
| replay | `GET /api/replays` 找到条目，再取 `GET /api/runs/{run_hash}/replay` | 原始 gzip NDJSON journal，包含 `decision`、`outcome`、`play`、`end_turn` 及状态变化事件 | 唯一能给出逐行动顺序的公开资料，但它是事件日志，不是每步观察快照。 |

OpenAPI 对[导出 run](https://spire-codex.com/openapi.json)明确称每行是“full raw game JSON”，列出 players、`map_point_history`、deck、relics、`card_choices`；该 schema 没有 replay journal。仓库的 [replays 路由](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/backend/app/routers/replays.py) 则确认 replay 是另一份原始 gzip 文件，需按 run hash 获取。

公开无 key 的普通 API 限额为 15 次/分；公开导出分页是独立的 120 credits/小时预算（每个分页请求 1 credit，未加参数的全量请求 60 credits），详见[开发者页](https://spire-codex.com/developers)。replay 浏览和读取的源码默认各为 120 次/分；上传还要求拥有该 run。服务端还限制每个 replay 至 2 MiB 压缩、16 MiB 解压、20 万行，见 [replays_db.py](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/backend/app/services/replays_db.py)。本核查只读取了一条 run 导出和两条 replay，不进行批量下载。

当前 beta 版本接口返回 `v0.111.0`。`GET /api/replays?build_id=v0.111.0&limit=1` 在核查时返回 `total: 5350` 及可读条目；这只证明该过滤器当时有结果，**不用于估计有效训练样本量**。该条目的脱敏最小证据在 [public-sample-v0.111.0.json](replay-09/public-sample-v0.111.0.json)，其[精确公开下载 URL](https://spire-codex.com/api/runs/33aa17883752e74b/replay)固定。它的 header 是 replay format 7、build `v0.111.0`、A10、单人；终止记录为 `capture_status: complete`。这些都是该样本本身的字段，而非推断自网站总 run 数。

## 字段审计

公开的当前样本有 1,231 条 journal 行：29 条 `decision`、98 条 `play`、50 条 `end_turn`。`decision` 给出 option index、类型/定义 ID、局部 instance ID、`presented`、`selectable`，在适用处还有 `min_select`、`max_select`、可拒绝标志。`outcome` 或后续 `acquire`/`remove`/`upgrade` 行可以关联已选择的 option。仓库前端的[解析器](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/frontend/lib/replay.ts)特意按 option index 或 instance ID 交叉核对，而不把卡牌定义 ID当作实例身份；同一奖励可出现相同卡牌。

因此，一个可直接提取但范围很窄的监督对是：给定一个 `card_reward` 的三项本地选项及 `selectable` 标志，标签是选择的 option index。最小实例如下，完整无 PII 版本见 [证据文件](replay-09/public-sample-v0.111.0.json)：

```json
{
  "observation_fragment": {
    "decision_type": "card_reward",
    "options": ["FORGOTTEN_RITUAL", "THUNDERCLAP", "DRUM_OF_BATTLE"],
    "selectable": [true, true, true],
    "decline_available": true
  },
  "action_label": {"option_index": 0, "option_id": "FORGOTTEN_RITUAL"}
}
```

同一现象适用于 map node、事件/宝藏/休息处，以及具备 `min_select`/`max_select`、option instance ID 与结果的牌组升级/移除。它们可以支持独立的选择器、候选项排序或作为非战斗头的行为克隆训练数据。

| 所需信息 | replay 实际是否直接给出 | 影响 |
| --- | --- | --- |
| 非战斗候选项与局部合法性 | 是，`decision.options` 的 `presented` / `selectable` | 可构造局部选择监督。 |
| 非战斗选择结果 | 通常是，`outcome` 或决议事件可关联 | 必须按 replay 版本和解析器的 `known` / `partial` / `conflict` 状态过滤。 |
| card/relic/potion/deck 实例 | 部分是，`c`、`deck_c`、`instance_id`、target CID 出现在不同事件 | 足以局部关联；不是每个时刻所有实体的统一快照。 |
| 战斗实际出牌与目标 | 是，`play` 含牌实例，目标存在时带 target CID；`end_turn` 也记录 | 可做事后 action 序列分析。 |
| 决策前完整手牌、抽牌/弃牌/消耗堆、敌人 HP/格挡/力量/意图、药水和所有合法动作 | 否 | 无法直接对齐为 AutoSpire 的 observation tensor 与 action mask。 |
| 战斗中的选择屏候选集合 | 否 | 前端源码明确写明 `pick` 只记录被选的牌，“in-combat screens record no offer, so no decision is claimed”。不能从它训练 discard/retain/upgrade 等完整选择策略。 |
| 当前/未来抽牌顺序 | 是 | `draw_order.order_c` / `order_deck_c` 和 `shuffle.order_c` 是模型输入禁止的隐藏未来信息。 |
| seed、start time、mod/harmony 环境 | 是 | 同样必须移除，不能作为策略输入。 |

前端解析器还说明 journal 字段缺失表示“not known”，并把 `capture_status: gapped` 或 `truncated` 当作不完整记录；该状态及格式版本必须成为导入过滤条件，而不能以缺失字段补零。它也保留 `unknown` 行来让新版 recorder 降级而不是伪造状态。

## 可用任务与不可用任务

可用的第一阶段导入是：

1. 仅导入目标游戏 build、`player_count == 1`、`capture_status == complete`，且可被版本化解析器验证的 replay。
2. 提取 `decision` + 已验证选择结果，训练/评估 card reward、map、event、treasure、rest、deck remove/upgrade 等局部 policy head；对于多选，只接受 recorder 明确给出完整 `selected_option_indices` 的样本。
3. 将 `play`、target CID、`end_turn` 保留为**待重放核验**的事件标签，而非直接喂给模型。

不应从这些 replay 直接训练完整通关战斗策略。要把 `play` 变成符合本项目协议的样本，仍需一个固定 build 的确定性重放器，在每个动作前重建完整玩家可见状态和当时合法动作；重放器必须剔除 seed、抽牌序和 shuffle 顺序，并验证每个记录的 card/target instance 映射。若不能做到该重建，最安全的可用产物是局部 decision-surface 数据集，不是 BC 的完整战斗轨迹。

## 可复查来源

- [Spire Codex 开发者页](https://spire-codex.com/developers)，公开 API、导出、beta 与限额说明。
- [当前 OpenAPI](https://spire-codex.com/openapi.json)，`/api/exports/runs`、`/api/replays` 与 `/api/runs/{run_hash}/replay` 的公开契约。
- [上游仓库固定提交](https://github.com/ptrlrd/spire-codex/tree/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d)，特别是 replay [存储/校验](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/backend/app/services/replays_db.py)、[HTTP 路由](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/backend/app/routers/replays.py) 和[浏览器解析器](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/frontend/lib/replay.ts)。
- 上游公开测试样本 [real-replay.jsonl](https://github.com/ptrlrd/spire-codex/blob/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d/backend/tests/fixtures/real-replay.jsonl)，可用于实现 importer 的离线契约测试；不能替代当前 v0.111.0 样本验证。
