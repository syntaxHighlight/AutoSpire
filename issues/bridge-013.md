---
id: bridge-013
title: 将进程复用改为原生清场并隔离样本资格
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

当前 Swift 和 C# 都用原生胜负限定进程复用。原生探针已从地图、商店及安静战斗清场，同进程重新开同种子局的初帧一致。扩展 C# 与 Swift 的现行续开契约，继续从基线档案创建逐局状态。 [复用契约 B2](../specs/grpo-engine-lifecycle-20261122.md#b2-以原生清场判定复用) · [回退契约 B3](../specs/grpo-engine-lifecycle-20261122.md#b3-独立记账与冷回退)

- [x] 在下一局 `start_run` 内清场和续开，沿用常驻目录及纯预检。用原生生命周期测试和采集测试确认非终局续开、旧回合任务有界完成、连续三局隔离、初始档案及下一动作一致。覆盖挂起选择、奖励、活动任务、房间退出及确认弃局。
- [x] 最后有效的原生边界与归档写入分别记账。截断或归档不全的旧槽仍按现行训练资格处理。已经证实的终局归档保有其证据与资格，随后清场故障单独记录。
- [x] 回执确证新局未启动时允许同槽冷开一次，保留槽身份和采样流。未知启动或动作不得补发。负向测试覆盖清场故障、超时、回执丢失和提交后的歧义，故障 worker 有界退役。
- [x] 同步 C# 与 Swift 协议、现行采集调用点及引擎文档，复用热路径无需独立清场或全目录请求。 [验收 A2、A3](../specs/grpo-engine-lifecycle-20261122.md#5-验收与测量)

14 个专项原生检查覆盖地图、商店、战斗、Trial 和故障路径。一次真实 Swift 连续采集在暖启确认上一局任务未结算后，同槽恰好冷开一次，三个计划槽各只生成一个归档身份。 [原生检查](../.local/grpo-engine-verify.isYLUH/native-reuse-results.txt) · [现场采集](../.local/grpo-engine-verify.isYLUH/swift-fallback/summary.json) · [Swift 测试](../.local/grpo-engine-verify.isYLUH/swift-full-final.log)
