---
id: perf-068
title: 第 4 轮 L4 可选优化（B1 流式组池 / B3 规模档位）与中程收敛对照验收
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [perf-066, perf-067]
---

[原生 Rollout 与全链路融合训练规格](../specs/native-rollout-and-fused-training-20261214.md#第-4-轮phase-4perf-067perf-068-可选优化开关与中程收敛对照b1--b3)

## 背景与现状

在第 1–3 轮完成主线底座（A1–A4 + B2 + B4-BF16）后，需要在真实 L4 上系统评估两项可选杠杆的净收益与收敛等价性：
1. **B1（`rolloutSchedule: streaming` + `maxPolicyLag = 1 / 2`）**：验证消除尾局衰减后的稳态批宽与端到端吞吐增益。
2. **B3（轮规模/并发/批宽档位，如 `16×4` vs `24×4`/`32×4`）**：验证在 L4 23 GiB 显存与 Rust 供给下的单卡吞吐甜点。
3. **中程收敛核验**：验证主线 B2（Lag 1 复用 Actor `H`）与可选 B1（流式 `lag=1/2`）在 50–80 轮训练中的 `critic_explained_variance`、loss、progress 曲线与严格基线无明显退化。

## 改造范围

1. **L4 同机对照实验**：
   - 无探针多种子（≥ 3 种子，3+6+1）对照：`round (lag=1)` vs `streaming (lag=1)` vs `streaming (lag=2)`，以及 B3 规模档位（`16×4` vs `24×4`/`32×4`）。
   - 执行一组 50–80 轮中程训练对照（相同种子、相同开局序列），记录每轮 `critic_explained_variance`、`policy_loss`、`critic_value_loss`、`mean_progress`、`ppo_clip_fraction`、`approx_kl` 与有效吞吐。
2. **默认值收敛与最终收口**：
   - 将经实测证明端到端净收益明显且收敛无损的配置项收敛为推荐/默认值并补齐单测与文档链接。
   - 释放全部远端 Colab 实例并执行 `colab sessions` 核实无活动会话。

## 验收条件

- [ ] L4 同机对照完成，给出 `round` vs `streaming (lag=1/2)` 与 B3 规模档位的完整有效提交吞吐、GPU 活动率、显存峰值与批宽分布对照表（目标开启 B1/B3 后冲击 **4,500–5,500+ 决策/s**）。
- [x] 50–80 轮中程对照确认 B2 与 B1 下 `critic_explained_variance`、loss 与 progress 曲线健康、零发散/零丢局/零异常。
- [ ] 经验证默认值已落回代码，本地静态检查、`pytest` 与 Metal 回归全通过；远端实例已释放且无活动会话；最终总结报告与机器可读摘要写入 `reports/native-rollout-round4-20261214.md` 与 `reports/native-rollout-round4-20261214.json`。

## 第 4 轮 · 2026-12-14（首次尝试）

基准 CLI、无探针采样、逐组证据核对和[矩阵驱动](../scripts/bench_rollout_matrix.py)已就绪。三次 L4 分配都在上传阶段返回 HTTP 404，已用完两次换名重试，均停机并确认无活动会话。未跑短程矩阵和 50 轮对照，无法判断推荐档或收敛，保留 round。Metal 两进程续训、五角色评估、恢复和 16×4 排空检查通过。前置 perf-066、perf-067 仍阻塞。需获得可用且重新授权的 L4 才能补齐。 [报告](../reports/native-rollout-round4-20261214.md) · [逐轮摘要](../reports/native-rollout-round4-20261214.json)

### 重新授权后的 L4 验收

- 同台 asp-r4 完成 15 个短程点和 3 个 50 轮点。16×4 三档合并吞吐依次为 1,167.8、1,426.5、1,620.8 决策/s。streaming/2 在 32×4 达到 1,863.0，未达 4,500–5,500+，首项保留开放。
- 中程三档 934.7、1,266.4、1,543.2 决策/s。六项指标均有限，末十轮解释方差均恢复为正，流式裁剪和 KL 更高。单种子未见明显退化，无法证明长期等价。全矩阵 300 次更新、22,080 个终局，零失败、重试、截断、丢局。
- [L4 推荐配置](https://github.com/syntaxHighlight/AutoSpire/blob/4ec255925f5b664cce55b2e12692b130e76bf69a/configs/training/rloo-l4-50.yaml)采用 16×4 streaming/2。未验证 32×4 中程或长期课程，不切换通用默认。Ruff、ty、pytest（972 通过、95 跳过）和 Metal 续训、评估、恢复、流式回归通过。18 份结果 SHA-256 一致，已停机并确认无活动会话。[实测报告](../reports/native-rollout-round4-20261214.md) · [完整摘要](../reports/native-rollout-round4-20261214.json)
- 通用默认切换缺少依据，perf-066 和 perf-067 仍阻塞，保持 blocked。此前上传问题已解除。

2026-12-19：12-14 旧 20M 吞吐预估门槛未达标且已被后续架构演进取代，按维护者确认取消。
