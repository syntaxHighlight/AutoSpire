---
id: arch-004
title: 更新默认训练与模型配置并完成本地全量验收
status: done
depends_on: [arch-003]
category: enhancement
---

## 目标

按照 [统一架构规格](../specs/unified-architecture-route-b-20261218.md) A4，更新默认模型与训练配置及架构版本标识，同步修复全部受影响测试/CLI/面板解析，并在本机完成全套静态检查、单测与 CPU `--debug-validation` 端到端冒烟。

## 验收条件

1. `configs/training/rloo-all-characters.yaml` 更新为 `32×4` 满局配置、`rolloutConcurrency: 128`、`rolloutBatchSize: 64`、Cosine LR（`warmupUpdates: 32`, `decayUpdates: 2560`, `minLearningRateRatio: 0.1`）、`maxGradNorm: 3.0`、`criticMaxGradNorm: 1.5`、`criticTrunkGradScale: 0.5`、`betweenCombatEntropyWeight: 0.006`、`differenceWeight: 1.0`、`differenceGradCap: 0.2`。
2. `configs/models/scene-l12-d256.yaml` 更新 `critic.layers: 4`、`critic.hlGaussSigmaRatio: 1.25`，并升级 `RECIPE_MODEL_ARCHITECTURE`。
3. `cargo test`、`uv run ruff check .`、`uv run ty check`、`uv run pytest -q` 全绿。
4. 本机 CPU 小规模 `autospire train --debug-validation` 通过（验证单步多选、行为 logP 审计、Critic 主干梯度、后继 PCGrad、检查点保存与恢复）。

## 验证证据

2026-12-18 本地通过。六角色模板采用每轮 32 组 × 4 局、128 路并发和批宽 64。模型标识为 `recipe-swiglu-rmsnorm-mingru-route-b-v9`。配置、CLI、终端和面板的现行指标回归通过。

- [Rust 构建与测试](arch-001.md)通过 46 项。`uv run ruff check .` 与 `uv run ty check` 通过，ty 使用项目配置的 `src` 范围。`uv run pytest -q` 通过 827 项，跳过 139 项，默认筛选排除 59 项。另行运行受影响的 6 项慢测试，全部通过。
- 最终构建的规则摘要以 `0296dbb4e182baec` 开头。先前构建的检查点在引擎更新后因词表身份不同被拒绝，未放宽检查。下表只使用最终构建的新实验，两轮配方词表 ID 均以 `0714e9f1cc91963e` 开头。

### CPU 端到端冒烟

本地设置 `AUTOSPIRE_DEVICE=cpu`、`AUTOSPIRE_STORAGE=''`。从六角色模板缩小到 Silent 每轮 1 组 × 2 局，并发与批宽均为 2，种子 `20261218`，训练预算 1024 MiB，关闭课程与评估。保留 12 层主干、独立 M 块、六角色专家和 4 层 Critic。模型宽度 32、2 头，专家层共享和专属宽度分别为 32 和 64。主干 FP32，`VisibleRound` BF16。

运行 `autospire train <目录> --model <模型> --training <训练> --debug-validation` 完成第 1 轮。仅将实验保存的 `training.json` 中 `rounds` 从 1 改为 2，执行 `autospire resume <目录> --debug-validation`。第 2 轮行为策略 ID 等于第 1 轮检查点 ID，优化器计数从 1 继续至 2，成功保存 `round-2`。

| 指标 | 新训第 1 轮 | 恢复第 2 轮 |
| --- | ---: | ---: |
| 合格终局数 | 2 | 2 |
| 战斗 / 局外决策数 | 101 / 30 | 73 / 6 |
| SELECT_ONE / FINISH_SELECTION / CANCEL | 9 / 1 / 0 | 3 / 0 / 0 |
| 行为 logP 最大绝对误差 | 1.19e-7 | 1.19e-7 |
| 可见行写入、复用、比对数 | 6195 | 3536 |
| Critic 主干梯度余弦 / 范数比 | -0.001925 / 0.005572 | -0.001952 / 0.011653 |
| 后继梯度原始 / 有效范数比 | 22.6819 / 0.2000 | 21.9144 / 0.2000 |
| Actor / Critic 梯度范数 | 1.9920 / 0.8203 | 2.1544 / 0.9235 |
| Actor / Critic 裁剪系数 | 1.0 / 1.0 | 1.0 / 1.0 |

实际裁剪由独立单测触发。上述冒烟验证本地执行和数值，L4 实机、128 轮 A/B 与 R2 上传留给 [arch-005](arch-005.md)。
