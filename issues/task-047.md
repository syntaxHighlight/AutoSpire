---
id: task-047
title: 实现独立蒸馏实验（autospire distill）与 RL 权重接力（--init-from）
status: todo
category: enhancement
triage: ready-for-agent
depends_on: [task-044, task-045, task-046]
parent: architecture-and-training-v3
---

# 实现独立蒸馏实验（autospire distill）与 RL 权重接力（--init-from）

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)（US-5）。

## 目标与上下文

为避免新 V3 模型从 A0 零基础重爬，需要一条独立的在线蒸馏管线：从既有冻结 V2 检查点（如 `R8192` 的 `L8·D384`）加载模型权重、词表与课程进度，通过「阶段 1 教师引导采集 → 阶段 2 学生 DAgger 蒸馏」产出标准可复用的 V3 检查点；再由独立 RL 实验通过 `autospire train --init-from` 载入权重与课程，以全新 RL 优化器与纯净曲线开跑。

## 修改范围

- `src/autospire/training/distill.py`（新增：跨词表教师适配、Forward-KL + Critic 软 BCE 蒸馏步、Teacher→DAgger 调度）
- `src/autospire/training/online.py`、`src/autospire/training/online_runtime.py`（接入双环自适应 LR、动态熵地板、因果步数自适应 $\lambda$、`--init-from` 权重/课程热启）
- `src/autospire/cli/train.py`、`src/autospire/cli/__init__.py`（新增 `autospire distill` 子命令与 `train --init-from` 选项）
- `configs/training/distill-v3.yaml`（新增）
- `tests/autospire/test_distill.py`（新增）、`tests/autospire/test_online_training.py`、`tests/autospire/test_cli.py`

## 验收条件

- [ ] 跨词表/跨特征教师适配器：加载冻结 V2 检查点（只读 `model.pt` + `checkpoint.json`，不读 `optimizer.pt`），将 V3 帧/动作实时重映射到教师词表（忽略教师词表不含的新增 V3 符号/后果角色），在同一批 Rust 轨迹上产出教师策略分布与 Critic 条件概率，无需二次模拟。
- [ ] `autospire distill <exp> --teacher <source>` 支持阶段 1（教师采集，默认 32 轮）→ 阶段 2（学生 DAgger 采集，默认 160 轮，总 192 轮），联合优化策略 Forward-KL 与 Critic 软 BCE（教师 3 头自动对齐学生前 3 头），定期运行留出评估并保存标准 `autospire-checkpoint-v5`（含 V3 权重、V3 词表与继承的教师课程状态）。
- [ ] `autospire train <exp> --init-from <source>` 从本地目录或 S3 检查点载入模型权重与课程进度，以第 0 轮与全新优化器/自适应状态启动独立 RL 实验（拒绝与 `--resume` 混用，校验模型结构与词表兼容）。
- [ ] 在线 RL 主循环完整接线双环自适应 LR（`AdaptiveLrState`）、联动动态熵地板与按 `(character, ascension)` 因果步数自适应 GAE $\lambda$，且检查点保存/恢复无缝延续状态。
- [ ] 新增端到端测试：用合成 V2 检查点作为冻结教师跑 `distill`（验证两阶段损失下降且保存完整 V3 检查点），再通过 `train --init-from` 启动 V3 RL 并完成跨轮保存与恢复。

## 验证入口

- `uv run ruff check src/autospire tests/autospire && uv run ty check src/autospire`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_distill.py tests/autospire/test_online_training.py tests/autospire/test_cli.py`
