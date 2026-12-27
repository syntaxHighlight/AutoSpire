---
id: task-051
title: 修复动作头角色-标量耦合编码、静态内核对拍、模型预览与性能诊断
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **08、27、P3（`cuda_profile` 与 `preview`）**，并强化场景/动作头与 CUDA Graph 回归测试。

## 独占修改范围

- `src/autospire/torch_model/action_head.py`
- `src/kernels/_triton_actor.py`
- `src/autospire/torch_model/recipe_policy.py`
- `src/autospire/representation/preview.py`、`src/autospire/representation/preview_parameters.py`
- `src/autospire/bench/cuda_profile.py`、`src/autospire/cli/__init__.py`
- `tests/autospire/test_v2_architecture.py`、`tests/autospire/test_cuda_graph.py`、`tests/autospire/test_recipe_policy.py`

## 验收条件

- [ ] (**08**) V3 动作头（`scene_action_heads=True`）将标量编码升级为按角色独立投影（`role_scalar_embedding[role] * signed_log1p(val)`），同步动态编码与 `_triton_actor.py` 静态内核；同时保留 V2 `scene_action_heads=False` 的 1D `scalar_embedding` 契约确保冻结 V2 教师无缝加载。交换 `END_TURN` 四个标量后动作表示在 FP32 与 BF16 下均显著可分，且动态与静态路径数值严格对拍。
- [ ] (**27**) 补齐四场景两角色交错对照、选牌差异化目标路由隔离测试及 V3 混合场景 CUDA Graph 真机捕获测试（CPU 环境下保留布局/静态对拍测试并在标注 CUDA 实机对拍入口）。
- [ ] (**P3-cuda_profile**) `cuda_profile.py` 缺失或空 `streamId` 标记为未知而非流 0；`bench profile` 复用 `StrictArgumentParser` 拒绝参数缩写。
- [ ] (**P3-preview**) `preview.py` 按各层实际启用的角色/场景专家组合展示宽度，准确反映 V3 Critic 架构描述。
- [ ] `ruff`、`ty` 与相关 `pytest` 全部通过。
