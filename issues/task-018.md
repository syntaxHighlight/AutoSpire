---
id: task-018
title: 调优 Learner RMSNorm、SwiGLU 与 SceneAttention Triton 核
status: done
depends_on: []
parent: gpu-learner-optimization
category: enhancement
---

# 目标

针对大批量高 SM 架构（Blackwell SM120 / Hopper SM90）调优 Learner 三类高占比 Triton 核：`_rms_norm_fwd`/`_rms_norm_bwd`（基线 `2.48s`）、`_swiglu_kernel`（基线 `1.88s`）与 `_triton_scene_attn_{fwd,bwd_dq,bwd_dkv}`（基线 `1.99s`），提升 HBM 带宽利用率与 Tensor Core 吞吐，同时保持严格数值等价与 `int64` 大行偏移安全。

关联规格：[specs/gpu-learner-optimization.md](../specs/gpu-learner-optimization.md)

# 现状与修改边界

**独占写入范围**：
- `src/kernels/_triton_learner.py`
- `src/kernels/_triton_cuda.py`
- `tests/kernels/test_learner_fusion.py`
- `tests/kernels/test_torch_scene_attention.py`

**改动要求**：
1. `src/kernels/_triton_learner.py`：
   - 审查 `_rms_norm_tile(width)`、`_rms_norm_fwd` 与 `_rms_norm_bwd`：当前 `D=384` 时 `BLOCK=512, ROWS=1, num_warps=2`，单 CTA 仅处理 1 行；`_rms_norm_bwd` 写死 `programs = min(cdiv(n, rows), 512)` 与 `num_warps=4`。
   - 改为更适合大批量高 SM 架构的 tile 与 warp 策略：例如前向按 `width` 提高 `ROWS`（如 `D <= 512` 用 `ROWS=4` 或 `8`、`num_warps=4`），反向提高 CTA 并发数（结合 `torch.cuda.get_device_properties(device).multi_processor_count` 或放宽上限至 `min(cdiv(n, rows), max(512, sm_count * 4))` 并调优 `ROWS`/`num_warps`），保持 `row.to(tl.int64)` 指针安全与 FP32 归约精度，不引入数值偏差。
2. `src/kernels/_triton_cuda.py`：
   - 审查 `_swiglu_kernel` 与 `_swiglu_config(width, backward)`：当前 `width > 256` 写死 `ROWS=1/2, COLS=1024, warps=8`，发射极大量细碎 CTA 且对 `width=1024` 存在寄存器压力/访存不够饱满。针对大批量 BF16（`width` 常见 `768`/`1024`/`1536`）调优分块（如按 `COLS=256` 或 `512` 配合 `ROWS=4` / `num_warps=4`，保持 128-bit 合并访存与严格两次 BF16 舍入语义：`silu = (gate * sig).to(tl.bfloat16).to(tl.float32)`、`product = (dy * up).to(tl.bfloat16).to(tl.float32)`），保持 `int64` 偏移安全。
   - 审查 `_LEARNER_TILE` 与 `_tiled_forward`/`_tiled_backward`：当前统一写死 `AttentionTile(rows=32, columns=32, warps=4, stages=3)`。为 `sm >= 90` 且 BF16、`head_dim <= 64` 提供自适应 Learner tile（例如 `AttentionTile(rows=64, columns=64, warps=4, stages=3)`），同时保持 `sm < 90` 与 FP32 路径使用安全 tile，并确认 `q_scene`/`k_scene` 的构建（如有 tile 行数依赖！）与 `_LEARNER_TILE.rows` 保持一致（**务必核实 `pack_scene_attention` / `PackedSelfAttention` 中 `q_start` / `k_start` tile 切分是否依赖 `tile.rows`！**）。
   - 注意：仔细核对 `PackedSelfAttention` 在哪里切分 `q_scene`/`q_start`/`k_scene`/`k_start`，确保 tile 尺寸变更时切分与核函数 `BLOCK_M`/`BLOCK_N` 100% 匹配，不遗漏任意 token 或越界。

# 验收条件

- [ ] `_rms_norm_fwd`/`_rms_norm_bwd`、`_swiglu_kernel` 与 `_triton_scene_attn_*` 在任意非 2 次幂宽度（如 `D=384`, `FFN=672/1024`, `head_dim=64`）与变长场景下均通过精确数值测试，且保留 `int64` 大行索引安全。
- [ ] `SceneAttention` 的 `q_scene`/`k_scene` 切分与实际启动的 `BLOCK_M`/`BLOCK_N` 严格一致，无边界漏算或越界。
- [ ] `ruff check`、`ty check` 与 `pytest tests/kernels/` 全部通过（本地 CPU 逻辑单测通过，CUDA 精度与速度在 G4 实测验收）。
