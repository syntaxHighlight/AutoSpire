# GPU Learner 吞吐优化规格（SM120 / H100 通用）

## 问题陈述

在 Colab G4（NVIDIA RTX PRO 6000 Blackwell, SM120, 96 GiB GDDR7）上运行 `L12·D384` 六角色在线训练（`round-3072` 真实场景，48 组 × 4 局 = 192 局，约 `95,032` 决策步/轮，2 轮 PPO）时，稳态吞吐仅 `4,692 dec/s`（`interval = 20.25s`，`update = 18.57s`，`capture = 11.96s`）。整个训练完全受 Learner 端 `update_s` 瓶颈限制。

通过 `autospire bench online --checkpoint /tmp/ckpt_3072 --profile-update --diagnostics` 在 G4 上抓取单轮 `update_trace.json.gz` 并按 CUDA Stream 拆解（Learner Stream `tid=13` 总墙钟 `20.516s`、GPU 核函数 `18.305s`、空转气泡 `2.224s`），暴露出四类高占比且严格数学等价可消除的瓶颈：

1. **MoE 层 `F.grouped_mm` 的 SM80 回退与偏置全量物化（~`4.25s / 20.7%`）**：
   - `src/autospire/torch_model/layers.py` 的 `TransformerLayer.training_residual` 在多角色混合微批中调用 `F.grouped_mm`，在 SM120 上落回 Ampere `cutlass_80` 核（`~2.48s`）而非原生 Blackwell `nvjet_sm120`；
   - 因 `F.grouped_mm` 不支持 bias，每层强制 `torch.cat([b.expand(...)])` 物化十几万行的 `bi_rows`/`bo_rows` 并单独做 `aten::add`（`0.803s`）、反向 `reduce_kernel`（`0.646s`）与 `cat`（`0.332s`），额外消耗大量 HBM 带宽与显存；
   - 每次调用触发 `cudaMemcpyAsync` host 同步等待（`1,296` 次，累计 host 阻塞 `8.588s`）。
   - 此外，Phase A 冻结 Critic 前向在超大 `M`（百万行级）下进入 `triton_linear_swiglu` 小 tile 核，仅 16 次调用就耗时 `0.374s`（`23.4ms/次`）。
2. **Learner 纯带宽 Triton 核未针对大批量高 SM 架构调优（`~6.35s / 31.0%`）**：
   - `_rms_norm_fwd`（`0.994s`）对 `D=384` 使用 `BLOCK=512, ROWS=1, num_warps=2`，单 CTA 仅处理 1 行；`_rms_norm_bwd`（`1.488s`）写死 `programs <= 512, ROWS=1, num_warps=4`；
   - `_swiglu_kernel`（`1.878s`）在 `width > 256` 时写死 `ROWS=1/2, COLS=1024, warps=8`，发射大量小 CTA；
   - `_triton_scene_attn_{fwd,bwd_dq,bwd_dkv}`（`1.994s`）写死 `32×32` 保守 tile（`_LEARNER_TILE = AttentionTile(32, 32, 4, 3)`）。
3. **CPU→GPU 空转气泡（`2.224s / 10.8%`）**：
   - `t = 0.00..0.83s`（`833ms`）：`_compute_update` 在提交 Phase A 的 `_prefetch_critic` 前，先向 `ThreadPoolExecutor` 提交了 3 个重的 Phase B `prepare_training_batch` 任务，导致 Phase A 轻量任务排队阻塞在线程池尾部，GPU 空等；
   - `t = 1.98..2.28s`（`301ms`）：Phase A 结束后，`_RoundCredit.add` 将 `95k × 3` 概率张量 `.tolist()` 转为 Python 嵌套列表，并在纯 Python 循环中逐决策步计算 `state_value`、`macro_step_gae_targets`、`policy_advantages_v2` 与 `CreditDiagnostics`；
   - `_critic_value_report` 在每个 PPO epoch 重复构造 `~95k` 个 Python 20-tuple 并执行 `np.asarray`。

## 解决方案

在**保持训练数学语义、BF16/FP32 舍入行为与检查点/接口完全等价**的前提下，通过三条可并行实施、文件互不冲突的优化主线系统压缩 Learner 端耗时（同时适配 Blackwell SM120 与 H100 SM90）：

1. **MoE 线性层与 Phase A 前向路径优化（`task-017`）**：
   - Learner `training_residual` 在多角色混合微批中默认改走按角色切片的 `_training_ffn`（原生 `F.linear`/`addmm` 命中 `nvjet_sm120` 并融合 bias，消除 `bi_rows`/`bo_rows` 显存物化与 `cutlass_80` 回退；保留 `AUTOSPIRE_LEARNER_GROUPED_MM=1` 开关用于 A/B 对照，同时完全保留 Actor CUDA Graph 推理路径的 `F.grouped_mm`）；
   - `projection_residual` 中对 `triton_linear_swiglu` 增加行数上限门控（`len(ffn_in_tokens) <= 16384`），大批量 Phase A 改走原生 cuBLAS `policy_linear` + `_swiglu`。
2. **Learner Triton 核心算子针对大批量 SM90/SM120 调优（`task-018`）**：
   - 优化 `_rms_norm_fwd` / `_rms_norm_bwd` 的 `ROWS`、warp 配置、SM 并行度与 128-bit 向量化访存；
   - 优化 `_swiglu_kernel` 针对 `D >= 512` 的分块与访存效率（支持按需 `ROWS`/`COLS` 调优）；
   - 为 `_triton_scene_attn_*` 在 `sm >= 90` 且 BF16 `head_dim == 64` 场景启用更大的 tile（如 `64×64`），保留低算力/FP32 回退路径并保持 `int64` 指针偏移安全。
3. **消除 CPU→GPU 流水线空转气泡与重复打包（`task-019`）**：
   - 调整 `_compute_update` 预取调度顺序：优先提交 Phase A `_prefetch_critic`，待 Phase A 在 GPU 上启动后再并行提交 Phase B 的 `prepare_training_batch`；
   - 向量化 `_RoundCredit.add`、`critic_credit` 标量价值/目标/优势计算与 `CreditDiagnostics` 统计（基于 NumPy 数组，避免 `.tolist()` 28.5 万浮点装箱与逐局 `np.fromiter` 重复分配）；
   - 缓存每批 `_critic_value_report` 的 NumPy 元数据数组，避免 PPO 多 epoch 重复构造 Python tuple。

## 调用场景

1. **SC-1（G4 SM120 端到端基准）**：在 Colab G4 上以 `round-3072` 真实检查点运行 `autospire bench online --model /tmp/ckpt_3072/model.json --checkpoint /tmp/ckpt_3072 --training configs/training/rloo-48x4-g4.yaml --rounds 3 --warmup 2 --drain 0 --gpu-telemetry --profile-update --diagnostics --dashboard-storage none`，相比基线（`update=18.57s`, `interval=20.25s`, `4692 dec/s`, `peak_vram_alloc=73.79 GiB`），验证 `update_s`、`interval_s`、吞吐 `dec/s` 与峰值显存的真实变化。
2. **SC-2（数值与行为等价性）**：所有现有单元测试（含 BF16 投影精度、CUDA Graph Actor、Triton Learner 融合核、Scene Attention、Critic Credit、RLOO 多 epoch 行为一致性测试）全部通过，且在 G4 上新增/复核大批量 BF16 前反向数值对齐测试。
3. **SC-3（H100 迁移就绪）**：所有优化不写死 SM120 专有指令，对 SM90（H100）同样生效，且不破坏 Actor CUDA Graph 或检查点兼容性。

## 实现决策

- **文件所有权隔离（支持三路并行）**：
  - `task-017` 独占：`src/autospire/torch_model/layers.py` 及对应层测试；
  - `task-018` 独占：`src/kernels/_triton_learner.py`、`src/kernels/_triton_cuda.py` 及 `tests/kernels/` 测试；
  - `task-019` 独占：`src/autospire/training/critic_credit.py`、`src/autospire/training/credit_diagnostics.py`、`src/autospire/training/rloo.py` 及对应训练/性能测试。
- **不改训练超参数与数学定义**：不改变 `ppoEpochs`、Critic loss 权重或目标公式；仅消除冗余算子、小 tile 与 CPU 串行等待。
- **Actor 路径隔离**：`AUTOSPIRE_CUDA_GROUPED_MM` 继续控制 Actor CUDA Graph 推理；Learner MoE 路径单独受 `AUTOSPIRE_LEARNER_GROUPED_MM`（默认 `"0"`）控制，互不干扰。
- **性能声明纪律**：不在实测前宣称具体加速比；所有加速数据以 G4 `round-3072` 同种子同配置的 A/B benchmark 实测为准。

## 测试与验收

验证入口：
- 本地静态与单测：`uv run --project . ruff check`、`uv run --project . ty check src/`、`uv run --project . python -m pytest -q tests/autospire/test_bf16_projections.py tests/autospire/test_perf_layers.py tests/autospire/test_critic_credit.py tests/autospire/test_credit_diagnostics.py tests/autospire/test_perf_credit.py tests/autospire/test_rloo.py tests/autospire/test_cuda_graph.py tests/kernels/`
- G4 实机验证：在 Colab G4 上运行 `pytest tests/kernels/ tests/autospire/test_bf16_projections.py tests/autospire/test_rloo.py` 与同配置 `round-3072` 3 轮 `autospire bench online --profile-update --diagnostics`，记录前后实测对比。

- [x] 给定多角色混合微批训练，Learner MoE 前反向默认走原生逐角色 `F.linear`/`addmm`，不触发 `bi_rows`/`bo_rows` `cat(expand)` 与 `F.grouped_mm` 回退；Actor CUDA Graph 路径保持不变，BF16 数值与梯度一致（`task-017`，commit `e9279745`，G4 SM120 257/257 CUDA 单测通过）。
- [x] 给定大批量（`M > 16384`）无梯度前向（如 Phase A Critic），`projection_residual` 绕过小 tile `triton_linear_swiglu` 走原生 cuBLAS + `_swiglu`，输出与参考一致（`task-017`，Phase A `_linear_swiglu` 从 `0.374s` 降至 `0.000s`）。
- [x] 给定 BF16 `RMSNorm`、`SwiGLU` 与 `SceneAttention` 在 G4（SM120）大批量前反向，调优后的 Triton 核通过全部数值精度与 `int64` 大行偏移测试，且内核耗时较基线下降（`task-018`，commits `df4f8bfb`/`d8856707`/`d38ee521`：`rms_norm_bwd` 从 `1.488s` 降至 `0.890s`（`-40.2%`）；按 SM120 实测回调了负优化的 `SwiGLU` 切分与 `SceneAttention 64×64`）。
- [x] 给定 192 局 ~95k 决策步的完整轮次，Phase A 预取不再被 Phase B 阻塞、`_RoundCredit` 与 `_critic_value_report` 完成向量化与跨 epoch 缓存，Learner 空转气泡与单轮 `update_s` 较基线显著下降（`task-019`，commit `eac52df8`，Learner `idle_gap` 从 `2.224s` 降至 `1.720s`（`-22.7%`））。
- [x] 在 Colab G4 上完成 `round-3072` 实测 A/B 对比，输出精确的 `update_s`、`interval_s`、`dec/s`、`peak_vram_alloc` 与关键核函数前后对照数据（稳态 `update_s`: `18.57s → 16.86s`（`-9.2%`），`interval_s`: `20.25s → 18.53s`（`-8.5%`），`Throughput`: `4,692.0 → 5,017.7 dec/s`（`+6.9%`））。

## 范围之外

- FP8（`float8_e4m3fn` / `torch._scaled_mm`）线性层训练（涉及数值收敛稳定性验证，留作下一阶段独立实验）；
- 改变 `ppoEpochs` 或跳过 Epoch 2 Critic 更新等非等价算法权衡；
- CPU 评估边界采样窗口锯齿修复（属遥测口径问题，与 GPU 吞吐优化解耦）。

## 补充说明

- 实施就绪状态：**就绪**（已获得用户明确授权：先 `/to-spec` 拆并行工单并 `/implement`，完成后直接在当前 Colab G4 上实测加速比）。
- 基线数据来源：2026-12-25 G4 `/tmp/prof_g4_3072`（commit `87cddd7a`，`round-3072`，`4,692.0 dec/s`，`update=18.57s`，`interval=20.25s`，`peak_vram_alloc=73.79 GiB`）。
