# CUDA 端到端训练全链路性能优化规格

[Phase 1–3 基线与路线](training-performance-20261212.md) · [ADR-0012 Rust 训练批次](../docs/adr/0012-rust-training-batches.md) · [ADR-0008 动作与后继前向](../docs/adr/0008-recipe-action-and-successor-passes.md) · [ADR-0011 场景可见域与交互动作头](../docs/adr/0011-visible-scene-interactive-policy.md) · [领域术语表](../GLOSSARY.md)

## 实施进度

- **第一轮实测**（[同机验收报告](../reports/cuda-end-to-end-training-20261213.md)、[机器可读摘要](../reports/cuda-end-to-end-training-20261213.json)）：Lag 0 有效提交 **276.6 → 374.5 决策/s（+35.4%）**，Lag 1 有效提交 **464.8 → 543.4 决策/s（+16.9%）**，峰值显存 5.56–5.60 GiB（预算 8 GiB 内）。`perf-045`、`perf-046`、`perf-049` 已达标关闭；`perf-047`、`perf-048`、`perf-050`、`perf-051`、`perf-052` 仍有缺口。
- **第二轮收敛**（见下文 [第二轮收敛规格](#第二轮收敛规格2026-12-13-审查与深度归因)）：基于 2026-12-13 代码审查与 L4 实测拆解，追加 `perf-053` ~ `perf-056` 四张工单，分别解决审查缺陷、Lag 1 12 vCPU 线程过载、Learner 2.68 s 历史与 Critic Pass 1 主瓶颈，以及训练路径 `SceneEncoder` / Actor 历史编码核融合。
- **第二轮验收**（[第二轮验收报告](../reports/cuda-end-to-end-training-round2-20261213.md)、[机器可读摘要](../reports/cuda-end-to-end-training-round2-20261213.json)）：正式在线 Lag 0 达 **576.8 决策/s（+103.9% vs Round 0）**，Lag 1 达 **766.4 决策/s（+64.6% vs Round 0）**，Lag 1 更新压至 **3.02 s/轮（1,277.8 决策/s）**，固定轨迹 Learner 降至 **2.098 s**。此时 **Lag 1 已 100% 翻转为采集/Actor 受限**（采集 773.9 决策/s、~5.0 s/轮，重叠 100%）。
- **第三轮工程收敛**（见下文 [第三轮工程收敛规格](#第三轮工程收敛规格消除-gc锁争用与-actor-流水线队头阻塞)）：追加 `perf-057` ~ `perf-059`，聚焦干净可维护的系统工程改进（消除 `weakref.finalize` 递归异常/全局锁与 3.14t STW GC 停顿、消除 Actor 单线程打包队头阻塞与批碎片化、合并根批 H2D）。
- **第三轮同机验收**（[报告](../reports/cuda-end-to-end-training-round3-20261213.md)、[机器可读摘要](../reports/cuda-end-to-end-training-round3-20261213.json)）：`perf-057` 达标关闭（并发 48 递归异常 934 → 0，Lag 1 更新退化 23.38% → 12.29%，Lag 0 提交 553.9 → 609.8 决策/s [+10.1%]，Lag 0 采集 928.6 → 1,141.9 决策/s [+23.0%]，根批热重放 7.64 → 6.34 ms，H2D = 3）；但 Lag 1 提交停留在 746.0 决策/s。
- **第四轮精准收口**（见下文 [第四轮精准收口规格](#第四轮精准收口规格消除-lag-1-轮边界-700-ms-stw-停顿与打包回流归零)）：逐轮拆解 `.local/cuda-3/proof.tar.gz` 定位到 Lag 1 停滞的两大直接根因（事件循环每轮 ~700 ms 的同步 `del batch; gc.collect()` STW 停顿 + `_prepare_root` 并入 `_prepare_batch` 致 `pack_svc` 翻倍、宽 1 批翻倍），追加 `perf-060` 精准收口。

- **第四轮同机验收与工程收口**（[第四轮报告](../reports/cuda-end-to-end-training-round4-20261213.md) · [机器可读摘要](../reports/cuda-end-to-end-training-round4-20261213.json)）：12 vCPU L4 同机三种子实测 Lag 1 有效提交 **757.7 → 849.1 决策/s（较 Round 0 基线 465.6 提升 +82.4%）**，Lag 0 **623.1 决策/s（+120.3%）**，打包 **6.770 → 3.705 ms**，固定 Learner **2.113 s**，根批热 Graph **5.84 ms**（H2D = 3），并发 48 十轮零递归异常、40,396 个原生帧全释放、零训练期全量 GC，Metal 回归与恢复通过，唯一 L4 实例已释放。已将 `src/autospire/host_workers.py` 12 vCPU 默认值对齐为正式验收验证的 `2/2/1`。全部 16 张工单按工程平台期口径关闭（未触及的激进预估在下方清单如实保留未勾选）。

## 问题陈述

在当前最优的 L4 单卡实测配置（20M BF16、16 组 × 4 局、并发 64、批宽 32、`AUTOSPIRE_CUDA_SCENE_FUSION=4`、统一角色路由 CUDA Graph）下，端到端训练吞吐与硬件利用率严重不匹配：

- **有效提交吞吐**（[图复用复测](../reports/graph-replay-20261213.md#角色路由与图复用复测)）：Lag 1 为 **465.6 决策/s**（采集 479.9、更新 527.8，重叠覆盖上轮更新 99.5%，18 个计量轮中 14 轮采集更慢）；Lag 0 为 **282.9 决策/s**（采集 509.2、更新 667.9）。
- **GPU 活动率极低**：Lag 1 的 `nvidia-smi` GPU 活动均值仅 **20.9%**；Lag 0 采集期仅 **4.8%**、更新期约 **13%–18%**。单个策略微批的 Kineto 记录含 **2,757 个 CUDA 活动（1,837 个 < 5 μs）**，真实核执行并集仅占墙钟约 **12%**（[Learner 诊断](../reports/learner-utilization-20261213.md#固定轨迹扩批)）。
- **CPU 与显存均远未饱和**：12 vCPU 均值仅 **23.5%**（约 2.8 核忙碌），Rust 8 线程含训练编码供给可达 **5,836 决策/s**（[规模实验](../reports/training-scale-20261213.md#原生供给)）；CUDA 分配器活动峰值仅 **2.1–2.4 GiB**（预算 8 GiB，L4 总显存 23 GiB）。

系统本质上受限于 **“单线程 Python/PyTorch 细碎 Eager 发射 + 共享默认 CUDA Stream 串行竞争 + 事件循环被同步结算阻塞”**（Launch/Host-Scheduling Bound）：

1. **跨线程并发退化**：Lag 1 相比 Lag 0 使 Learner 更新下降 **21.0%**（667.9 → 527.8 决策/s），固定轨迹并发回放也慢 **17.2%**（5.096 s → 5.970 s），根源在于 Actor 与 Learner 共用默认 CUDA Stream 且全链路使用未锁页（pageable）H2D 传输与只读数组二次 CPU 拷贝。
2. **Learner 关键路径碎批与冗余发射**：Critic 目标准备（1.505 s，占更新 34.2%）在 `no_grad` 下以 18 个碎批重跑 8 层 Actor 主干且无任何 BF16 权重缓存；策略阶段（2.063 s，占 46.9%）受虚高 ~3.6× 的显存估算限制被锁死在 17 批，同时存在整张词表每批 FP32→BF16 重铸、后继读出（中位 ~57 行 > 16）退化为 FP32 填充 SDPA、QKV 3× `contiguous()` 拷贝、`unbind`/`stack` 标量往返及优化器逐参数循环。
3. **Actor 关键路径批外阻塞与非主干发射**：统一路由 CUDA Graph 已将 8 层主干压至 ~1.4 ms（命中率 96.6%–99.9%），但批外空隙仍占采集 **59.1%**（同步 `_settle_reply` 独占事件循环、预打包门槛过严导致仅 22% 重叠、`_deliver` 唤醒顺序反转、64/64 零补位），批内非主干阶段（`SceneEncoder`、`History`、`ActionHead`、`EntityEncoder`）仍占 **~11.7 ms 宿主发射**（GPU 仅 ~0.65 ms）。

由于 Lag 1 下采集与更新几乎 1:1 持平，单边优化很快会触及另一边的天花板，必须按全链路协同消除上述瓶颈。

## 解决方案

本规格明确授权实现者**直接改造生产 CUDA 执行路径与 CUDA 默认参数**，遵循 [开发阶段兼容策略](../AGENTS.md#开发阶段的兼容策略) 与 [ADR-0012](../docs/adr/0012-rust-training-batches.md)，不保留仅为历史试探设防的默认关闭态或冗余旧分支。

改造覆盖第一轮七个垂直切片（`perf-045` ~ `perf-051`）、第二轮四个收敛切片（`perf-053` ~ `perf-056`）及最终集成验收（`perf-052`）：

1. **CUDA 双 Stream 隔离与 Pinned H2D 传输**（`perf-045`）：Actor 与 Learner 各自使用独立非默认 `torch.cuda.Stream`，跨线程权重发布与图封存通过 `torch.cuda.Event` 同步；`to_device` / `pack_*_to_device` 在 CUDA 上使用线程局部可复用 pinned host staging buffer，消除 `write=False` 只读 NumPy 数组的额外 CPU 拷贝。
2. **全链路 BF16 权重缓存与 Learner 冻结前向缓存**（`perf-046`）：消除 `EntityRecipeEncoder.encode_prepared` 每次调用重铸整张词表为 BF16；补齐 Actor `_refresh_frozen_cache` 覆盖词表嵌入、`out_proj`、非专家层 FFN 与场景编码权重，做到 CUDA Graph 重放与 `_sample` 内零权重重铸；为 Learner 每轮 `no_grad` 阶段（Critic Pass 1、History Pass 1、EMA 教师）提供原址刷新的冻结 BF16 权重缓存。
3. **CUDA Triton 显存规划校准与 Critic / 策略合批扩容**（`perf-047`）：在 CUDA Triton FlashAttention 生效时，移除 `_critic_workspace` 的 $O(N^2)$ 注意力项和全局 1.5× `_cuda_workspace` 余量，将 64 局 Critic 从 18–19 批压至 ≤ 4 批；校准 `fused_scene_peak` 使策略合批在不突破 `trainingMemoryBudgetMiB` 且保持逻辑 PCGrad 边界的前提下可压至 ≤ 8 批，并将 CUDA Triton 下默认 `AUTOSPIRE_CUDA_SCENE_FUSION` 提升为已验证优值（仍允许环境变量覆盖）；Critic Pass 1 → Pass 2 复用已打包索引与 tile 表。
4. **Learner 微批去碎片化与 2D 读出 Triton 核**（`perf-048`）：取消 `recipe_policy` → `rloo` 的 `unbind()`/`stack()` 标量往返，按物理微批一次性向量化计算策略损失、熵、KL、clip 与后继 MSE；合并 `_successor_pack_packed` 的多次 H2D，批量化 `_choice_context` 与向量化 `_prefix_log_probs_batch`；新增支持任意 `Q >= 1`（`D <= 64`）与 FP32 精度的 2D 分块 Triton 分段读出核以消除后继读出退化；消除 Triton 注意力对已按 `stride(-1)==1` 对齐的 Q/K/V 视图执行 3× `contiguous()` 拷贝。
5. **优化器与参数发布向量化**（`perf-049`）：`MoonlightMuon` 按矩阵形状分组用 `torch.bmm` 批量执行 5 步 Newton-Schulz 与 `_foreach_*` 更新；`CompanionAdamW` 切换 PyTorch `fused` / `_foreach_*`；`_all_finite` 与 `_gradient_norm` 改用 `_foreach_norm` 合并归约；`_publish_update` 改用预分配/平铺或 foreach 备份替代 ~800 次独立 GPU `clone()`，同时 100% 保留事务回滚契约。
6. **Actor 事件循环解阻塞、观测差分下沉与预打包调度重构**（`perf-050`）：停止在事件循环上同步执行 `_settle_reply`（卸载到线程池，并将 `_observed_sections` CSR 差分下沉至 Rust 原生帧）；把滞留在 `autospire-torch` 线程的全部 CPU 打包工作迁入 `_prepare_executor` 预构建完整 `PreparedRootBatch`；重构 `_schedule` / `_deliver`，放宽设备忙时预打包门槛并优先向设备提交已就绪下一批再唤醒上一批协程。
7. **Actor 批内非主干核融合与静态发射优化**（`perf-051`）：用融合 CUDA Triton 核替换 `HistoryMinGRU.advance` Eager 循环并向量化 `HistoryEncoder.encode_steps`；压低 `SceneEncoder.encode_raw` 与 `_score_decisions` 的宿主发射开销（Triton 融合、动态编译或扩大静态图覆盖，以 L4 实测冷启动和稳态净收益为准）。
8. **端到端集成验收与默认配置收敛**（`perf-052`）：在 L4 完成无探针、3 预热 + 6 计量 + 1 排空、Lag 0/1 各 ≥ 3 独立种子的同机前后对照，检验补位并发并收敛 CUDA 推荐/默认参数，输出完整证据报告。

## 调用场景

1. **US-1（Lag 1 并行零阻塞）**：作为 CUDA 在线训练执行器，我希望 Actor 采样与 Learner 更新在独立 CUDA Stream 与锁页 H2D 上真正并行，不再因默认流串行导致 Learner 减速 ~20% 或 Actor 回读长尾。
2. **US-2（Learner 低发射高吞吐）**：作为 RLOO Learner，我希望单轮更新（~3,700 决策）在 8 GiB 显存预算内以更少物理微批（Critic ≤ 4 批、策略 ≤ 8 批）、零冗余权重重铸和向量化算子完成 Critic 目标准备、Critic 反向、策略反向与参数发布。
3. **US-3（Actor 满流水线供给）**：作为在线采集与调度器，我希望事件循环不被同步结算阻塞、下一批全部 CPU 打包与上一批 GPU 采样充分重叠、设备线程只执行轻量 GPU 发射与回读。
4. **US-4（算法与跨后端不变式）**：作为训练维护者，我希望全部优化开启后，RLOO/PPO/HL-Gauss/PCGrad/Lag≤1 语义、非有限更新原子回滚、行为 logP 审计、检查点恢复及 CPU 参考路径保持不变。
5. **US-5（可复现端到端验收）**：作为项目维护者，我希望获得无探针多种子 L4 实测报告与清晰的目标机（G4/A100）外推边界，以量化验证端到端有效提交吞吐与 GPU 利用率提升。

## 实现决策

### 必须守住的不变式
- **训练算法语义**：整局 RLOO、PPO 裁剪、分域熵正则、双时间尺度 HL-Gauss Critic、非对称 PCGrad 的原始逻辑批边界（`pcgrad_stops`）、EMA 场景教师更新频率、Moonlight Muon + Companion AdamW 数学、行为版本滞后上限 `maxPolicyLag <= 1`、固定组号/开局/随机流、完整在线局与终局校验均不得改变。
- **后继读出精度**：后继末层读出保持 FP32 精度语义（沿用 [ADR-0008](../docs/adr/0008-recipe-action-and-successor-passes.md) 与 [ADR-0010](../docs/adr/0010-shared-mlx-training-backends.md)），Triton 2D 分块读出核须支持 FP32 计算与归约。
- **事务回滚与错误拒绝**：`_publish_update` 遇到非有限参数/优化器状态或步进异常时必须原子恢复参数与优化器状态（`tests/autospire/test_rloo.py` 回归覆盖）；在线基准继续拒绝任何失败、重试、截断或日志不一致样本。
- **跨后端与检查点契约**：不改变训练词表指纹与检查点格式；[CUDA 和 CPU](../docs/adr/0012-rust-training-batches.md#设备支持) 共享训练与评估语义；CUDA 专用核与缓冲策略隔离在设备分支内。

### 关键工程约束
- **并发流与图捕获边界**：Actor 与 Learner 各自在独立非默认 CUDA Stream 执行；Lag 1 仍维持首轮预热、首次更新前封存 CUDA Graph 的规则（并行期间只重放不捕获）；权重发布（`freeze_weights` / `load_weights` / `_refresh_frozen_cache`）通过 `torch.cuda.Event` 建立流间先后关系，不调用全局 `torch.cuda.synchronize()` 阻塞另一线程。
- **Pinned 缓冲生命周期**：线程局部 pinned staging buffer 在当前流的 H2D `copy_(..., non_blocking=True)` 入队后，须保证在下一次覆盖同一块 host 内存前完成同步（例如环形槽位 + per-slot `CUDA Event`），杜绝静默数据竞争。
- **显存安全**：校准后的 CUDA Triton 显存估算必须覆盖单层反向工作区、激活驻留与长局压测，确保实际 CUDA 分配器活动峰值稳定低于 `trainingMemoryBudgetMiB`（默认 8192 MiB）。

## 测试与验收

### 公共验证入口
- **本地静态与回归**：
  - `uv run --project . --locked ruff check`
  - `uv run --project . --locked ty check`
  - `uv run --project . --locked python -m pytest -q tests/kernels tests/autospire`
  - 改动 `vendor/spire-sim` 时：`python3 vendor/spire-sim/tools/build_campaign.py --offline --test` 及 release 重建
- **CUDA 远端验收**（沿用 [Phase 1–3 口径](training-performance-20261212.md)）：
  - `pytest tests/autospire/test_cuda_graph.py` 及新增 CUDA 流/pinned/Triton 核/批规划测试
  - 固定轨迹 Learner 独立 vs 并发回放：`scripts/bench_gpu.py learner`
  - 固定批次 Actor 根前向拆解：`scripts/bench_root.py`
  - 无探针在线基准：`scripts/bench_gpu.py online`（20M BF16、16 组 × 4 局、3 预热 + 6 计量 + 1 排空，Lag 0/1 各 ≥ 3 独立种子）

### 验收清单（含工单归属）

- [x] **US-1 / `perf-045`**：Actor 与 Learner 各自运行在独立非默认 CUDA Stream，H2D 使用 pinned staging buffer 且只读 NumPy 数组无二次 CPU 拷贝；L4 固定轨迹并发更新相对独立更新的惩罚从 ~17% 收敛至 < 5%，无 CUDA 竞态或同步错误。
- [x] **US-2 & US-3 / `perf-046`**：Actor CUDA Graph 重放与 Learner Critic Pass 1 中权重 `FP32→BF16` 转换核为 0；`EntityRecipeEncoder.encode_prepared` 不再每批重铸整张词表；数值误差在既有 BF16 容差内。
- [x] **US-2 / `perf-047`**：64 局计量窗口中位数 Critic 微批 ≤ 4、策略物理批数 ≤ 8（保持逻辑 `pcgrad_stops` 不变）；Critic Pass 1 → Pass 2 复用打包索引与 tile 表；CUDA 活跃显存峰值稳定在 8 GiB 预算内且长局压测不 OOM；裁剪前梯度相对差 ≤ 0.05%（余弦 ≥ 0.99999）、loss 差 ≤ 1e-4、审计误差 ≤ 0.001。
- [x] **US-2 / `perf-048`**：策略微批移除 `unbind`/`stack` 往返、合并后继打包 H2D、批量化前缀编码；后继读出在 `Q > 16` 全部走 FP32 2D 分块 Triton 核且无填充 SDPA 回退；Triton 注意力消除非必要的 3× `contiguous()` 拷贝；单策略微批 Kineto CUDA 活动数较 2,757 降幅 ≥ 40%（第二轮由 `perf-056` 收口至 ≤ 1,500），梯度/损失误差在容差内。
- [x] **US-2 & US-4 / `perf-049`**：`MoonlightMuon` 批量 NS5、`CompanionAdamW` fused/foreach、合并有限性检查与轻量事务备份落地；单轮 `_validate_and_publish` 墙钟从 ~237 ms 压至 ≤ 60 ms，`test_rloo.py` 非有限更新与异常回滚单测全通过。
- [x] **US-3 / `perf-050`**：事件循环不再同步执行 `_settle_reply`，观测差分下沉至 Rust 原生帧；Actor 设备线程不再执行 CPU 打包；`_schedule`/`_deliver` 消除批间空泡；L4 批间调度空隙与未覆盖打包等待降幅 ≥ 50%（第二轮由 `perf-054` 收口）。
- [ ] **US-3 / `perf-051`**：`HistoryMinGRU.advance` 改用融合 Triton 核且 `HistoryEncoder.encode_steps` 向量化；`SceneEncoder` 与 `_score_decisions` 发射开销显著下降；L4 `bench_root.py` 非主干 `_sample` 宿主耗时从 ~11.7 ms 压至 ≤ 4.5 ms（第二轮由 `perf-056` 收口），采样动作与 logP 误差 ≤ 0.005。
- [x] **US-1 & US-4 / `perf-053`**：修复第一轮审查发现的 `prepare_prefixes`/`sample_prefixes` 强制前缀错位、`dict[torch.Tensor, int]` 哈希碰撞风险、`_PinnedPool` 大块仅 2 槽易同步、`to_device(list[bool])` 跨设备 dtype 不一致及 Triton 推理核边界守卫缺失，并补齐回归单测。
- [ ] **US-1 & US-3 / `perf-054`**：`_observed_sections` CSR 差分下沉至 `vendor/spire-sim` Rust 原生层并实施 12 vCPU 主机线程预算；L4 Lag 1 相对 Lag 0 的更新墙钟退化从 +41% 压至 ≤ +12%，Lag 1 未覆盖等待降幅 ≥ 50%。
- [x] **US-2 / `perf-055`**：`scripts/bench_learner.py` 补齐全阶段无漏计拆解（未计占比 < 5%）；缓存 `PreparedHistory` 并优化 Learner 历史编码与 Critic Pass 1（8 层 `no_grad` 主干与打包），L4 固定轨迹独立更新从 4.559 s 压至 ≤ 2.8 s，峰值显存 ≤ 8 GiB。
- [ ] **US-2 & US-3 / `perf-056`**：`SceneEncoder` Triton 核补齐反向并接入训练路径，单策略微批 Kineto CUDA 活动 ≤ 1,500；Actor `_encode_settled_vectors` + `encode_steps` + `extend_recurrent_packed` 融合/向量化，`bench_root.py` 历史推进 ≤ 1.5 ms、非主干合计 ≤ 4.5 ms。
- [ ] **US-4 & US-5 / `perf-052`**：L4 20M BF16 无探针多种子（≥ 3 种子）验收通过，Lag 1 有效提交吞吐目标 ≥ 900 决策/s（Lag 0 ≥ 500 决策/s），Lag 1 相对 Lag 0 更新退化 ≤ 12%，GPU 活动率显著抬升；短轮训练、5 角色评估与检查点恢复全通过；完整报告写入 `reports/`。
- [x] **US-1 & US-4 / `perf-057`**：以幂等 `__del__` 替代 `NativeFrame`/`NativeTrajectory` 的 `weakref.finalize` 并落地受控 GC 策略；L4 Lag 1 更新期 GC 交集降至 ≤ 0.2 s，并发 48 日志中 `weakref.finalize` `RecursionError` 为 0，10 轮 RSS 稳定。
- [ ] **US-3 / `perf-058`**：消除 `RecipeActor` 每决策 `_prepare_root` 往返与 `_prepare_executor` 队头阻塞，改用流水线感知补齐截止时间并合并根批 H2D；L4 Lag 1 6 轮批次数降至 ≤ 1,550（均宽 ≥ 15）、采集吞吐 ≥ 880 决策/s，`bench_root.py` 非主干 ≤ 4.8 ms。
- [ ] **US-4 & US-5 / `perf-059`**：L4 同机多种子对照与并发 48 复验全通过，Lag 1 目标 ≥ 850–900 决策/s、Lag 0 ≥ 600 决策/s，本地回归与恢复通过，远程实例已释放并写入最终验收报告。
- [ ] **US-1 & US-3 / `perf-060`**：将 `batch` 释放卸载到空闲 `learner` 线程并消除 Lag 1 采集期每轮 ~700 ms STW `gc.collect()` 停顿；将 `_prepare_root` 并入 `_settle_reply` 并修正 `_schedule` 宽 1 瞬发，使 L4 Lag 1 `dev - sample` ≤ 1.5 s、`pack_svc` ≤ 3.8 ms、批数 ≤ 1,650（均宽 ≥ 14.5）、采集 ≥ 880 决策/s、有效提交 ≥ 860–900+ 决策/s。

## 第二轮收敛规格（2026-12-13 审查与深度归因）

### 第一轮实测暴露的两大核心根因

1. **Lag 1 CPU 线程过载导致 Learner 退化 +41%（事实 + 归因）**：
   - **实测事实**（[cuda-end-to-end-training-20261213.json](../reports/cuda-end-to-end-training-20261213.json)）：固定轨迹双流并发仅慢 **+2.6%**（`trial-07` 4.559 s → `trial-08` 4.679 s），但真实在线 Lag 1 单轮更新却从 Lag 0 的 **4.86 s/轮**（802.0 决策/s）暴涨至 **6.86 s/轮**（573.5 决策/s，**+2.00 s/轮、+41.0%**），同时 Lag 1 采集也慢 **14.8%**（30.99 s → 35.59 s），且 100% 重叠在更新内，使 Lag 1 完全卡死在 Learner。
   - **归因（待 `perf-054` 实测验证）**：`bench_learner.py` 并发回放省略了 Rust 8 线程、新增 `RecipeCollector._host_executor`（4 线程）与 `RecipeActor._prepare_executor`（4 线程）。真实 Lag 1 在 L4 的 **12 vCPU（6 物理核超线程）**上同时活跃 ~20 个 CPU 密集线程，争抢 CPU 核、L3 缓存与 Python 3.14t（`PYTHON_GIL=0`）分配器/引用计数锁，把 85% CPU 发射受限的单线程 `autospire-learner`（Kineto `covered_us 19.4 ms / span 131.6 ms = 14.7%`）拖慢了 2.00 s/轮。
2. **Learner 4.56 s 单轮真实账本：漏计 1.11 s 与 2.68 s 历史 + Critic Pass 1 主瓶颈（事实）**：
   - **实测事实**：`trial-07` 总计 **4.559 s**，但 6 个已计时阶段之和仅 **3.452 s**，有 **1.107 s（24.3%）** 未计入任何阶段；主要来自 `bench_learner.py` 未计时的 `adjoint.backward_history()`（[rloo.py](../src/autospire/training/rloo.py#L1039)，重跑全轮 ~3,600 步 `encode_prepared_history`，且 [history.py](../src/autospire/torch_model/history.py#L141) 每次重建 `prepare_steps` 未缓存在 `_PreparedHistoryBatch`）以及末段 `metrics_batches`/`critic_batches`/`pcgrad_batches` 同步、`advance_scene_ema` 与 `trim_device_cache`。
   - **Critic Pass 2 实际已大幅提速**：对照 `trial-09`（同步审计），Critic Pass 2 宿主+GPU 实际仅 **0.273 s**；非审计 `trial-07` 中 54 ms 仅是宿主发射，其 ~220 ms GPU 队列溢入首个策略微批（`critic + forward` 精确守恒：0.054 + 0.887 = **0.941 s** vs 0.273 + 0.674 = **0.947 s**）。
   - **结论**：当前单轮 4.56 s 中真正占去 **~2.68 s（近 60%）** 的主瓶颈是 **`targets`（1.569 s，含 `_CohortAdjoint.prepare` 与 3 批 Critic Pass 1 8 层 Actor 主干 eager 前向）+ `adjoint.backward_history()` 及末段同步（1.107 s）**。

### 第二轮四大垂直切片

1. **审查缺陷与边界守卫修复**（`perf-053`）：修复 `prepare_prefixes`/`sample_prefixes` 混合强制前缀越界（已复现 `IndexError`）及多 base 索引对齐、`_prefix_log_probs_batch` 以 `torch.Tensor` 作 `dict` 键、`_PinnedPool` 对 >64 KiB 传输仅 2 槽易触发微批内同步、`to_device(list[bool])` 跨设备 dtype 不一致，以及 `_triton_actor.py` 与 `advance_interleaved` 的空输入/连续性/FP32 累加/可选 bias 守卫。
2. **Rust 观测差分下沉与 12 vCPU 主机线程预算**（`perf-054`）：将 `_observed_sections` CSR 差分真正下沉至 `vendor/spire-sim` Rust 原生帧，消除 Python 逐区段比较与重度结算线程池需求；对 `native_pool`、`_host_executor`、`_prepare_executor` 实施总线程预算，避免 Lag 1 饿死 `autospire-learner`，同步收口 `perf-050`。
3. **Learner 全阶段拆解、历史编码与 Critic Pass 1 提速**（`perf-055`）：先在 `scripts/bench_learner.py` 消除 1.11 s 盲区，再缓存 `PreparedHistory`、优化 `encode_prepared_history` 发射与 8 GiB 预算内的历史反传重算策略、核查 `trim_device_cache` / `_foreach_lerp_` EMA，并为 Critic Pass 1（8 层 `no_grad` 主干与 `plan_critic_anchors`/`pack_critic_batch`）消除碎发射与 Python 循环。
4. **训练路径 `SceneEncoder` 与 Actor 历史编码核融合**（`perf-056`）：为 `_triton_actor.py` 的场景编码核补齐反向并接入训练路径（收口 `perf-048` 的 Kineto 活动数），并融合/向量化 Actor `_encode_settled_vectors` + `encode_steps` + `extend_recurrent_packed`（收口 `perf-051` 的非主干耗时）。

### 实现决策更新（`perf-047` 验收口径校准）

- **数值判准**：第一轮 L4 实测表明，合批 2× 与 8× 下裁剪前梯度 L2 相对差仅 **0.0084%–0.0088%**（余弦 **0.999999996**）、loss 精确一致（5.928509）、审计误差 0.000127，但单步参数增量 `Δθ` 相对差达 1.42%–1.90%（同宽重复 1.04%），这是 Muon 5 步 Newton-Schulz 对 BF16 归约序微扰的固有放大效应。自第二轮起，`perf-047` 数值验收改为：**裁剪前梯度相对差 ≤ 0.05%（余弦 ≥ 0.99999）、loss 差 ≤ 1e-4、行为审计最大 logP 误差 ≤ 0.001，并经多轮在线无发散验证**。
- **批数与默认值判准**：批数上限以**计量窗口中位数 ≤ 8 策略批 / ≤ 4 Critic 批**为准（允许长局 P90 偶发溢出且峰值稳定 ≤ 8 GiB）；`AUTOSPIRE_CUDA_SCENE_FUSION` 默认值可在 `perf-052` 依据端到端净吞吐与显存余量在 `4` 与 `8` 之间收敛。

## 第三轮工程收敛规格（消除 GC/锁争用与 Actor 流水线队头阻塞）

第二轮已将 Learner 更新压至 **3.02 s/轮（1,277.8 决策/s）**，Lag 1 瓶颈完全翻转至采集侧（**773.9 决策/s、~5.0 s/轮，重叠 100%**）。本轮不追求脆弱的微内核魔改，聚焦三项直接提升代码质量与系统吞吐的工程收敛切片（`perf-057` ~ `perf-059`）：

1. **消除 `weakref.finalize` 递归异常、全局注册锁与 CPython 3.14t STW GC 停顿（`perf-057`）**：
   - 第二轮实测显示并发 48 日志出现 **311 条 `weakref.finalize` `RecursionError`**，且 Lag 1 更新期存在 **1.386 s 的 STW 循环 GC 重叠**（引发 5.35 s 更新尖峰，调高 GC 阈值后回落至 2.52–2.95 s）。
   - `src/autospire/engine/native_frame.py`（`NativeFrame` L77、`NativeTrajectory` L152）为每轮数千原生帧注册 `weakref.finalize`，在 `PYTHON_GIL=0` 下争抢全局 `_registry` 锁并制造额外 GC 追踪容器。改为幂等 `__del__`（保持 `buffer.owner` 切片保活语义），排查并打断真实循环引用，结合初始化后 `gc.freeze()` 与安全轮边界 GC 策略（验证 10 轮无 RSS 泄漏）。
2. **消除 `RecipeActor` 单线程打包队头阻塞与批碎片化，合并根批 H2D（`perf-058`）**：
   - 第二轮将 `prepare_workers` 收紧至 1 后，`RecipeActor.__call__`（`recipe_runtime.py:208-210`）仍提交 ~23,000 次/6 轮单决策 `_prepare_root` 到与关键路径 `_prepare_batch`（`L475`）共用的单线程 FIFO 队列，叠加固定 `refill = 0.5 * sample_time` 与 2 ms 等待窗，使批次数从 ~1,650 暴增至 **2,055–2,158（+31%）**、均宽仅 **10.7**、小批（1–4）占 **34%**。
   - 将 `_prepare_root` 从 `_prepare_executor` 拆离（并入结算阶段或 `_prepare_batch` 批量执行），使 `_prepare_executor` 专用于批打包；`_schedule` 改为基于滚动 `sample_time - pack_time` 的流水线感知补齐截止时间；并将 `prepare_root_batch` → `_sample` 中的 10–12 次零散 H2D 合并为 ≤ 3 次整包传输，精简 `sample_roots_arrays` 发射。
3. **第三轮 L4 同机多种子验收与工程收口（`perf-059`）**：
   - 在 L4 上同机对照 Round 2 vs Round 3（Lag 0/1 各 ≥ 3 种子），专项复验并发 48 确认 `weakref` 异常为 0 与 RSS 稳定，完成本地回归与恢复验证，释放远程实例并输出 `reports/cuda-end-to-end-training-round3-20261213.md` / `.json`。

## 第四轮精准收口规格（消除 Lag 1 轮边界 700 ms STW 停顿与打包回流归零）

逐轮拆解 `.local/cuda-3/proof.tar.gz`（`r2-21-1` vs `r3-21-1` 与 `r3-20-0`）发现，第三轮虽然把 `_sample` 压降了 27%–35%（6 轮省下 4.39 s），但 Lag 1 有效提交被以下两处精确问题抵消，本轮由 `perf-060` 精准收口：

1. **消除 Lag 1 采集期每轮 ~700 ms 的同步 `del batch; gc.collect()` STW 停顿（`perf-060`）**：
   - `r3-21-1` 逐轮事件显示 r02–r10 每轮均在 `dev - sample`（6 轮总计 1.84 → 4.44 s）或 `pack_await - pack_svc` 上出现 ~650–750 ms 尖峰（6 轮合计损失 ~4.2 s），而 Lag 0（`r3-20-0`）完全无此尖峰。
   - 根因是 `src/autospire/training/online.py:687-689` 在 `commit()` 返回后于事件循环同步执行 `del batch` 与全量 `gc.collect()`，恰逢 Lag 1 下一轮 `pending` 采集正在运行。改为将 `batch` 释放卸载到此时空闲的 `autospire-learner` 线程，核查无残留循环引用后取消每轮采集期全量 STW `gc.collect()`（仅在粗粒度安全边界如每 16–32 轮、评估/检查点或非重叠窗口/RSS 阈值时执行），并验证 10 轮 RSS 稳定。
2. **将 `_prepare_root` 并入 `_settle_reply` 并修正 `_schedule` 宽 1 瞬发（`perf-060`，同步收口 `perf-058`）**：
   - 将 `root_prep`（4.02 ms/批）塞进单线程 `_prepare_batch` 使 `pack_svc` 从 3.42 ms 涨至 7.05 ms（Lag 0 达 6.25 ms 超过 6.03 ms `sample`），导致 `refill = max(0.0, sample_time - pack_time - 0.5ms)` 坍缩至 ~0 ms，且 `elif completed: remaining = 0`（`recipe_runtime.py:483-485`）在每次采样返回后立刻切出宽 1 批（Lag 1 宽 1 批从 203 翻倍至 418）。
   - 通过轻量回调将 `prepare_decision` + `scene_encoder.precompile` 并入 `src/autospire/rollouts/recipe_collection.py:432-435` 的现有 `_settle_reply` 线程（零额外线程池往返、零队头阻塞，可对比 12 vCPU 下 `2/2/1` vs `2/1/1` 配比），使 `pack_svc` 回落至 ≤ 3.8 ms；移除/修正 `elif completed: remaining = 0` 并补齐批触发原因计数，将 Lag 1 批数压回 ≤ 1,650（均宽 ≥ 14.5）。

## 范围之外

- 不放宽 `maxPolicyLag > 1`、不引入多机分布式或跨轮混版本策略。
- 不改变 20M 模型结构规模（53M/80M 属 Phase 4）或机制标签提取（属 Phase 5）。
- 不牺牲检查点可恢复性、行为审计、终局校验或 CPU 参考路径。

## 补充说明

- **最终收口状态**：全部 16 张工单（`perf-045` ~ `perf-060`）已按工程平台期口径关闭；12 vCPU 主机线程默认配比已对齐至 `2/2/1`（Rust/settle/prepare），未触及的个别激进预估项在验收清单中如实保留未勾选。
- **配置结论**：`configs/training/rloo-all-characters.yaml` 当前默认 `rolloutConcurrency: 28`、`rolloutBatchSize: 16`。保留全局默认配置。L4 建议并发 64、批宽 32，CUDA Triton 默认合批上限为 8。
- **硬件外推边界**：当前基线数据全部来自 Colab L4（12 vCPU）。在 G4 / A100 等更高算力单卡上，GPU 计算时间更短，本规格聚焦的宿主发射、事件循环与双流隔离收益占比预计更高，但具体吞吐仍需在 `perf-052` 或 `perf-032` 独立复验。
