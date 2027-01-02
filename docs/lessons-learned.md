# 关键问题与工程教训（Lessons Learned）

本文沉淀 AutoSpire 从 V1 演进至 V8 过程中已验证的工程教训、实测反例与架构取舍，避免后续迭代重复踩坑。配套设计详见 [架构总览](architecture.md) 与 [训练与运维指南](training-guide.md)。

---

## 1. 游戏规则与模拟器边界

- **训练主线用进程内 Rust，C# 仅保留薄宿主桥接**（[ADR-0001](adr/0001-rust-sim-and-thin-csharp-bridge.md)）：早期通过外部 `sts2-cli`（~79.5k LOC C# + Protobuf）采集时，单 lane 在线归因仅 `101.95 dec/s`（含启动 `8.64 dec/s`），其中引擎与 IPC 占 `89.0 / 107.9 ms`（82.5%）。主线切换为进程内 Rust `vendor/spire-sim` 后彻底消除 IPC 与 `.NET` 依赖；C# 仅以零 NuGet、零 Protobuf 的薄胶水层保留在 [`tools/sts2-bridge/`](../tools/sts2-bridge/README.md)，负责原生 `sts2.dll` 静态目录提取、无头对拍与实机观战（`Sts2Bridge.LiveMod`）。
- **动态数值不在静态元数据表里**：STS2 许多卡牌、遗物与怪物的有效数值在 `sts2.dll` 的 C# 构造函数与属性中动态计算，静态解析元数据易遗漏或失真。版本升级必须加载真实 `sts2.dll` 导出静态目录，并与 Rust 模拟器逐项对拍。
- **原生边界竞态与隐含语义**：
  - `VoidForm` 等机制可能在原生 `Phase.Play` 仍可读时提前触发回合结束；判定决策边界必须联合检查行动侧、回合结束状态与可执行选择，不可单看 phase。
  - **多选顺序语义**：手牌多选与 `Dredge` 等战斗牌堆网格多选保序（同牌不同提交顺序触发不同原生结算），而纯集合选择按成员编码，不可一概视作无序集合或盲目合并同定义实例。
  - `MapPointType.Unknown` 表示“已知问号房”而非隐藏掩码；翼靴等非邻接可达性须以显式边表达。
  - **A10 双 Boss 与生命周期**：A10 第三幕两次 Boss 胜利须分别计分，击败第一位后再战败仍保留首胜；`Meat on the Bone` 等遗物状态在胜利回血与生命变化时有精确刷新边界，不可近似替代。
- **跨修订实体连续性**：战斗中手牌、牌堆与候选的实例键仅在当前决策有效；一旦公开可见性中断（如洗牌或离开可见区），连续性即中断，严禁按名字或槽位强行跨步对齐。

---

## 2. 模型、表示与强化学习

- **跨房间状态由引擎发布**（[ADR-0002](adr/0002-stateless-markov-recipe-policy.md)）。策略直接读取确定性的公开运行状态，省去跨步缓存与时序对齐。按 [ADR-0007](adr/0007-direct-pile-groups.md)，运行记忆使用四条结构化记录，各字段独立编码，牌堆分组直接进入主干。
- **实长打包布局远优于固定槽位**：早期固定槽位原型在样本上仅占 `18.62%` 有效槽，稠密注意力位置对数量是实长布局的 **`23.75×`**。现行变长打包 + 配方驱动结构彻底消除了无效填充。
- **单一权威源（Rust SSOT）**：词表索引、字段变换、实体行配方、动作路由与场景布局统一由 Rust 生成并只读借给 Python，避免双端推算错位与重复 JSON 解析；实机推理路径（`encode_public_frame`）同样复用 Rust 词表。
- **词表不变量是跨版本续训的生命线**：在线检查点强依赖实体词表大小（现行 `v0.115.0` 为 `table_size == 4799`，历史 `v0.114.0` 为 `4302`）与 `critic_move_count == 330` 等形状。游戏版本升级时，仅更新数值/机制实现而保持既有词表 ID 稳定（或经 `vocab_migration` 显式重映射），才能支持长跑实验无缝续训。
- **检查点校验与词表迁移**使用显式版本号（现行 **`autospire-checkpoint-v10`**，启用 EMA 时同步校验 `ema_model.pt`）与张量形状、dtype、有限值校验；跨代历史权重不做兼容探测，而同代跨 STS2 补丁词表变动通过统一 `vocab_migration` 重映射权重与优化器状态。仅可加载的现行教师能导出 `autospire-bootstrap-v2` 语料。
- **V7 双时间尺度信用分配与防死锁演进**（[ADR-0009](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md)）：历史上 V5 `1/√L` 逆局长加权与单战斗截断 GAE 曾在低胜率 A10 导致 Critic 低估归零并切断跨战斗信用；V6 单尺度 400 步 $\lambda=0.99$ 又使一层选牌信用衰减至 $0.018$，且 `logitSoftcap=24` + Shannon 熵导致尾部核心牌永久灭绝。V7/V8 通过双时间尺度 SMDP GAE（战斗不截断 $\lambda=0.99$ + 战略子序列 $\lambda_M=0.97$）、组内去中心化分场景 `softcap`、静态截断尾屏障 `L_tail` 与 $\mu/\nu/\pi_\theta$ 解耦自适应 KL（隔离 `D_lag` 与 `D_update`）从数学根源消除了上述退化。
- **V8 定宽规整化输入与全稠密算子栈**（[ADR-0010](adr/0010-v8-structured-fixed-width-architecture.md)）：早期变长 CSR `DualEmbeddingBag`、`SceneEncoder` GNN（FP32 原子加）、`sceneExperts` 全局重排与稀疏 `CrossActionAttention` 带来了高昂的定制核与搬运摩擦。V8 在 Rust `v8_pack.rs` 直接编译定宽 `32+32` Token 槽与 `[B, K_max]` 矩形动作、前移叶折叠（Token 编码行数约 `-43%`）并停发无用 `TargetDamage` preview 实体/边、用 `StructuredTokenEncoder` + 4 槽 `owner_tag` 绑定替代 GNN、用标准 SDPA 稠密分层 `ActionHead` 替代稀疏动作头、彻底移除 `sceneExperts`（全 12 层 `[A-L]` 角色 MoE + 无偏置 2 矩阵 `ReLU²` FFN），并将 2 层 Cross-Attention Critic 改为仅由特权行跨注意力查询 `[private + public]`，显著收敛算子面与热路径开销。
- **特权 Critic 隔离与可配置主干梯度缩放**：采样时以同一冻结版本在独立 CUDA 流异步攒批记录微观与宏观预期回报；评估与实机推理永不请求特权输入。与历史 V5 严格 `stopGradient: true` 不同，现行 V7/V8 保留 `stopGradient` 开关并默认通过可配置 **`trunkGradScale`**（默认 `0.2`）向共享公开主干按比例回传表征监督梯度，同时让 Critic 保持独立学习率（`criticLearningRate`），避免 Actor KL 控制器波动拉偏 Critic。
- **CUDA 训练单栈 Fail-Fast，消灭静默降级**：V3 曾因 `CriticHead.plan_batch` 键序与第 3 层 `readout` 漏传路由元数据导致单测全绿却线上静默跌回 `_mixed_character_ffn`。V4 起统一 `StaticMoEBranch` 并强制 CUDA 训练 BF16 + 自由线程 + Pinned Slab + 融合内核单栈，缺失前置条件立即抛错；外围权重与嵌入缓冲须纳入 `ComputeBuffer` 冻结缓存，避免每次前向触发隐性 FP32→BF16 重转。
- **`F.grouped_mm` 在 SM89 / SM120 vs SM90 / SM100 上的实测边界**：`F.grouped_mm` 反向要求 contiguous `grad_out`（否则在 broadcast 梯度上报 stride 错误）且不支持 CUDA Graph 捕获；此外在 **SM89（L4）与 SM120（G4 / RTX PRO 6000）** 上，PyTorch 2.15 的 `F.grouped_mm` 会回退为 `offs` 的设备到主机同步拷贝，因此现行 `nn_ops.py` 在 `major not in (9, 10)` 设备上按主机已知边界派发 `_SlicedMM`，在 **SM90 / SM100**（如 H100 / B200）上走设备端原生 `F.grouped_mm`，Actor CUDA Graph 全架构沿用 Triton 分组 `ReLU²` 投影（保留中间 BF16 舍入对齐），共享同一 3D `[E, ...]` 权重。历史上曾尝试在 SM89 专家层额外融合 SwiGLU，但 72 轮配对实测端到端增益仅 `+0.20%`（p=0.714，不显著）且需单行回退，已撤回。
- **历史 V5 采样与训练精度对齐教训**：CUDA 采样直接读取 FP32 实体嵌入主权重并在加权和完成后再舍入至 BF16、动作头在 RMSNorm 之后再舍入、主干在 `head_width == 64` 时复用训练端 32×32 Triton 注意力；历史 V5 L4 第 79 轮权重上超 `0.005` 行为 logP 误差的动作数由 16/1,158 降至 1/2,340（最大 `0.008485`），继续保留 `0.005` 严格调试校验阈值（`train --debug-validation`）。
- **（历史 V4–V7）`LigerSiLUMulFunction` 与视图切片**：`liger-kernel==0.8.7` 的 `LigerSiLUMulFunction` 使用 `@ensure_contiguous`，对 `[M, 2H]` 投影结果的 `.chunk(2, dim=-1)` 会触发双份拷贝；V8 主干 FFN 已切换为无偏置 2 矩阵 `ReLU²`（单次 Triton 核 `relu_squared`），RMSNorm 在输入/输出 dtype 一致时继续复用 `LigerRMSNormFunction`，跨 dtype 场景则走零额外 DRAM 往返的融合 Triton 核。

---

## 3. 性能、并发与 CUDA 剖析

- **4-lane 无超订并发，不盲目堆 worker**：将历史上 10 个分散线程池收敛为 4 条显式泳道（2 条 GPU stream 线程 + `workers.rust` + 统一 `workers.host`，满足 `rust + host + 2 <= cpus`，另加 1 条轻量 `housekeeper` 线程）。遇超时或吞吐下降时，先区分执行、转换、IPC 与写盘阶段，再定位根因。
- **先消除重复工作，再谈局部算子**：跨 PPO epoch 复用 `PreparedTrainingBatch`、消除逐项跨进程传输与重复序列化，端到端收益远高于微算子调优；将 `critic_batches` 按 4 切片在 `host_executor` 并行打包后，`L16-D384` 上 `149.57 ms` 的 `frozen_credit` GPU 空泡降至 `<1.3 ms`（`-99%+`）。
- **用剖析工具追踪瓶颈迁移**：CPU 打包与 FFI 瓶颈消除后，A100 上热点会迁移至 GPU kernel、轮次边界同步（`nsys` 检出 `<outside_nvtx>` 空泡 `833–861 ms`）与轨迹长尾气泡（`rollout/take_batch` `330–962 ms`）。统一使用 `autospire bench online` 配合 `--cpu-profile`、`--profile-update`、`--memory-snapshot` 及 `autospire bench profile`（`nsys` / `ncu`）做稳态剖析。
- **以实测为准，及时撤回无收益算子**：所有局部算子须经同机实测仲裁，劣化或无端到端收益即撤回，不长期维护多套后端。
- **数值精度底线**：CUDA BF16 模式下，RMSNorm、注意力内部累加、主干最终输出、最终 logits、近端策略 `all_log_probs`、HL-Gauss / BCE / SmoothL1 损失归约须保留 FP32；动作采样累计分布使用 FP64，防止强偏好下尾部合法候选因舍入丢失。

### 已验证关键数据速查

| 实验 / 对比 | 硬件与口径 | 实测结果 | 工程结论 |
| --- | --- | --- | --- |
| Pre-Markov → Markov + 场景可见性 + 4-lane | A100 同机热缓存（`Default`, 12r） | `6,134.5 → 7,624.1 dec/s`（**+24.3%**），VRAM `-21.7%`，RSS `-16.5%` | 无状态策略 + 紧凑可见性 + 4-lane 全面胜出 |
| 真实课程稳态长跑（无 `--fixed-openings`） | A100-40GB（4.7–4.9 min） | `Default` `6,291.7 dec/s`；`L16-D384` `4,948.3 dec/s`（`window_gpu 78.8%`） | 双流重叠有效（`nsys` `376–1,898 ms`），0 retries/OOM |
| `PackedSceneAttention` vs `varlen_attn` | L4 微基准（`64×256` BF16 fwd+bwd） | `0.9779 ms` vs `1.2232 ms`（`varlen_attn` 慢 **20.1%**） | 放弃替换，保留自定义 Triton 核 |
| `_triton_learner.scatter_add_settled` vs `index_add_` | L4 微基准（`4096×256` BF16 fwd+bwd） | `0.4639 ms` vs `0.4362 ms`（自定义核慢 `0.94×`） | 安全删除（`-162` LOC） |
| `F.grouped_mm` vs 主机切片 `_SlicedMM` | L4（SM89）vs SM90+ 实测 | SM89 上 `F.grouped_mm` 每次前反向同步拷贝边界；V5 改用 `_SlicedMM + liger_swiglu` 并叠加共享 FFN 融合与紧凑桶，L4 默认 A 端到端由 `1,540 → 1,922 dec/s`（**+24.8%**） | SM89 Learner 3D MoE 用 `_SlicedMM`，SM90+ 用 `F.grouped_mm`；Actor CUDA Graph 沿用 Triton grouped |
| V4 单栈在线训练稳态（`scene-l8-d256-v4`） | L4（60.6 W，8r/3w，`--fixed-openings`） | **`2,686.3 dec/s`**（`upd 2,825.3/s`, `cap 3,317.8/s`），`GPU 83.3%`，`VRAM 15.92 GiB`，`RSS 4.45 GiB` | 1,470/1,470 CUDA Graph 命中（0 回退），95.1% Lag-1 重叠，2,048/2,048 终局 |
| V4 离线软标签 Bootstrap 预热（单分片 240 局 / 147k 步） | L4（CUDA BF16 单 Slab，2 epochs） | Policy KL `0.7389 → 0.5485`，Critic BCE `0.4752 → 0.3235`，`VRAM 7.82 GB` | 12,000 局（7.27M 步 / 126.8 MB）已归档 S3，`--init-from` 接力 RL 验证通过 |

---

## 4. 远端训练、升级与实机观战运维

- **凭据隔离与原子发布**：Colab / S3 (R2) 凭据仅在运行进程内注入，不进入命令行、Git 或准备脚本；检查点先写临时目录并 `fsync`，全部权重文件就绪后最后原子更新 `checkpoint.json`，避免中断留下半残轮次。
- **Watchdog 替代人工轮询**：长跑实验使用 `autospire storage watch` 监控 S3 进度与卡死超时，配合 `autospire resume --rounds N` 实现无人值守续训与异常早发现。
- **版本升级 `--fuzz=0` 清单**：上游 `spire-mentor` 升级时，将叠加补丁归并为 `--fuzz=0` 的 1-to-1 每文件补丁，并同步核对 `Dockerfile`、`scripts/bootstrap.sh`、`.github/workflows/docker.yml` 中的静态数据文件名（如 `v115-mechanisms.json`），防止镜像构建因文件名漂移失败。
- **非阻塞暂停与 CLI 惰性 `torch`**：`autospire play` 暂停时须立即返回 `paused: true` 由客户端轮询，避免阻塞 HTTP 线程导致 `HttpClient` 超时与关闭挂起；`autospire.cli` 顶层禁止导入 `torch`，确保纯控制端无 PyTorch 依赖即可运行。
