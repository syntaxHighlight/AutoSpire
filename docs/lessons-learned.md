# 关键问题与工程教训（Lessons Learned）

本文沉淀 AutoSpire 演进至 v1.0.0 过程中已验证的工程教训、实测反例与架构取舍，避免后续迭代重复踩坑。配套设计详见 [架构总览](architecture.md) 与 [训练与运维指南](training-guide.md)。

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

- **纯马尔可夫策略优于跨步历史网络**（[ADR-0002](adr/0002-stateless-markov-recipe-policy.md)）：STS2 跨房间记忆几乎全部属于确定性公开运行状态（已触发事件、计数器、遗物状态等）。将其由引擎直接作为公开观察发布后，策略完全无状态化，消除了昂贵的跨步历史缓存、KV 对齐与复杂批规划；同时稀疏省略零/未激活计数并将 `Section::RunMemory` 折叠进 `NONCOMBAT_COLD_SECTIONS`，保留 100% 跨房间信息的同时减少可见 token **12.7%–13.0%**。
- **实长打包布局远优于固定槽位**：早期固定槽位原型在样本上仅占 `18.62%` 有效槽，稠密注意力位置对数量是实长布局的 **`23.75×`**。现行变长打包 + 配方驱动结构彻底消除了无效填充。
- **单一权威源（Rust SSOT）**：词表索引、字段变换、实体行配方、动作路由与场景布局统一由 Rust 生成并只读借给 Python，避免双端推算错位与重复 JSON 解析；实机推理路径（`encode_public_frame`）同样复用 Rust 词表。
- **词表不变量是跨版本续训的生命线**：在线检查点强依赖实体词表大小（现行 `v0.115.0` 为 `table_size == 4663`，历史 `v0.114.0` 为 `4302`）与 `critic_move_count == 330` 等形状。游戏版本升级时，仅更新数值/机制实现而保持既有词表 ID 稳定（或经 `vocab_migration` 显式重映射），才能支持长跑实验无缝续训。
- **检查点校验做减法**：采用显式格式版本号（现行 `autospire-checkpoint-v6`）配合张量级形状/dtype/有限值校验（`verify_checkpoint_tensors`）即可可靠拦截错配，不再维护脆弱的深层 JSON 结构 diff 或跨代旧权重适配分支；跨代成果统一经架构无关的 `autospire-bootstrap-v1` 离线软标签语料与 `autospire bootstrap` → `--init-from` 传递（[ADR-0005](adr/0005-v4-simplified-architecture.md)）。
- **特权 Critic 单向隔离与采样期同版本估值**（[ADR-0003](adr/0003-rloo-combat-gae-and-privileged-critic.md)、[ADR-0005](adr/0005-v4-simplified-architecture.md)）：V4 已彻底移除 `SuccessorHead` / PCGrad / EMA / `VisibleRound` 与 Phase A 冻结估值循环；训练采样在回传公开 `action_ordinal` 给 Rust 后异步攒批复用同款 Critic 产出 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})` 严格同版本 `q1..q4`，`eval`/`play` 永不读取特权列。
- **CUDA 训练单栈 Fail-Fast，消灭静默降级**：V3 曾因 `CriticHead.plan_batch` 键序与第 3 层 `readout` 漏传路由元数据导致单测全绿却线上静默跌回 `_mixed_character_ffn`。V4 统一 `StaticMoEBranch`、共享条件化 `ActionHead` 并强制 CUDA 训练 BF16 + Pinned Slab + 融合内核单栈，缺失前置条件立即抛错；同时 `scene_summary` 与 `ActionHead.scene_embed` 必须纳入 `ComputeBuffer` 冻结缓存，避免每次前向触发隐性 FP32→BF16 重转。
- **`F.grouped_mm` 在 SM89 上的实测边界**：Learner 侧 `F.grouped_mm`（BF16 fwd+bwd）较循环 `torch.mm` 加速 `1.70×–2.02×`，但反向要求 contiguous `grad_out`（否则在 broadcast 梯度上报 stride 错误）且 SM89 下不支持 CUDA Graph 捕获（内部触发 CPU→GPU 拷贝）；因此统一 `StaticMoEBranch` 内采用“Learner `F.grouped_mm` + Actor CUDA Graph Triton grouped”双路径共享同一 3D `[E, ...]` 权重。
- **`LigerSiLUMulFunction` 与视图切片**：`liger-kernel==0.8.7` 的 `LigerSiLUMulFunction` 使用 `@ensure_contiguous`，对 `[M, 2H]` 投影结果的 `.chunk(2, dim=-1)` 会触发双份拷贝；对 `[M, 2H]` 布局继续派发零拷贝 `kernels._triton_cuda.swiglu`，独立 `(gate, up)` 张量再走 `LigerSiLUMulFunction`。

---

## 3. 性能、并发与 CUDA 剖析

- **4-lane 无超订并发，不盲目堆 worker**：将历史上 10 个分散线程池收敛为 4 条显式泳道（2 条 GPU stream 线程 + `workers.rust` + 统一 `workers.host`，满足 `rust + host + 2 <= cpus`，另加 1 条轻量 `housekeeper` 线程）。遇超时或吞吐下降时，先区分执行、转换、IPC 与写盘阶段，再定位根因。
- **先消除重复工作，再谈局部算子**：跨 PPO epoch 复用 `PreparedTrainingBatch`、消除逐项跨进程传输与重复序列化，端到端收益远高于微算子调优；将 `critic_batches` 按 4 切片在 `host_executor` 并行打包后，`L16-D384` 上 `149.57 ms` 的 `frozen_credit` GPU 空泡降至 `<1.3 ms`（`-99%+`）。
- **用剖析工具追踪瓶颈迁移**：CPU 打包与 FFI 瓶颈消除后，A100 上热点会迁移至 GPU kernel、轮次边界同步（`nsys` 检出 `<outside_nvtx>` 空泡 `833–861 ms`）与轨迹长尾气泡（`rollout/take_batch` `330–962 ms`）。统一使用 `autospire bench online` 配合 `--cpu-profile`、`--profile-update`、`--memory-snapshot` 及 `autospire bench profile`（`nsys` / `ncu`）做稳态剖析。
- **以实测为准，及时撤回无收益算子**：所有局部算子须经同机实测仲裁，劣化或无端到端收益即撤回，不长期维护多套后端。
- **数值精度底线**：CUDA BF16 模式下，RMSNorm、注意力内部累加、主干最终输出、最终 logits、4 头软 BCE 与损失归约须保留 FP32（历史上 V2/V3 阶段的 HL-Gauss 与 PCGrad 归约亦遵循此底线）；动作采样累计分布使用 FP64，防止强偏好下尾部合法候选因舍入丢失。

### 已验证关键数据速查

| 实验 / 对比 | 硬件与口径 | 实测结果 | 工程结论 |
| --- | --- | --- | --- |
| Pre-Markov → Markov + 场景可见性 + 4-lane | A100 同机热缓存（`Default`, 12r） | `6,134.5 → 7,624.1 dec/s`（**+24.3%**），VRAM `-21.7%`，RSS `-16.5%` | 无状态策略 + 紧凑可见性 + 4-lane 全面胜出 |
| 真实课程稳态长跑（无 `--fixed-openings`） | A100-40GB（4.7–4.9 min） | `Default` `6,291.7 dec/s`；`L16-D384` `4,948.3 dec/s`（`window_gpu 78.8%`） | 双流重叠有效（`nsys` `376–1,898 ms`），0 retries/OOM |
| `PackedSceneAttention` vs `varlen_attn` | L4 微基准（`64×256` BF16 fwd+bwd） | `0.9779 ms` vs `1.2232 ms`（`varlen_attn` 慢 **20.1%**） | 放弃替换，保留自定义 Triton 核 |
| `_triton_learner.scatter_add_settled` vs `index_add_` | L4 微基准（`4096×256` BF16 fwd+bwd） | `0.4639 ms` vs `0.4362 ms`（自定义核慢 `0.94×`） | 安全删除（`-162` LOC） |
| `F.grouped_mm` vs 循环 `torch.mm` | L4 微基准（`M=4096/16384, E=4/6` BF16 fwd+bwd） | `0.642 ms` vs `1.298 ms`（**1.70×–2.02×**） | Learner 3D MoE 采用 `F.grouped_mm`；Actor CUDA Graph 沿用 Triton grouped（`0.422–0.478 ms/层`） |
| V4 单栈在线训练稳态（`scene-l8-d256-v4`） | L4（60.6 W，8r/3w，`--fixed-openings`） | **`2,686.3 dec/s`**（`upd 2,825.3/s`, `cap 3,317.8/s`），`GPU 83.3%`，`VRAM 15.92 GiB`，`RSS 4.45 GiB` | 1,470/1,470 CUDA Graph 命中（0 回退），95.1% Lag-1 重叠，2,048/2,048 终局 |
| V4 离线软标签 Bootstrap 预热（单分片 240 局 / 147k 步） | L4（CUDA BF16 单 Slab，2 epochs） | Policy KL `0.7389 → 0.5485`，Critic BCE `0.4752 → 0.3235`，`VRAM 7.82 GB` | 12,000 局（7.27M 步 / 126.8 MB）已归档 S3，`--init-from` 接力 RL 验证通过 |

---

## 4. 远端训练、升级与实机观战运维

- **凭据隔离与原子发布**：Colab / S3 (R2) 凭据仅在运行进程内注入，不进入命令行、Git 或准备脚本；检查点先写临时目录并 `fsync`，全部权重文件就绪后最后原子更新 `checkpoint.json`，避免中断留下半残轮次。
- **Watchdog 替代人工轮询**：长跑实验使用 `autospire storage watch` 监控 S3 进度与卡死超时，配合 `autospire resume --rounds N` 实现无人值守续训与异常早发现。
- **版本升级 `--fuzz=0` 清单**：上游 `spire-mentor` 升级时，将叠加补丁归并为 `--fuzz=0` 的 1-to-1 每文件补丁，并同步核对 `Dockerfile`、`scripts/bootstrap.sh`、`.github/workflows/docker.yml` 中的静态数据文件名（如 `v115-mechanisms.json`），防止镜像构建因文件名漂移失败。
- **非阻塞暂停与 CLI 惰性 `torch`**：`autospire play` 暂停时须立即返回 `paused: true` 由客户端轮询，避免阻塞 HTTP 线程导致 `HttpClient` 超时与关闭挂起；`autospire.cli` 顶层禁止导入 `torch`，确保纯控制端无 PyTorch 依赖即可运行。
