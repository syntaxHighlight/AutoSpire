# Rust 模拟器（v0.114.0）与在线 CUDA Graph 联调基准报告

- **日期**：2026-12-12
- **基线提交**：`bf786aef`（`perf-028` / `perf-029`）、`a6803944`（`sim-001`–`sim-003`）、`31e33edf`（`sim-004`）
- **关联工单**：[sim-000](../issues/sim-000.md) · [sim-002](../issues/sim-002.md) · [sim-003](../issues/sim-003.md) · [sim-004](../issues/sim-004.md) · [perf-028](../issues/perf-028.md) · [perf-029](../issues/perf-029.md)

---

## 1. 局部微基准汇总

| 模块 | 之前 | 现在 | 变化 |
| :--- | :--- | :--- | :--- |
| **模拟器单线程吞吐** | `.NET 9` C# 进程：~10–25 dec/s | 进程内 Rust（`libspire_native`，M4 Pro 单线程 JSON FFI）：**1,995 dec/s**（20 局 3,295 步 / 1.65s） | **~80–100×** |
| **MinGRU 仿射扫描（CUDA）** | PyTorch 逐布循环 | `_TritonAffineScan` | **23.8×** |
| **Varlen 场景注意力（CUDA）** | PyTorch 循环 / `nested_tensor` SDPA（4.0 ms） | `_TritonSceneAttentionFn` 32×32（**0.045 ms**） | **9.5×**（比 nested SDPA 快 88×） |
| **在线 CUDA Graph（L4 53M `32×4`）** | Eager（Graph OFF）：采集 7.92s，device 5.70s | 固定分桶 Graph + `_triton_grouped_linear_fwd` + 共享 `graph_pool_handle()`：采集 **7.65s**，device **5.25s**（显存仅 +0.03 GiB） | 采集 **-3.4%** / device **-7.9%**，显存几乎零增量 |

---

## 2. 端到端 RLOO 训练实测

### 2.1 新主线（进程内 Rust v0.114.0 模拟器 + `perf-028` + `perf-029`）

| 硬件 | 模型 | 并发/组 | 轮次 | 有效局数 | 决策数 | 采集耗时 | 更新耗时 | 整轮耗时 | 吞吐（整轮） | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M4 Pro (MPS)** | 20M（14.0M 激活） | `4×2`（audit） | R2 | 8 | ~450 | 1.1s | 2.3s | 3.4s | 136.0 dec/s | — |
| **Colab L4 (23G)** | 53M（33.2M 激活，330 招式） | `32×4`（audit） | R2 | 32 | 2,075 | 7.21s | 4.30s | 13.65s\* | 150.9 dec/s | 2.74 GiB |
| **Colab L4 (23G)** | 53M（33.2M 激活） | `32×4`（Graph OFF） | R2 | 32 | 2,075 | 7.92s | 3.23s | 13.29s\* | 154.9 dec/s | 2.70 GiB |
| **Colab L4 (23G)** | 53M（33.2M 激活） | `32×4`（Graph ON） | R2 | 32 | 2,075 | **7.65s** | **3.22s** | **10.88s** | **189.0 dec/s** | 2.73 GiB |
| **Colab L4 (23G)** | 53M（33.2M 激活） | `64×4`（Graph ON） | R2 / R3 | **64** | 4,044 / 3,707 | **13.01s / 12.08s** | **6.13s / 5.18s** | **19.15s / 19.39s\*** | **209.1 / 188.9 dec/s** | 2.83 / 2.74 GiB |

*\*含末轮 checkpoint 落盘约 2.1s。L4 `64×4` 折合 **~3.3 局/秒（~12,000 局/小时）**，显存余量仍剩 ~20 GiB。*

### 2.2 质量与正确性验证

- **本机 M4 Pro**：`ruff check src tests` 0 errors、`ty check` 0 errors、`pytest -q tests/kernels/ tests/autospire/` **688 passed, 21 skipped**。
- **Colab L4 CUDA**：
  - `bash scripts/prepare_colab.sh cuda`（含 Linux x86_64 Rust 编译 `libspire_native.so` 与 BF16 预检）105.3s 一次通过，零 `.NET 9` / `sts2.dll` 依赖。
  - `pytest -q tests/autospire/test_cuda_graph.py tests/autospire/test_rust_engine.py`：**13/13 passed（6.89s）**，覆盖单角色、多角色混合 permutation、以及权重原地更新后的零重捕获 CUDA Graph 精度对拍（`atol=2e-3, rtol=2e-3`）。
  - 53M `32×4` 2 轮 `--debug-validation` 审计通过。

### 2.3 与旧 C# 基线的口径说明

- 旧 C# 基线（`6e65d78b`）：L4 53M `32×4` 为 `390.3 dec/s`；A100 53M `32×4` 为 `460.5 dec/s`、`64×4` 为 `484.8 / R3 640.4 dec/s`；A100 81M `32×4` 为 `388.1 dec/s`（upd `9.80s`，峰值显存 `7.48 GiB`）。
- 旧 C# 协议将选牌与选目标拆成多步决策，未训练策略单局约 **170 步**；Rust 模拟器展平候选后，同样走到 ~5 层单局只需约 **60 步**（步数缩减近 2/3）。跨模拟器比较吞吐应优先看**局/秒（runs/s）与整轮墙钟时间**，而非裸 `dec/s`。

---

## 3. Colab L4 采集瓶颈拆解（62% 采集占比根因）

从 L4 R2 `rloo_group.batching` 实测统计看：

| 配置 | 采集总墙钟 | `device_service`（GPU 推理） | `host_prepare`（CPU 打包） | 其余（Rust 模拟 + 调度） | Batch 数 / 平均宽度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| L4 `32×4` Graph OFF | 7.92s | **5.70s** (72%) | **1.99s** (25%) | ~0.23s (3%) | 229 / **9.1** |
| L4 `32×4` Graph ON | 7.65s | **5.25s** (69%) | **1.98s** (26%) | ~0.42s (5%) | 237 / **8.8** |
| L4 `64×4` Graph ON | 13.01s | **8.25s** (63%) | **4.63s** (36%) | **~0.13s (1%)** | 264 / **15.3** |

**结论**：模拟器本身已经彻底不再是瓶颈（Rust 模拟 + 协程调度总计 **< 1%**）。当前采集侧 13.01s 的三大真实瓶颈是：

1. **`host_prepare` 与 `device_service` 完全串行**：`4.63s + 8.25s = 12.88s ≈ 13.01s`。[`RecipeActor._dispatch`](../src/autospire/torch_model/recipe_runtime.py) 每次先 `await` 线程池完成本批打包，再提交 GPU 推理，CPU 打包和 GPU 推理没有流水线重叠。
2. **有效 Batch 宽度偏小（`avg_w = 8.8 ~ 15.3`，远低于并发 `32 / 64`）**：受局末长尾（少数活得久的局拖尾只剩 1–4 并发）和 `rolloutBatchWaitMilliseconds = 2` 影响，4,044 个请求被拆成 264 个小 batch，GPU 侧平均每批 31.2 ms。
3. **在线 GPU 推理中 Transformer 仅占一部分**：Graph ON 相比 OFF 在 `device_service` 上省了 0.45s（-7.9%），其余时间分布在图外的 `scene_encoder`（稀疏嵌入 + 边聚合）、MinGRU 历史步进、动作打分头以及每批 GPU→CPU 采样同步。

### 下一步高收益优化方向

1. **`_dispatch` 1 步双缓冲预打包**：把下一批的 `host_prepare`（4.63s）与当前批的 `device_service`（8.25s）重叠，理论上可将采集耗时直接压掉 ~30–35%。
2. **拉高并发 / 减少长尾**：L4 仅占用 2.8 / 23 GiB 显存，可直接测试 `128×4` 或更高 `rolloutConcurrency` 提升 `avg_w`。
3. **扩大图捕获 / 算子融合范围**：将 `scene_encoder` 或动作打分头与主干进一步融合，减少图外小 kernel 与同步点。
4. **Rust FFI 二进制直出**：若未来将并发再放大 2–4×，可将 `libspire_native` 的 JSON 字符串返回改为紧凑二进制/结构体以消除 Python `json.loads` 开销。

---

## 4. Rust 模拟器“展平”与 Schema 映射说明

**AutoSpire 的模型输入与训练 Schema 本身未做破坏性修改**（仍为现行 `DecisionRecipes` / `RecipeRows` / `RecipeRelation` / `RecipeRoutes` / `RecipeAction` / `CriticInputs`）。变化集中在 [`rust_session.py`](../src/autospire/engine/rust_session.py) 对 Rust `spire_native` 输出的映射：

1. **动作展平（取消 `RecipeAction.choice` / `publish_recipe_prefix`）**
   - 原 C# 引擎对“选牌再选目标”或多选手牌采用两段式前缀树（`choice` + `publish_recipe_prefix`）。
   - Rust 模拟器直接输出扁平候选列表 `legal.candidates`（例如每个 `(牌, 合法目标)` 为一条独立 `PLAY_CARD(source_refs=[card], target_refs=[enemy_i])`），映射到 `RecipeAction(op, ordinal, operands, choice=None)`；`publish_recipe_prefix` 不再使用。
2. **实体、分段、地图操作数与 CriticInputs 对齐**
   - 实体按 `player`、`combat`（战斗阶段补 1 行合成标记以对齐 C# 契约）、`enemies`、`hand`、`map_nodes`、`relics`、`potions`、`orbs`、`powers`、`intents`、`choices`、`rewards`、`shop` 分段写入 `RecipeRows`。
   - 地图移动 `MOVE_TO_NODE` 映射为 `operation="travel"`，附带 `("map_node", "row", r)` 与 `("row", "scalar", floor)`、`("col", "scalar", col)` 操作数，完全兼容 `packing.py` 与 `critic_inputs.py`。
   - 特权信息 `privileged` 映射为现行 `CriticInputs`（`draw_order`、`normal`/`elite` 遭遇前缀、`enemy_moves` 接入 330 项 v0.114.0 真实招式词表）。
3. **与旧 C# 输出的 3 处口径差异**
   - **不含 `target_preview` 行**：Rust 侧未输出 C# 的动作伤害/格挡预演行（模型对该字段本就可选）。
   - **静态词表暂沿用 `data/catalog-24724944.json`**：为保持与现有检查点、机制标签和测试兼容，v0.114.0 新增卡牌/愚者专属词条暂未扩充新 ID（未知定义跳过定义特征，保留数值/类型槽位）；后续正式开训六角色含愚者时再统一升一次目录版本。
   - **单局步数缩减**：因动作展平，同等楼层下决策步数约为旧 C# 的 1/3。

---

## 5. 待补测项

- **Colab A100 / G4**：本次测试期间 A100 申请超时未分配（余量紧张），可使用工作区脚本 [scripts/colab_bench.py](../scripts/colab_bench.py) 补测 `53M 32×4`、`53M 64×4` 与 `81M 32×4 --debug-validation`：
  ```sh
  python3 scripts/colab_bench.py A100 --max-retries 20 --retry-wait 60
  ```
