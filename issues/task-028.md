---
id: task-028
title: 在实测填充率基础上评估静态图内核
status: done
depends_on: [task-023]
parent: online-pipeline-performance
category: enhancement
---

# 在实测填充率基础上评估静态图内核

固定容量可能引入空算。只有目标卡有效行分布和 profile 支持时才调整内核。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 在目标 CUDA 设备核对各桶有效行、填充率和核耗时。
- [x] 若空算值得处理，验证跨角色及尾部结果等价后按提交决策数和提交间隔报告收益。否则记录保留现状的实测依据。

## 验证

目标 GPU：`NVIDIA RTX PRO 6000 Blackwell Server Edition`（G4，96 GiB VRAM，48 vCPU），配置 `L8-D384 · 64×4 · c256 · b64 · 1-epoch`。

1. **基线定位（`3aa0f8ce`，`round-2182` 中后期检查点，3 稳态轮）**：
   - 整体 `graph_fill_fraction = 0.3758`（`16,190,930 / 43,087,616`），`resident_eager_batches = 7`。
   - 桶 `128`（主干 8,192 行）回放 3,985 次（占全容量 75.8%），均值仅 2,831 有效行（填充率 34.6%）。
   - `nsys --range capture`（13.37 s 窗口，93.96% GPU Busy）：Actor Stream 14 内核总耗时 7,399 ms（占总 GPU 计算 39.2%），与 Learner Stream 13（11,458 ms）重叠 6,195 ms。
   - 桶 64 溢流剖面（1,625 批 `n=64`）：`span` p99=3,358（99.8% `<= 4,096`），溢流几乎全部来自原始实体行上限 `64×96=6,144`（679 次）与叶折叠边上限 `rows×3//8=2,304`（315 次，实际 max=4,646）。
2. **改动（`f2ad0cf2`）**：在 `static_buckets.py` / `actor_graph.py` / `recipe_runtime.py` 中将原始实体行预算升至 `144/root`、收紧场景子桶比例（`fold_cap = rows*5//8` 等），并为 `batch=64` 解耦出 `64@2048` / `64@3072` / `64`（4,096）三档主干容量，不改动 Rust 原生扩展与模型数学契约。
3. **目标卡复测（`f2ad0cf2`，同配置 6 轮、预热 2、排空 1）**：
   - CUDA 单测：`118 passed in 4.07s`（覆盖静态图跨角色路由、权重刷新、尾批与异常采样）。
   - **`round-2182` 中后期（3 稳态轮）**：提交吞吐 `9,660.3 -> 10,014.8 dec/s`（**+3.7%**，较合并前实盘 `8,971.4` **+11.6%**）；Learner `update` `10,028.8 -> 10,986.2 dec/s`（**+9.5%**）；`graph_fill_fraction` **`0.3758 -> 0.8047`**（容量行 `-52.5%`）；桶 `128` 回放 `3,985 -> 5`；`eager` `7 -> 0`；峰值显存 `73.15 -> 73.12 GiB`。
   - **Fresh 早期（3 稳态轮）**：提交吞吐 `11,101.3 -> 11,678.4 dec/s`（**+5.2%**，较合并前 `7be61cec` `10,161.0` **+14.9%**）；`graph_fill_fraction = 0.7480`（`64@2048` 承接 95.5% 满宽批，填充率 85.7%）；`eager = 0`。
