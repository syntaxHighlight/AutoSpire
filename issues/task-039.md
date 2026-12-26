---
id: task-039
title: 修正冻结重放随机键、带检查点 A/B 窗口与性能诊断统计口径
status: done
category: bug
triage: ready-for-agent
depends_on: [task-035]
parent: code-quality-remediation
---

# 修正冻结重放随机键、带检查点 A/B 窗口与性能诊断统计口径

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#24`、`#25`）。

## 目标与上下文

1. **冻结重放与 A/B 窗口误差（`#24`）**：`bench/frozen.py`（L162-171, L245-257）把原生已派生的抽样键塞回普通请求，在 `recipe_runtime.py`（L490-502）二次派生导致重放选出不同动作；`bench/__init__.py`（L215-221）从已有检查点续跑时把目标设为累计轮次，而 `bench/online.py`（L420-425）拿累计轮次与本段窗口和比较导致合法 A/B 窗口被拒。
2. **性能诊断 4 处失真（`#25`）**：
   - `bench/timeline.py`（L47-65, L97-104）预热只计 eager 批，纯静态图回放被漏计；
   - `bench/gpu_diagnostics.py`（L100-114）跨轮开始早于上轮提交时会混入预热期 GPU 样本；
   - `bench/cuda_profile.py`（L227, L300-308）空 SQLite 误报 0% 忙碌率，三流完全重叠 1 ms 算出 `multi_stream_overlap_ms=2`；
   - `bench/frozen.py`（L274-287, L378-382）未测字段直接填 0 且 `history` 实为步号。

## 验收条件

- [x] 冻结重放直接接收并消费最终抽样键，不再二次派生；相同输入、权重与键在在线原生采样与冻结重放中产出完全一致的动作与概率。
- [x] 带检查点续跑的 A/B 汇总统一按本段轮数校验，合法 `warmup + measured + drain` 窗口通过，同时保留开局、组配置与窗口一致性校验。
- [x] `timeline.py` 在共同的成功批次边界计数，纯图、纯 eager、图回退均恰好计一次。
- [x] `gpu_diagnostics.py` 先与提交窗口取交集再聚合，不混入窗口外预热样本，无样本保持为空。
- [x] `cuda_profile.py` 缺测明确标记为 `None`/缺失而非 `0%`；明确区分累计并行节省时长与至少两流同时运行的墙钟重叠时长并按定义命名。
- [x] `bench/frozen.py` 删除未测量的占位零字段或接入真实测量，步号字段明确命名。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_bench_frozen.py tests/autospire/test_bench_gpu.py tests/autospire/test_bench_online.py`
