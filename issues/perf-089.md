---
id: perf-089
title: 修复 RecipeActor 96% 乒乓串行预取与尾部零空泡发射
status: done
depends_on: []
category: enhancement
---

## 目标

按照 [v9 底层性能优化第 2 轮规格](../specs/v9-perf-round2-20261218.md) R1，消除采集端 `settled_prepare_overlap_ms` 仅 4%（`66 / 1,597 ms`）的 GPU/CPU 乒乓串行化与尾部超时空泡。

## 验收条件

1. 修复 `src/autospire/torch_model/recipe_runtime.py` 调度逻辑：GPU 忙时当 `packing` 与 `ready` 为空且队列满足预取条件（达到 `min_batch`、或首请求已超时/达到动态下限）时立刻后台打包，使批次打包与 GPU 重放充分重叠。
2. 当活跃生产者全部就绪时（尤其是尾部 `width <= 8`）零等待立刻发射，减少 `wait_timeout` 空泡。
3. 补齐对应单测，L4 实测 `settled_prepare_overlap_ms` 占比与采集吞吐显著提升。

## 验证证据

设备采样期间，下一批未开始准备时按队首时间计算截止点。额外缓冲仍须满足批宽或工作量限制。已在途的局不计入可用生产者，剩余生产者全部到齐时直接打包。[调度回归](../tests/autospire/test_recipe_actor.py)覆盖采样未结束时的超时、达到阈值、生产者减少和仅预取一个超时批次。

2026-12-18 · [第 2 轮验收报告](../reports/v9-perf-round2-20261218.md)及[逐轮数据](../reports/v9-perf-round2-20261218.json)。第 74–128 轮打包重叠 589.42 ms/轮，打包等待 1744.34 ms/轮。重叠占等待的比例从 3.76% 提至 33.79%。采集从 331.34 降至 223.43 ms/千决策。仍有 11,432 个宽度不大于 8 的批次，生产者到齐即打包由调度回归独立验证。六角色训练配置最多等 4 ms，在可达 48 的并发设置下，剩余生产者降至 48 以下时最多等 2 ms。
