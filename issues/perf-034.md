---
id: perf-034
title: Rust 单局推进至实质决策或可信终局
status: done
depends_on: []
---

已发布，承接 [Phase 2 规格 A](../specs/native-collection-pool-20261213.md)。验证入口和共同口径见规格的测试与验收。

将跨块续行和提交校验收回 Rust，消除 Python 按强制帧续行的需要。沿用现行完整动作和真实后继语义。

- [x] 长链、强制开局、最后一步耗尽预算和中断均按 A 的事件序列发布。
- [x] 使用原生测试及 test_rust_engine、test_recipe_collection 验证分支、前缀、修订、重复回交及取消。

原生 99 步强制开局只发布一次，命令和事件按步保留。末步终局、合法域、修订、取消及未确认回交测试通过。详见[验收报告](../reports/native-collection-pool-20261213.md)。
