---
id: task-004
title: 修复 CLI play/resume、存储清理、3.14t 采样并发与 Bench 过期钩子
status: todo
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复 `cli/play.py` 远端恢复与安全缺陷、`resume --rounds` 持久化、`storage.py` 清理与超时校验、3.14t 并发同步及 `bench/` 过期钩子（对应 `SC-9` play 侧, `SC-17`, `SC-18`, `SC-19`）。

## 独占文件边界

- `src/autospire/cli/{play,experiment}.py`
- `src/autospire/training/{checkpoint_store,publication}.py`
- `src/autospire/storage.py`
- `src/autospire/rollouts/{native_round,recipe_collection}.py`
- `src/autospire/engine/rollout.py`
- `src/autospire/bench/{frozen,timeline,cuda_profile,profiling}.py`
- `tests/autospire/test_play_server.py`, `tests/autospire/test_bench_*.py`, `tests/autospire/test_storage.py`, `tests/autospire/test_checkpoint_store.py`

## 验收条件

- [ ] `cli/play.py` 远端恢复使用不存在子目录并校验实验名；补齐 `criticMoveVocabularyID`/`vocab_overrides`、`ext=ext`、HTML 转义、`Content-Length` 边界、Origin/CSRF 校验、`daemon_threads`/超时、锁保护 `status()` 与成功后扣减 `_step_tokens`。
- [ ] `test_play_server.py` 移除硬编码 `4302` 断言并新增安全/恢复回归测试。
- [ ] `resume --rounds` 将新 `rounds` 同步持久化到本地 `CheckpointStore`、原地 `checkpoints/training.json` 与 `S3CheckpointStore`。
- [ ] `storage.py` `_panel_files` 纳入 `dashboard/models/{key}.json`，`watch_remote_experiment` 拒绝 `NaN`/`inf` 超时。
- [ ] `native_round.py` 与 `engine/rollout.py` 同步共享状态并幂等 `close()`；`recipe_collection.py` 妥善处理 0 步完成轨迹。
- [ ] `bench/frozen.py` 与 `bench/timeline.py` 迁移至 `drive_native_rollout`；`bench/cuda_profile.py` 阻断 `.env` 恢复 S3 上传；`bench/profiling.py` 修正 mid-run VRAM 基线。

## 验证入口

- `AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire/test_play_server.py tests/autospire/test_storage.py tests/autospire/test_cli.py tests/autospire/test_checkpoint_store.py tests/autospire/test_native_rollout.py tests/autospire/test_native_rollout_concurrency.py tests/autospire/test_native_round_cancellation.py tests/autospire/test_bench_frozen.py tests/autospire/test_bench_timeline.py tests/autospire/test_profiling.py`
