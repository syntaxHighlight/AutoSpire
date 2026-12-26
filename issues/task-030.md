---
id: task-030
title: 加固检查点永久归档、安全修复与选轮一致性
status: done
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 加固检查点永久归档、安全修复与选轮一致性

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#03`、`#04`、`#12`）。

## 目标与上下文

1. **永久归档易失（`#03`）**：`checkpoint_store.py`（L55-76, L294-301）每次用当前启动参数 `archive_every_rounds` 重算历史轮资格，改间隔或置 0 会回溯删除旧里程碑；`publication.py`（L240-272, L341-355）在后台上传失败后仅打印错误并解除保护，后续清理可删除唯一本地副本。
2. **读错触发覆盖式修复（`#04`）**：`checkpoint.py`（L454-464）将 I/O 错误包装后，`checkpoint_store.py`（L159-181）对已三件齐全的目标也会执行覆盖修复（L97-138），绕开同轮身份校验。
3. **选轮与配置漂移（`#12`）**：`cli/experiment.py`（L198-202）原地恢复丢弃 `latest_complete_checkpoint` 选出的完整轮，下游 `online_runtime.py`（L389-398）经最大轮号选中不完整目录报错；远端覆盖 `training.json` 先于新清单提交；本地列表/S3 列表/Worker/UI 对“完整检查点”判定不一致。

## 验收条件

- [x] 已提交轮持久化不可被后续 `archive_every_rounds` 参数撤销的归档资格（独立于 `final`/`curriculum` 等发布原因）；改间隔（如 `512 → 1024` 或 `0`）不会删除已归档轮。
- [x] 待确认归档在远端上传成功前持续受本地清理保护；若训练结束前仍有未完成归档上传，必须显式报错或可见告警，不静默丢弃。
- [x] 自动修复严格限定为已证实缺件的目标；对三件齐全的目标注入 `_open_regular` 的 `OSError`、权限错、身份冲突或损坏清单时，保留原三件文件字节不变并报错；真正缺件时仍可分阶段修复并最后发布清单。
- [x] 在实验锁内选轮一次并将所选元数据向后传递给运行时，不再重选未提交的更大轮号；枚举接口明确区分完整可用、缺件与读错；修复上传失败导致 `training.json` 与已提交清单不一致的问题，并同步 Worker/UI 对完整检查点的展示判定。
- [x] 保持现有 v5 检查点张量与原子发布安全边界（CPU 独立快照、阶段目录、清单最后发布）。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_checkpoint.py tests/autospire/test_checkpoint_store.py tests/autospire/test_storage.py tests/autospire/test_online_training.py`
- `node --test deploy/dashboard-worker/test/*.test.mjs`
