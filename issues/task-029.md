---
id: task-029
title: 保护工作树更新脚本与面板及 S3 删除边界
status: done
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 保护工作树更新脚本与面板及 S3 删除边界

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#01`、`#02`）。

## 目标与上下文

1. `scripts/bootstrap.sh`（L138-149, L291-306, L317-329）仅通过 `-d .git` 判断 Git 仓库，把 `.git` 为文件的链接工作树误判为容器安装目录并覆盖 `src`/`configs`/`scripts`/部分 `vendor`；普通克隆分支还会吞掉快进失败。
2. `src/autospire/storage.py`（L98-109, L359-383, L462-496, L524-527）与 `src/autospire/cli/storage.py`（L116-118）在 `rm-panel` 时再次剥离 `.json` 后缀，导致并存 `R1` 与 `R1.json` 时删错目标；基准 `trial` 与训练 `bench--trial` 面板键冲突；两个批量删除循环忽略 S3 返回的 `Errors` 列表假报成功。

## 验收条件

- [x] `scripts/bootstrap.sh --update` 使用 `git -C … rev-parse --show-toplevel` 识别工作树根（含 `.git` 为文件的链接工作树）；非容器安装目录或脏工作树/快进失败时原样保留文件并非零退出；容器覆盖仅在具备明确安装身份时执行。
- [x] 用临时克隆、带未跟踪文件的链接工作树、无 Git 容器目录三类场景验证更新与失败现场，确认未提交/原文件内容不变。
- [x] `storage.py` 仅在列表读取文件名时剥离存储后缀，删除直接使用列表键；训练与基准在面板命名空间严格隔离，删基准不误伤同名训练面板项。
- [x] S3 批量删除集中检查 `Errors` 响应并抛出包含失败键的明确错误。
- [x] 扩展 `tests/autospire/test_storage.py`：共存 `R1` 与 `R1.json` 删除后者后前者字节不变；注入部分删除 `Errors` 时报错并指名失败键。

## 验证入口

- `bash -n scripts/bootstrap.sh` 及临时目录隔离脚本验证
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_storage.py`
