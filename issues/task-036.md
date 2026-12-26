---
id: task-036
title: 统一 CLI 选项解析、配置字段校验与原生构建标签发布
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: code-quality-remediation
---

# 统一 CLI 选项解析、配置字段校验与原生构建标签发布

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#20`、`#21`）。

## 目标与上下文

1. **CLI 解析与转发不一致（`#20`）**：根解析器禁用了长选项缩写，但子命令解析器（`cli/experiment.py` L294-304 等）仍允许 `train R --gp local`，`cli/common.py`（L169-191）转发过滤未剥离该参数，导致本地准备后重新进入调度循环；同时 `config.py`（L496-534）对引擎与评估配置未拒绝未知字段（如 `gready: false` 静默忽略）。
2. **原生构建标签与实际产物脱节（`#21`）**：`vendor/spire-sim/tools/build_campaign.py`（L280-300, L351-354）中 `--ensure-native` 与普通构建未共用发布与标签失效步骤，A→B→A 切换会误报复用 A 而实际保留 B；`Dockerfile`（L77-83）在容器内原地替换源码后仍保留旧构建提交。

## 验收条件

- [ ] 所有 CLI 子解析器统一 `allow_abbrev=False`；测试 `train R --gp local` 被拒绝，且合法设备选项经转发过滤后再解析不再包含设备调度参数。
- [ ] `EngineConfig` 与 `EvaluationConfig` 在解码边界统一拒绝未知字段（如 `gready: false` 抛 `ValueError`），无需逐个写历史键分支。
- [ ] `build_campaign.py` 所有写库路径共用发布步骤：写入前先令旧标签失效，构建并校验规则身份后再写入新标签；覆盖 A→B→A、构建中断与合法容器预装库三类测试。
- [ ] 容器运行脚本在源码被原地替换时重新核实当前 Git 提交，不沿用旧镜像构建提交。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_cli.py tests/autospire/test_config.py tests/autospire/test_launch.py`
- 临时目录 `build_campaign.py` A→B→A 与中断隔离测试
