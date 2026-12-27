---
id: task-049
title: 修复归档保护、检查点配置绑定、监控完成判断与构建引导安全
status: todo
category: bug
triage: ready-for-agent
depends_on: []
parent: v3-code-quality-remediation
---

## 目标

修复外审报告 [code-quality.md](../reports/code-quality.md) 中的 **01、02、03、05、12、13、17、18、32** 及归档旧版回推清理（简化 #3）：确保任一写入/上传失败均有可恢复的一致版本，失败归档不可被清理，监控从真实清单与完成事件判定状态，容器更新与原生构建身份不可失配。

## 独占修改范围

- `src/autospire/storage.py`
- `src/autospire/training/checkpoint.py`
- `src/autospire/training/checkpoint_store.py`
- `src/autospire/training/publication.py`
- `src/autospire/training/__init__.py`
- `scripts/bootstrap.sh`
- `tests/autospire/test_checkpoint_store.py`、`tests/autospire/test_checkpoint.py`、`tests/autospire/test_storage.py`、`tests/autospire/test_cli.py`

## 验收条件

- [ ] (**01**) `S3Backend` 统一捕获 boto3 传输层异常（含 `S3UploadFailedError`）；`CheckpointPublisher` 归档入队即受保护且仅确认成功后解除，替换任务前先收取上一任务异常，任何非预期异常均保留失败状态与原因。
- [ ] (**02**) 远端与本地归档分类严格区分“已归档 / 确认未归档 / 资格未知（读取或解析失败）”，资格未知时保留现场并报错，不误删；完成 01/02 后收口按当前间隔反推旧归档的兼容探测。
- [ ] (**03**) 检查点清单 `checkpoint.json` 绑定不可变 `trainingConfiguration`（写齐再发布清单），本地镜像与 S3 恢复优先读取清单绑定的训练配置（根 `training.json` 仅作展示/回退）。
- [ ] (**17**) 选轮先按名称枚举再统一判定，目录级 I/O 错误不被 `is_dir()` 吞掉；对确认缺件的新目录在锁内隔离或覆盖，保证回退选轮后原位再发布不会触发 `CheckpointExistsError`。
- [ ] (**18**) 明确只读选轮与续训选轮规则：只读加载（本地与 S3）统一仅要求 `model.pt` + `checkpoint.json`，续训仍严格要求三件齐全。
- [ ] (**12**) `storage.py` 读取清单实际字段 `online_policy_id`，`rloo_completed` 纳入面板事件集合；监控结合当前策略 ID 与显式完成事件区分正常完成、中间达标、中断与证据不足。
- [ ] (**05**) `bootstrap.sh` 覆写许可仅跟随目标目录安装标记（可独立调用函数测试），删除仅靠进程环境和构建产物判定身份的分支。
- [ ] 参数化故障注入测试覆盖全部反例，且相关 `ruff` / `ty` / `pytest` 通过。
