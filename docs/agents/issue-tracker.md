# 本地工单

每项工单单独保存在项目根的 `issues/`。在正文记录目标、验收条件和验证证据，相关规格链接到 `specs/`。示例 frontmatter 如下。

```yaml
---
id: task-001
title: 验证动作前缀
status: todo
depends_on: []
---
```

- `id` 使用稳定且唯一的字符串。`depends_on` 列出前置工单 ID，无依赖时使用空列表。可选 `parent` 记录同一目标下的归属关系。
- `status` 记录执行状态，取值为 `todo`、`in-progress`、`blocked`、`done` 或 `cancelled`。可选 `triage` 记录分诊判断，可选 `category` 取值为 `bug` 或 `enhancement`。 [分诊状态](triage-labels.md)
- 执行前核对前置工单，完成时逐项核对验收条件并记录结果。发布或获取任务均使用 `issues/`。
