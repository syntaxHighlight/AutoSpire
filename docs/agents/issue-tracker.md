# Issue tracker: Local Markdown

- 每个功能使用 `.scratch/<feature-slug>/`。
- 设计规范保存为该目录下的 `spec.md`。
- 每张任务独立保存为 `issues/<NN>-<slug>.md`，从 01 按依赖顺序编号。
- 任务包含 What to build、Blocked by、Status 和验收标准。
- Blocked by 使用任务编号和标题；没有依赖时明确写 None。
- 领取任务前检查其所有阻塞任务是否完成。
- Status 使用 `triage-labels.md` 定义的 triage 状态。
- triage 状态不代表完成情况；完成时核对验收项，并记录验证结果与完成日期。
- 讨论记录追加到任务文件的 Comments 部分。

技能要求“发布任务”时，在以上位置创建文件。
技能要求“获取任务”时，读取对应任务文件。
