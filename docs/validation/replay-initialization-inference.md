# 有界初始化推断：实现与定向重放

2026-10-15。用户授权尝试构建阶段推断后，实现 `--initialization infer`；默认 `off`。依据 [等价类分析](replay-unlock-initialization-equivalence.md)，不把推断结果宣称为真实账号恢复。

## 行为

- 固定单人 Standard、来源 seed/角色/难度/第一幕，确认开局 Neow；其他上下文保留默认构建并记录不支持原因。
- 首轮原生探测 34/64 个战斗等价类，按来源连续普通/精英队列的匹配前缀排序。仅在严格优于 all 配置时展开；这些比较用于初始化候选选择，不在执行过程中加房间状态门槛。
- 次轮展开匹配类中的具体解锁集合和 Darv/Orobas 状态，至多 768 个；用连续来源内的正常战斗遗物奖励与古代人身份筛选。仍歧义时保留全部成员，按关闭节点最少、字典序固定选择一个。
- 重复 header、进程内 remap、resume、gap 等截断初始化队列证据。不会把整个录制按房间去重后假定仍是连续开局。
- 来源难度传入原生生成。高难度不能直接证明时间线节点已揭示，因此不强制打开 X3/X7 等节点。
- 选定列表写入 IR `start.replay_locked_epochs`，来源哈希、假设、候选及选择原因在 `metadata.initialization`。独立复播只执行固定列表，不需要来源文件或推断模块。现有 IR 保持兼容，新增字段可选；旧引擎不支持新输入，验证身份随引擎/代码变化而失效。
- 当前适配精确绑定 DLL SHA256。推断假设其余节点已揭示、非首局、encounters_seen 全已见；不是完整历史求解器。失败或没有严格改进时保留默认构建，不提高对象搜索预算，不修改 RNG/遭遇。
- 生成探测使用独立进程和原生初始化函数，逐候选清理；用于探测的进程禁止再执行实际运行。没有并发展开候选。

## 定向清单

从原 399 条固定清单和已确认的首战差异诊断筛选，并验证每份原始 gzip 内容的 SHA256：

- `.local/data/replay-initialization-targets/equal-rng-9.json`：9 条最终 RNG 计数相同但遭遇不同的来源。
- `.local/data/replay-initialization-targets/floor2-62.json`：全部 62 条首战初始化差异来源。

这些清单和原始来源均为本地忽略数据，不纳入提交。批次使用独立输出目录，不能与此前无身份/其他运行目录混用。

先测 9 条：

```sh
.venv/bin/python scripts/replay.py run \
  --manifest .local/data/replay-initialization-targets/equal-rng-9.json \
  --initialization infer --workers 4 \
  --output .local/data/replay/initialization-equal-rng-9
```

扩大至 62 条：

```sh
.venv/bin/python scripts/replay.py run \
  --manifest .local/data/replay-initialization-targets/floor2-62.json \
  --initialization infer --workers 4 \
  --output .local/data/replay/initialization-floor2-62
```

上述 run 本身执行编译和独立复播验收；候选改善不直接记为复播修复。模式和实现进入编译缓存身份；无需删除旧结果以强制新模式生效。

## 验证

- 原生构建通过；新增告警为 0，仍有既有 nullable/unused 告警。
- 实际来源 `114f6253c1d592cf`：来源奖励约束排除关闭 DEFECT3，选择关闭 DEFECT6，构建完成了战斗且额外独立复播 digest 一致。
- `dfc9a457c51fcfeb`：原生候选筛选选择关闭 IRONCLAD6、保留 IRONCLAD3；确认类数/探测上限、实际难度和歧义成员记录。
- 非法跨角色、重复、未知节点及非数组输入在运行状态改变前拒绝；随后正常 start 仍可执行。
- 重载边界回归：header 与 in-process remap 均截断。remap 用例修复前失败（错误收集 2 场），修复后通过（仅 1 场）。
- 定向初始化/CLI/包检查 20 项通过；审查修复后的初始化/配置检查 56 项通过；mypy 24 个源文件通过，修改范围 Ruff 与 diff whitespace 检查通过。
- 全套初跑：820 passed、569 skipped、7 failed。其中新增默认配置字段的 1 项断言已更新并通过；6 项既有本机 HTTP 测试因沙箱 bind 被拒，允许本机端口后独立复跑 6/6 通过，未改其 ingestion 实现。新增 remap 参数化用例也已单独通过。
- 9 条清单 CLI preflight 通过；没有代用户启动 9/62/399 条重放批次。测试逐项执行，未超过 4 workers。

审查：Standards 轴无发现；Spec 轴发现漏截断 in-process remap，已修复并补红→绿回归。测试输出和审查基线保存在忽略目录 `.local/diagnostics/unlock-implementation/`。
