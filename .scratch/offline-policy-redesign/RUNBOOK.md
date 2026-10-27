# Flow/IQL 训练交接

从项目根目录运行。集成分支为 `codex/flow-iql-integration`；配置为
`configs/train/flow-iql.yaml`。本轮只完成实现与有界验证，正式训练和训练后游戏评估由用户启动。

## 启动与恢复

先查看只读预检；它不创建模型、不导出转移、不启动训练：

```sh
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --dry-run
```

正式运行一条命令，自动完成认证转移准备、BC 4 epoch、MC 价值头预热 1 epoch、
联合 Flow/IQL 4 epoch、策略导出及新的 A0 每角色 10 局评估：

```sh
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml
```

中断后恢复相同配置和运行目录：

```sh
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --resume latest
```

单独执行／恢复最终游戏评估：

```sh
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --evaluate
```

默认输出 `.local/training/flow-iql-v1`，与旧训练隔离。既有产物必须通过恢复入口继续，
不静默覆盖。缺少认证 sidecar 时正式入口自动生成；已有 sidecar 身份不符则停止。
首次认证会扫描完整数据，耗时不包含在只读预检的约 6 秒内。

可选 `--smoke` 使用最多两条训练轨迹、每阶段一个更新，并输出到独立 `smoke/`；
它不会执行原生游戏评估，但缺少 sidecar 时仍需先完成全量认证准备。

## 默认设计及指标

一个在线 Scene／Trace 主干共享 Flow、V 和完整动作双 Q；目标 EMA 复制完整 Q 路径，
没有目标优化器。MC 阶段暂时冻结主干，联合阶段解冻并统一更新。Flow 默认 16 步、
束宽 8；Q/V 使用 gamma=1、expectile=0.7、EMA=0.005；联合优势权重裁剪到 [0.2,5]。
没有 TD 资格的示范保留行为监督，权重为 1。未引入 loop 门控或自动 loss 权重。

Flow 的槽位混合直接复用 Scene 双向 Pre-RMSNorm／SwiGLU 块的实现，参数独立，
注意力明确使用 SDPA；默认两层、192 宽、8 头、FFN 隐藏宽 512，残差系数保持 1。
交叉注意力、时间 MLP 与最终 LayerNorm 保持原结构。Flow 模型与训练 workflow 身份
已升级至 v2；旧 v1 Flow 试跑权重／checkpoint 不支持继续恢复，需选择新运行目录重训。
输出目录名只是运行名称，不决定模型版本；旧自回归模型身份不受此次修改影响。

开发集指标包含未加权终点分类损失、最多 64 个完整动作的自由生成匹配率、fallback、
分组 Q/V 尺度及 TD 残差。终点损失不是旧自回归 NLL，V 不是胜率；示范历史下的动作匹配
也不等于自主游戏表现。正式训练完成后的原生评估才用于报告这一轮模型的实际表现。

## 验证边界

已完成的检查记录在各 [任务](issues/01-flow-iql-policy.md) 和最终审查记录中。
旧生产尺寸 EMA 代理测量的增量约 17.4%，见 [测量记录](ema-benchmark/README.md)；
它不能替代新流程的全量训练成本。另已通过 [生产尺寸有界冒烟](resource-smoke/README.md)：
637 决策、轨迹内最大 352 实体，joint 的 MPS driver 采样最大约 1.30 GiB。
它仍不能证明全数据极值及
生产累积批次的峰值内存可接受。没有运行正式训练、完整数据资格导出或 50 局质量评估；
模型收益尚无实测结论。遇到资源或资格错误时应保留报错和运行目录，不通过静默删样本继续。

正式训练前追加的 [性能审查与修正](performance-review.md) 已合入：Q 稀疏对象投影、
Flow block 损失及采样传输批量化。运行命令与训练目标不变，未新增长期特征缓存。

## 内存保护

`runtime.memory_guard` 默认 `soft_gib: 16`、`hard_gib: 20`、
`cleanup_cooldown_updates: 50`、`max_restarts: 2`。采样主进程 physical footprint；达到软阈值后在
完整更新／开发轨迹／评估进度边界同步设备、执行 GC 并释放空闲设备缓存。
软清理有更新数冷却，硬阈值不受冷却限制。清理后仍达到硬阈值，先保存最新完整
checkpoint，再以内存保护专用退出码 75 停止。日志写入失败不阻断硬停保存；checkpoint 写入失败
仍会报错。事件记录在输出目录的 `memory-guard.jsonl`。

关闭其他占用或调整上述资源阈值后，可用 `--resume latest` 恢复；阈值不绑定恢复身份。
两阈值均设为 0 可关闭保护。独立 `--evaluate` 硬停保持训练 checkpoint 不变，
再次执行同一评估命令由既有 journal 恢复。

正式训练入口的轻量父进程会等待训练子进程退出，再以新进程 `--resume latest` 恢复，
每次启动命令最多自动重启 2 次（合计最多 3 个训练进程）。只有清理后仍达到硬阈值、
checkpoint 保存成功且本次子进程的专属重启记录有效才重试；软清理后仍高于 16 GiB
但低于 20 GiB 会继续运行，不触发重启。连续两次在同一已提交训练位置超限会提前停止。
普通异常、清理异常、保存失败及手动中断不自动重试，Ctrl+C 仍返回 130。
第一次 Ctrl+C 等待当前安全更新边界保存退出；再次中断强制终止。SIGTERM 最多等待
30 秒后清理进程组，不保证保存当时正在执行的更新。
`max_restarts: 0` 关闭自动重启，其他内存保护行为保留。

自动重启覆盖训练及阶段内开发验证，不覆盖最终游戏评估；后者超限后保留 journal，
用 `--evaluate` 手动恢复。独立评估硬停仍返回 130。dry-run、smoke、检查／状态命令
不由父进程自动重启。重启次数只在当前命令内累计，手动重新启动会重新获得该预算。

这是安全边界采样保护，不是内存硬上限：不覆盖更新／单局内瞬时峰值、子进程及系统
总内存；初始化、保存检查点也可能产生额外分配。GC 不能释放仍被引用的内核对象，
`empty_cache` 不能清除所有驱动状态。本实现不清内核 LRU、不重置 Dynamo；
LRU 条目数上限不等于字节预算。TileLang 磁盘缓存也未引入，磁盘缓存减少重复编译
成本，不负责释放驻留内存。
