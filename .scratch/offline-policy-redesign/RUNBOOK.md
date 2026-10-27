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
