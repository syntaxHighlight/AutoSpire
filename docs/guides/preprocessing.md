# 生成可直接训练的预存输入

默认使用统一入口：先固定本地引擎并构建 replay，再使用同一份冻结运行时生成训练输入。

```sh
uv run --project . python -m cli.data check
uv run --project . python -m cli.data run
uv run --project . python -m cli.data status
# 中断后继续两个阶段的未完成工作
uv run --project . python -m cli.data resume
```

统一入口读取 `configs/replays/ir-sql.yaml` 和 `configs/preprocess/replay.yaml`，
预处理的输入自动绑定本次 replay 输出；`--workers` 同时设置两阶段并发。
引擎改动后应使用新目录完整重建，不能把新引擎用于旧 IR。

也可以在 replay 批次完成后单独运行预处理。默认配置 `configs/preprocess/replay.yaml` 从
`.local/data/replay/sql-infer` 读取 SQL IR，输出到训练默认目录 `.local/data/replay-traces-all`。
不会重新构建 IR，也不会修改 replay 成果。

```sh
uv run --project . python -m cli.preprocess check
uv run --project . python -m cli.preprocess run
uv run --project . python -m cli.preprocess status
```

默认配置沿用 replay 批次冻结的引擎和 Python 运行时，执行已有确定 IR 一次，导出玩家观察，
再并行生成动作结构、二进制数组输入和轨迹长度索引。常规导出不计算或比较逐步状态摘要，也不重复做相邻观察的投影证明。
显式指定 `engine` 和 `dotnet` 仅检查与 replay 运行时是否一致，不替换执行环境；不一致时要求重建 replay。
最终产物为 `preprocessing.sqlite3`，同时保存索引、词表和完整训练轨迹；不生成 gzip 分片。

原始 records 通过有界进程管道逐条传递并转换，不写完整临时 JSON。
消费速度不足时，复播会等待，不积压整批原始观察；临时控制文件只保留小型任务配置、包输入和错误日志。
每条轨迹完成后以 zlib level 1 压缩，在事务中写入 SQLite 并释放内存，不写中间轨迹文件。
整个批次结束时只固定全局词表；训练按轨迹读取并映射局部 ID，不为固定词表重写场景数据。

默认包含可执行前缀；仅要完整路径时使用 `--no-include-prefixes`。
用 `--batch PATH` 覆盖输入批次，重复该参数可选择多个批次；跨批次重复来源会报错。
可用 `--run-hash ID` 先验证少量来源，需要多个来源时重复指定。
当前配置每个原生导出任务最多 120 秒，5 个并发任务，用 `--timeout`、`--workers` 调整。
没有 IR 的来源直接计入未发布；缺少必要种子信息或没有决策动作的来源计入排除，原因见 `report`。
缺少玩家标识不会排除来源；全部合格轨迹用于训练，不划分离线验证集。

中断后沿用相同配置续跑：

```sh
uv run --project . python -m cli.preprocess resume
uv run --project . python -m cli.preprocess report
```

来源、包、catalog 或实现版本发生变化时，需新建输出目录，不能把新输入混入已固定的数据集。
任务失败会保留来源级诊断，命令返回非零；失败来源不进入训练数据。
`resume` 继续未完成的任务；已事务提交的轨迹可复用，即使中断发生在全局词表固定之前。
修复失败原因后再次 `run`，会重试失败来源并复用成功来源。
损坏或缺失的 SQL 轨迹不会被训练读取，重新运行预处理可单独重建。
全局词表未固定时训练入口拒绝加载，不把未完成索引当作可用语料。

预处理完成后可直接启动训练：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml
```

训练使用与预处理相同的 catalog，默认均为 `data/catalog-24724944.json`。
若修改输出位置，训练时传 `--set 'data.dataset=PATH'`，或修改训练 YAML 的 `data.dataset`。
固定词表的预打包输入不能使用另一个 catalog；需要变更时重新预处理。

预存类别 ID、精确原始数值与可用性状态、实体和关系索引，不预存展开后的数值特征。
训练在组装微批时批量编码数值并生成 padding；缓存不包含依赖模型参数的 embedding、场景向量或 KV。
浅层缓存使用 prepared v2，与旧 v1 不兼容；SQLite 存储也改变了实现版本，已有输出需使用新目录重新预处理。
训练仍执行模型前向、反向和当前微批组装；单条超长轨迹的加载与激活成本仍需注意。
完整契约见[预处理参考](../reference/preprocessing.md)。
