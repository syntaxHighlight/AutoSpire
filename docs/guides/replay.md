# 处理回放数据

先按[环境准备](setup.md)准备引擎和 .NET 9，以下命令从项目根执行。
不传 `--config` 时读取 `configs/replays/ir-sql.yaml`，处理下载数据库
`.local/data/replays-v7/acquisition.sqlite3` 中通过初筛的全部 v7 来源（不限胜利标签）。
下载新数据见[v7 下载](download.md)。可用 `--manifest PATH` 指定另一下载数据库或固定 JSON 来源清单。
配置中的相对路径以项目根为基准。

需要直接生成训练数据时，使用 `uv run --project . python -m cli.data run`。
它会连续执行 replay 和 preprocess，两阶段共用本批冻结的本地引擎；
中断后使用 `cli.data resume`，详细说明见[训练输入预处理](preprocessing.md)。

## 构建与审计

每批使用新的输出目录：

```sh
uv run --project . python -m cli.replay check
uv run --project . python -m cli.replay run --output .local/data/replay/new-run --workers 6 --no-reuse
uv run --project . python -m cli.replay status --output .local/data/replay/new-run
uv run --project . python -m cli.replay audit --output .local/data/replay/new-run --workers 6
```

`run` 发布已在原生引擎执行成功的完整路径或可执行前缀。
`audit` 使用批次冻结的清单和运行时隔离复播，每完成一条就更新结果；有失败时返回非零退出码。

## 查看结果

| 存储 | 用途 |
| --- | --- |
| `replay.sqlite3` | 批次配置、来源清单、逐来源适配结果、IR 包和隔离审计结果 |
| `snapshots/` | 冻结的代码与原生运行时；配置共享存储时位于共享目录 |

新批次不再生成持久的 `run.json`、`status.json`、`packages/` 和 `regression.json` 文件。
用 `status` 查看摘要、`report` 查看逐来源结果；报告中的 `package` 是数据库内的逻辑路径，
仍可直接传给 `replay --package`，不要求该路径存在实体 JSON 文件。
工作进程间的临时 JSON、显式导出的 `--records` 文件和运行时快照保留原格式。

批次成果只读写 SQL，不迁移或回退读取旧 JSON 批次。请为新构建选择空输出目录。

来源胜利标签不保证原生回放获胜。查看 `native_result` 判断实际终局，
`completed_combats` 统计保留路径中有原生完成回执的战斗；`actions` 包含恢复后废弃的命令，不能当作训练样本数。

## 准备训练输入

独立执行已有包并保存复播记录：

```sh
uv run --project . python -m cli.replay replay \
  --package PATH --engine PATH --dotnet PATH --records PATH
```

IR 包不含训练张量或动作 token。正式批量导出使用[训练输入预处理](preprocessing.md)：
执行确定 IR 并导出观察后，保存可由训练入口直接读取的预打包轨迹。
常规复播不计算或比较逐步状态摘要；独立验收使用显式 `audit`。
上面的 `--records` 用于单包显式导出；日常训练无需手工拼装轨迹清单。

搜索预算、性能选项、格式契约和历史验收见[回放参考](../reference/replay.md)。
