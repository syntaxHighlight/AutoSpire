# 任务 17：正式数据集的一次性动作 IR 迁移

这些脚本只用于本票固定数据集，不由生产加载器导入。脚本从原始数组轨迹中补齐公开动作 IR，
保留全部数值 NPY 成员、原生命令、来源身份、动作顺序和转移证据；同时重绑 SQL 索引、
三类长度索引和派生缓存身份。旧派生元数据为 v2／8 字段，新派生元数据为 v4／10 字段。

从项目根目录运行，保持当前任务 17 的实现及 uv 环境：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python \
  .scratch/query-scene-interleaved-flow/migration/migrate_action_ir.py \
  --source .local/data/replay-traces-merged-20261026 \
  --destination .local/data/replay-traces-merged-20261026-action-ir-v3-staging \
  --report .scratch/query-scene-interleaved-flow/migration/full-migration.json
```

首次执行要求暂存目录不存在。中断后，先确认旧迁移进程已经退出，再对相同原始输入、
暂存目录和当前实现追加 `--resume`。续跑逐条从原始输入重建 IR 和统计，核验已提交行的
来源、SHA、大小、完整元数据及全部非元数据 NPY 字节后复用；未提交行重新转换。
不支持并发迁移，也不应在核验完成前把暂存目录交给训练。原始目录始终只读。

独立读回检查全部 SQL 行、原始和派生元数据、动作结构、转移证据、长度索引校验和及
训练／验证成员。全部数值数组在迁移写回时逐成员比较，续跑复用时再次逐成员比较。

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python \
  .scratch/query-scene-interleaved-flow/migration/verify_action_ir.py \
  --source .local/data/replay-traces-merged-20261026 \
  --destination .local/data/replay-traces-merged-20261026-action-ir-v3-staging \
  --report .scratch/query-scene-interleaved-flow/migration/full-readback.json \
  --migration-report .scratch/query-scene-interleaved-flow/migration/full-migration.json
```

`--migration-report` 允许在迁移运行时跟随已提交行，并等待完成报告；离线完整读回时可省略。
迁移及读回报告都必须完整覆盖 4,551 条成功轨迹、1,614,145 次决策，失败项为空，
操作分布和训练／验证成员一致，然后才能切换目录。

最终目录切换使用同一文件系统内的重命名：原始正式目录保留为
`.local/data/replay-traces-merged-20261026-before-action-ir-v3-20261030`，暂存目录改为
`.local/data/replay-traces-merged-20261026`。切换后再次通过正常加载入口核对数据集身份，
结果写入 `publication.json`。重命名不修改原始输入内容。需要重新读回时，把上方命令的
`--source` 改为备份目录、`--destination` 改为正式目录，并省略 `--migration-report`。

证据文件：

- `inventory.json`：迁移前产物盘点、原生回放保持不变的依据及身份更新范围。
- `full-migration.json`：全量操作分布、原生命令摘要、数组保留字节数、划分和耗时。
- `full-readback.json`：独立全量读回结果和转移证据校验和。
- `publication.json`：实际目录切换、原件位置及切换后正常加载结果。
- `full-migration.log`、`full-readback.log`：有界的每 100／200 条进度日志。

此次迁移从已提交的 1,483 条暂存记录续跑，读回检查与迁移并行。报告耗时包含续跑核验和
并行读回的资源竞争，不作为生产训练加载器的独立性能测量。

脚本检查：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . pytest -q \
  .scratch/query-scene-interleaved-flow/migration/test_migrate_action_ir.py
UV_CACHE_DIR=.local/cache/uv uv run --project . ruff check \
  .scratch/query-scene-interleaved-flow/migration
UV_CACHE_DIR=.local/cache/uv MYPYPATH=src uv run --project . mypy --strict \
  .scratch/query-scene-interleaved-flow/migration/migrate_action_ir.py \
  .scratch/query-scene-interleaved-flow/migration/verify_action_ir.py
```
