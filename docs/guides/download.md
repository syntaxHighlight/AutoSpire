# 下载 v7 回放

在项目根执行以下命令，无需启动游戏引擎。当前游戏版本选 `v0.111.0`。

## 下载与续传

```sh
uv run --project . python -m replay.ingestion.archive \
  --game-version v0.111.0 --recorder-version 7 \
  --output .local/data/replays-v7 --refresh-index --old-version-streak 0
```

索引、分页进度、下载状态、筛查结果和压缩回放原文都保存在输出目录的
`acquisition.sqlite3`。下载器只读写数据库，不再生成 JSON 清单和 `raw` 文件。
每页只提交有变更的来源和分页进度；每个下载结果与压缩原文在同一事务中提交。
下载时会检查传输和压缩数据的完整性；失败时不提交成功记录，也不留下半成品回放文件。

重复执行直接复用已入库归档，不再解压或全量校验已有归档的哈希。
只有旧归档缺少筛查元数据或需要重新筛查时，才会解析；收窄版本范围时使用已存元数据。

`--refresh-index` 按来源时间倒序查找新增来源：已有完整索引时，遇到旧来源后扫描完
边界时间戳组即停止，避免漏查跨页的同时间戳来源。缺少可靠时间戳时改为完整扫描；
首次建立索引也会完整扫描。中断后保留刷新前的边界，不把本轮刚发现的来源当作旧边界。
这一机制假设服务端按时间倒序列出来源，不支持向旧时间位置补插来源。
只需继续下载已发现的来源时，可以去掉 `--refresh-index`。

`--old-version-streak 0` 关闭连续遇到旧格式后的提前停止，避免因此漏查更早的 v7。
默认上限仍为 20,000 个候选、跨续传累计 1 GiB 传输预算。达到上限后，需提高
`--max-candidates` 或 `--max-body-bytes` 再继续，不能视为已完成全量下载。

默认 4 个 worker，可用 `--workers 1|2|4` 调整。API key 可通过 `--api-key-file PATH` 提供；
不提供时匿名下载。worker 数量只影响下载并发，不改变发现分页和全局请求速率。

旧 JSON/文件数据通过一次性脚本迁移，下载器不提供自动迁移或双写兼容。
现有 `.local/data/replays-v7` 成果已迁入 SQLite，重复的旧 JSON 清单和原始文件已清理。
旧的 `--cache-manifest`、`--source-index` 文件输入参数已移除。

只需下载通过初筛的候选时，也可使用 `python -m replay.ingestion.download --output PATH`；
该入口同样写入 SQLite，固定筛选 v7，默认候选数和下载数上限均为 6,000。
两种采集策略需使用不同输出目录。

## 回放读取接口

数据库通过 `run_hash` 关联 `index_runs`（来源元数据）、`source_state`（下载与筛查状态）
和 `journals`（`compressed` 列保存 gzip 原文）。前两表的 `value` 列为 JSON，
可用 SQLite 的 `json_extract` 查询；`PRAGMA user_version` 标记数据库格式版本。
读取单条原文可以调用 `Store.read_journal(run_hash)`，或只读连接查询 `journals`。

回放入口可以直接读取 SQLite：

```sh
uv run --project . python -m cli.replay check --manifest .local/data/replays-v7/acquisition.sqlite3
uv run --project . python -m cli.replay run --manifest .local/data/replays-v7/acquisition.sqlite3 \
  --output .local/data/replay/sql-run
```

输入只选已下载且通过初筛的 v7 来源，构建前和实际加载时都会检查来源哈希。
每批的适配结果和 IR 包保存在输出目录的 `replay.sqlite3`。
初筛通过仍需原生回放验证，不能直接作为训练数据。
后续状态查看和审计见[回放指南](replay.md)。
