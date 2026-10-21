# 用配置文件运行重放验证

后续批次回归共用一份 YAML，通过 `scripts/replay.py` 执行。相对配置路径和 YAML 内路径以仓库根目录为基准；显式命令行参数覆盖 YAML，未指定的参数保留配置值。

默认配置 `ir-sql.yaml` 直接读取下载数据库，通过初筛的 v7 来源均会进入批次；成果只写 SQL。

已验证的进程复用组合见 `process-reuse.yaml`。修改 `sources` 选择来源集合，修改 `output` 隔离实验结果；并发、预算、初始化和优化开关也放在同一文件中。

```sh
# 预检查，不启动批次
.venv/bin/python scripts/replay.py check --config configs/replays/process-reuse.yaml

# 构建并直接发布已执行 IR
.venv/bin/python scripts/replay.py run --config configs/replays/process-reuse.yaml

# 查看结果和进一步隔离审计，沿用配置中的 output
.venv/bin/python scripts/replay.py report --config configs/replays/process-reuse.yaml
.venv/bin/python scripts/replay.py audit --config configs/replays/process-reuse.yaml

# 单包复播也读取配置中的 engine 和 dotnet
.venv/bin/python scripts/replay.py replay --config configs/replays/process-reuse.yaml --package /path/to/package.json
```

单包 `replay` 只从共享配置读取运行时路径。包内 start、profile 和验收身份保持不变，使用 fresh 进程；配置中的批次 output 不作为单包输出。已有包仍须使用与其身份匹配的引擎；配置文件不会放宽身份检查。不指定配置时，原有 `--engine`、`--dotnet` 用法继续可用。

临时对照可以覆盖配置，例如关闭跨来源热复用和相邻缓存，改用 full 证据，并写入另一目录：

```sh
.venv/bin/python scripts/replay.py run --config configs/replays/process-reuse.yaml \
  --no-session-reuse --no-cache-adjacent --replay-evidence-profile full \
  --output .local/data/replay/full-fresh-comparison
```

该命令保留 YAML 中的 probe_cache（最终初始化推断结果缓存，中间候选不落盘）。若要测完全无持久缓存基线，另存一份 YAML 并设置 `probe_cache: null`、`reuse: false`，避免把初始化结果缓存或包缓存混入对照。`reuse` 表示包复用，`session_reuse` 表示进程内会话复用。

这些入口用于真实回放回归；pytest 单元测试继续使用各自隔离的测试数据，不受运行配置影响。

## 同一配置运行多次

`process-reuse.yaml` 已启用以下配置：

```yaml
output: .local/data/replay/process-reuse
output_mode: runs
snapshot_store: .local/data/replay/shared
```

每次 `run` 自动创建 `output/runs/<运行ID>/`，通过 `replay.sqlite3` 保存运行元数据、状态、IR 包和审计结果；命令的 JSON 输出包含实际目录和运行 ID。运行 ID 使用 UTC 时间加随机后缀，无须手动改路径。旧的结果目录不会迁移或覆盖。

冻结的源码和引擎位于 `snapshot_store/snapshots/<内容摘要>/`。相同内容跨运行、跨配置共享，内容变化生成新快照；并发发布加锁，复用前校验内容，损坏报错。不同配置填写相同 `snapshot_store` 即可共享。未指定时，多次运行模式使用 output 根目录作为存储位置。

```sh
# 列出该配置的历次运行，最近启动的在前
.venv/bin/python scripts/replay.py runs --config configs/replays/process-reuse.yaml

# 默认查询最近启动且已在 SQL 写入运行元数据的运行（它可能仍在进行）
.venv/bin/python scripts/replay.py report --config configs/replays/process-reuse.yaml

# 精确查询或审计某一次；运行 ID 从 runs 输出取得
.venv/bin/python scripts/replay.py audit --config configs/replays/process-reuse.yaml --run-id <运行ID>
```

共享的是不可变运行时快照，包、状态和诊断仍属于各次运行。包缓存不会因此跨运行命中；探测缓存是否共享仍由 `probe_cache` 控制。原始来源沿用现有内容哈希检查，外部 dotnet 运行时沿用身份校验，本次没有把它们改为快照副本。

不设置 `output_mode` 时仍为 `single`，保留旧版直接写入 output 的行为。`--output` 在多次运行模式下覆盖的是根目录。查询旧目录可使用旧配置，或将 `--output` 直接指向具体运行目录。

## 中断后续跑

正常 Ctrl+C 后可以在同一运行目录继续，不创建新批次：

```sh
.venv/bin/python scripts/replay.py resume --config configs/replays/process-reuse.yaml --run-id <运行ID>
```

`resume` 使用该次数据库中保存的配置和来源集合，当前 YAML 只用于定位运行根目录；省略运行 ID 时选择最近一次。它保留已记录结果，未处理来源继续构建，已记录的失败不自动重试。运行目录仍被占用时拒绝续跑。运行时身份、来源输入或保存配置不一致时明确拒绝，不能把不同版本混入同一批次。

构建过程中已在原生引擎执行并确认的 IR 直接发布。日常配置不再接受 `verify`，命令行不再提供 `--verify`、`--no-verify` 或 `validate`。批次报告不记录额外验收状态或耗时；`audit` 和 `replay` 保留为显式开发审计/复播入口，底层独立复播实现暂留。
