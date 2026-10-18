# 本轮冻结基线（2026-10-17）

修改生产代码之前，以现有 `prepare_snapshot` 冻结当前 dirty 有效源码、原生源及有效 DLL，另外完整复制 .NET 运行时。`freeze.json` 指定身份、HEAD、冻结路径；`native-source-checksums.json` 记录四个 dirty/新增原生源的 SHA-256 均出现在同期 portable PDB；本轮真实水晶球预览请求也成功。未重新编译或覆盖用户 DLL。`dirty.patch`、`native-dirty.patch` 只记录差异，完整有效文件以冻结目录为准。运行时每文件摘要见 `runtime-sha256.json`。

最小基线四条都已重新完成来源→构建包→fresh 独立复播，结果见 `summary.json`，逐来源完整包、固定 job 和指标在 `build/`、`verify/`。历史结果仅用于找来源，以下都是本轮执行值。

| 来源 | 当前覆盖类型 | 构建墙钟秒 | fresh 验收墙钟秒 | 物理动作 | 来源恢复 | 初始化重试 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ab86d673b028db0f | 正常长路径，858 动作胜利 | 8.532 | 5.687 | 858 | 0 | 0 |
| 4e53b3cc8d60a0b7 | 水晶球 + 来源恢复，1060 动作胜利 | 10.420 | 7.780 | 1060 | 20 | 0 |
| 3ed70e4fdeb4b10e | 初始化困难，163 动作预算前缀 | 22.713 | 2.690 | 5270 | 32 | 32 |
| 6c56122fd052325e | 含 transfer 的来源恢复，865 动作前缀 | 11.026 | 8.131 | 865 | 1 | 0 |

四条 fresh 验收全部 passed、最终摘要与构建一致。保留完整 IR、操作位置、终局、动作/战斗数、逻辑预算与 search_trace，可逐指令对比。另以 fresh 进程实际生成并核验四例逐指令累积摘要侧车：858/1100/165/867 条，长度与最终 IR 完全一致，末项与构建摘要一致，见各 verify 目录的 instruction-digests.json；后续变体可逐位置定位差异。该诊断轮与初轮计时分开，不把侧车写盘混入初轮计时。所有 response 只计字节数、不留 frame，不保存全 wire。request 包含原生执行、传输和解析，observe 包含 canonical，不能把嵌套计时相加。原生结束内存采样在构建报告 host events，Python 峰值在 result；峰值、采样值不混称。

**绑定回退的现状：** 旧唯一绑定案例 4e53 在当前代码中不再回退，因此本轮绑定回退为 0，相同初始化的重复前缀动作也为 0。计数按相同初始化和全部先前指令的滚动摘要识别，不能把不同解锁配置的相似命令算作安全可复用前缀。初始化困难案例的 5270 动作主要来自 33 个不同初始化尝试，不能声称搜索快照可省去这些成本。现有 `test_search_v5.py` 提供绑定冲突协议边界；任务 09/10 仍必须补真实适用案例，不能使用本轮零样本证明搜索复用收益。

## 冻结条件与复现

- 四条共享一个新建、初始为空的 probe-cache；各来源独立请求首次冷算，没有用历史缓存冒充新实验。
- initialization_history 固定为空，infer；search_limit=64、reload_limit=40、backtrack_limit=256、time_budget=180、timeout=30。这是本轮固定条件，并非复刻上一轮逐来源历史。
- 包复用关闭，显式新构建；构建 host session_reuse=true，cache_adjacent=true，core_v1。验收是新 Python 进程及 fresh 原生，不共享构建 host、probe-cache 或搜索状态。
- 顺序运行、至多一个原生进程、DOTNET_PROCESSOR_COUNT=1。没有 40/24 全量扩张。
- `requests.json` 与 `sources/` 冻结原始输入；源码与 DLL 从 freeze 指定的 snapshot 读取，启动器从冻结 runtime 读取。Python 使用现有项目 uv 环境，依赖版本由 effective identity 与项目锁文件约束。
- 可执行入口为 `experiments/replay-performance-next/baseline/run_baseline.py`；它调用冻结测量脚本逐个构建，然后独立 verify。重复实验应复制请求到新的输出目录并给独立 probe-cache；不能覆写本次证据或把已有包当构建命中。
- 日常命令入口：`UV_CACHE_DIR=/private/tmp/autospire-analysis-uv uv run --project . --no-sync python scripts/benchmarks/replay_build.py <job.json>`；运行前设 `PYTHONPATH=<snapshot>/snapshot/src`、`AUTOSPIRE_DOTNET=<frozen runtime>/dotnet`、`DOTNET_PROCESSOR_COUNT=1`。job 的 engine、identities、source 路径必须保持一致。

额外水晶球 ed293c6cfe485a03 已完成：180 秒构建预算耗尽，507 动作/19 战斗的前缀 fresh 复播通过；作为有时限搜索补充，不作为固定工作量提速对照或最小四条基线完成条件。初轮脚本留为 experiments/replay-performance-next/baseline/initial_measurement.py，测量代码摘要见 measurement-identities.json。尚未进行三轮交错对照，不能给出提速比例；留给各切片及任务 11。测量脚本 ruff 和 strict mypy（MYPYPATH=src、follow-imports=silent）通过。
