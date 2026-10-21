# 无色药水回放验收

2026-10-18，固定游戏 public-beta build 24724944（v0.111.0+41cef1ea）、.NET 9.0.20。

## 行为与范围

Python IR 和原生初始化白名单增加 COLORLESS1–5。无色配置不会加入开局组合；只有紧邻的、同楼层的人类单选明确来自无色药水，且实际候选缺少来源所选牌时，才产生最多 31 个其他配置。去重键为排序后的完整锁定节点元组，其他域的重试保留已有无色配置。

使用药水前，私有构建接口 `replay_colorless_options` 在原生同阶段 RNG 副本上枚举 32 种无色配置。它复用原生牌池过滤和随机抽取，不创建实际卡牌，不推进真实 RNG。未知生成方法补丁使预览返回不支持。结果只调整候选顺序，仍通过正常原生动作执行、来源选择校验和独立复播验收。最终 IR 不依赖预览接口。

调度器按可执行前缀深度、生成匹配提示依次排序；已排队配置在同深度得到匹配提示时可以提升，旧提示不会被同深度的非匹配提示降级。未匹配配置保留，搜索和恢复共用原有预算。

## 真实结果

来源 `c4b6385a50cfe6f6`，SHA256 `603981c51ade6fe7f842670a46ec174ee778dba4bce2364d3bbdd94dc91a45b6`。来源 index 550 使用无色药水，index 551 选择 ENTROPY。固定使用前状态的 `combat_card_generation=0`，全解锁配置实际生成 PURITY、RESTLESSNESS、MIND_BLAST；32 种配置中，只有锁定 COLORLESS4/5 会生成 ULTIMATE_DEFEND、ENTROPY、AUTOMATION。真实引擎测试重复预览后再使用药水，验证实际结果一致。

| 对照 | 动作 | 完成战斗 | 搜索次数 | 恢复次数 | 独立复播 |
| --- | ---: | ---: | ---: | ---: | --- |
| 同版禁用本功能 | 41 | 2 | 60 | 40 | 通过 |
| 本轮实现 | 56 | 2 | 64 | 39 | 通过 |

这是同一来源、同一引擎和参数的功能消融。基线仅禁用 `owned_colorless_pick`，从而关闭药水预览和无色冲突重试；它不是冻结的历史实现。历史批次已有 45 个动作，因此相对历史增加 11 个动作，同版消融则增加 15 个动作。两种基线不混算。

原预算保留：`search_limit=64`、`reload_limit=40`、`time_budget=180`、`backtrack_limit=256`、`timeout=30`、`initialization=infer`、`recovery=True`、`verify=True`。本轮最佳前缀推进到 source index 609，后续搜索仍耗尽预算，完成战斗数未增加。预览每次检查固定 32 个配置，不对随机结果做二分，也不依据目标牌是否存在于静态牌池排除配置。

无关完整来源 `0da437959525faff` 的同版禁用/启用结果均为 849 个动作、24 场战斗、5 次搜索、3 次恢复，完整执行并通过独立复播；两次最终 IR program 和执行摘要 digest 也完全一致。

## 验证

从项目根执行，`UV_CACHE_DIR=.local/cache/uv`：

- `uv run --project . pytest tests/replay tests/game/engine/test_colorless_preview.py -m 'not integration' -q`：663 通过；6 个 HTTP 本机绑定测试受沙箱限制，单独在沙箱外重跑 `tests/replay/ingestion/test_transport.py -q`，6 个全部通过。
- `uv run --project . pytest tests/game/engine -m 'not integration' -q`：144 通过、2 跳过。
- `uv run --project . pytest tests/replay/compilation/test_initialization_scheduling.py tests/replay/compilation/test_colorless.py -q`：21 通过，覆盖同深和更深的提示提升、来源归属边界、无色配置保留、预算及协议异常。
- 设置 `AUTOSPIRE_ENGINE=$PWD/vendor/sts2-cli`、`AUTOSPIRE_DOTNET=$PWD/.local/runtime/dotnet/dotnet`、`DOTNET_PROCESSOR_COUNT=1`，运行 `uv run --project . pytest tests/game/engine/test_colorless_preview.py -q`：1 个真实引擎测试通过。
- `dotnet build vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj --no-restore`：0 警告、0 错误。改动文件的 Ruff 和 10 个源文件的严格 mypy 均通过。扩大至整个 `src/replay` 的 mypy 有 153 条既有错误，集中在未修改的 11 个文件，本轮未扩大修复。

长期夹具为 `tests/fixtures/replay_colorless_potion.json`，只含重现药水前状态所需的显式初始化和指令；测试不依赖本地诊断产物。原始定向诊断记录位于 `.local/diagnostics/ticket29-2026-10-18`。

Ticket 29 继续开放。正常历史槽位闭包和未选奖励、商店的正向证据仍未实施，本轮未做全量来源回归，也未证明能新增完整战斗或完整对局。
