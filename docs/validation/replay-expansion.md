# 重放扩展盘点

2026-10-06。并行盘点 Spire Codex 新来源与现有转换失败。新增数据独立保存，未并入训练集，也未启动训练。

## 来源与准入

游戏版本继续接受 `v0.111.0` 的任意构建后缀，保留完整版本作为来源证据；候选准入不代表固定本地引擎可重放所有构建。现有特殊旧版本别名仍需列表版本佐证。

本轮使用匿名接口、60 请求/分钟、最多 200 次来源下载、128 MiB 响应体预算。来源列表按单人和游戏版本枚举，没有先按胜负过滤。下载批次按列表顺序取前段，不是随机样本。旧来源通过 manifest 复用。

修复后的分页器完成两轮刷新，共观察到 5,335 条来源，比 10 月 4 日的 4,844 条新增 491 条，旧列表来源均仍在本轮列表中。结果于北京时间 2026-10-06 17:40 完成；[盘点证据](evidence/replay-expansion-census-2026-10-06.json)保存筛选统计与文件指纹。只有本轮限量部分经过来源筛选，不能把整个列表当成兼容数据集。

本轮 200 条全部是旧盘点之外的新来源：103 条通过候选筛选、92 条排除、5 条不可访问，读取响应体 13,679,268 字节。排除原因：77 条声明 gameplay mod、7 条每日挑战或 modifiers、3 条记录器版本不支持、2 条缺少开局、3 条控制台记录。103 条候选均为 v7，候选不等于重放成功。

103 条候选覆盖 IRONCLAD 33、SILENT 22、REGENT 17、NECROBINDER 16、DEFECT 15；列表胜局 25、败局 78。其中 A0 仅 4 条，说明继续按最新来源顺序下载并不能自动改善当前 A0 训练目标的分布；后续批次应按角色、进阶和深度补缺。

下载器现支持 `total_is_lower_bound`：总数只是下界时继续读到短页或空页；`--refresh-index` 保留筛选与下载缓存并重新枚举。增加楼层、放弃状态和新筛选记录的模组元数据。已有终态筛选记录不会自动补齐这些字段。接口没有快照游标，两轮对账仍是观察到的盘点，不保证实时全量快照。

上游依据：[列表路由](https://github.com/ptrlrd/spire-codex/blob/main/backend/app/routers/replays_browse.py)、[分页实现](https://github.com/ptrlrd/spire-codex/blob/main/backend/app/services/runs_db_mongo.py)。

## 记录器兼容范围

v7 继续走现有严格准入和状态核验。仅声明不影响玩法的模组可通过现有环境筛选；未知环境不自动视为无修改。控制台修改、缺少开局、多人、未支持的每日挑战或 modifiers 继续排除。

v6 具备进一步适配基础，但本轮没有将它加入训练准入：

- [v6 增加 RNG、实例 ID 和遗物移除记录](https://github.com/ptrlrd/spire-codex-mod/commit/205c5ee8953705fef7d2a9fde70432a54b42fe53)，与现有重放核验有较多共同信息。
- [v7 修复批量和随机变形的记录](https://github.com/ptrlrd/spire-codex-mod/commit/126ff1f2b103fa5eb357c8b558978f893282ca34)，因此旧格式不能仅修改版本条件就宣称兼容。
- 抽查公开 v6 来源 `9ba4cc30aa64703b`、`7948c6291f41068f`，均为 `v0.111.0+41cef1ea`、记录器 `v1.0.17`，但缺少 `mods` 和 `harmony_owners`。记录器版本无法证明没有其他流程修改。[环境记录的上游变更](https://github.com/ptrlrd/spire-codex-mod/commit/c45b4e9b4a39f0cf56f3367048e01e6e8739b9c9)解释了新增这些证据的原因。

因此 v6 的下一步是补充独立环境证据并验证代表轨迹，而非直接放开。v5/v4 缺少更多核心字段，暂未证明可适配。此前拒绝的 487 条 v6、451 条 v5、12 条 v4 是调查候选数量，不是可新增训练轨迹数量。

## 失败分析与优先级

基于现有 323 条来源逐条核对原始内容 SHA256，统计报告停止序号之后的原始事件。[逐条证据](evidence/replay-expansion-yield-2026-10-06.json)保留 primary error 和 restart_error；聚合优先使用 restart_error，以免遗漏重载原因。

这些后续事件可能包含被撤销分支，数量仅表示值得调查的范围，不是可恢复样本数，也不能跨重叠分类相加。

1. **重载边界和被撤销尝试校验。** 73 条 `not terminal` 中 42 条还带有 restart_error，其中 41 条停止点后有战斗，共 450 个原始 combat_start。全批按 restart_error 分类，`unsupported room` 28 条对应 338 个后续战斗开始，`missing exit/header boundary` 24 条对应 269 个。`abandoned attempt failed validation` 则有 46 条、795 个后续战斗开始，但它是上层错误，必须先追到具体失败，不能直接跳过被撤销尝试的校验。代表：`1005ed9a1c6f9944`、`1129df0fab5ca23e`、`96db1e6a642daf64`。
2. **初始敌人与敌人数差异。** 按 primary error 分别为 14 条/187 个、14 条/225 个后续战斗开始。已有样本少不代表收益低，早期失败可能截断整局；优先核对初始化、环境和重载上下文。代表：`a8a767720c6a5b46`、`2374957cc01474e7`。
3. **奖励、药水实例和选择记录。** `reward mismatch` 9 条/110 个后续战斗开始；药水实例歧义 11 条/76 个；选择记录缺失 9 条/58 个。从代表轨迹建立回归后再扩到同类，避免按结果猜测实例对应关系。

不能单凭 `left_run` 或 `is_game_over=false` 判断原始游戏没打完：旧批次有 8 条标记胜利的 not-terminal 来源，尾段包含 Architect 终局线索。来源胜负、记录器结束状态、引擎核验通过的终局必须分别报告。

使用当前引擎重新执行 `a8a767720c6a5b46`、`2374957cc01474e7`、`1005ed9a1c6f9944`、`66da187ab609b06f`，分别仍在初始敌人、敌人数、未到终局、10 秒决策等待处停止。结果在 `.local/data/replay-expansion-probes-2026-10-06/`，没有覆盖历史转换结果。此次完成根因候选排序与复现，尚未修复这些重放机制。

## 新来源试重放

试验目录 `.local/data/replay-expansion-pilot-2026-10-06/`。从当时已下载的新来源中，按角色和列表胜负各选至多一条；只有 7 条，缺少 REGENT 和 NECROBINDER 败局组合。这是诊断样本，不估计全站成功率。

7 条中 6 条贡献 1,667 个已校验决策，覆盖 53 场战斗；其中 442 个非战斗决策，284 个来自部分重放。DEFECT 来源 `89b46d3d21997f74` 完整胜利重放通过，贡献 527 个样本。其余停止原因包括奖励、事件选项、变形目标、手牌差异和未到终局。[试重放证据](evidence/replay-expansion-pilot-2026-10-06.json)保留逐条结果及指纹。

全部 1,667 个样本通过观察编码和合法动作往返；批次报告核对来源哈希、样本数量、引擎/转换器指纹及验证边界。未执行冻结训练词表检查，未与旧数据合并划分，不能直接称为已接入训练。

下载器和游戏版本兼容的定向测试 26 项通过，相关 Ruff 和 diff 空白检查通过。

## 复现

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.ingestion.download \
  --output .local/data/replay-census-2026-10-06 \
  --cache-manifest .local/data/replay-decisions-2026-10-04/manifest.json \
  --max-candidates 10000 --max-downloads 0 --max-body-bytes 134217728 \
  --requests-per-minute 60 --workers 2 --refresh-index

AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet" UV_CACHE_DIR=.local/cache/uv \
uv run --project . python -m autospire.replay.execution.converter \
  --dataset .local/data/replay-expansion-pilot-2026-10-06 --engine vendor/sts2-cli \
  --include-noncombat --profiles data/replay-profiles-v1.json --reuse

UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.validation.report \
  --dataset .local/data/replay-expansion-pilot-2026-10-06 \
  --output .local/data/replay-expansion-pilot-2026-10-06/replay-report.json
```

上面第一条只刷新列表；后续下载需显式设置本轮 `--max-downloads`，已有筛选终态不会重复下载。

## v6/v7 原始归档

用户随后明确将范围改为先完整归档 `v0.111.0` 各构建的单人 v6/v7 日志。
`v0.110.0` 是笔误；它的空列表检查不计入本批。

归档入口 `src/autospire/replay/ingestion/archive.py` 使用固定的 5,335 条来源列表，复用已有
426 条来源的原始文件并验证内容哈希。用户进一步指出可按时间顺序在旧格式区段停止；
因此使用 `2026-09-27T00:00:00Z` 为上传时间下界，检查其中 2,050 条，跳过更早的
3,285 条。此下界早于官方 v6 升级提交的 `2026-09-27T19:00:58Z`，保留了当天缓冲；
不是“看到第一条 v5 就停止”，因为新版上传中仍混有零星旧格式日志。逐条检查时间
而非依赖字典顺序，包含刷新时追加到列表末尾的新来源。时间边界属于本批采集范围，
并未验证每条被跳过来源的记录器版本。

v6/v7 即使缺少模组字段、含流程修改或控制台
记录、capture 不完整，也保存原始内容和标记，供后续调查。其他记录器版本只记录
排除原因。此处扩大的是原始资料归档范围，现有训练准入没有放宽。

清单名为 `archive-manifest.json`，明确标记 `raw_archive_only` 和尚未评估训练资格，
不会生成转换器默认读取的 `manifest.json`。已有文件可通过多个 `--cache-manifest`
复用；归档状态逐项保存，重跑同一命令恢复尚未完成项。

限流默认按接口的 120 次/分钟启动，响应头可上调或下调，去掉固定初始等待和折扣
系数。耗尽配额和 429 遵循 `Retry-After` 与 reset；成功且仍有配额的响应不会因为
携带 `Retry-After` 而暂停。实时配置可能改变，以运行状态和响应头为准。

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.ingestion.archive \
  --output .local/data/replay-archive-v0.111.0-v6-v7-2026-10-06 \
  --game-version v0.111.0 \
  --submitted-since 2026-09-27T00:00:00Z \
  --source-index .local/data/replay-census-2026-10-06/index.json \
  --cache-manifest .local/data/replay-decisions-2026-10-04/manifest.json \
  --cache-manifest .local/data/replay-census-2026-10-06/manifest.json
```

本轮原始响应体预算为 1 GiB，4 个 worker 共享同一速率调度；不启动重放或训练。

归档于北京时间 2026-10-06 18:05 完成，随后完整性复核通过：

| 结果 | 数量 |
| --- | ---: |
| 时间范围内检查来源 | 2,050 |
| 归档 v7 | 1,081 |
| 归档 v6 | 490 |
| 其他记录器版本 | 462 |
| 404 不可访问 | 17 |
| 按时间范围跳过，未逐条验证版本 | 3,285 |

共 1,571 条归档，复用 426 条，新增保存 1,145 条。归档引用的压缩文件总计
175,417,483 字节（约 175 MB），解压总计 884,823,364 字节；本轮累计读取响应体
129,536,774 字节。最终恢复检查逐条解压、核对原始内容 SHA256、解析 JSON，全部通过，
没有新增网络传输或待重试项。

490 条缺少模组环境元数据，412 条声明 gameplay mod，79 条含控制台事件；这些是
相互可能重叠的证据标记，不是训练资格结论。原始归档中包含模组角色，后续准入仍需
独立筛选。此次未运行归档数据的重放或训练。

归档/限流/游戏版本相关测试 45 项通过，Ruff 及 diff 空白检查通过。
[归档验收证据](evidence/replay-archive-v6-v7-2026-10-06.json)保存统计、实现与清单指纹。
