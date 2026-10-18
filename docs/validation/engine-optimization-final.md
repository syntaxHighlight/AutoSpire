# 引擎优化固定集合验收

> 历史验收记录：其中旧运行时已删除，产物仅留作历史证据，旧基准脚本已退役。当前入口及删除范围见[清理记录](replay-runtime-cleanup.md)。以下命令仅记录当时运行条件。

2026-10-14 完成 06，01–05 的实现与各自验收均已核对。
固定 40 条来源的编译、内置验证、额外独立复播和重复测量已完成；最终全仓检查无新增失败，
保留两项已确认的既有选择元数据失败，不能宣称全套绿色。

## 结果与计数

与[冻结基线](engine-optimization-baseline.md)逐来源比较，仍为 **27 条原生完整胜利、13 条已验证前缀**，
0 条无产物、0 条内置验证失败，覆盖 **851 场完成战斗**；额外独立复播 **40/40 passed、0 errors**。
来源的 win 标签仍为 40，不用它代替原生胜利。

40/40 来源的实际执行流完全一致：将新 IR 的自动回执展开后，每条命令的来源位置、动作、参数、
决策与 guard 均匹配旧版，capture/restore/checkpoint 的顺序与语义也一致。
40/40 独立复播检查点前缀保持，包括资源、终局与适用来源事实；搜索次数、覆盖和失败位置未变。
没有通过增加预算、减少路径、重新筛选来源或放宽证据获得改善，**0 个语义回归**。

| 口径 | 基线 | 候选 |
| --- | ---: | ---: |
| 实际成功命令响应 | 36,205 | 36,205 |
| 外部显式命令 | 36,205 | 35,922 |
| 政策 1 自动命令 | 0 | 283 |
| IR 总指令 | 38,578 | 38,469 |
| IR action 指令 | 36,205 | 35,922 |
| IR advance 指令 | 0 | 174 |
| capture / restore / checkpoint | 174 / 283 / 1,916 | 174 / 283 / 1,916 |
| canonical action 指令 | 32,419 | 32,146 |

36 条来源使用了新自动回执，4 条未改变；其中 109 个自动步骤融合进未提交末尾 action，
因此实际总 IR 减少 109 条，而不是把 action 减少的 283 条都算作总指令减少。
273 条旧 canonical action 由相同来源位置与 guard 的自动回执接管；其余自动动作原本不属于 canonical 范围。
这里是配对 IR 计数，未运行新训练导出或正式训练，不能直接当作新数据集样本数量。
实际动作量没有减少，自动动作不会新增策略 Transition；执行与原生效果完成仍分开核验。

原来的 13 条前缀都保留了同一停止点：

| 来源 | 已完成战斗 | 停止原因（新旧相同） |
| --- | ---: | --- |
| `113856ac98d52e2d` | 18 | 房间入口仍有未完成选择 |
| `2390aac8b5b567b1` | 19 | 共享恢复/搜索次数预算耗尽 |
| `3891613a483b75cd` | 17 | 生成卡牌序列在消费点无法对齐 |
| `4912aa881611c43e` | 12 | 出牌来源身份不匹配 |
| `4e53b3cc8d60a0b7` | 11 | 共享恢复/搜索次数预算耗尽 |
| `50b45b17c4cc7124` | 1 | 来源事件选项与原生页面冲突 |
| `6c56122fd052325e` | 23 | 战斗中重载缺少归属存档 |
| `792515faa8fdcf03` | 16 | 事件继续输入有多个合法候选 |
| `9e207b21c3c00fd4` | 21 | 来源保存 HP 不匹配 |
| `ae1de4c1977c2ff2` | 23 | 开场敌人身份不匹配 |
| `c92eace816df7b44` | 25 | 来源选牌信息不足 |
| `d0ea010cb095acf2` | 21 | 来源奖励获取缺少原生选牌提示 |
| `ea705c1eb40e9af9` | 24 | 来源检查点 HP 80 与实际 77 不匹配 |

逐来源的完整位置、错误、覆盖、命令流与独立检查点对照位于
`.local/diagnostics/automatic-advance/cohort-compare-2026-10-14.json`。
诊断工具为 `.local/diagnostics/automatic-advance/cohort_compare.py`，只读取包与结果 JSON，
不执行、猜测或重新绑定来源动作。

## 性能

首次编译批次没有 IR 缓存，workers=3，预算与基线相同：search_limit=64、reload_limit=40、
worker_timeout/time_budget=240s、单请求 30s、recovery=auto、reuse=false。
“冷启动”指新进程与 JIT，不代表清空 OS 文件缓存。

| 测量 | 冻结基线 | 最终候选 |
| --- | ---: | ---: |
| 编译和内置验证批次墙钟 | 561.350s | 387.788s |
| 编译累计 | 993.751s | 685.057s |
| 内置验证累计 | 605.757s | 406.043s |
| 额外 audit 墙钟 | 215.610s | 150.081s |
| 额外独立复播累计 | 613.508s | 422.739s |
| 首次批次父进程高水位 RSS | 76,234,752 B | 73,236,480 B |
| 子进程最大高水位 RSS | 249,528,320 B | 261,357,568 B |

首次批次墙钟缩短约 30.9%，额外 audit 约 30.4%；两者只各运行一次，不能从累计耗时推算墙钟或误当重复测量。
子进程高水位增加约 4.7%；这是 macOS 子进程最大值，不是并发峰值或内存总和。

使用原选例规则固定的五条来源 `47dd89c69061c173`、`eac0a9b9ef5496f5`、`e7bf60e773297572`、
`3bff2bb368d03067`、`228dae00568cacb1`，同日重测新旧绑定运行时，各三轮、每轮 3 workers。
每轮均完成 **6,799 次实际命令、121 场战斗**；旧版显式 6,799，新版显式 6,766 + 自动 33。
两组都为 15/15 独立复播通过，不包含失败或更早停止的路径。

| 轮次 | 同日旧冻结版墙钟 | 新版墙钟 |
| --- | ---: | ---: |
| 1 | 46.670s | 33.773s |
| 2 | 47.698s | 33.109s |
| 3 | 47.498s | 33.241s |
| 均值 ± 样本标准差 | 47.289 ± 0.545s | 33.374 ± 0.351s |

固定工作量的重复测量墙钟缩短约 **29.4%**，差异大于这两组三轮波动。
新组三轮先执行，旧组三轮后执行，未交错；每次均启动新 native 进程，不能宣称同进程 JIT 稳态或统计显著性。
历史旧测均值 45.964 ± 0.321s 单独保留，不作为本次同日比值的分母。
这是 02–05 与表现等待优化整合后的结果，不能把各切片百分比相加，也不能归因给自动推进单独贡献。

原始测量位于 `.local/data/engine-optimization/`：
`candidate-2026-10-14-timing.json`、`candidate-2026-10-14-audit-timing.json`、
`candidate-2026-10-14-repeat-timing.json`、`final-baseline-repeat-timing.json`。
实际 argv 与条件保存在对照报告的 benchmark_invocations/measurements 中。
一次候选重复试跑漏传 `--run`，在启动 native 前被旧 v3 验证器拒绝；另一次诊断漏读 automatic 字段产生假差异。
两次均有独立无效记录，已纠正并排除在正式性能、结果与回归计数之外。

### 正常协议路径与健康重启

最终引擎对候选 `6f7d841fbdf0bb23` 的无 restore 胜局包串行重复三轮，
每轮新进程、正常非回放 start_run，执行 **588 个显式动作 + 2 个自动动作 = 590 次动作请求**。
全部动作 guard、自动回执的实际执行/完成、停止原因及公共边界匹配包，三轮均到原生 victory。
每轮结束后在同一健康进程显式 `reuse_completed_run=true` 重启，3/3 成功，初始决策 guard 相同。
47 个 IR checkpoint 在本协议 sidecar 中不执行；整包 checkpoint 的验收由上述独立复播承担。

| 窗口 | 三轮均值 ± 样本标准差 |
| --- | ---: |
| 新进程 ready | 0.513 ± 0.327s |
| 首次 start_run | 0.697 ± 0.039s |
| 590 次动作完整路径墙钟 | 3.185 ± 0.008s |
| 动作请求往返累计 | 1.179 ± 0.004s |
| Python guard 与循环累计 | 2.007 ± 0.011s |
| 健康终局后的第二次 start_run | 0.0369 ± 0.0018s |

ready 三轮原值为 0.890/0.327/0.321s，启动波动单独保留。
请求往返包含原生推进/等待、快照/序列化、管道与 Python 解析，未用插桩进一步拆开；
Python 窗口为路径墙钟减去往返累计。第二次 start_run 只测重新初始化及首个决策，
未执行第二局完整路径，不能当作同进程 JIT 稳态或正式训练吞吐。
原始结果与条件为 `.local/data/engine-optimization/candidate-final-protocol-timing.json`。

## 最终检查与限制

- 最终隔离引擎构建通过：0 errors、16 个存量 warnings。89 个最终构建清单文件与批次冻结快照各自核对 SHA，未混淆两种文件范围。
- 原生自动推进代表检查 32 passed；覆盖唯一合法动作、多个候选、未消费奖励、预算/revision/非法请求、真实保存代次、嵌套选择、未完成外层操作和错误退役。
- 共享自动政策与客户端检查、回放 IR/恢复/因果归属检查、训练计数/奖励/轮次边界检查及受改文件 Ruff / strict mypy 通过，详见 [03 完成记录](../../.scratch/engine-optimization/issues/03-auto-advance-and-ir.md)。04 的生命周期、恢复隔离与健康复用检查亦通过，原有适配器 hook 保持。
- 最终 full pytest：**1,439 passed、2 skipped、2 failed，1,430.49s**。仅 `test_native_owned_choice_lifecycle[nested_begin]` 与 `[entropy]` 失败，分别为 `nested borrowed discard cause` / `Entropy borrowed discard cause` 断言；两项在上一切片已还原 02 前起点确认存在，本轮未回退用户的选择元数据源码。该限制保留，不能称全仓测试通过。日志与摘要为 `.local/diagnostics/automatic-advance/{full-pytest.log,final-suite-summary.json}`。首次缺少隔离 DOTNET_CLI_HOME/NUGET_PACKAGES 的启动错误试跑已单独保留并排除；正式完整结果使用项目内环境目录。
- 最终 DLL 五角色各五局检查 **25/25 正常结束、0 errors，34.428s**；Ironclad、Silent、Defect、Regent、Necrobinder 均 5/5，随机策略均原生死亡，不作为胜利覆盖或性能对照。结果为 `.local/diagnostics/automatic-advance/final-random-25/native-random-25.json`。
- Standards / Spec 双轴审查无剩余实质发现；已修正审查发现的未完成自动终局退役和对照诊断口径。未运行正式训练、新监督数据导出或长时间复用内存实验；自动回执没有 accepted/discarded 标记，废弃自动记录数量仍为未知，不补零。

## 身份、复现与迁移

- 固定清单 SHA256 `205207eb2d88ea1532a0a36f50e418282a83be97f148edf6bcf5879c2e0cec4f`；40/40 解压来源 SHA 匹配。
- 游戏保持 build 24724944，`sts2.dll` SHA256 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`；.NET host 9.0.20 arm64，LatestPatch，JIT call-counting delay 数值 0。
- 最终引擎 `.local/diagnostics/automatic-advance/final-engine`，DLL SHA256 `95668ce6d87619f8932e5b637f33189a2226f426e7976a4671f22c80c4c2e650`，runtimeconfig SHA256 `c910c613e67c34df6cc6895fc403058074a52e8c09f278ca30b61cad952d020b`。
- 批次 `.local/data/engine-optimization/candidate-2026-10-14/`；冻结 snapshot `47c3923dab345af3d3928895dc9944237b690c42a0a32f40b45fdc25b50df5f3`，266 个声明文件全部 SHA 核验通过（engine 227 + Python 39），无缺失或 symlink。`run.json` 与独立 audit 引用同一快照/身份。
- 新 IR 为 v4、自动政策 1、执行记录 v2，包 envelope 仍 v1；程序、政策实现及共享模块参与缓存身份。新编译输出目录为空，reuse=false；旧包使用原绑定版本，当前执行器明确拒绝旧 v3 输入，不能仅改版本号复用缓存。
- 旧 v3 代表包仍在其冻结运行时实际独立复播通过，396 个声明文件 SHA 完整；旧包、数据、模型与运行版本未删除。新模型结构无需迁移，旧训练实验因政策签名变化拒绝 resume，需新实验目录，未默认重训。
- 健康终局训练进程复用默认关闭，通过 `reuse_engine: true` 显式启用；不能用于回放恢复、截断、超时或错误。04 的固定六局同 DLL 对照与约 48% 收益仅属于该实验，不外推正式训练吞吐或长期内存。

当时使用的 `scripts/maintenance/engine_optimization_benchmark.py` 已退役。以下保留历史命令含义：`run` 和 `audit` 显式指定候选
`--engine` 与新 `--run`，`repeat` 同时指定包和该包绑定的 `--run`。
旧包重复通过 baseline 的冻结 snapshot 执行；从来源重新编译旧版时使用基线 PYTHONPATH。
协议 sidecar 已支持 action 附属回执和独立 advance；`--reuse-completed-run` 只对 protocol 生效，显式开启健康重启门禁。
默认 vendor 路径仍需按[引擎说明](../engine.md)重建；本次保留其 bin/obj，不覆盖旧运行进程。

未运行 399 条、正式训练或游戏升级。验收阶段未创建提交或外部发布；
用户随后授权提交本轮修改及最小必要前置，其余回放工作区修改保留，提交不包含推送。

## 提交范围复核

2026-10-14 按后续授权拆出本轮实现与必要前置，其他回放清理、CLI 切换、无界面适配及
选择元数据扩展保留工作区。原生前置包含 reconstruction 捕获/传输，以及新编译器实际读取的
商店购买回执、战斗方和开场证据；没有仅按编译符号判断行为依赖。两处多余末尾空行已去除。

从两仓库暂存区导出隔离源码后，构建通过，最初的最小副本定向检查 **212 passed，75.65s**。
补齐上述私有证据后再次构建通过；最终提交副本对 `6f7d841fbdf0bb23` 重新编译和内置验证，
仍为原生胜利、18 战斗、590 动作（588 外部 + 2 自动），额外新进程复播 digest 相同。
证据位于 `.local/diagnostics/automatic-advance/commit-verification/`。

本节是最小提交范围的额外检查；前面的 40 集、重复性能与全仓结果属于测量时的完整工作区候选，
以其独立冻结身份为准，不把它们改写成这个较小提交快照的性能或全仓结果。
