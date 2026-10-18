# 05：优化输出与运行时配置

**What to build:** 在现有协议边界实现 UTF-8 单帧输出，并使引擎自身限制在 .NET 9 的受支持补丁范围；通过对照测量评估 JIT 候选参数，只采纳具有稳定收益且保持语义一致的调整。

**Blocked by:** [01：固定代表集合与优化基线](01-baseline-and-regression-set.md)

**Status:** ready-for-agent

规格：[引擎优化：自动推进、IR 简化与调用性能](../spec.md)

## 实施范围

- 核对当前序列化、编码、写出和刷新路径，让一个协议响应以完整 UTF-8 帧写出并及时可读；复用现有 framing 契约，不让日志混入协议，不因减少系统调用丢帧、截断非 ASCII 文本或破坏响应顺序。
- 引擎项目当前 roll-forward 为 `LatestMajor`，而 Python 启动路径已使用 `LatestPatch` 限制。将引擎自身的运行时配置限制到 .NET 9 的补丁范围，核对构建后的 runtimeconfig 和实际启动行为，使直接启动与 Python 启动一致；不把已有 Python 限制描述为缺失。
- 将 `CallCountingDelayMs=0`（实际环境变量 `DOTNET_TC_CallCountingDelayMs=0`）作为 JIT A/B 候选而非预定优化结论。对照当前默认值，记录实际运行时、参数生效证据、启动/预热和稳定阶段墙钟及适量内存；其他参数仅在证据支持且与本票目标相关时评估，无需强上所有 JIT 参数。
- 分别衡量 UTF-8 单帧输出、运行时限制和 JIT 候选的影响，使用 01 固定的当前工作区 fresh baseline、输入及性能分项，保持完整游戏动作定义和语义工作量一致。说明重复测量、波动和采用/不采用理由，不能宣称未经测量的收益。
- 保留现有对模型、训练和回放的职责边界，不移植 friend model / `public_history` 耦合；只有输出正确性或本票的测量证据需要时才调整 localization，不扩大为无关的本地化重构。
- 可按规格进行必要的 C# / Python 版本化重构，清楚标识协议、配置与产物兼容性，保留旧产物而不删除。固定游戏构建 `24724944` 和 .NET 9，不升级游戏，不创建提交或外部发布；规则纠偏差异独立解释。

## 验收标准

- [x] 领取前核对 01 的验收及完成记录；`ready-for-agent` 本身不表示依赖已解除。
- [x] UTF-8 单帧输出保持协议 framing、完整性和响应顺序；中文或其他非 ASCII 内容、较大响应及连续多帧均能按现有客户端边界正确解析，日志不污染协议，刷新行为不引入等待死锁。
- [x] 引擎构建产物的运行时目标和 roll-forward 配置明确限制在 .NET 9 补丁范围；直接启动与 Python 启动的策略一致，不回退到跨大版本运行，并说明缺少受支持运行时的失败行为。
- [x] `CallCountingDelayMs=0` 与默认设置完成同输入 A/B，记录候选设置、运行时身份、启动/预热、稳定阶段墙钟和必要内存证据；测量方法与波动足以支持结论。
- [x] 若 JIT 候选没有稳定收益或产生退化，可以不采纳；保留测量与理由，最终配置只包含有依据的调整，不以全部候选均启用作为完成条件。
- [x] 输出与运行时改动前后的语义结果对照通过；规范化运行时 ref、revision 等随机标识时保留身份关系，不通过少计完整游戏动作、漏执行或省略校验宣称性能改善。
- [x] 未引入 friend model / `public_history` 耦合，localization 的任何调整都有本票所需证据；版本和兼容性变化已说明，旧产物保留。
- [x] 完成与改动相称的协议、配置与真实启动最小验证，记录性能结论和剩余限制；最终固定回归子集对照交由 06 汇总验收。
- [x] 与 02 整合后的固定代表新包，通过绑定实现身份的合法独立复播；性能 sidecar 不替代此项。

## Comments

- 2026-10-13：仅发布任务，未实施、未运行引擎或基准。`ready-for-agent` 是 triage 状态，不代表完成或依赖已解除；本票不预先宣称性能收益，后续完成时核对验收项并记录验证结果与完成日期。
- 2026-10-13：完成输出/运行时正确性切片，05 整票尚未完成。新增公共 `Utf8JsonLineWriter`，先序列化到可复用 UTF-8 buffer，成功后在与 `Console.Out` 共用的锁内写出完整 JSON + LF 并刷新；不生成整帧 UTF-16 string，序列化失败不泄露半帧。日志与帧保留各自完整行，客户端继续忽略已有非 JSON 日志。原 `JsonOpts` 命名、空值和 escaping 行为保留；无协议版本变化、无 localization / friend 模块修改、旧基线未改写。
- 正确性证据：公共 Stream 检查先在写入器缺失时构建失败，再实现后通过；包含非 ASCII/嵌入换行/引号、失败后继续写出以及 24 个并发日志/大帧的完整性。`tests/game/engine/test_engine_output.py` 经标准 `EngineClient` 验证连续 3 个大帧，并在真实游戏 24724944 / .NET 9.0.20 验证 ready、非 ASCII 种子 start_run、重复 get_map 和 3 个固定 catalogue 响应；3 passed（3.01s）。Ruff 与 `MYPYPATH=src` strict mypy 通过。
- 独立副本 `.local/data/engine-optimization/05-engine` 从当前 vendor 源复制构建，不使用或修改 baseline-input；完整初构建 15 个已有警告、0 错误。仅此副本的 `Program` 接入新写入器，真实工作区 `Program` 留给 03 单一 owner 挂接；原入口需添加 `using Sts2Headless.Runtime`，在 `JsonOpts` 后创建 `new Utf8JsonLineWriter(Console.OpenStandardOutput(), JsonOpts, Console.Out)`，`WriteLine` 调用该实例的 `Write(data)`。当前勾选的输出正确性证据来自已挂接副本，最终入口挂接/整合验收仍待 03 / 06。
- 运行时证据：独立副本的 runtimeconfig 为 `net9.0` / framework `9.0.0` / `rollForward=LatestPatch`。移除环境变量覆盖后，直接使用 .NET 9.0.20 正常 ready、退出 0；系统仅有 .NET 10.0.12 时直接启动退出 150，明确要求安装 .NET 9，未跨大版本启动。Python 原有 `DOTNET_ROLL_FORWARD=LatestPatch` 保留。
- JIT 尚未运行性能 A/B、未采纳候选，不能宣称收益。已核对与固定 .NET 9.0.20 host commit `3879076d9a` 匹配的[官方配置定义](https://github.com/dotnet/runtime/blob/3879076d9a/src/coreclr/inc/clrconfigvalues.h#L535)及[官方读取路径](https://github.com/dotnet/runtime/blob/3879076d9a/src/coreclr/vm/eeconfig.cpp#L623)：正确名字是 `DOTNET_TC_CallCountingDelayMs`，或 runtimeconfig 的 `System.Runtime.TieredCompilation.CallCountingDelayMs`，零值可进入原生配置；不是猜测的 `CallCountingDelay`。这证明受支持的配置路径，不等同于已观察游戏进程中的 JIT 行为或性能收益。02 / 03 / 04 整合稳定后，06 安排串行窗口，以同输入默认与零值交替 3 轮、记录有效配置/运行时、启动/预热/整路径墙钟和必要 RSS，并保持身份合法、动作与语义工作量一致；不绕过旧包身份拒绝。

### 2026-10-13 继续实施：入口整合与隔离 A/B

- 已将真实工作区 `Program` 接入 `Utf8JsonLineWriter`，不再等待 03 owner。变更仅为 namespace、共用现有 `JsonOpts` 的静态写入器，以及 `WriteLine` 委托；保留其他已有协议和回放改动。原始负责文件已备份于 `.local/data/engine-optimization/continuation-start/files/`。03 后续修改入口须保留此输出路径。
- 真实入口 C# build 通过（9 个存量警告、0 错误）；Output.Checks/客户端纯协议检查 2 passed；真实游戏的非 ASCII start_run、连续 get_map、3 个完整 catalogue 响应检查 1 passed。`tests/game/engine/test_engine_output.py` 的 Ruff / strict mypy 通过。整合 JIT runtimeconfig 的最终核验由主代理记录。
- 输出隔离候选 `.local/data/engine-optimization/05-continuation/utf8-only-engine` 从 01 冻结源码复制构建（15 个已有警告、0 错误）。逐源码核对只有 `Program.cs` 修改及 `Runtime/Utf8JsonLineWriter.cs` 新增；游戏 DLL 完全一致。`freeze.json` 的 311 个非 bin/obj 输入（含源码和游戏依赖等）全部哈希复核未变；生成产物不与冻结前工作区产物混作源码身份，使用本次报告记录的实际 DLL SHA256。该性能副本保留基线 `LatestMajor`，固定唯一 .NET 9.0.20，以分离 UTF-8 输出效果和 roll-forward 配置。运行时限制是兼容性/失败行为修正，不据其宣称吞吐改善。
- 健康输入固定 01 的 `6f7d841fbdf0bb23` 无 restore 包；冻结 Python、正常非回放 start_run，每局执行同样 590 个完整合法命令，固定包包含 18 场已验证战斗，终局原生 victory。637 个 IR 指令中的 47 个 checkpoint 在两端均不作为此首局 sidecar 的操作，未冒充执行过整包校验。输出与 JIT 分别同输入交替 3 轮（A/B/A/B/A/B），共 12 个全新 native 进程；与 02 测试串行，不清 OS 文件缓存。请求往返包含原生推进/等待、快照/序列化、管道和 Python 解析，不能归因为纯序列化耗时。
- 每局 590 个已有 `action_guard` 全部匹配冻结 IR；图投影保留实体身份关系，并按现有定义将故意按随机 ref 排序的 draw pile 作为无序可见多重集。12 个完整终局公共帧经一一映射 ref/revision 后相同，未删除终局字段。仅全局 UUID 置换的全帧摘要在旧 serial 自身重复也不同，原因是上述 draw 集的随机表示顺序；该摘要只作为诊断，不能误报语义退化或忽略真实图差异。此项是公共语义与固定合法动作路径对照，不声称私人证据或绑定身份的整包独立复播已经通过。
- 原始结果与复现脚本位于 `.local/data/engine-optimization/05-continuation/{output-ab.json,jit-ab.json,compare.py,semantic-evidence.json}`。有界捕获的 12 份重复全程响应已在语义复核后删除，保留摘要、计数及一个完整终局响应。第一回试跑完成健康胜利后因沙箱禁止 `ps` 而未记入正式测量；正式数据改用关闭 stdin 后 `os.wait4` 返回的该 native 子进程高水位 RSS（macOS bytes），不混入其他子进程或当作 private bytes。

以下均为三轮均值 ± 样本标准差，时间单位 s，RSS 单位十进制 MB：

| 隔离变量 | 新进程 ready | 首次 start_run | 前 100 动作窗口 | 后 490 动作窗口 | 全路径墙钟 | 请求往返累计 | native 高水位 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 serial 输出 | 0.065 ± 0.026 | 1.087 ± 0.147 | 0.867 ± 0.017 | 5.056 ± 0.122 | 5.923 ± 0.129 | 3.798 ± 0.089 | 155.72 ± 2.45 |
| UTF-8 输出 | 0.053 ± 0.003 | 0.995 ± 0.024 | 0.848 ± 0.014 | 5.033 ± 0.094 | 5.881 ± 0.108 | 3.746 ± 0.074 | 151.02 ± 0.57 |
| UTF-8 / 默认 JIT | 0.062 ± 0.028 | 1.134 ± 0.280 | 0.835 ± 0.025 | 4.799 ± 0.057 | 5.634 ± 0.082 | 3.536 ± 0.081 | 150.34 ± 0.49 |
| UTF-8 / DelayMs=0 | 0.047 ± 0.001 | 0.912 ± 0.018 | 0.761 ± 0.009 | 3.852 ± 0.035 | 4.613 ± 0.028 | 2.509 ± 0.017 | 162.57 ± 0.29 |

- UTF-8 隔离配对的全路径分别为 serial `5.885/5.818/6.067`，UTF-8 `5.757/5.956/5.930`。均值约下降 0.7%，小于重复波动且第二配对变慢，因此采用完整 UTF-8 帧的正确性/分配路径改进，不宣称已取得稳定墙钟提速。采样 RSS 均值约下降 3.0%，只是此路径三次 native 高水位观察。两个隔离实验依次运行，基准均值有阶段波动，不将两个百分比相加或串联外推。
- JIT 配对全路径为默认 `5.636/5.551/5.714`，零值 `4.585/4.642/4.610`；三配对均改善，全路径均值下降 18.1%，native 高水位 RSS 增加 8.1%（约 12.23 MB）。据此采纳零值，主代理在引擎 csproj 以 `RuntimeHostConfigurationOption` 写入 `System.Runtime.TieredCompilation.CallCountingDelayMs=0`，核对生成配置为数值 0；不在 Python 中添加隐含旗标。参见 [.NET 官方运行时配置文档](https://learn.microsoft.com/en-us/dotnet/core/runtime-config/)及前述匹配 host commit 的具体读取定义。
- 参数证据为本次实际子进程配置环境、唯一运行时 .NET 9.0.20 / arm64 / commit `3879076d9a` 和匹配源码配置读取路径；未采集 tier 转换事件，不猜测已观察到 Tier1、PGO 提升或调用计数延时具体生效时刻。前 100 / 后 490 是固定观察窗口，不等同证明 JIT 已达到稳态。每轮为新 native 进程且只跑第一局，未重复失败 restart、未修复 04；同进程稳态、进程复用、完整 40 集收益均未测，不能由本表推算。

复现隔离测量（项目 uv 管理的 `.venv`，不读取来源、不搜索、不执行训练）：

```sh
PYTHONPATH="$PWD/.local/data/engine-optimization/baseline-input/python/src" .venv/bin/python .local/data/engine-optimization/05-continuation/compare.py output
PYTHONPATH="$PWD/.local/data/engine-optimization/baseline-input/python/src" .venv/bin/python .local/data/engine-optimization/05-continuation/compare.py jit
```

05 的最终真实 runtimeconfig / 默认配置启动及与 02 整合的合法新包独立复播尚待主代理填入实际证据后核对完成日期；06 仍负责完整固定代表集合验收。

## 最终整合验收

2026-10-13 完成 05 输出/运行时切片。工作区与仅任务源码导出均构建成功，生成配置为 `net9.0` / `LatestPatch`，`System.Runtime.TieredCompilation.CallCountingDelayMs` 为 JSON 数值 `0`；默认配置由本地 .NET 9.0.20 实际启动。五角色各五局共 25/25 正常 game_over，无崩溃、卡死或协议超时，随机策略均正常死亡，不把死亡局当胜利。

02+05 组合在冻结 Python 下新编译固定三条长局来源，3 原生胜利、3/3 内置验证与 3/3 额外独立 audit、75 战斗，动作数、IR 指令数及覆盖与基线相同。产物绑定快照为 `1aa0530adc132946acf5a73af497dd117aad19c665d8a23daa0766b5860a366a`，402 个快照文件哈希全部核对，详见 02 的 `integrated-comparison.json`。这项是整包独立复播，不能用首局性能 sidecar 代替。

最终源码另恢复了选牌兼容入口并修正验证夹具，计时和整包证据保留测量时各自的实际源码身份；没有把补修后的不同构建伪写为已测版本。正式训练、同进程稳态、04 进程复用及完整 40 条来源的最终对照仍未执行，交由对应任务继续。代码审查 Standards/Spec 均无实质发现；本轮全量测试及补修范围、已有工作区差异见 02 最终整合记录。
