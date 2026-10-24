# Scene token 精简验收

2026-10-24。[规格](../../.scratch/scene-token-simplification/spec.md)；模型 scene-trace-v9，训练状态 scene-trace-training-v7。以下只报告已取得的证据。

普通 Scene 已改为主体加摘要。四类附件按直接归属自底向上融合；取消附件动作指针、owned_by 学习偏置和独立区块头。trace_width=0 默认派生拼接宽度，异宽使用无 bias Linear。水晶的专用棋盘和动作接口保持原契约。

## 规模复核

复用原 token 盘点的 200 条轨迹，种子 20261024。验证索引、词表及有序 run hash 完全一致；不重跑游戏回放。实际新布局处理 78,667 条记录，其中非终局 78,543（普通 78,498、水晶 45），错误 0。运行期间相关源码指纹未变化。

| 指标 | 原布局 | 新布局 |
| --- | ---: | ---: |
| 平均有效长度 | 78.0945 | 56.4019 |
| P50 | 75 | 54 |
| P95 | 123 | 92 |
| P99 | 145 | 110 |
| 最大 | 205 | 147 |
| 有效长度总和 | 6,133,775 | 4,429,973 |
| 平方和相对值 | 1 | 0.53309635 |

水晶 N=10/11/12 的场景数仍为12/9/24。统计包含摘要，不包含 padding。[实跑结果](evidence/scene-token-simplification-2026-10-24/new-layout-200.json)。

## 有界资源对照

固定 card-selection 协议 fixture，两个完整决策，Scene d16、2 heads、1层，Trace 1层，summary2；CPU FP32、2线程、2次预热、5次测量。每次包含 encode、监督损失与 backward；不包含优化器更新。旧模型来自实施前工作区快照，新模型使用同一配置与输入，权重初始化不要求相同输出。

| 指标 | 原布局 | 新布局 |
| --- | ---: | ---: |
| 两个 Scene 有效位置总数（含摘要） | 140 | 108 |
| 两个 Scene 实际执行位置总数（含 padding） | 192 | 192 |
| 注意力单元（含2 heads） | 36,864 | 36,864 |
| encode+loss+backward 中位数 | 11.400 ms | 13.518 ms |
| 进程峰值 RSS | 357,302,272 B | 359,759,872 B |

这个小样本的耗时增加约18.6%。虽然有效位置减少，分桶后两版均执行两个96位置的 Scene；新增局部聚合仍有成本。RSS是整个进程的峰值，不能精确归因于某个模块。没有用这个低维 CPU 结果推断生产 MPS 吞吐或策略质量。首次沙箱探测无法访问 MPS；随后在允许设备访问的环境补做了下述 MPS 验证。生产规模吞吐尚未测量。

复现脚本：[measure_policy.py](evidence/scene-token-simplification-2026-10-24/measure_policy.py)、[measure_layout.py](evidence/scene-token-simplification-2026-10-24/measure_layout.py)。原始结果同目录 old/new-cpu.json 与 old/new-layout.json。运行时 PYTHONPATH 指向相应源码快照的 src 和根目录。

## MPS 复核

在同一台机器的设备可访问环境，按相同 d16 fixture、2次预热、5次测量串行对照：

| 精度 | 原布局中位数 | 新布局中位数 |
| --- | ---: | ---: |
| FP32 | 58.622 ms | 58.701 ms |
| BF16 autocast | 65.268 ms | 56.911 ms |

每版进程独立；计时前后同步 MPS。当前分配内存增加70,144 B，driver分配不变。RSS约增加22–24 MB，仍只表示进程峰值。小样本FP32基本持平、BF16约快12.8%，不外推到生产模型或长轨迹。结果见同目录 old/new-mps-fp32.json 与 old/new-mps-bf16.json。

另用公开策略接口在 MPS 上覆盖 FP32/BF16、activation checkpointing、普通嵌套附件与水晶混合批、Trace异宽24、有限损失与384组有效参数梯度、在线/完整前缀解码及保存加载，均通过。[脚本](evidence/scene-token-simplification-2026-10-24/mps_policy_validation.py)与[结果](evidence/scene-token-simplification-2026-10-24/mps-policy-validation.json)。

BF16批量/标量对照曾暴露共享对象投影的分段梯度舍入偏差。现以普通Linear参数执行AMP内FP32投影，再恢复目标dtype；非AMP路径不变。原梯度容差未放宽。上述MPS测量包含此修复。生产精度方式仍为FP32主权重加autocast；未新增无autocast的整模型BF16权重支持。

## 新策略与真实引擎闭环

临时目录安装官方 .NET SDK 9.0.319/runtime9.0.21，未修改系统配置或仓库依赖。固定模型随机种子19和引擎种子，使用新 SceneTracePolicy 与 PolicySession 在线缓存，经 ObservationAdapter、完整动作解码、ActionSpace.command 校验后调用 EngineClient.submit。

- 战斗：上限2个完整动作，实际2次 play_card 均被接受。
- 嵌套选择：固定原生准备动作进入 card_select；上限1个完整动作，策略选择两张牌并 finish，原生返回 combat_play。
- 水晶：固定事件准备；上限2个完整动作，策略两次 choose_option 均被接受。

在线历史每个完整动作增加一个 Scene 和一个 Action 位置。另有4项原生战斗、嵌套选择及水晶测试通过；这些手工命令测试作为引擎环境验证，独立于策略闭环。

[闭环脚本](evidence/scene-token-simplification-2026-10-24/policy_engine_smoke.py)与[逐步结果](evidence/scene-token-simplification-2026-10-24/policy-engine-smoke.json)。运行时设置 DOTNET_ROOT、PATH、DOTNET_CLI_HOME 指向兼容.NET9，AUTOSPIRE_ENGINE 指向本地 sts2-cli，PYTHONPATH 包含项目 src 和根目录；脚本不训练模型。

## 测试与审查

公开策略边界已覆盖四类附件梯度、内部效果条件选择小拟合、重排与引用重命名、状态区分、非法图拒绝、普通/水晶等宽异宽适配、在线缓存及保存加载。另已验证异宽模型图导出后与公开策略路径数值一致。

本轮11个源文件的严格 mypy 检查通过。全项目 mypy 报115项存量错误、涉及12个文件；实施前快照同样报115项，错误集合一致。相关源码 Ruff 通过。

独立 Standards 与 Spec 两轴审查未发现代码层面的实质问题；Spec 审查指出的默认 Trace 层数/头数文档错误已修正。

全量测试在可访问 MPS 和本地多进程的环境运行，结果为 **3357 passed、616 skipped、1 xfailed、8 failed**（318.71秒）。其中6项在实施前源码快照逐项复现，结果同为失败：

- 默认训练配置、loop 配置、模型分析共3项，旧断言仍期待此前的 batch/层数/摘要宽度；本轮保留用户当前配置。
- 回放恢复 fixture 1项缺少当前实现要求的 snapshot 元数据。新建记录会写入该字段，但格式标识仍未变化；若历史同格式记录缺字段，恢复也会直接抛出 KeyError，存在需要明确处理的兼容边界。
- 联合训练恢复 FP32/BF16 两项在恢复已执行后断言旧的 compile_query_head 签名字段；当前兼容签名排除 compile_query_head、compile_targets 等运行选项，编译状态另存于报告。测试后续仍期待改变编译选项会拒绝续训，也需要同步现行约定；这些后续断言未因本次失败日志而得到验证。

另2项已处理：不把“整模型BF16权重且无autocast”扩大为新支持范围；固定容量测试同步现有最小padding宽度。最终批量动作、真实Inductor query与模块编译相关 **43项定向测试通过**。全量测试没有被报告为全绿；上述6项存量失败不计为本轮新增回归。

初次沙箱内全量运行因本地通信与进程限制中断，不能代替上述完整运行。全项目 mypy 的实施前后诊断已排序比对完全一致。

追加审查发现的局部FP32投影/AOT反向AMP问题已修复：训练编译入口在惰性捕获期间局部设置 backward_pass_autocast='off'，retain_graph路径保留donation设置，不更改全局值。底层同权复现的输入和权重梯度误差均归零；公开策略真实CPU Inductor BF16全梯度对照通过。MPS行为证据见上节，生产规模性能仍不由这些小模型测量推断。

真实 MPS Inductor 对照也已通过：Scene、完整动作编码器、查询头三处编译、checkpoint 开启，FP32/BF16 前向在 AMP 配置内、反向在其外；320组梯度逐参数比较通过。FP32最大绝对梯度差3.58e-7；BF16按项目既有 rtol=.03、atol=.003 验收，最大绝对差.0078125对应较大梯度，仍满足组合容差。首次试用更严atol=.001时两个摘要参数超限，未以该标准宣称通过。AOT配置离开作用域后恢复。[脚本](evidence/scene-token-simplification-2026-10-24/mps_inductor_equivalence.py)与[完整结果及源码哈希](evidence/scene-token-simplification-2026-10-24/mps-inductor-equivalence.json)。
