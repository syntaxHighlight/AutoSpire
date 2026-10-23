# 模型输入与计算路径验收

2026-10-23。六项实现及依赖任务完成，架构为 `scene-trace-v7`，不兼容旧checkpoint。本轮不调参、不运行长训练。原始观察／缓存／原生命令协议保持不变。

后续设计调整：用户随后选择将水晶卷积特征按输出通道展平为多个整棋盘 token（不做空间pooling），进入共享 Scene Transformer，并取消 Small／Big 重复字段一致性检查。下文是 v7 完成时的历史验收与测量，不能作为调整后架构的耗时、内存或质量结论；当前结构见 [ADR 0010](../adr/0010-model-input-compute.md)。

## 实现与行为

- 普通属性按直接owner批量聚合；实例、来源、availability、精确数值保留。Power、Intent、CardEffect及必要动作目标／跨边属性仍独立。`owner_slots=1/2`、`field_dimension`可配置，预算使用实际交互位置。
- 水晶球校验并按坐标合并Small／Big公开字段，固定选Small记录作为同格表示，避免输入顺序影响。棋盘高宽分别补到二次幂，每层屏蔽补齐格；11×11使用16×16。轻量编码替代普通Scene attention，工具／x／y使用有界容量和真实合法mask，点击仍是一个完整动作。保留药水操作及普通奖励／选牌续接。
- 字段参数采用按参数列连续存储；原叶子、优化器角色及unused grad=None保留。初始化、加载、转换和deepcopy重建别名。前向不复制／拼接权重，不重复优化bank。
- 普通动作最多三个固定阶段，复用对象投影与K/V；深层通用结构仍走独立前缀路径。训练／评估桶内归约，公开分数按需物化。诊断确认窄／宽查询分别使用2／128容量的CE，避免全批128宽；水晶坐标也按容量补齐，强制阶段不进入无意义CE。
- GDN-2有效Trace一次打包，投影、prepare、WY、分段扫描和FFN贯通packed布局；状态与梯度段间隔离。checkpoint、在线追加／crop／事务、SDPA保留。

## 验证

最终全量 `pytest -q --tb=short --show-capture=no`：**3174 passed，618 skipped，1 xfailed**，257.37秒，真实MPS可用。跳过项不计为通过。随后新增的混合策略packed／dense完整loss及全部梯度对照单独通过；水晶物理容量测试亦通过。原生环境单独设置 `AUTOSPIRE_ENGINE=vendor/sts2-cli`、`AUTOSPIRE_DOTNET=.local/runtime/dotnet/dotnet`、`DOTNET_PROCESSOR_COUNT=1` 后，公开模型Small／Big有界点击和奖励返回map通过。

专项检查覆盖owner一／两槽位、合法引用与标签独立、精确字段、重排、保存加载、混合历史、非点击概率、BF16延迟物化、普通／多选／深层动作概率和梯度、packed空段／尾块／非方形状态／初末状态梯度与内核复用。参数存储对照多次Muon／AdamW更新、unused字段、checkpoint以及恢复／dtype／设备转换后的下一次更新；CPU、MPS FP32／BF16均有验证。MPS Metal内核实际编译通过。

本轮20个改动源文件的mypy及相关ruff通过，`git diff --check`通过。全项目mypy仍有115个既有错误，集中在12个replay／game diagnostics文件，不将其记作全库类型检查通过。Standards和Spec两路独立评审发现的记录顺序、棋盘容量与错误导出问题均已关闭。

## 固定输入资源与吞吐

原始配置、参数量、布局、更新指标和采样数据见[JSON记录](model-input-compute.json)。设备为M4 Pro／MPS，CPU线程4，随机种子42；使用当前默认配置：Scene128、2层、2摘要，Trace256、GDN-2 8头、2独立层×4共享循环，BF16，checkpoint开启，owner_slots=1、field_dimension=0（派生128）。Muon／AdamW和学习率沿用YAML；在导入PyTorch前应用MPS配置（prefer_metal=true、fast_math=false、fallback=false）。

输入使用 `tests.policy.test_scene_trace.example()` 普通场景、引擎种子 `model-input-compute-measure` 的初始 `UNCOVER_FUTURE` 水晶棋盘、terminal fixture。三个轨迹依次为普通／水晶／普通／结束、水晶／结束、普通／普通／结束，训练update输入数组，每条结束提供价值监督。有效Trace长度6、2、4，合计12；原矩形为3×6=18。packed token／sequence／chunk容量为12／3／3，chunk长度32。这个小输入不是训练语料的代表性长度分布。

独立进程、相同初始种子和权重；一次热身、两次同步完整更新计时，再单独一次10ms采样更新。dense对照仅将Trace内部恢复为矩形后调用既有dense主干，再打包恢复接口；包含这层适配成本，没有逐段模型调用或设备读回。两边更新均检查所有参数及实际梯度有限。数据加载、磁盘I/O、保存checkpoint不在计时内。

| 指标 | packed | 同新架构dense参考 |
| --- | ---: | ---: |
| 两次更新耗时（秒） | 0.418 / 0.411 | 0.414 / 0.403 |
| 更新中位数（秒） | 0.415 | 0.408 |
| 冷启动更新（秒） | 9.356 | 8.843 |
| 采样活跃张量最大值（bytes） | 77,350,656 | 81,891,584 |
| 采样驱动分配最大值（bytes） | 154,206,208 | 154,206,208 |
| 进程生命期RSS高水位（bytes） | 1,002,881,024 | 986,742,784 |

本次packed耗时约高1.6%（两次采样不足以确立稳定差异），不宣称端到端加速或内存下降。短轨迹仍承担三个32长chunk的容量和打包开销；真实语料吞吐需另测。采样峰值是下界，可能漏掉短暂峰值；RSS包含加载与编译，是进程生命期值，不是单步峰值。

packed WY保留float32工作区：g为[H,N,C,Kp]，a/m为[H,N,C,C]，r为[H,N,C,Vp]，s为[H,N,2,Kp,Vp]，本配置H=8、N=3、C=Kp=Vp=32。s只保留chunk边界状态。prepare、lower、派生矩阵等临时工作区用后释放；上述不是整个更新峰值或所有层同时存活量，checkpoint会重算。独立布局统计保存在JSON中；水晶完全退出普通attention预算，其卷积和轻量目标仍有成本。

## 明确限制

- 属性聚合及水晶轻量编码改变模型表达能力，未验证长训练质量或收益，不保证与旧模型质量等价。
- 模型图导出目前拒绝包含水晶专用分支的样本，避免导出错误的普通路径。普通样本torch.export重载对照通过，但PyTorch共享权重归档出现4条alias警告；未验证非CPU导出归档。
- CPU `torch.compile(backend="aot_eager", fullgraph=True)` 的小探针在新连续参数及原独立参考两侧均被现有 `_NumberFeatures` 前向构建Module阻断。该限制不等于Metal内核编译失败。
- 没有迁移旧权重，没有宽度／槽位扫描；后续参数入口为默认YAML中的`owner_slots`、`field_dimension`及原Scene／Trace配置。
