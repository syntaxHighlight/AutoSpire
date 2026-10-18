# Scene／Trace 接入与验收

实现任务：[01 — Scene／Trace 压缩历史动作监督训练](../../.scratch/model-architecture/issues/01-scene-trace-policy.md)。规格：[发布 spec](../../.scratch/model-architecture/spec.md)。

## 训练入口

沿用模仿学习入口，选择 `--architecture scene-trace`。`--batch-size` 表示完整轨迹数，`--accumulation-steps` 表示每次更新累计的轨迹微批数；轨迹内部不乱序，不做隐藏截断。旧单步模型仍为默认 legacy，检查点必须匹配当前完整配置签名；两种架构的权重不互相冒充。

```sh
.venv/bin/python -m autospire.cli.imitation \
  --architecture scene-trace --dataset /absolute/path/to/trace-dataset \
  --output /absolute/path/to/new-experiment --device mps \
  --batch-size 1 --accumulation-steps 1 --summary-tokens 2 \
  --dimension 32 --heads 4 --scene-layers 1 --trace-layers 1
```

以上是资源探测配置，不是已证明的最优训练配置。当前 Scene 字段宽度为 8/8/8；不支持的新架构选项（compile、continue-training、Trackio、内部样本排除）显式拒绝。支持 AdamW/Muon、现有学习率调度、TensorBoard、完整更新后检查点与 `--resume latest`。新架构检查点为 `checkpoints/trace-latest.pt`。

## Scene／Trace loop 配置

共享权重循环示例见 [scene-trace-loop.yaml](../../configs/train/scene-trace-loop.yaml)：`model.scene_layers: 1`、`model.scene_loops: 2` 表示同一层计算两次，参数不复制；两层循环三次则为六次层计算、两层参数。Trace 通过 `trace_layers`／`trace_loops` 独立配置，示例同样为一层循环两次。Scene 字段编码与摘要汇聚各一次；当前 Trace 各层使用相同序列位置的 RoPE，在全部循环结束后做最终 RMSNorm，再供动作头读取。eval 解码使用每 loop 独立的临时 KV cache；训练全序列前向不使用缓存，缓存不写入检查点。

```sh
uv run --project . python -m autospire.cli.imitation \
  --config configs/train/scene-trace-loop.yaml \
  --dataset /absolute/path/to/trace-dataset \
  --output /absolute/path/to/new-experiment
```

示例默认 CPU，可显式使用 `--device mps`。YAML 可配置宽度、注意力头数、Scene／Trace 层数和各自循环次数、摘要数及容量上限。CLI 可覆盖，例如 `--scene-loops 3 --trace-loops 2 --trace-layers 1`。旧层数名称 `encoder_layers`／`decoder_layers` 及其 CLI 选项均拒绝。配置随模型保存，并进入续训签名；更改循环次数后不能继续原优化器状态。当前 SceneTrace 模型和训练检查点采用 v3 格式，使用 RoPE＋Pre-RMSNorm＋SwiGLU 的 Trace；旧 v1/v2 格式、缺失或不一致的主干规格均拒绝，不自动迁移。legacy 架构拒绝非 1 的任何 loop。

循环功能以策略与训练入口回归验证；此前整局资源数字均对应 `scene_loops=1, trace_loops=1`，不能当作多循环配置的资源或能力结论。

循环增量验证（2026-10-17）：相关测试 135 passed、1 skipped，覆盖共享参数、上游梯度、合法解码、因果隔离、YAML 实际训练、保存加载和续训兼容。新循环测试及三份核心实现严格类型检查通过，改动文件 Ruff 通过；配置／旧检查点模块仍有 6 项既有类型问题。独立审查未发现实现问题，补强了字段编码器梯度断言。未对多循环配置做整局性能评测。

## 连续轨迹数据

数据目录放 `trace-manifest.json`，格式为 `autospire-traces-v1`，`runs` 每项含 run_hash、player_group、seed_hash、ascension、records、sha256、source 和 package。records 是相对清单目录的原生执行记录 JSON 路径；sha256 绑定文件原始字节。source 是原始来源 JSONL（可 gzip），package 是现有原生 IR 包；路径相对清单目录。来源字节须匹配包内 sha256，run_hash/ascension 与包一致，player_group/seed_hash 分别为包内 source.player/source.seed 的 UTF-8 SHA-256。同一玩家或种子不能人为拆组。训练入口沿用 admit_replay，拒绝未知环境、控制台修改、缺少开局或被排除来源；记录须覆盖完整 IR，不能截取中段后重新编号。来源和包也纳入续训指纹。

原生记录可由现有 replay 命令的 `--records` 导出。只接受已执行、按原始 order 完整排列的保留路径，每个动作须有 observation、after 和 command。废弃动作显式拒绝，应先通过现有 IR 流程产生有效路径并重新复播。不能把旧随机单步 samples 文件改名作为轨迹。

加载器用已有公开观察投影校验前一 after 与后一 observation，允许无语义的 ref／revision 变化；不会输入私有回放证据。自动 capture/restore 不成为动作标签、不清空历史，自动动作的前后观察仍用于连续性校验。真实终局无动作标签；非终局末端保持为数据截断。

## 验收范围

策略接口覆盖完整动作评分、teacher forcing、自身与未来信息隔离、批内轨迹隔离、地图动态与静态去重、附属对象寻址、现有所有动作 fixture、动作容量边界及保存加载。训练入口覆盖完整轨迹更新与续训、梯度累积权重、零有效批次、连续性失败与自动控制。

### v3 Llama 风格 Trace 验证（2026-10-17）

`test_trace_backbone.py`、`test_scene_trace.py`、`test_scene_buckets.py`、`test_scene_loops.py` 及训练目录下的 `test_scene_trace.py` 共 43 项 CPU 测试通过。覆盖同权重 HF LlamaModel 单循环输出逐位一致、RoPE 相对距离敏感性、未来与轨迹隔离、padding、共享循环各轮梯度、最终 RMSNorm 仅执行一次、分桶等价，以及 v3 保存／续训和拒绝旧 v2。变更代码 Ruff 与定向严格类型检查通过。独立审查发现的旧 Transformers 依赖范围问题已通过收紧为 >=5.18,<6 修复，锁文件检查通过，没有升级锁定包。

此阶段验证不包含新主干的真实整局 MPS 资源、学习效果；KV cache 的后续验证见下节。以下历史资源与拟合数字不作为 v3 验收结果。

### KV cache 增量验证（2026-10-17）

主干及缓存测试 27 项、策略／训练／循环／分桶回归 53 项，共 80 项通过。覆盖逐 token logits 与完整前缀一致、各 loop 独立缓存、裁剪和失败回滚、参数改变后的缓存失效、预测错误后恢复示范历史、地图静态去重、嵌套附件、轨迹隔离和完整动作长度边界。核心变更 Ruff 和定向严格类型检查通过，独立审查无阻塞项。训练仍走完整前向，缓存不保存到 v3 检查点。

CPU 微基准使用 64 个重复 fixture 场景、dimension=32、2 层与 2 个 Trace loop、2 个 CPU 线程，交替测量三轮：自由解码中位耗时由 1.529 秒降至 0.151 秒，两路径动作一致。此测量排除 Scene 编码、损失、训练和引擎 I/O，仅说明该人工样例上的前缀复用收益，不代表真实整局吞吐或 MPS 性能。缓存生命周期限于单次 `act` 或 `act_trajectory` 调用，尚未提供跨引擎调用的常驻会话。

真实资源测量使用现有回归路径重新原生复播出的完整记录，仅用于容量测量，不保存训练模型或用回归集合报告泛化性能。测量包括一次前向、反向和 AdamW 更新，脚本为 `.scratch/model-architecture/measure.py`。MPS 需要主机设备访问，沙箱内可能报告不可用。RSS 和采样的 MPS driver 内存不能简单相加解释为精确统一内存峰值。

## 验证记录（2026-10-17）

环境：macOS 27.0.1 arm64，PyTorch 2.14.1，本机 MPS。

以下拟合、历史扰动及整局资源数字均来自替换为 Llama 风格 Trace 之前的实现，不能作为 v3 主干的效果或资源证明。

- 完整测试：1061 passed、603 skipped；另外 6 项本机 HTTP 测试受沙箱端口权限阻止，主机重跑 6 passed。没有未解释的测试失败。Scene 批量关系计算调整后，编码、策略及训练入口相关 22 项再次通过。
- 新增六个核心模块的 mypy 通过；全库 mypy 仍有 229 项错误，涉及 20 个既有模块（含缺少类型注解及 PyYAML stubs），全库类型检查不宣称通过。相关源码 Ruff 通过。
- 小样本拟合及历史扰动结果见 本地 `.scratch/model-architecture/fit-check.json`（不随仓库提交），脚本 [fit_check.py](../../.scratch/model-architecture/fit_check.py)。这是固定 fixture 和人工控制实验，不能代替验证集泛化成绩或游玩胜率。历史实验未通过时应视为训练方案仍需调试，而不是压缩摘要已经有效的证据。
- 资源测量原始记录仅保存在本地 `.scratch/model-architecture/` 的 short-resource.json／long-resource.json／long-small-resource.json／long-fixed-resource.json，不随仓库提交；测量使用 32 维、K=2、Scene/Trace 各一层、单完整轨迹、AdamW 一次更新。耗时不含读取与校验数据；RSS 包含该进程加载的两条测量轨迹。首次实测定位逐关系小算子的调度成本，改为按场景批量消息与 GRU 计算；保留相同信息流。

短轨迹（589 场景）前向／反向／更新共 106.27 秒，峰值 RSS 2.22 GiB，MPS driver 采样峰值 1.51 GiB。小样本拟合：120 次更新，完整动作平均损失 2.0824 → 0.1909，33 个示例精确复现 30 个；明细按场景写入 JSON。仅改变历史金币的控制实验在 180 次更新后仍约为 50%／50%，清零历史摘要后不变，未证明模型学会利用这个历史信号。

补充控制实验固定地图、序列位置、动作前缀和当前观察，只将早期卡牌身份统一改为两种不同卡牌。180 次更新后，两条轨迹正确候选概率分别为 0.999980／0.999997；清零早期摘要后为 0.999980／0.000000409，模型退回相同候选。说明摘要路径能学习强历史信号；不能据此宣称所有历史细节可被保留。见 本地 `.scratch/model-architecture/history-diagnostic.json`（不随仓库提交） 与可复跑脚本 [history_diagnostic.py](../../.scratch/model-architecture/history_diagnostic.py)。探索中仅改变早期角色身份也停在约 50%，未作为通过证据。

长轨迹的 32 维、K=2 配置未通过：1618 场景前向得到 loss=2.5420，反向阶段 Metal command buffer 报 Insufficient Memory，Python 未抛异常且 loss 被改成 0。原脚本的 passed 字段已按设备日志纠正为 failed。失败进程峰值 RSS 3.86 GiB、MPS driver 采样峰值 5.80 GiB，不是可用内存预算证据；测量不能只检查退出码。训练更新已增加反向前后损失不可变检查，遇到该故障在优化器更新前失败，不能将其当作有效训练。该检查只覆盖已观察到的损坏形式，不保证检测所有静默设备错误。

16 维／K=1 的初次尝试在反向后设备同步停滞，约 6 分钟后终止，记为 aborted，不能视为成功。进一步将字段张量先按批次和对象拆为共享视图，避免每个对象索引分别生成整个批次的梯度；组合回归及独立标准复核覆盖这一调整。修正后的整局测量同时检查反向前后损失一致、梯度非零且有限、优化器确实改变参数。

最终修正后，同一 **32 维／K=2** 长轨迹通过：1618 场景、1608 个有效完整动作、3724 个子选择，前向／反向／AdamW 更新共 **205.64 秒**；loss 保持 2.5420，梯度范数 2.4550 且有限，参数确实发生变化，设备日志没有内存错误。峰值 RSS **4.81 GiB**，MPS driver 采样峰值 **6.56 GiB**。两个指标不能相加作为精确统一内存峰值。该结果支持此配置作为本机起步基线，不能推广为任意长度／宽度都安全。失败和中止记录保留，避免仅呈现成功重试。

资源来源为回归包 `6f7d841fbdf0bb23/88857060473c979c9c2b563fe8144730986426f237e703faa0ce983cf4092f3e.json` 与 `eac0a9b9ef5496f5/b14ce7b102b33b3b1a1f4051ad4133ca58562605e1c8af9ae83f63469c4bf2f9.json`，均在 `.local/data/replay/current/packages/` 下。长轨迹先以既有 `retained_positions` 取得有效 IR，再通过原生引擎重新执行；不能直接删掉记录中的废弃动作。重建测量清单后，以 `measure.py --dataset <目录> --index 0/1 --dimension 32 --summary-tokens 2 --output <报告>` 运行。测量路径明确使用 measurement_only，不具备正式训练准入资格。验收后清理本次约 264 MiB 原始导出及临时清单，保留汇总结果和源包；测试不依赖这些本机导出。

## Standards

覆盖基点 e117e1a 及本任务已暂存、未暂存和新文件。初审指出指针 keys 重复投影及查询字段元组不清晰；已改为每次 encode 缓存 keys 与具名查询结构，复审通过。关系批量计算另经定向审查，无新增问题。

## Spec

初审指出训练数据缺少来源准入和开局完整路径绑定；已增加来源筛选、原生包及完整记录绑定，并覆盖拒绝场景，复审通过。

审查剩余问题：Standards 0，Spec 0。

## 实际限制

完整轨迹稠密注意力与对象编码仍受显式容量上限限制。训练目前一次加载输入轨迹；大型语料需另测主存占用。Scene 的递归附属聚合仍含许多小算子，完整长轨迹的单次更新耗时以分钟计；当前是可验证的训练基线，不是高吞吐训练实现。eval 自由解码默认复用 KV cache，训练态或显式关闭缓存时仍重算前缀；完整验证还包含 Scene 编码和全序列损失计算。MPS driver 采样不是硬件精确峰值，不能将有限样本测量推广到任意整局或默认更大模型。当前不宣称策略已学会高质量游玩。

Trace 循环与配置破坏性更新（2026-10-17）：策略／Trace 训练／架构测试 58 passed、1 skipped，配置／启动测试 93 passed。验证共享参数、梯度、因果隔离、新格式往返及续训、旧字段与旧格式拒绝。核心实现和循环测试 mypy 通过，相关文件 Ruff 通过。此更新取消上文早期记录中的旧检查点兼容行为。多循环整局资源与胜率仍未评测。
