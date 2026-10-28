# 统一 Scene Transformer 消融

2026-10-28：以下模型测量命令是历史记录；旧 Torch 模型脚本已退役。当前 MLX 模型使用 `python -m cli.train --measure`。独立的数据和回放工具仍保留。

`ablate.py` 用一次加载、完成连续性检查的真实原生观察，对动作头及统一 Scene 做单变量对照。`verify.py` 对完整已加载轨迹运行一次公开 `update` / `evaluate`，检查有限梯度、完整动作合法性及 v4 保存重载。

生产已采用去重复适配路径；脚本的 `canonical` 显式保留原先重新适配和比较的基线，`no_repeat_adapter` 调用当前生产编码器。校验保留在观察适配和缓存反序列化入口，历史 JSON 不因这次代码整理而改写。

从仓库根运行，MPS 需要可见且设备独占：

```bash
PYTHONPATH=src uv run --project . python experiments/scene-transformer/ablate.py \
  --records .local/action-preprocessing/real-traces/6f7d841fbdf0bb23.json \
  --ascension 8 --output .local/scene-transformer/mps-d16.json --device mps
```

64 维添加 `--dimension 64` 并更换输出路径。CPU 冒烟可用 `--device cpu --scenes 3 --rounds 1 --inner 1`。默认 16 维、2 heads、Scene 两层、Trace 一层、K=1、loops=1、CPU 两线程、种子 7。来源 ascension=8 绑定 `docs/validation/evidence/action-preprocessing-2026-10-18.json` 的 `source_manifest.runs[0]`。

抽取各场景类型及对象数量极值，默认 12 个实际场景，单场景至多 512 个实体。生产 `SceneTracePolicy.encode` 和 Scene 消融均使用 `_scene_batches(summary_tokens=1, heads=2)`；最终实际 5 批，batch 大小为 5/2/2/2/1，不截断输入。原固定四场景分组结果已废弃，不用于正式结论。

读取、解析、连续性校验、选样、词表和输入/权重初始化全部移出计时。各候选方案复用相同模型、keys、Trace hidden 和权重，不做 optimizer 更新。预热一次后 5 轮交错，每轮轮换先后顺序并内部重复 3 次，只在吞吐区域边界同步 MPS。JSON 保存原始轮次及中位数。单 query 解码区域为 15 条独立 query 的串行评分，排除 Trace 自回归计算；Scene 使用摘要、对象和指针输出的诊断目标，不能当作完整策略训练吞吐。

动作头对照：

- `ragged`：`baseline_candidate_scoring.py` 是 `f2eed94:src/policy/candidate_scoring.py` 的实验冻结副本，原源 SHA256 为 `237154773a63b0bb317a1ac2c8c7de1c5d1f29419a37bc287f372c24c6700ac3`。生产不导入此文件，生产优化不会污染该基线。
- `dense_reference`：每次一条 query 对其最多 512 个对象和 19 个符号评分，再筛合法候选，不构建完整 query × 场景对象矩阵。
- `single_fast`：直接 gather 单条 query 的合法候选，对纯符号、纯指针分别简化，混合候选保持原顺序。
- `symbol_dense`：最多 128-query/8192-candidate 的有界分组内计算全部 19 个符号，指针只计算合法候选。

四方案保留候选顺序、单候选零 logit、padding 负无穷及头的零值梯度连接；校验 logits、CE、hidden/keys/head 参数梯度。诊断 keys 是独立叶张量，未使用叶的 None 梯度按零比较，不改变生产 optimizer。Scene `no_repeat_adapter` 只跳过第二次 canonical adapter 和结构比较，仍逐次重建 Observation、collate、搬运和编码；输出逐项 bitwise 相同，梯度按 atol=2e-5、rtol=2e-4 检查。生产保留公共输入校验。

完整验证：

```bash
PYTHONPATH=src uv run --project . python experiments/scene-transformer/verify.py \
  --dataset .local/scene-transformer/source \
  --output .local/scene-transformer/integration.json --device mps
```

`source/trace-manifest.json` 明确 `training_eligible: false`，records 指向既有真实源，不制造第二来源。单来源无法满足正式 `prepare` 的独立 train/validation 分组要求；此测量入口执行相同 SHA 和 `_validated_steps` 检查，再使用正式缓存 writer/reader 构造单源 `TraceDataset`，不作质量评估。加载移出计时，小前缀 warmup 后恢复初始权重，完整更新一次，再对更新后权重评估一次。临时 checkpoint 自动清理；本次自建轨迹缓存已清理，重跑会重新生成。

正式结果、分组、局限和检查见 [验收记录](../../docs/validation/scene-transformer.md)，完整小型 JSON 见 [证据](../../docs/validation/evidence/scene-transformer-2026-10-18.json)。分段诊断额外同步，区域可能嵌套，不能相加解释吞吐。只有固定一条路径和有界样本，不证明训练质量或泛化，也不要求新模型与旧 GRU 数值等价。
