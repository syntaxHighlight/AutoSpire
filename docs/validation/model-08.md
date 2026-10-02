# 08：小型策略模型与 MPS

## 实现边界

`PolicyModel` 从随机权重初始化：实体属性拼接投影和三轮非线性有类型关系消息（求和保留数量） → 两层双向 Transformer → 一层带交叉注意力的动作解码器。默认维度 64、4 heads、FFN 256、FP32，共 319,803 个参数（使用本次目录与样本词表）。

复用 Transformers 5.18.0 的 `BertEncoder`、`BertConfig`、`PreTrainedModel` 和 checkpoint 生命周期，注意力使用 PyTorch 2.14.1 SDPA。[BERT 文档](https://huggingface.co/docs/transformers/model_doc/bert)说明解码与交叉注意力配置；[自定义模型文档](https://huggingface.co/docs/transformers/custom_models)说明配置与权重保存机制。项目直接使用 Transformer 层栈，不使用文本 tokenizer、BERT 词向量或语言模型预训练权重。观察侧无位置向量；只有动作前缀添加顺序向量。

观察通过 `encode` 计算一次。`score` 读取固定观察、已选前缀及其合法候选；符号分类与实体指针评分合并后仅保留合法项。`loss` 对实际动作前缀做教师强制；`act` 逐步解码直到动作完整。候选评分和前缀实体读取使用批量 gather，避免逐候选 GPU 索引。关系投影收到非零梯度，实体重排保持对应指针分数。

## 协议与目录

`data/catalog-24724944.json` 通过原生已初始化 ModelDb 导出 1,660 个注册 ID 及 20 类静态类别字段，约 135 KB；仅含静态定义，无隐藏运行状态或 RNG。复现脚本 `scripts/capture_catalog.py`。`Vocabulary.with_catalog` 将静态类别与指定观察语料的运行时键合并，随后冻结索引；目录哈希与完整类别映射随模型配置保存。

目录不声称枚举了每种动态事件页面/选项键或所有运行时属性组合。未见的运行时类别仍明确报错，须在训练前补充语料并重建版本化词表，不能中途扩表改变已有索引。批处理携带词表指纹；模型拒绝不匹配映射。配置另保存布局、数值方案、尺度与动作符号的 schema 指纹，并拒绝不兼容值。

实体与动作前缀具有可配置资源上限；当前默认 4,096 个实体、512 个前缀位置。该上限是明确失败的协议防线，不是已验证的最大吞吐/内存容量。未知关键字段、版本、类别以及超限分别在观察、collate 或模型入口失败。

终局可编码为胜负实体；原生死亡样本在 `terminal.json`。终局解码返回空动作，提交被拒绝；不把终局当作待行动状态。

## 验证与性能

本机 M4 Pro，macOS 26.6.2；MPS 必须在允许访问本机 GPU 的进程中执行，未启用 CPU fallback。五项模型测试全部通过：训练与合法动作解码、保存加载一致性、实体重排与前缀依赖、CPU/MPS 前向一致性与有限梯度、版本/词表/资源失败路径及终局行为（部分检查合在同一项）。CPU/MPS FP32 比较使用 `atol=rtol=2e-4`。

基准使用 33 个真实受控观察，九类决策、五角色，56–131 个实体；按实体数分桶，batch=4（末桶可更小），2 次预热、10 次测量。模型训练包含 forward、loss、backward、AdamW；张量准备与传输另计。数据见 `policy-cpu-08.json` 与 `policy-mps-08.json`。

| 指标 | CPU，4线程 | MPS |
| --- | ---: | ---: |
| 训练观察/秒 | 280.1 | 8.4 |
| 完整动作解码观察/秒 | 942.6 | 32.1 |
| 训练步中位数 | 13.6 ms | 197.5 ms |
| 进程最大 RSS | 365.6 MB | 1046.6 MB |
| MPS 当前张量/驱动分配 | — | 7.0 / 83.3 MB |

这是短程、极小模型的探索性测量。MPS 路径正确，但此规模的小算子与调度成本较高，CPU 更快；不能外推到更大 batch 或模型。当前 MPS 分配不是峰值显存。

修复前已单独记录的引擎单次测量（没有混入本次模型基准）：开局 1,501 ms、Neow 选择 18.6 ms、进入战斗 48.3 ms、结束回合 31.9 ms。引擎耗时未混入模型吞吐，也不将四次测量当作完整采样分布。

复现入口：

```sh
uv run --project . pytest tests/test_policy.py
uv run --project . python scripts/benchmark_policy.py --device cpu --steps 10 --output .local/cpu.json
uv run --project . python scripts/benchmark_policy.py --device mps --steps 10 --output .local/mps.json
```

本票不包含策略训练至通关、胜率评估或完整强化学习系统。静态目录与小样本验证不能证明所有游戏机制已穷尽覆盖。

最终审查修复了单跳线性关系传播造成的卡包歧义。回归覆盖属性归属交换、属性类别/数值配对以及重复关系数量；schema 指纹随算法更新，旧 checkpoint 会明确拒绝。新增 `reward_screen` 的领取、跳过和离开符号；奖励原生多级提示包含在最终样本中。最终全套 43 项测试（含 MPS 和真实引擎）通过，见 [最终审查](final-review.md)。
