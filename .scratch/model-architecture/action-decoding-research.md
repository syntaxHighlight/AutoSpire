# Scene / Trace 的结构化动作解码调研

日期：2026-10-16。范围：成熟方法与设计选项，不构成新的架构决定。已读取 CONTEXT.md、领域文档规则和 ADR 0001/0002。

## 已有证据

### AlphaStar：类型与参数自回归，实体指针处理当前对象

DeepMind 官方介绍明确采用实体 Transformer、LSTM 时间核心和带指针网络的自回归策略。它是“历史建模＋当前实体寻址”的先例，不是场景可逆压缩的先例。[官方介绍](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii)

官方公开 AlphaStar 实现中，普通参数头先生成参数，再将参数 embedding 合回 vector stream；unit_tags 用 PointerLogits，采样结果对应的实体表示进入后续参数选择；target_unit_tag 使用实体流作为 keys。训练使用 teacher forcing。选多个单位时，实体 keys 在内部循环外计算并作为 constant_inputs 复用。[官方 heads.py](https://github.com/google-deepmind/alphastar/blob/main/alphastar/architectures/standard/heads.py)

PointerLogits 明确接收一个 query 和一组实体 keys，并生成每实体一个 logit 与 mask；掩码可依据可选择或可作为目标的条件产生。这是当前实体集合的选择，不是重新扫描所有游戏对象种类词表。[官方 units.py](https://github.com/google-deepmind/alphastar/blob/main/alphastar/architectures/components/units.py)

注意：公开仓库实现不能不加区分地视为 2019 Nature 模型每个细节的逐行复现。

### OpenAI Five：动作类型＋有语义的参数头

最终论文附录 F 将动作表达为一个主动作加参数；参数包括延迟、单位选择、空间偏移。主动作使用可用性过滤；不适用的参数在训练时屏蔽梯度。单位选择对应观察中的 189 个单位位置，说明有限编号可以作为动作接口。部分非法目标组合仍执行为 noop，不能说它实现了任意前缀下的完美合法性 mask。附录还解释了为什么将传送目标与一般战斗目标分开输出。[最终论文附录 F](https://arxiv.org/html/1912.06680v1#A6)

2018 官方博客说当时的各动作头独立计算；它与最终版本不宜混用为同一架构描述。[2018 官方介绍](https://openai.com/index/openai-five/)

### Pointer Networks：输出的是输入中的位置

原论文直接解决输出字典随输入长度变化的问题，利用注意力选取输入成员，输出位置编号。因而“输出第几个目标”与“使用 pointer”不是互斥设计：前者是动作编码形式，后者是计算该编号概率的方法。[原论文](https://arxiv.org/abs/1506.03134)

### Perceiver IO 与 RT-1：可借鉴但须限定类比

Perceiver IO 以输出 queries 从少量潜变量解码结构化输出。queries 可包含位置、任务或输入信息。其 SC2 输出 query 使用单位特征，因此不能据此宣称只靠压缩表示就已经证明了可变实体寻址能力。[原论文](https://arxiv.org/html/2107.14795v3)

附录 B 的 SC2 实验将最多 512 个实体经 32 个 latent 处理，再输出实体表示与池化摘要，仍使用单位指针选择。实体编码器 FLOPs 从 3.3B 降到 0.93B，但整体训练速度均为 2.9 steps/s：局部算量下降不一定改善端到端瓶颈。[附录 B](https://arxiv.org/html/2107.14795v3#A2)

RT-1 用 TokenLearner 压缩视觉 token，并输出离散动作变量，是“压缩观察＋结构化动作”的实例；机器人固定控制维度并不等同于任意数量卡牌/敌人的对象选择问题。[项目主页](https://robotics-transformer1.github.io/)

## 数学澄清与成本推断

以下是数学推断，而非上述系统的性能测量。

共享输入 embedding 和 LM head 是权重绑定，不是逆映射。若 E 为 V×d，输入 i 查 E_i；输出为 softmax(Eh)。即便 h 恰等于某一行的转置，得到的是各行相似度，不是保证恢复输入的逆运算。一般 EEᵀ 不等于单位矩阵。相关原论文论证共享权重的语言建模价值，不保证可逆性。[权重绑定论文](https://arxiv.org/pdf/1608.05859)

训练 Scene 的 decoder 可以学习近似重建，但 decoder 存在不意味着压缩无损。只有要求对支持集合中的每个输入精确恢复，才要求编码在该集合上区分它们。生成动作更弱：只需要保留决策相关信息，不要求恢复所有场景字段。

对 N 个当前候选和 d 维 keys，点积评分 Kq 的成本为 O(Nd)，不是全轨迹所有实体互相注意力的 O(L²d)，也不是枚举完整动作笛卡尔积。例：N=100,d=256，单次得分点积约 25,600 个乘加；这不包含实体编码、投影、主干、训练反向传播和内存成本，不能当总延迟估算。候选表示不变且 keys 不依赖动作前缀时可缓存；若 key 包含前缀条件则需重算相关部分。固定槽位的线性头本身也有 O(Nd) 的 logits 计算，pointer 不因“对候选评分”就天然巨大。

## AutoSpire 可比较的方案（未决定）

1. 固定动作语法＋固定编号分类头：例如 PLAY → HAND_3 → ENEMY_1，后续条件于前缀，用真实观察和前缀做 mask。Scene 必须编码槽位身份，摘要承担区分同名实例的责任；需定义容量、空位、排序变化和溢出。
2. 相同动作语法＋动态实体指针：仍输出 HAND_3 等编号，但 logits 来自 Trace 查询与当前对象表示。额外保留当前对象 keys，不把全部对象沿时间展开。更贴近 AlphaStar，但有额外读取路径。
3. 固定 slot queries 从摘要解码动作分数：借鉴 Perceiver IO 的输出查询思想；不重建完整实体。是否仅凭压缩摘要足够，是本项目待验证假设。

“类型一段＋目标编号一段”最好明确为自回归的离散字段序列，或条件参数头，避免同时独立输出产生不兼容组合。不必把动作压成一串连续向量再要求可逆恢复。

目前证据支持保留分解动作和合法 mask，也支持把固定编号方案列为基线；没有证据要求为了动作输出强制 Scene 可逆。最终选择应比较任务表现、当前候选规模、输出头成本和摘要容量，不能仅凭架构是否像普通 LM 决定。
