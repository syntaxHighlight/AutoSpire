# 结构化动作监督学习：损失、采样与失败轨迹

日期：2026-10-17。此文记录来源核查，不改变架构决定或实现。

## AlphaStar Unplugged：可以直接参考的行为克隆实现

官方公开代码的监督目标为各动作参数的交叉熵，输入 logits 已屏蔽非法选项。目标违反 mask 时该项置零并记录 wrong_mask_ratio，防止发散；全局 mask 排除不适用参数、终止状态的占位动作、burn-in 和 overlap。unit_tags 在固定最大选择单位轴上取 mean，然后各参数按权重相加。[损失源码](https://github.com/google-deepmind/alphastar/blob/main/alphastar/unplugged/losses/supervised.py)、[mask 工具](https://github.com/google-deepmind/alphastar/blob/main/alphastar/unplugged/losses/util.py)

learner 最后对 batch 与 unroll 时间轴做普通 mean；并非每个参数先除以有效标签数量。日志的有效数量统计不等于训练目标的归一化。[learner 第 116–127 行](https://github.com/google-deepmind/alphastar/blob/main/alphastar/unplugged/modules/learner.py#L116)

默认配置各头权重：function=40，delay=9，queued=1，repeat=0.1，target_unit_tag=30，unit_tags=320，world=11。数据源设 player_min_mmr=3500。配置说明它使用任务相关头权重与数据质量过滤，不支持把这些 SC2 数值直接移植为 AutoSpire 最优值。[官方配置](https://github.com/google-deepmind/alphastar/blob/main/alphastar/unplugged/configs/alphastar_supervised.py)

训练动作前缀使用 teacher forcing：采样接口在训练时读取 behavior features，并将参数 embedding 传入后续头。[动作头代码](https://github.com/google-deepmind/alphastar/blob/main/alphastar/architectures/standard/heads.py)

## Decision Transformer：回报条件不是负样本标注

DT 在目标 return-to-go、历史状态和动作条件下预测行为动作。低回报轨迹仍提供动作标签，只是带不同回报条件；它不将失败轨迹的所有动作视为错误，也不是给这些动作乘负交叉熵。[原论文](https://arxiv.org/abs/2106.01345)

官方 Gym 代码默认 pct_traj=1，即使用全部轨迹；可按轨迹回报选择高回报子集，阈值实际依据累计 timestep 预算。采样轨迹概率与长度成比例，再均匀随机选择该轨迹内起点；这是按 timestep 权重取起点，不是每轨迹同权，也不是按回报加权所有样本。窗口尾部截断意味着不能进一步宣称每个训练 token 完全等概率。[experiment.py 第 90–149 行](https://github.com/kzl/decision-transformer/blob/master/gym/experiment.py#L90)

该 Gym 连续动作实现仅用有效位置动作 MSE；seq_trainer 去掉 padding 后调用动作损失，梯度裁剪为 0.25。虽然模型声明 state/return 输出层，论文实验并不训练它们。不能把这里的连续动作 MSE 直接搬到离散游戏参数；离散标签使用分类损失。[训练器](https://github.com/kzl/decision-transformer/blob/master/gym/decision_transformer/training/seq_trainer.py)、[模型](https://github.com/kzl/decision-transformer/blob/master/gym/decision_transformer/models/decision_transformer.py)、[损失与优化器配置](https://github.com/kzl/decision-transformer/blob/master/gym/experiment.py#L218)

## 本地观察，非根因诊断

当前 `src/autospire/policy/model.py` 的 loss 将所有动作子 token CE 求和，再除以所有动作子 token 数。只有一个候选的位置 CE 为零，但仍进入分母。因此语法中强制位置比例会影响报告损失和梯度尺度。这是数学性质，不证明它是收敛慢的根因，也不说明 AlphaStar 自动避免了全部类似问题。[本地实现](../../src/autospire/policy/model.py)

保存的 `.local/training/imitation-baseline-plus3/bootstrap-metrics.json` 在第 9 轮记录 train CE 约 0.422994、validation CE 约 0.447308、整体完整动作准确率约 0.582863；战斗 0.538281、选牌 0.348259、地图 0.835878。不同阶段效果明显不同。这些数值不能等同胜率，也不能把不够理想的动作准确率解释为模型完全没有学习。诊断仍需训练曲线、有效选择项指标、数据一致性、泛化与实际游玩评估。

## 对 AutoSpire 的建议：先选一条可核查主线

若目标是首先可靠学会已有求解行为，最直接的成熟主线是 AlphaStar 式行为克隆：合法 mask、真实前缀 teacher forcing、适用参数的分类 CE、明确归一化、独立验证集与实际游玩评估。先让该目标稳定，再评估辅助场景损失；不要一次同时引入回报条件、负样本损失、偏好训练和表示预测而难以定位问题。这是工程建议，并非文献保证。

失败轨迹如何处理取决于标签来源。失败说明整段回报低，不能定位每个动作错误；未经额外证据不可把整条失败轨迹逐动作标负。对纯行为克隆，纳入某动作就是增加它的模仿概率：如果数据行为本身明显低质，需先明确筛选标准。若目标明确是利用混合质量轨迹来学习高回报行为，则 DT 是另一条已发表主线，但加入回报条件改变任务定义，需确定奖励和推理目标，不能声称只是替换 CE 权重。

可将 AutoSpire 的归一化明确为“逐完整游戏动作求有效子选择 CE 之和，再对动作平均”，或“对所有有效非强制子选择平均”；两者分别控制动作权重和子选择权重，长动作的相对贡献不同。它们是待选择的本地规格，不是上述源码共同采用的唯一成熟公式。不能偷偷把 forced 位置排除解释为已被论文证明最佳。

本轮没有发现支持“失败轨迹应全部逐动作反向惩罚”或“更复杂损失必然解决已有收敛困难”的来源证据。
