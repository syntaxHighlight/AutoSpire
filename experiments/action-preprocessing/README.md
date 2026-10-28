# 动作预处理资源对照

2026-10-28：以下模型测量命令是历史记录；旧 Torch 模型脚本已退役。当前 MLX 模型使用 `python -m cli.train --measure`。独立的数据和回放工具仍保留。

这些脚本测量完整原生保留路径，不保存训练模型，不把固定回归路径当作泛化验证集。

`export_measurement.py` 接收多个 `--package`、`--engine` 和一个尚不存在的 `--output` 目录，先按既有 `retained_positions` 取得保留 IR，再由原生引擎完整执行，导出观察记录。清单明确标记 `training_eligible: false`；仅供 `measurement_only` 使用。失败导出不会发布完整清单。

`measure.py --dataset <目录> --index <轨迹编号> --output <报告.json>` 默认在 MPS 上运行。配置固定为 16 维、两个 attention heads、一个摘要 token、Scene/Trace 各一层、两个 CPU 线程；可通过 `--loops` 调整 Trace 循环。每个进程先预热一次，默认测两轮完整训练更新和评估。每轮通过数据集索引读取轨迹，读取包含在迭代计时内；一次性来源预检另计。所有计时边界同步 MPS；分段诊断另跑一遍，不能与未插桩吞吐混为一谈。

从仓库根用 `uv run --project . python experiments/action-preprocessing/measure.py ...` 运行。基线在独立进程中设置 `PYTHONPATH=<冻结源码目录>/src`，使用相同环境、输入、随机种子与配置。冻结源码只需 `git archive <基点> src`，不要把进行中的改动覆盖到基线目录。

`measure_data.py --dataset <目录> --mode read --indices 0 1 --output <报告.json>` 在独立进程中测缓存读取及释放，不运行模型。分别选择单条长轨迹与短、长两条轨迹，可以比较增加语料后的加载峰值。`--mode prepare --reuse-validated-precheck` 先运行完整来源预检，再用绑定校验源码的版本复用确定性预检结果；第一次建立该版本的缓存后，再用相同命令测跨进程复用。这个测量入口不执行正式训练来源准入，不能用于绕过训练入口的准入要求。

RSS 为进程高水位，MPS driver 每 50 ms 采样，二者不能相加解释为精确统一内存峰值。数据读取成本另由数据层实验报告；首次应用读取并不等于清空系统页缓存后的物理冷盘读取。完整轨迹模型激活与单条原始 JSON 数组的解析峰值仍随轨迹长度增长。

测量后保留汇总报告和源包定位，清理本次生成的大型原始导出与缓存。常规测试不依赖这些本机导出，也不设置固定耗时加速门槛。

本系列结果见 [验收记录](../../docs/validation/action-preprocessing.md)。
