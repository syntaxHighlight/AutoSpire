# 08 — 内存阈值保护与缓存边界

## What to build

用户要求达到内存范围后触发 GC 等保护，并核实内核缓存。机器物理内存为 24 GiB；
Flow/IQL 生产配置先采用 footprint 16 GiB 软阈值、20 GiB 硬阈值，软清理冷却 50 更新。
在没有反传图的更新／验证边界同步设备、回收 Python 不可达对象和 MPS 空闲缓存；
硬阈值清理后仍超限则保存最新完整 checkpoint 并受控停止。阈值可在恢复时调整。

保护仅采样主进程 footprint，不能保证单次操作内瞬时峰值或系统总内存上限；
不清内核 LRU、不重置 Dynamo、不修改系统设置。游戏评估复用已有进度回调，
不改变引擎接口。独立验证进程、训练框架迁移、TileLang 磁盘缓存不在本次实现内。

## Blocked by

07 — 历史 epoch 降速诊断与 Flow 热路径批量化（已完成）

## Status

ready-for-agent

## 验收标准

- [x] 软阈值、冷却、硬阈值及清理后回落行为通过注入式 CPU 检查，不分配大内存做测试。
- [x] 硬停保存完整更新／EMA／阶段／RNG；恢复不重复更新，验证中断可重做。
- [x] 日志 IO 失败不能阻断保护和 checkpoint 保存；checkpoint 错误仍显式暴露。
- [x] 独立审查、定向检查与真实 MPS 清理冒烟通过；合回集成分支并清理工作树。
- [x] 运行说明明确配置、停止码、恢复方式、限制及内核／磁盘缓存区别；正式训练未启动。

## Comments

完成日期：2026-10-27。实现 6850f3d，合并 1a3a977；已合回
`codex/flow-iql-integration` 并移除临时工作树，尚未合 main。
相关 CPU 检查 104 通过，旧流程兼容检查 8 通过；Ruff、7 文件严格 mypy、
独立复核通过。真实 MPS 三阶段／恢复冒烟 1 通过（14.09 秒）。
另用 256 KiB 张量验证真实清理：17/15 GiB 是注入读数，不是真实分配；
driver 内存从 8,880,128 降至 491,520 bytes，active 为 0，CPU/MPS RNG 精确保持。
真实 footprint 266,028,064 bytes 未变化，说明 allocator 回收不等于 footprint 同步下降。
未运行正式训练或原生游戏评估。

2026-10-27：已核实缓存分为 GDN2 Metal／TileLang 函数级 LRU、推理 AOT artifact 和
框架内部状态。项目 LRU/AOT 以条目数限制，不是字节预算；GC 无法回收仍被引用的对象。
TileLang 0.1.15 默认 Metal/torch 后端显式禁用标准磁盘缓存；现有 adapter 用
`tilelang.lower → compile_shader`。源码／启动描述缓存可减少重复 lowering，不能释放
驻留 shader，也不能直接视为 Metal 二进制缓存。未因此切换后端或安装训练框架。
