# 02 统一运行依赖与精简身份快照

**What to build:** 定义版本化运行依赖清单，使输入检查、身份计算、快照复制和worker校验使用相同边界，排除非运行历史日志而保留完整性。

**Blocked by:** 01 冻结基线与分解真实成本

**Status:** ready-for-agent

规格：[路径重放器后续性能优化与搜索回退复用](../spec.md)

## 实施范围

- 核实动态资源加载，列全有效依赖；不删除原日志。
- 保留旧包及冻结运行时的身份规则，新格式明确版本。
- 身份缓存仅在可证明不可变边界内另行采用，不用mtime或路径代替内容校验。

## 验收标准

- [x] 日志新增/变化不改变新身份或快照内容，必要依赖新增/删除/变化可检测。
- [x] 冻结运行时能完成代表来源与独立复播；旧包兼容路径保留。
- [x] 记录身份扫描与快照大小/耗时的同输入对照。
- [x] 损坏或缺失必要文件失败，不静默沿用旧缓存。

## Comments

- 2026-10-17：依据用户要求建立，测试边界已由用户确认。尚未实施；领取前核对阻塞任务的完成记录，完成时补验证结果与日期。


- 2026-10-17 实施完成：新增 `autospire-native-runtime-v1`，输入检查、引擎身份、快照和 worker 身份校验共用运行集合；覆盖有效输出、动态 DLL 与英/中文资源，拒绝缺失必要文件、损坏 JSON、外部符号链接及冻结后新增 DLL。仅保留有效运行输入，不删除原目录。原生启动固定快照内 `STS2_LIB` 并移除 `STS2_GAME_DIR` 外部覆盖；旧 frozen 代码、旧身份和包读取规则未改写。未增加摘要缓存。
- 验证：TDD 确认旧实现对日志变化、依赖缺失、外部加载、损坏资源及新增冻结依赖失败后修复；runtime/batch/runs 定向 31 tests passed（2 native integration deselected），新增模块/输入/产物及新增测试 strict mypy、ruff 通过。全套与最终双轴审阅由主代理整合。
- 同输入三轮交错文件 I/O：557 文件 / 1,032,819,872 bytes → 106 文件 / 15,713,904 bytes（减少 98.48%）；身份扫描中位数 0.49124s → 0.03243s；fresh 快照中位数 1.36008s → 0.08205s。含缓存暖化；部分时间与03验证重叠，不能外推整批提速。原始有界证据：[io-results](../../../.local/replay-performance-next/runtime-manifest/io-results.json)，[测量入口](../../../.local/replay-performance-next/runtime-manifest/measure.py)。每轮临时完整快照已释放。
- 真实验收：在01冻结代码上仅叠加02改动构建 ab86，858 动作、25 战斗、victory，完整 IR 与旧包逐字段一致，摘要一致；新精简快照和原旧快照均在 fresh Python/native 进程公共 replay_package 通过。[验证结果](../../../.local/replay-performance-next/runtime-manifest/verification.json)。独立复播不读原始来源，不导入 compiler；旧引擎树历史日志仅允许用于旧身份哈希，保持旧包规则。
- 已定位存量正式 audit guard 问题：现有 audit_playback 禁止 budget 导入，但旧 host 为 BudgetExceeded 顶层导入 budget；旧全树身份还会读取引擎历史日志而触发来源后缀禁读。本切片未修改或放宽正式 guard，未将其失败宣称通过；主代理在11处理正式审计兼容。上述受控 fresh 验证保留该限制说明，不替代最终整合门槛。
