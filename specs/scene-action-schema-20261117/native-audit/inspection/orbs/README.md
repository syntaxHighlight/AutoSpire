# 充能球与空槽提示

本文中的 `src/schema/` 和 `tests/schema/` 指向历史实现与用例，可从退役前的提交定位。 [历史证据与提交](../../../../../reports/rebuild-evidence.md#node-诊断与历史用例)

固定原版 `sts2.dll` SHA-256 为 `9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4`，MVID 为 `57785517-0b16-42b9-8b36-bad6fb28384b`。

| 原版入口 | 公开条件与内容 |
| --- | --- |
| `NOrb.OnFocus` (`0x06007fc9`) | 已占用槽的提示取当前 `Model.HoverTips`。本机空槽读取 `OrbModel.EmptySlotHoverTipHoverTip`。`NOrbManager` 以玩家的 `OrbQueue.Capacity` 创建槽，按队列追加球，移除时腾出末尾空槽。 |
| `OrbModel.get_HoverTips` (`0x06001af2`) | 五种常规充能球各有一条实例提示。使用 `.title` 与 `.smartDescription`，在同一球上绑定 `PassiveVal`、`EvokeVal` 与 `Owner.Character.CardPool.Title` 后调用原版本地化。Glass 的实例入口包括 Glasswork、Refract 和 Spinner，静态 `ModelDb.Orbs` 的四项清单不足以判断可见性。 |
| `NOrb.UpdateVisuals` (`0x06007fc8`) | 稳定槽位中，Lightning、Frost、Glass 显示被动数字，Dark 同时显示两个数字，Plasma 两个都隐藏。Plasma 的悬停说明仍用原版能量图标表达被动 1 与激发 2。数值与标签可见性分别发布。 |
| `NPlayerHand.OnPeekButtonToggled` | 手牌选择开启 Peek 时，`NCombatRoom.EnableControllerNavigation` 恢复本机 `OrbManager` 的可聚焦控件，`NCreature.UpdateNavigation` 和 `NOrbManager.UpdateControllerNavigation` 可依次进入每个槽。`NPlayerHand.SelectCards` 取消出牌 UI，`NCardPlay.TryPlayCard` 返回时的 `Cleanup` 也会清除当次激发预览，再进入可操作的 Peek。 |

发布范围是固定版、无修饰器、本机活着的单人战斗。稳定 `combat_play` 和确实就绪且公开 Peek 权限的原生手牌选择可以查阅当前球与空槽。Grid 选择、受遮挡的选择和恢复帧缺少该认证。缺少词条或格式化失败时省略提示，仍保留能核实的槽位数字标签。旧帧的标签为 `not_provided`。空槽使用一个共同文本来源，模型可结合容量与已占用槽查阅。普通兼容镜像保留原来的显示字段与数值转换。

生产者依照原版 `HoverTips` 的三个实参使用 native `SmartDescription`。`CombatObservationProjection` 每帧按实例读一次被动与激发的原生十进制值，向兼容镜像、结构化数值和提示分别派生。Plasma 只有两个固定能量图标调用、且有明确非回退前缀时，允许同一模拟器复用最近一次经过原生格式化的静态文本。缓存命中还要求两个原词条、语言、文化、前缀及该帧读取的两个数值吻合。动态 Dark 球及其他球仍按各自实例当步渲染。[原生发布](../../../../../vendor/sts2-cli/src/Sts2Headless/AutoSpireOrbInspection.cs) · 模型绑定（`src/schema/cli-observation.mjs`）

## 重算

按引擎文档配置 .NET 9 和原版程序集，先构建 `Sts2Headless`，再构建 `tests/Observation.Checks/Observation.Checks.csproj`。从主仓根目录运行下列指令。可以将 `engine` 改为相同源码与原版依赖的隔离构建目录。

```sh
engine="$PWD/vendor/sts2-cli"
runtime="$PWD/.local/runtime/dotnet/dotnet"
capture=/private/tmp/autospire-orb-inspection.json
AUTOSPIRE_ORB_INSPECTION_CAPTURE="$capture" STS2_LIB="$engine/lib" \
  "$runtime" "$engine/tests/Observation.Checks/bin/Release/net9.0/Observation.Checks.dll" "$engine" orb_inspection
```

同一局只进入一场 `SHRINKER_BEETLE_WEAK`。测试通过原生 Defect 起始遗物、四张生成球的出牌和 Capacitor，得到五种在列球。第二个 Dark 和 Focus 通过原生命令准备，测试另调用实际的 Discovery 和 Scavenge 出牌以打开两类待决窗口。受阻 Deck 选择和恢复标记属于定向守门样本。普通英文与紧凑中文在同一当前原生状态各编码一次，逐槽正文与原生 `HoverTips` 对照。模型专项经共享 `public_face` 块冷读，核对数值、图标、场景门槛和旧帧降级。[原生专项](../../../../../vendor/sts2-cli/tests/Observation.Checks/NativeOrbInspectionChecks.cs) · 模型专项（`tests/schema/orb-inspection.mjs`）

## 局部测量

在原生专项的 Focus 后同一场战斗，预热 32 次后各测 512 次。结构化提示使用当帧已读取的数值，统计包括生成提示行的线程分配。耗时只覆盖提示构造。

| 当前提示构造 | 原版每次耗时与分配 | 结构化每次耗时与分配 |
| --- | ---: | ---: |
| Plasma 1 / 2 | 38.00 µs，120,065 B | 3.59 µs，648 B |
| Dark 8 / 12 | 13.59 µs，4,208 B | 10.26 µs，2,952 B |
| Dark 8 / 6 | 13.72 µs，4,200 B | 10.34 µs，2,944 B |

同一帧六个充能球的结构化提示平均共 56.68 µs、15,488 B。更改 Plasma 原始模板的探针确认旧渲染结果不会跨词条键命中。最终原生证据的 headless SHA-256 为 `f8a8fcba60fe0226c5f7ce6a882441e7672267cd1ccafae3f509f3692932629f`，捕获文件 SHA-256 为 `a453dd8ca59490dece9a3b716d42d445c00171c096200d31a4c84b7b0c39766c`。
