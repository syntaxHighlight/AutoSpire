# 从加载参数追溯动态场景

固定 Steam build 24724944 的[动态场景目录](../catalog.tsv)有 674 项缺少完整 IL 路径拼写。本批给其中 **431** 项定位了参数来源，**243** 项仍缺可核对的加载来源。此处确认路径如何生成。具体模型在单人当局是否出现，场景读取什么数据、是否显示玩家可访问的新事实，仍依赖相应消费者。

| 剩余目录项 | 数量 | 下一层需要判断的内容 |
| --- | ---: | --- |
| 普通 VFX 与卡牌 VFX | 123 | 114 个普通 VFX、9 个卡牌 VFX。资源可能经导出属性、场景子节点、模型替换或内置 VFX 回调加载。 |
| 交互候选和通用控件 | 47 | 28 个交互候选、19 个控件。其中 31 项已追到场景节点或导出属性的实际绑定，9 项仅见声明，7 项尚无运行消费证据。[逐键与资源证据](interaction/README.md) |
| 开发测试、菜单查阅和教程候选 | 53 | 32 个开发测试、20 个菜单查阅、1 个教程。仅目录分类，是否排除要看入口及配置。 |
| 背景与 Creature visuals | 20 | 14 个背景含 Factory 的 12 个旧资源和两个主菜单背景。6 个 creature 资源未由当前普通 Monster/Character getter 生成。其他引用仍待查。 |

## 程序集第一参数

[PathOrigins](Program.cs) 对固定 DLL 逆向读取 `AssetCache.GetScene`、`SceneHelper.GetScenePath/Load/Instantiate` 和字符串为第一参数的 `ResourceLoader.Load<PackedScene>`。共 **610** 个调用，其中 `GetScene` **305** 个。跟踪 IL 求值栈、块内局部赋值和有限分支前驱。多条前驱返回同一来源才合并。再展开唯一字段写入或唯一 getter 返回，最多两层。`SceneHelper` 保持原版规则，只移除一个起首 `/` 并添加 `scenes/` 与 `.tscn`。实际读取资源并实例化需要额外消费证据。通过其他重载、反射、序列化节点或非托管调用获得的参数不属于此调用分母。

| 第一参数来源 | 调用数 | 其中 `GetScene` |
| --- | ---: | ---: |
| 字面值或单一定义 | 553 | 277 |
| 注册模型的 getter 和调用者 | 35 | 18 |
| 固定 PCK 的目录枚举 | 3 | 2 |
| 上游原生调用者已定位的转发 | 7 | 5 |
| 只转交调用者参数的通用 `SceneHelper` | 3 | 0 |
| 仍依赖 VFX 调用者或资源脚本 | 6 | 3 |
| 编辑器的任意场景路径 | 3 | 0 |

`NBgLayerDebug.ReloadLayers` 从编辑器当前场景的 `SceneFilePath` 拼接三种资源路径，`_Ready` 只在 `Engine.IsEditorHint` 时调用。函数的开放输入不属于普通开局。局内 `SceneHelper` 和 `VfxCmd` 接收字符串，但目前未发现普通单人提供包外任意路径的入口。相关 Godot 反射桥和资源导出属性仍需证明实际挂接。 [57 个非字面调用](remaining-calls.tsv)

## 可枚举原版来源

- `ActModel.GenerateBackgroundAssets` 用幕的注册标识。`EncounterModel.GetBackgroundAssets` 在 `HasCustomBackground` 为真时改用 encounter 注册标识，常规幕和 encounter 的集合可枚举。`BackgroundAssets` 按 `title` 打开 `backgrounds/<title>/layers`，将 `_bg_` 按分组编号、将 `_fg_` 作为前景候选，选择后由 `NCombatBackground.Create / AddLayer` 加载。已按固定 PCK 目录对应 17 个背景根和 162 个层，覆盖这条构造的直接输入域，无需加载背景正文。门槛为真实选中的幕或 encounter、有效目录和实际 RNG 选择。
- `MonsterModel` 与 `CharacterModel` 的 `VisualsPath`、`EncounterModel.HasScene`、`EventModel.LayoutType` 和 `CardModel.HasBuiltInOverlay` 从有效 getter 解析。`HasScene` 为真时找到 24 个目录资源。`LayoutType.Custom` 只得到 Fake Merchant 的主布局，附近其他场景需沿其内部实例绑定证明。Mock 和未解锁的登记项仍在注册表分母中。`MonsterModel` 的模型覆写及 fallback 独立于默认 ID 拼接。如 `BattlewornDummy` 某资源名不能反推当局使用它。
- Character 的能量、商店、休息处、选角及轨迹场景，Orb 的棋子场景，以及 `NCard` 的 affliction/built-in overlay，分别从注册标识和实际创建控件求路径。`NCard` 在有 Affliction 且覆层存在时优先生成该层，才考虑牌自身内置覆层。当前 CLI 已发布 affliction 定义与数量。覆层承载何种额外可见语义仍须沿其控件证据核对。
- `NPowerUpVfx.CreatePowerUpVfx` 的两个普通调用者给出 Normal 和 Ghostly 的固定场景。`NodePool<T>.Instantiate` 读取池的 `_scenePath`，`NodePool.Init` 只从 `NCard.InitPool` 与 `NGridCardHolder.InitPool` 收到直接原版调用。`Trial.AddVfxAnchoredToPortrait` 的参数来自 `Accept` 的裁决分支，经本地 owner 守卫后才挂肖像。这些是传参后的有限来源。

## VFX 转发与资源属性

对 `VfxCmd`、AttackCommand 攻击和命中特效设置器、原版 projectile factory 追收 **624** 个路径参数站点。排除命名空间中的 Debug 和生成的 Godot 反射桥后，识别 **419** 个直接字面值，**190** 个 null，**15** 个转发值。15 个中 6 个是 `AttackCommand.Execute` 的攻击者字段或 `HitVfx` getter，后者唯一 setter 在 `WithHitFx`。另 5 个是 `VfxCmd.PlayOn*` 的通用转发。余下 4 项需要分别看来源，入口未发现任意局外文件。

| 非字面源 | 已核对的边界或剩余证据 |
| --- | --- |
| `JungleMazeAdventure.DontNeedHelp` | `_fx` 的本地 tuple 列表用事件 RNG 重排，节点可见时播放对应 VFX 与声音。随后扣血、加金币以及置完成独立执行。提取器未解析该列表的聚合初始化。 |
| `TheArchitect.AnimPlayerAttackIfNecessary` | `Owner.Character.GetArchitectAttackVfx()` 返回当前角色定义的列表，再进入 `Rng.Shuffle` 与 `DivideWildly`。需枚举角色覆盖并核对动画与回执时点，不能忽略已存在的原生 RNG 调用。 |
| `NOrbVfx.SpawnEvokeVfx` | 路径由固定 `vfx/orbs/` 加已绑定资源的导出字符串组成。仍缺其不同具体绑定的 `*.tscn` 属性索引。 |
| `NVfxProjectileHandler.SpawnImpactVfx` | 正常 Dark 与 Plasma 的两条 `Create` 调用提供固定 handler 与 projectile。分支前驱一致性证实 Plasma 最后一参数的条件只影响 Callable。定点读两个 handler 的 `_impactParticlesScenePath`，从原版资源得到两个 impact 场景。Dark 传默认 Callable，Plasma 的回调为空，未发现这一分支通过回调结算。 [资源证据](projectile-resources.tsv) |

已解出的动态项目仍须保留“可能参与规则”这一边界。例如同为 VFX 的 Rolling Boulder 在此前核审中确实通过碰撞启动原生伤害。本批没有按目录去除任何 VFX，也没有新发现可稳定复现的公开动作差异。

## 复验

[路径表](paths.tsv) 包括 674 项及其来源，`unresolved` 保留原目录分类。只定点读两个 projectile handler 共 2,466 字节并核验 PCK 目录中的 MD5。未运行游戏、展开其余场景或读纹理。

```sh
audit=specs/scene-action-schema-20261117/native-audit/scene-closure/dynamic/path-origins
scratch=$(mktemp -d)
dotnet build "$audit/PathOrigins.csproj" "-p:CecilDll=$CECIL_DLL" --artifacts-path "$scratch"
dotnet "$scratch/bin/PathOrigins/debug/PathOrigins.dll" \
  vendor/sts2-cli/lib/sts2.dll.original > "$scratch/origins.tsv"
node "$audit/projectile-resources.mjs" "$GAME_PCK" | cmp "$audit/projectile-resources.tsv" -
node "$audit/resolve.mjs" "$scratch/origins.tsv" | cmp "$audit/paths.tsv" -
node "$audit/resolve.mjs" "$scratch/origins.tsv" --remaining-calls | cmp "$audit/remaining-calls.tsv" -
node "$audit/resolve.mjs" "$scratch/origins.tsv" --totals
```

`--calls` 输出完整的 610 个调用和第一参数，`--totals` 只输出分母和计数。原版程序集 SHA、MVID 和 PCK 目录摘要与[上级证据](../../README.md)一致。
