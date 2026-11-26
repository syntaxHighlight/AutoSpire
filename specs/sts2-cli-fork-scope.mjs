// stdout is one ownership row for every path changed from the upstream tree.
import { execFileSync } from 'node:child_process';
const fork = new URL('../vendor/sts2-cli/', import.meta.url);
const git = (...args) => execFileSync('git', args, { cwd: fork, encoding: 'utf8' }).trimEnd();
const groups = [
 ['01 Release 构建与隔离依赖',/^(?:\.gitignore|Directory\.Build\.(?:props|targets)|src\/Sts2Headless\/Runtime\/GameLibrary\.cs|setup\.sh|src\/Sts2Headless\/Sts2Headless\.csproj|tests\/conftest\.py)$/],
 ['02 安装、历史回归及选择顺序文档',/^(?:README\.md|agent\/bug\.md|docs\/(?:compatibility-v0\.111\.0|selection-order)\.md)$/],
 ['03 交互终端与原生存续档',/^(?:launch\.py|python\/play\.py|src\/Sts2Headless\/Persistence\/.+)$/],
 ['04 在线 HTTP 与批量游戏客户端',/^(?:agent\/sts2_bridge|python\/play_full_run)\.py$/],
 ['05 Godot 成员 ABI 与回归',/^(?:src\/GodotStubs\/|tests\/GodotStubs\.(?:ConnectAbi|Smoke)\/)/],
 ['06 CLI 启动、分派与受控调试',/^src\/Sts2Headless\/(?:Program|RunSimulator|Simulation\/RunSimulator\.Debug)\.cs$/],
 ['07 公开观察、目录与场景展示',/^src\/Sts2Headless\/(?:AutoSpire(?:Observation|StaticCatalog|Catalog|Noncombat|TopBarBoss)|ObservationMapProjection|Presentation\/RunSimulator\.(?:RoomState|PlayerState|MapState|CombatState|EventState)|Localization\/(?:LocLookup|RunSimulator\.Localization))\.cs$/],
 ['08 决策、选择、操作与队列边界',/^src\/Sts2Headless\/(?:AutoSpire(?:ChoiceContext|Operations)|Runtime\/(?:InlineSynchronizationContext|OperationSignal|SelectionPublication|RunSimulator\.Waiting)|Simulation\/RunSimulator\.(?:CardSelector|CombatActions|Decisions|Navigation|Rewards))\.cs$/],
 ['09 奖励、宝箱、Trial 与水晶球',/^src\/Sts2Headless\/AutoSpire(?:Rewards|TreasureExecution|Trial|CrystalSphere)\.cs$/],
 ['10 原生结局、运行时所属与进程复用',/^src\/Sts2Headless\/AutoSpire(?:RunOutcome|TerminalBadges|RunReuse|SimulatorLifetime)\.cs$/],
 ['11 无界面原生适配注册与补丁',/^src\/Sts2Headless\/(?:AutoSpire(?:Compatibility|MerchantCardRemoval)|Headless\/HeadlessAdapters|Headless\/Compatibility\/(?:CombatCompletion|CombatPileChoice|RelicRewards|MerchantPotion|MapHistory|MerchantHistory|RollingBoulderFidelity)|Runtime\/RunSimulator\.(?:Initialization|Yield))\.cs$/],
 ['12 自动推进、线上投影与原子 JSON 行',/^src\/Sts2Headless\/(?:AutoSpireAutomaticAdvance|AutoSpirePolicyWire|Runtime\/Utf8JsonLineWriter)\.cs$/],
 ['13 观察及动作边界检查',/^tests\/(?:Observation|Operations)\.Checks\//],
 ['14 输出及投影性能检查',/^tests\/(?:Output|Projection)\.Checks\//],
 ['15 策略客户端的动作路由和失败处理',/^agent\/(?:auto_play|combat_helper|policy_commands)\.py$/],
 ['16 晶球离线外观与运行时遮蔽',/^(?:scripts\/(?:prepare_crystal_appearance\.py|render_crystal_appearance\.gd)|src\/Sts2Headless\/AutoSpireCrystalAppearance\.cs)$/],
 ['17 局内披露、确认预览及参数动作',/^src\/Sts2Headless\/AutoSpire(?:CardDisclosures|AstrolabeDisclosure|PandorasBoxDisclosure|TransformPreview|DeckEnchantment|DeckArguments)\.cs$/],
 ['18 战斗投影和已访问地图记录',/^src\/Sts2Headless\/(?:CombatObservationProjection|AutoSpireIntentTips|AutoSpireHealthBarCues|AutoSpireVisibleQueue|AutoSpireRetainedEnemyBodies|AutoSpireEnemyHeldCards|Presentation\/RunSimulator\.MapHistory)\.cs$/],
 ['19 执行确认及分段计时',/^src\/Sts2Headless\/Runtime\/(?:CommandTiming|RunSimulator\.ExecutionBoundary)\.cs$/],
 ['20 JSON 行与终端回归',/^tests\/test_(?:(?:card_reward|combat|event_continuation|execution_failure_clients|play|run_protocol|save_load|treasure)\.py|(?:event_completion|card_pile_disclosures|potion_hover_locale)_native\.mjs)$/],
 ['21 原生对白与说话者',/^src\/Sts2Headless\/AutoSpire(?:WhisperingEarring|Architect|NeowDialogue)\.cs$/],
 ['22 战斗牌公开引用与执行进度',/^src\/Sts2Headless\/AutoSpire(?:CombatCardReferences|Progress)\.cs$/],
 ['23 普通商店已上架遗物的免费查阅',/^src\/Sts2Headless\/AutoSpireShopRelicInspection\.cs$/],
 ['24 库存、状态与事件的原生可见值',/^src\/Sts2Headless\/AutoSpire(?:InventoryValues|OrbInspection|PotionHover|PowerValues|EventOptionDisplay|EventOptionTips|EventCompletion|DummyEventCompletion)\.cs$/],
 ['25 暂停菜单、档案进度与可查图鉴',/^(?:src\/Sts2Headless\/AutoSpire(?:Compendium(?:Cards|Inventory|Bestiary)?|ProgressProfile)\.cs|tests\/Compendium\.Inventory\.Checks\/)/],
 ['26 档案限定的角色、选幕与房间生成',/^(?:src\/Sts2Headless\/AutoSpireProfile(?:Start|Acts)\.cs|tests\/ProfileDiscovery\.Checks\/)/],
];
const args = process.argv.slice(2);
if (args.length && (args.length !== 1 || args[0] !== '--worktree')) throw new Error('Expected optional --worktree');
const worktree = args.length === 1;
const rows = git('diff', '--no-renames', '--name-status', 'bf4336d', ...(worktree ? [] : ['ee61633'])).split('\n').filter(Boolean);
if (worktree) {
  const added = git('ls-files', '--others', '--exclude-standard').split('\n').filter(Boolean);
  rows.push(...added.map(path => 'A\t' + path));
} else if (rows.length !== 81) throw new Error('Expected the 81 changed paths in the audited fork');
for (const row of rows) {
  const [status, path] = row.split('\t');
  const matches = groups.filter(([, pattern]) => pattern.test(path));
  if (matches.length !== 1) throw new Error(`${path} matches ${matches.length} groups`);
  console.log([matches[0][0], status, path].join('\t'));
}
