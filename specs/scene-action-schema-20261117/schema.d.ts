/** AutoSpire scene-action-v2: public decisions, live transitions and derived labels.
 * Contract for public decisions emitted by sts2-cli and consumed by online training.
 * Field availability, identity, cross-record constraints and numeric ranges are
 * specified in schema.md and reference.md. The action contract is closed.
 */

// 1. Values and identity
export type Int = number; // Exact source Int32; no floating-point coercion.
export type Count = number; // Nonnegative safe integer; list cardinalities/counts.
export type DecimalString = string; // Finite exact CLR Decimal, invariant base 10.
export type ExactNumber = { kind: 'integer'; value: Int } | { kind: 'decimal'; value: DecimalString };
export type Known<T> = { state: 'known'; value: T };
export type Value<T> = Known<T> | { state: 'unknown' } | { state: 'not_applicable' } | { state: 'not_provided' };
export type DefinitionId = string; // Exact native ModelId; resolution is separate.
export type ObjectKey = string; // Execution reference scoped by DecisionRef. See OrderedContinuity for comparisons.
export type ContentId = string; // SHA-256 of a complete immutable public data block.
export type Shared<T> = { kind: 'inline'; value: T } | { kind: 'reference'; id: ContentId };
export type SourceIdentity = string; // Exact published initiating source; not an immediate-effect assertion.
export type CatalogValue = string; // Member of its named build-bound category, see reference.md.

export type RoomType = 'Boss' | 'Elite' | 'Event' | 'Map' | 'Monster' | 'RestSite' | 'Shop' | 'Treasure' | 'Unassigned';
export type CardType = 'Attack' | 'Curse' | 'None' | 'Power' | 'Quest' | 'Skill' | 'Status';
export type CardRarity = 'None' | 'Basic' | 'Common' | 'Uncommon' | 'Rare' | 'Ancient' | 'Event' | 'Token' | 'Status' | 'Curse' | 'Quest';
export type PotionRarity = 'None' | 'Common' | 'Uncommon' | 'Rare' | 'Event' | 'Token';
export type RelicRarity = 'None' | 'Starter' | 'Common' | 'Uncommon' | 'Rare' | 'Shop' | 'Event' | 'Ancient';
export type TargetType = 'AllAllies' | 'AllEnemies' | 'AnyAlly' | 'AnyEnemy' | 'AnyPlayer' | 'None' | 'Osty' | 'RandomEnemy' | 'Self' | 'TargetedNoCreature';
export type Keyword = 'Exhaust' | 'Ethereal' | 'Innate' | 'Unplayable' | 'Retain' | 'Sly' | 'Eternal';
export type NativeCardTag = 'Strike' | 'Defend' | 'Minion' | 'OstyAttack' | 'Shiv';
export type GroupedCardZone = 'deck' | 'draw' | 'discard' | 'exhaust';
export type CardZone = GroupedCardZone | 'hand' | 'play' | 'offer';
export type IntentKind = 'Attack' | 'Buff' | 'Debuff' | 'Defend' | 'Escape' | 'Heal' | 'Hidden' | 'Summon' | 'Sleep' | 'Stun' | 'StatusCard' | 'CardDebuff' | 'DeathBlow' | 'Unknown';
export type MapKind = 'Unassigned' | 'Unknown' | 'Shop' | 'Treasure' | 'RestSite' | 'Monster' | 'Elite' | 'Boss' | 'Ancient';
export type RelicStatus = 'Active' | 'Disabled' | 'Normal';
export type StackType = 'None' | 'Counter' | 'Single';
export type PowerType = 'None' | 'Buff' | 'Debuff';
export type PotionUsage = 'None' | 'CombatOnly' | 'AnyTime' | 'Automatic';
export type PreviewKind = 'normal' | 'multi_creature_targeting';
export type RestKind = 'CLONE' | 'COOK' | 'DIG' | 'HATCH' | 'HEAL' | 'KINDLE' | 'LIFT' | 'MEND' | 'SMITH';
export type AfterSelected = 'None' | 'EndSelectionAndDoNotCompleteReward' | 'EndSelectionAndCompleteReward' | 'DoNothing';
export type AlternativeKind = 'Skip' | 'REROLL' | 'SACRIFICE';

// Publicly rendered gameplay content. Localized wording and semantic icons survive projection.
export type PublicTextRun =
  | { kind: 'text'; text: string; emphasis: 'plain' | 'highlight' | 'positive' | 'negative' | 'disabled' }
  | { kind: 'icon'; icon: string; label: Value<string> };
export type PublicText = PublicTextRun[];
export interface PublicFace {
  title: Value<PublicText>;
  description: Value<PublicText>;
  notes: Value<PublicText[]>; // Distinct visible lines such as costs, warnings and requirements.
}
// 2. Parameters and card-local previews
export interface ParameterIdentity {
  producer: string;
  native_name: string;
  native_type: string;
  binding_kind: 'none' | 'unknown';
}
export type ParameterScope = 'canonical' | 'instance_base' | 'instance' | 'untargeted_preview' | 'targeted_preview';
export type ParameterValue =
  | { value_kind: 'number'; value: Value<ExactNumber> }
  | { value_kind: 'boolean'; value: Value<boolean> }
  | { value_kind: 'audit_text'; value: Value<string> };
export type Parameter<S extends ParameterScope = ParameterScope> = ParameterIdentity & ParameterValue & {
  scope: S;
};
export type ParameterSet<S extends ParameterScope = ParameterScope> = Value<Parameter<S>[]>;
export interface Parameters {
  instance_base: ParameterSet<'instance_base'>;
  instance: ParameterSet<'instance'>;
}
export type CardPreview = {
  kind: PreviewKind;
  face: Value<Shared<PublicFace>>;
} & (
  | { scope: 'untargeted_preview'; parameters: ParameterSet<'untargeted_preview'>; attack_summary?: never }
  | { scope: 'targeted_preview'; target: { kind: 'player' } | { kind: 'creature'; key: ObjectKey };
      parameters: ParameterSet<'targeted_preview'>;
      attack_summary: Value<AttackSummary> }
);
export interface AttackSummary {
  per_hit: Value<Int>;
  hits: Value<Int>;
  total_damage: Value<Int>;
}
export interface Cost {
  kind: Value<'fixed' | 'x' | 'unplayable'>;
  amount: Value<Int>; // The current public amount, never a prior captured X payment.
}
export interface StarCost {
  kind: Value<'fixed' | 'x'>;
  amount: Value<Int>;
}
export type StaticCost = Value<{ kind: 'fixed'; amount: Int } | { kind: 'x' } | { kind: 'none' }>;
export interface CardEffect {
  definition: Value<DefinitionId>;
  amount: Value<Int>;
  title: Value<PublicText>;
}
export interface EnchantmentEffect extends CardEffect {
  status: Value<string>;
  description_key: Value<string>;
  description_parameters: ParameterSet<'instance'>;
}
export interface CardFacts {
  definition: Value<DefinitionId>;
  card_type: Value<CardType>;
  rarity: Value<CardRarity>;
  target_type: Value<TargetType>;
  cost: Cost;
  star_cost: StarCost;
  upgrade: Value<Int>;
  exhaust_on_next_play: Value<boolean>;
  retain_this_turn: Value<boolean>;
  sly_this_turn: Value<boolean>;
  keywords: Value<Keyword[]>;
  enchantment: Value<EnchantmentEffect | null>;
  affliction: Value<CardEffect | null>;
  parameters: Parameters;
  canonical_parameters?: Known<Parameter<'canonical'>[]>; // Actually published rows not covered by the bound Definition.
  face: Value<Shared<PublicFace>>;
}
export interface CardDescription extends CardFacts {
  can_play: Value<boolean>; // Public card-level playability; not the full action domain.
  position: Value<Int>;
  target_highlights: Value<({ kind: 'player' } | { kind: 'creature'; key: ObjectKey })[]>;
  previews: Value<CardPreview[]>;
  views: Value<CardInspection[]>;
}
export interface Card {
  key: ObjectKey;
  zone: Exclude<CardZone, GroupedCardZone>;
  description: CardDescription;
}
export type CardUse = { kind: 'reference'; key: ObjectKey } | { kind: 'inline'; card: Card & { zone: 'offer' } };
export interface CardGroup {
  description: CardFacts;
  views: Value<CardInspection[]>; // Free inspections common to all members.
  count: Count;
}
export interface CardCollection {
  groups: CardGroup[];
  display_order: Value<Count[]>; // Inspection display, not necessarily the order of gameplay.
  sequence: Value<PublicCardSequence>; // Only independently disclosed positions in the gameplay order.
}
export type PublicCardSequence =
  | { kind: 'complete'; groups: Count[] }
  | { kind: 'sparse'; positions: { position: Count; group: Count }[] };
export interface CardRef {
  key: ObjectKey;
  zone: GroupedCardZone;
  group: Count; // Index in this snapshot's collection for zone.
  display_position: Value<Count>;
  sequence_position: Value<Count>;
}
export interface Power {
  definition: Value<DefinitionId>;
  stack_type: Value<StackType>;
  power_type: Value<PowerType>;
  amount: Value<Int>; // Native Counter badge. Tooltip Amount is a separate instance parameter.
  parameters: Parameters;
}
export interface Intent {
  kind: Value<IntentKind>;
  damage: Value<Int>; // Per hit for Attack and DeathBlow.
  hits: Value<Int>;
  total_damage: Value<Int>; // Separately published native total.
  status_card_count: Value<Int>;
}
export interface PublicCreatureHealth {
  hp: Value<Int>;
  max_hp: Value<Int>;
  hp_display: Value<'hidden' | 'normal' | 'infinite_with_numbers' | 'infinite_without_numbers'>;
  lethal_cues: Value<[] | ['poison' | 'doom']>; // Current native HP label warning. An empty list attests the normal label.
}
export interface Enemy extends PublicCreatureHealth {
  key: ObjectKey;
  definition: Value<DefinitionId>;
  block: Value<Int>;
  position: Value<Int>; // Current live-enemy ordering, not identity.
  slot: Value<string | null>; // Native formation slot name.
  powers: Value<Power[]>;
  intents: Value<Intent[]>;
  intends_attack: Value<boolean>;
  held_card_faces?: Value<CardFacts[]>; // Current faces shown or inspectable on this enemy, without action references.
}
export interface RetainedEnemyBody {
  key: ObjectKey;
  definition: Value<DefinitionId>;
  slot: Value<string | null>;
}
export interface Pet extends PublicCreatureHealth {
  key: ObjectKey;
  definition: Value<DefinitionId>;
  alive: Value<boolean>;
  block: Value<Int>;
  powers: Value<Power[]>;
}
export interface Orb {
  definition: Value<DefinitionId>;
  position: Value<Int>;
  passive: Value<Int>;
  evoke: Value<Int>;
  numeric_labels?: Value<'none' | 'passive' | 'passive_and_evoke'>; // Settled slot labels. Older snapshots may omit the field.
}
export interface Relic {
  definition: Value<DefinitionId>;
  status: Value<RelicStatus>;
  counter: Value<Int>;
  stack_count: Value<Int>; // Kept for legacy archives. The current public projection leaves it not_provided.
  wax: Value<boolean>;
  melted: Value<boolean>;
  parameters: Parameters;
}
export interface Potion {
  key: ObjectKey;
  definition: Value<DefinitionId>;
  target_type: Value<TargetType>;
  usage: Value<PotionUsage>;
  position: Value<Int>;
  parameters: Parameters;
}

// 3. Player and independently readable public data
export interface PlayerCombat {
  player_turn: Value<Int>;
  energy: Value<Int>;
  max_energy: Value<Int>;
  stars: Value<Int>;
  orb_slots: Value<Int>;
  hand: Value<(Card & { zone: 'hand' })[]>;
  pile_inspection: Value<'available' | 'blocked'>; // Free inspection of the three combat piles at this decision.
  pile_counts: { draw: Value<Count>; discard: Value<Count>; exhaust: Value<Count> }; // Independent of member visibility.
  draw: Value<CardCollection>;
  discard: Value<CardCollection>;
  exhaust: Value<CardCollection>;
  play: Value<(Card & { zone: 'play' })[]>;
  visible_queue: Value<CardFacts[]>; // Public queued card faces, in displayed queue order.
  pets: Value<Pet[]>;
  orbs: Value<Orb[]>;
}
export interface PlayerState extends PublicCreatureHealth {
  character: Value<DefinitionId>;
  ascension: Value<Int>;
  act: Value<Int>; // One-based act number, 1 through 3.
  act_definition: Value<DefinitionId>; // Current native act identity, independent of the act number.
  floor: Value<Int>; // Native ActFloor; starts at 0 and resets on an act change.
  total_floor?: Value<Int>; // Run-wide floor shown by the top bar. Older stored observations may omit it.
  block: Value<Int>;
  gold: Value<Int>;
  max_potion_count: Value<Int>;
  relics: Value<Relic[]>;
  powers: Value<Power[]>;
  potions: Value<Potion[]>;
  deck: Value<Shared<CardCollection>>;
  combat: Value<PlayerCombat>;
}
export interface Position { row: Int; col: Int }
export type AncientMapIconId = `EVENT.${'NEOW' | 'DARV' | 'NONUPEIPE' | 'OROBAS' | 'PAEL' | 'TANX' | 'TEZCATARA' | 'VAKUU'}`;
export interface MapNode {
  position: Position;
  kind: Value<MapKind>;
  encounter: Value<DefinitionId>;
  children: Position[];
  ancient_icon_id?: Value<AncientMapIconId>; // Published icon identity on the Ancient start widget.
}
export interface MapLayout {
  act: Int; // One-based, like PlayerState.act.
  nodes: MapNode[];
}
export interface MapState {
  layout: Shared<MapLayout>;
  current: Value<Position | null>;
  visited: Value<Position[]>; // Membership only; no invented visit order.
  quest_markers: Value<Position[]>; // Known covers the entire layout. Only coordinates with a visible quest icon are listed.
}
export interface Battle {
  round: Value<Int>;
  phase: Value<'player' | 'enemy' | 'resolving' | 'ended'>;
  enemies: Value<Enemy[]>;
  retained_enemy_bodies?: Value<RetainedEnemyBody[]>; // Visible fallen bodies in an attested, stable combat scene.
}
export interface SceneBase {
  room_type: Value<RoomType>;
  boss: Value<CatalogValue>; // context:boss; not necessarily a full ModelId.
  top_bar_bosses?: Value<DefinitionId[]>; // Current top-bar icon identities in display order. Known empty means the widget is hidden.
  map: Value<MapState>;
  battle: Value<Battle>;
}

// 4. Scene entries
export interface EntryBase { key: ObjectKey; enabled: Value<boolean> }
export interface PricedEntry extends EntryBase { price: Value<Int>; parameters: Parameters }
export interface CardChangePreview {
  card: ObjectKey;
  description: CardFacts; // Preview of this current instance, not a new owned card.
}
export interface CardArgument {
  submission?: 'open_selection'; // A separate decision can take place in the native picker.
  candidates: ObjectKey[];
  minimum: Count;
  maximum: Count;
  allow_repeated: false;
  order: 'ordered' | 'unordered';
  previews: Value<CardChangePreview[]>;
}
type CardArgumentAvailability =
  | { enabled: Known<false>; card_argument?: CardArgument }
  | { enabled: Known<true> | Exclude<Value<boolean>, Known<boolean>>; card_argument: CardArgument };
type ShopRemovalAvailability =
  | { used: Known<true>; enabled: Known<false>; price: { state: 'not_applicable' }; card_argument?: never }
  | ({ used?: Value<false> } & CardArgumentAvailability);
export type ShopEntry =
  | (PricedEntry & { kind: 'card'; card: CardUse; on_sale: Value<boolean> })
  | (PricedEntry & { kind: 'relic'; definition: Value<DefinitionId> })
  | (PricedEntry & { kind: 'potion'; definition: Value<DefinitionId> })
  | (PricedEntry & { kind: 'removal_service' } & ShopRemovalAvailability)
  | ExitEntry;
export interface ExitEntry extends EntryBase { kind: 'exit' }
export interface EventOption extends PricedEntry {
  option_identity: Value<string>;
  lethal_warning: Value<boolean>; // Native warning on this button. The option's enabled state controls submission.
  subjects: Value<PublicSubject[]>; // Only publicly indicated card, potion or other associations.
}
export type RestOption = PricedEntry & { kind: 'rest_option' } & (
  | ({ option_kind: 'SMITH' | 'COOK' } & CardArgumentAvailability)
  | { option_kind: 'CLONE' | 'DIG' | 'HATCH' | 'HEAL' | 'KINDLE' | 'LIFT' | 'MEND' }
);
export type RewardEntry = EntryBase & {
  display_text?: Value<PublicText>; // Native reward-screen button text. Older saved observations may omit it.
} & (
  | { kind: 'gold'; amount: Value<Int> }
  | { kind: 'potion'; definition: Value<DefinitionId> }
  | { kind: 'relic'; definition: Value<DefinitionId> }
  | { kind: 'card'; icon_variant?: Value<'standard' | 'uncommon' | 'rare'> } // Native parent button texture variant.
  | { kind: 'special_card'; card: CardUse }
  | { kind: 'card_removal' }
);
export interface RewardAlternative {
  key: ObjectKey;
  kind: AlternativeKind;
  after_selected: AfterSelected;
}
export interface Bundle { key: ObjectKey; cards: CardUse[] }
export interface DeckEnchantmentSelection {
  source: 'native_deck_enchant_v1';
  definition: Known<DefinitionId>;
  face: Value<Shared<PublicFace>>; // Rendered current selection text, including any visible numbers.
  instruction: Value<PublicText>;
  confirmation: 'enchanted_card' | 'selected_cards';
  // Exact single-card confirmation faces at their current candidate references.
  previews: Value<(CardChangePreview & { before?: Pick<CardFacts, 'face'> })[]>; // Older saved previews may omit before.
}
export interface SelectionContract {
  source: Value<SourceIdentity>;
  instruction?: Value<PublicText>; // Native hand or combat pile prompt. Older saved observations may omit it.
  transform_source?: 'RELIC.ASTROLABE'; // Native source of the pending transform.
  ui?: 'hand' | 'grid'; // Published on new snapshots. Older saved selections may omit it.
  candidate_display_order?: 'native' | 'unverified'; // Draw-pile selection grid.
  candidates: CardUse[];
  sly_gold_candidates?: Value<ObjectKey[]>; // Actual gold borders on current native discard candidates, in candidate order.
  enchantment?: Value<DeckEnchantmentSelection>; // Older saved observations may omit the field.
  transform_previews?: Known<CardChangePreview[]>; // Public deterministic after-faces keyed by current candidates.
  minimum: Count;
  maximum: Count;
  cancelable: boolean;
  allow_repeated: false;
  order: 'ordered' | 'unordered';
  submission_order_normalization?: 'definition_ordinal_v1'; // Stable native definition-ID sort, as used by Pael's Tooth.
}
type CrystalValue<T> = Exclude<Value<T>, { state: 'not_applicable' }>;
export type CrystalVisibleItem =
  | { kind: 'empty' | 'relic' | 'curse' }
  | { kind: 'gold'; big_gold: CrystalValue<boolean> }
  | { kind: 'potion'; rarity: CrystalValue<PotionRarity> }
  | { kind: 'card'; rarity: CrystalValue<CardRarity> };
export type CrystalCell = { x: Int; y: Int } & (
  | { visibility: 'hidden'; item?: never }
  | { visibility: 'revealed'; item: CrystalValue<CrystalVisibleItem> }
);

// 5. Twelve scene variants
export interface CombatScene extends SceneBase { type: 'combat'; battle: Known<Battle> }
export type ShopSlot =
  | { ordinal: Count; stocked: true; entry: ObjectKey }
  | { ordinal: Count; stocked: false; entry?: never };
export interface ShopScene extends SceneBase {
  type: 'shop';
  entries: Value<ShopEntry[]>;
  slots: { cards: Value<ShopSlot[]>; relics: Value<ShopSlot[]>; potions: Value<ShopSlot[]> };
}
export interface EventScene extends SceneBase {
  type: 'event';
  event: Value<DefinitionId>;
  page: Value<string>;
  language: Value<string>; // CLI language setting. Individual rendered entries may fall back.
  options: Value<EventOption[]>;
}
export interface RestScene extends SceneBase { type: 'rest'; entries: Value<(RestOption | ExitEntry)[]> }
type RelicReward = Extract<RewardEntry, { kind: 'relic' }>;
export type TreasureScene = SceneBase & { type: 'treasure' } & (
  | { stage: 'unopened'; relics?: never }
  | { stage: 'revealed'; relics: [RelicReward, ...RelicReward[]] }
);
export interface RewardsScene extends SceneBase { type: 'rewards'; entries: Value<RewardEntry[]> }
export interface CardRewardScene extends SceneBase {
  type: 'card_reward';
  source: Value<SourceIdentity>;
  from_event: Value<boolean>; // Release-attested owning room is an event.
  cards: CardUse[];
  alternatives: RewardAlternative[];
  battle: Value<Battle>;
}
export interface CardSelectScene extends SceneBase {
  type: 'card_select';
  selection: SelectionContract;
  battle: Value<Battle>;
}
export interface BundleSelectScene extends SceneBase {
  type: 'bundle_select';
  source: Value<SourceIdentity>;
  bundles: Bundle[];
  battle: Value<Battle>;
}
export interface MapScene extends SceneBase { type: 'map'; map: Known<MapState> }
export interface CrystalScene extends SceneBase {
  type: 'crystal';
  grid_width: 11;
  grid_height: 11;
  divinations_remaining: Value<Int>;
  cells: CrystalCell[]; // Exactly one record for each public board coordinate.
}
export interface TerminalScene extends SceneBase {
  type: 'terminal';
  result: 'victory' | 'defeat';
}
export type Scene = CombatScene | ShopScene | EventScene | RestScene | TreasureScene | RewardsScene | CardRewardScene | CardSelectScene | BundleSelectScene | MapScene | CrystalScene | TerminalScene;

export type PublicSubject =
  | { kind: 'scene' | 'player' | 'battle' | 'map' | 'crystal' | 'top_bar_boss' }
  | { kind: 'object'; key: ObjectKey }
  | { kind: 'card_group'; zone: GroupedCardZone; group: Count }
  | { kind: 'relic' | 'orb'; index: Count }
  | { kind: 'map_node'; position: Position }
  | { kind: 'power'; owner: { kind: 'player' } | { kind: 'creature'; key: ObjectKey }; index: Count }
  | { kind: 'intent'; enemy: ObjectKey; index: Count }
  | { kind: 'control'; control: 'end_turn' | 'open_chest' | 'leave' | 'cancel' | 'submit' | 'divine_small' | 'divine_big' }
  | { kind: 'resource'; resource: 'hp' | 'block' | 'gold' | 'energy' | 'stars' | 'potion_slots' | 'orb_slots' };
export type PublicTip =
  | { kind: 'text'; content: Shared<PublicFace> }
  | { kind: 'relic' | 'potion'; definition: Known<DefinitionId>; content: Shared<PublicFace> }
  | { kind: 'card'; card: CardFacts };
export interface CardInspection {
  variant: 'current' | 'base' | 'upgrade' | 'enchantment' | 'transform';
  certainty: 'exact_preview' | 'illustration' | 'canonical_preview';
  card: CardFacts;
  tips: Value<PublicTip[]>;
}
export type ShopRelicInspection =
  | { visibility: 'visible'; rarity: RelicRarity }
  | { visibility: 'locked' | 'undiscovered'; rarity?: never };
export type Inspection =
  | { kind: 'detail'; subject: PublicSubject; content: Shared<PublicFace>; shop_relic?: ShopRelicInspection }
  | { kind: 'help' | 'notice' | 'confirmation' | 'availability'; subject: PublicSubject; content: Shared<PublicFace> }
  | { kind: 'tooltip'; subject: PublicSubject; tips: PublicTip[]; source?: 'shop_relic_preview' }
  /** This single current icon has zero or one native tooltip. Omitted inspections are unprovided. */
  | { kind: 'tooltip'; subject: Extract<PublicSubject, { kind: 'intent' }>; source: 'intent_hover';
      tips: [] | [{ kind: 'text'; content: Shared<PublicFace> }] }
  | { kind: 'tooltip'; subject: { kind: 'orb'; index: Count } | { kind: 'resource'; resource: 'orb_slots' };
      source: 'orb_hover'; tips: [{ kind: 'text'; content: Shared<PublicFace> }] }
  | { kind: 'tooltip'; subject: Extract<PublicSubject, { kind: 'object' }>; tips: PublicTip[];
      source: 'event_option_focus' | 'potion_holder_hover' | 'potion_reward_hover' | 'potion_shop_hover'; complete: boolean };
export interface ResultPageCard extends CardFacts {
  views: Value<CardInspection[]>; // The result page's published comparison faces.
}
export type PublicDisclosure =
  | { kind: 'dialogue'; content: Shared<PublicFace>; source?: never }
  | { kind: 'dialogue'; source: 'RELIC.WHISPERING_EARRING'; speaker: 'player'; loc_table: 'relics';
      loc_key: 'WHISPERING_EARRING.approval' | 'WHISPERING_EARRING.warning'; language: 'en' | 'zh'; content: Shared<PublicFace> }
  | { kind: 'merchant_purchase_failure'; shop_entry: ObjectKey; status: 'FailureForbidden' | 'FailureSpace' }
  | { kind: 'notice'; content: Shared<PublicFace>; event_page?: {
      event_id: DefinitionId;
      page_key: string;
      language: string; // Published locale preference, including an empty fallback preference.
    } }
  | { kind: 'card_result'; original_ref?: ObjectKey; before: Value<CardFacts>; after: Value<CardFacts>; content: Value<Shared<PublicFace>> }
  | { kind: 'card_result_batch'; source: 'RELIC.PANDORAS_BOX';
      cards: [ResultPageCard, ...ResultPageCard[]] };
// Public snapshot representation. The first RL policy's required reads are listed in issues/schema-017.md.
export interface Observation {
  player: PlayerState;
  scene: Scene;
  card_refs: CardRef[]; // Only collection members referenced by the current decision.
  inspections: Value<Inspection[]>; // Published details can distinguish the choices in this decision.
}

// 6. Complete actions and their public domains
export type Use = { operation: 'use'; source: ObjectKey; target: ObjectKey | null };
export type Buy = { operation: 'buy'; shop_entry: ObjectKey; cards?: never };
export type BuyWithCards = { operation: 'buy'; shop_entry: ObjectKey; cards: ObjectKey[] };
export type ChooseItems = {
  operation: 'choose';
  control: 'submit';
  selected: ObjectKey[];
  cards?: never;
};
export type ChooseOne = ChooseItems & { selected: [ObjectKey] };
export type ChooseWithCards = { operation: 'choose'; control: 'submit'; selected: [ObjectKey]; cards: ObjectKey[] };
export type CancelChoice = { operation: 'choose'; control: 'cancel'; selected?: never; cards?: never };
export type Choose = ChooseItems | ChooseWithCards | CancelChoice;
export type Travel = { operation: 'travel'; destination: Position };
export type Divine = { operation: 'divine'; tool: 'small' | 'big'; x: Int; y: Int };
export type Discard = { operation: 'discard'; source: ObjectKey };
export type EndTurn = { operation: 'end_turn' };
export type OpenChest = { operation: 'open_chest' };
export type TakeReward = { operation: 'take_reward'; reward: ObjectKey };
export type SkipReward = { operation: 'skip_reward'; reward: ObjectKey };
export type Leave = { operation: 'leave'; scope: 'room' | 'rewards' };
export type FiniteAction = Use | Buy | ChooseOne | Travel | Divine | Discard | EndTurn | OpenChest | TakeReward | SkipReward | Leave;
export type CompleteAction = FiniteAction | BuyWithCards | ChooseItems | ChooseWithCards | CancelChoice;
export type Operation = CompleteAction['operation'];
export type ActionRule =
  | { kind: 'finite'; legal: [FiniteAction, ...FiniteAction[]] }
  | { kind: 'pending_cards' } // Reads the one current CardSelectScene.selection.
  | { kind: 'purchase_cards'; shop_entry: ObjectKey } // Reads the entry's card_argument.
  | { kind: 'option_cards'; option: ObjectKey }; // Reads the rest option's card_argument.
/** Public diagnostic projection. Model routes and selection prefixes use the engine recipe protocol. */
export type ActionSpace =
  | { kind: 'active'; rules: [ActionRule, ...ActionRule[]] }
  | { kind: 'terminal' };

// 7. Live decisions and execution; native object routes remain executor-private.
/** Optional description. Live training snapshots bind publication_id directly. */
export interface PublicationProfile {
  id: ContentId;
  schema: 'scene-action-v2';
  game_build: '24724944';
  producer_id: ContentId;
  unprovided_fields: string[]; // Canonical type-qualified observation field names.
}
export interface DecisionRef { run_id: string; revision: Count }
export interface SnapshotBase {
  schema: 'scene-action-v2';
  decision: DecisionRef;
  catalog_id: ContentId;
  publication_id: ContentId; // Build and versioned sts2-cli projection rules. CPU-only.
  card_ref_scope?: 'combat_decision_v1'; // CLI scope evidence for model-history eligibility. CPU-only.
  inventory_values_source?: 'native_inventory_tooltip_v1'; // Native held relic and potion parameter evidence. CPU-only.
  power_values_source?: 'native_power_tooltip_v1' | 'native_power_tooltip_v2'; // Versioned native Power tooltip evidence. CPU-only.
}
export interface ActiveDecisionSnapshot extends SnapshotBase {
  observation: Omit<Observation, 'scene'> & { scene: Exclude<Scene, TerminalScene> };
  actions: Extract<ActionSpace, { kind: 'active' }>;
}
export interface TerminalDecisionSnapshot extends SnapshotBase {
  observation: Omit<Observation, 'scene'> & { scene: TerminalScene };
  actions: Extract<ActionSpace, { kind: 'terminal' }>;
}
export type DecisionSnapshot = ActiveDecisionSnapshot | TerminalDecisionSnapshot;
export interface CliPolicyHistoryEntry {
  readonly observation: Observation;
  readonly action: CompleteAction;
  readonly disclosures: readonly PublicDisclosure[];
}
export interface CliPolicyHistory extends Iterable<CliPolicyHistoryEntry> {
  readonly length: Count;
}
// CPU input to a policy feature encoder. Opaque references bind actions;
// audit_text and process identities are excluded from model features.
export interface CliPolicyInputSource {
  readonly observation: ActiveDecisionSnapshot['observation'];
  readonly actions: ActiveDecisionSnapshot['actions'];
  readonly history: CliPolicyHistory;
}
export interface ActionSubmission { before: DecisionRef; request_id: string; action: CompleteAction }
export interface ExecutionIdentity { before: DecisionRef; request_id: string }
export interface OrderedContinuity { hand: boolean; play: boolean; enemies: boolean }
export interface Progress {
  floors_by_act: [Count, Count, Count];
  bosses_by_act: [Count, Count, Count];
}
export interface ExecutionFacts {
  continuity: OrderedContinuity;
  progress: Value<Progress>;
  disclosures: PublicDisclosure[];
}
export type NativeTerminalSource = 'run_ended_victory' | 'run_ended_defeat' | 'player_death_completed';
export interface ExecutionInterruption {
  code: 'unsupported_decision' | 'invalid_observation' | 'engine_failure' | 'result_unconfirmed';
  detail: string;
}
export type ExecutionReceipt = ExecutionIdentity & (
  | ({ status: 'advanced'; next: ActiveDecisionSnapshot } & ExecutionFacts)
  | ({ status: 'terminal'; next: TerminalDecisionSnapshot; outcome_source: NativeTerminalSource } & ExecutionFacts)
  | { status: 'abandoned'; observed: Observation | null }
  | { status: 'rejected'; code: 'stale_decision' | 'illegal_action' | 'request_id_conflict'; detail: string }
  | { status: 'interrupted'; reason: ExecutionInterruption; observed: Observation | null }
);

// 8. Build-bound static material; audit_text and provenance are CPU-only
export interface DefinitionBase {
  id: DefinitionId;
  native_kind: string;
  resolution: 'resolved' | 'partial' | 'unresolved';
  canonical_parameters: ParameterSet<'canonical'>;
  accepted_tags: Value<string[]>;
  references: Value<DefinitionId[]>;
  evidence: ContentId[];
}
export type Definition = DefinitionBase & (
  | { kind: 'card'; native: {
      card_type: Value<CardType>; rarity: Value<CardRarity>; target_type: Value<TargetType>;
      energy_cost: StaticCost; star_cost: StaticCost; keywords: Value<Keyword[]>;
      native_tags: Value<NativeCardTag[]>; pool_ids: Value<DefinitionId[]>;
    } }
  | { kind: 'potion'; native: {
      rarity: Value<PotionRarity>; target_type: Value<TargetType>; usage: Value<PotionUsage>;
      pool_ids: Value<DefinitionId[]>;
    } }
  | { kind: 'relic'; native: { rarity: Value<RelicRarity>; pool_ids: Value<DefinitionId[]> } }
  | { kind: 'power'; native: { stack_type: Value<StackType> } }
  | { kind: 'other' }
);
export interface ParameterSourceRule {
  id: string;
  key_rule: 'dynamic_var_name' | 'current_visible_locstring_key';
  type_rule: 'dynamic_var' | 'localization_value';
  binding_rule: 'producer_type_name';
  scopes: ParameterScope[];
}
export interface NativeParameterSources {
  schema: 'autospire-native-parameter-sources-v1';
  game_build: '24724944';
  coverage_kind: string;
  emitter_paths: string[];
  unresolved: [];
  producers: ParameterSourceRule[];
  native_dynamic_types: string[];
  generic_dynamic_types: { definition: string; argument_base: string }[];
  sources: { path: string; sha256: ContentId; symbols: string[] }[];
  name_sources: { rule: string; symbols: string[]; description: string }[];
  value_rules: { number: string; boolean: string; audit_text: string; calculated_base: string };
  boundary_cases: { case: string; status: string; reason: string }[];
  type_inventory: { native_source: string; canonical_source: string; rule: string };
}
export interface Category { field: string; values: string[] }
export interface DefinitionCatalog {
  id: ContentId;
  game_build: '24724944';
  categories: Category[];
  definitions: Definition[];
  parameter_sources_id: ContentId;
  accepted_tag_vocabulary: string[];
}

// 9. One live run. Each successor snapshot appears once in the trajectory.
export type SharedAsset =
  | { id: ContentId; kind: 'deck'; value: CardCollection }
  | { id: ContentId; kind: 'map_layout'; value: MapLayout }
  | { id: ContentId; kind: 'public_face'; value: PublicFace };
export type CommittedReceipt = Extract<ExecutionReceipt, { status: 'advanced' | 'terminal' }>;
export interface LiveTransition<R extends CommittedReceipt = CommittedReceipt> {
  action: CompleteAction;
  automatic?: true;
  substantive?: boolean; // Derived from the preceding legal domain when reading a verified CLI archive.
  receipt: R;
  behavior: { policy_id: string; log_probability: number } | null;
}
export type AdvancedTransition = LiveTransition<Extract<CommittedReceipt, { status: 'advanced' }>>;
export type TerminalTransition = LiveTransition<Extract<CommittedReceipt, { status: 'terminal' }>>;
export type IncompleteRunEnd =
  | { kind: 'cut'; reason: string }
  | { kind: 'abandoned'; submission: ActionSubmission; receipt: Extract<ExecutionReceipt, { status: 'abandoned' }> }
  | { kind: 'interrupted'; reason: ExecutionInterruption; pending: {
      submission: ActionSubmission;
      receipt: Extract<ExecutionReceipt, { status: 'interrupted' }> | null;
    } | null };
export interface LiveRunBase {
  schema: 'scene-action-live-run-v1';
  id: string;
  game_build: '24724944';
  catalog_id: ContentId;
  locale: string; // Pinned locale supplying the recorded public display text.
  start_id: ContentId; // Effective native start configuration, including the environment seed. CPU-only.
  group_slot: { plan_id: ContentId; slot: Count } | null;
  initial: ActiveDecisionSnapshot;
  assets: SharedAsset[];
}
export type CompleteLiveRun = LiveRunBase & {
  transitions: [...AdvancedTransition[], TerminalTransition];
  end: { kind: 'terminal' };
};
export type IncompleteLiveRun = LiveRunBase & { transitions: AdvancedTransition[]; end: IncompleteRunEnd };
export type LiveRun = CompleteLiveRun | IncompleteLiveRun;
export type EpisodeScore = 'remaining-progress-v1' | 'victory-binary-v1';
export interface GrpoGroupPlan {
  id: string;
  start_id: ContentId;
  publication_id: ContentId;
  policy_id: string; // Frozen checkpoint and sampling contract.
  score: EpisodeScore;
  run_ids: [string, string, ...string[]]; // IDs assigned before rollout, in slot order.
}
export interface GrpoGroup { plan_id: ContentId } // Published only when every assigned run qualifies.

// 10. Earlier endpoint comparison proposal. See model-change-draft.d.ts for the model contract draft.
export type EffectParameterSet<S extends ParameterScope> = Value<Exclude<Parameter<S>, { value_kind: 'audit_text' }>[]>;
export interface EffectParameters {
  instance_base: EffectParameterSet<'instance_base'>;
  instance: EffectParameterSet<'instance'>;
}
export type EffectCard = Pick<CardFacts,
  'definition' | 'cost' | 'star_cost' | 'upgrade' | 'exhaust_on_next_play' | 'retain_this_turn' |
  'sly_this_turn' | 'keywords'
> & { enchantment: Value<EffectCardEffect | null>; affliction: Value<EffectCardEffect | null>; parameters: EffectParameters };
export type EffectCardEffect = Pick<CardEffect, 'definition' | 'amount'>;
export type EffectDeckCard = Pick<EffectCard, 'definition' | 'upgrade' | 'keywords' | 'enchantment' | 'affliction'> & {
  instance_base: EffectParameterSet<'instance_base'>;
};
export type EffectPower = Omit<Power, 'parameters'> & { parameters: EffectParameters };
export type EffectRelic = Omit<Relic, 'parameters'> & { parameters: EffectParameters };
export type EffectPotion = Omit<Potion, 'key' | 'parameters'> & { parameters: EffectParameters };
export interface Counted<T> { item: T; count: Count }
export type EffectCreature = Pick<Enemy, 'definition' | 'hp' | 'max_hp' | 'block'> & {
  powers: Value<Counted<EffectPower>[]>;
};
export type EffectEnemy = EffectCreature & Pick<Enemy, 'slot' | 'intents'>;
export interface EffectCombat extends Pick<PlayerCombat, 'player_turn' | 'energy' | 'max_energy' | 'stars' | 'orb_slots' | 'orbs'> {
  hand: Value<EffectCard[]>;
  play: Value<EffectCard[]>;
  draw: Value<Counted<EffectCard>[]>;
  discard: Value<Counted<EffectCard>[]>;
  exhaust: Value<Counted<EffectCard>[]>;
  pets: Value<Counted<EffectCreature>[]>;
}
export interface EffectBattle { round: Value<Int>; enemies: Value<EffectEnemy[]> }
export type EffectPlayer = Pick<PlayerState, 'act' | 'floor' | 'hp' | 'max_hp' | 'block' | 'gold' | 'max_potion_count'>;
export type EffectScene =
  | { type: Exclude<Scene['type'], 'card_select' | 'card_reward' | 'bundle_select' | 'terminal'> }
  | { type: 'card_select'; source: Value<SourceIdentity>; candidates: Counted<EffectCard>[];
      minimum: Count; maximum: Count; cancelable: boolean; order: SelectionContract['order'] }
  | { type: 'card_reward'; source: Value<SourceIdentity>; candidates: Counted<EffectCard>[];
      alternatives: Omit<RewardAlternative, 'key'>[] }
  | { type: 'bundle_select'; source: Value<SourceIdentity>; bundles: Counted<EffectCard>[][] }
  | Pick<TerminalScene, 'type' | 'result'>;
export interface EffectObservation {
  player: EffectPlayer;
  deck: Value<Counted<EffectDeckCard>[]>;
  relics: Value<Counted<EffectRelic>[]>;
  potions: Value<Counted<EffectPotion>[]>;
  powers: Value<Counted<EffectPower>[]>;
  combat: Value<EffectCombat>;
  battle: Value<EffectBattle>;
  room_type: Value<RoomType>;
  scene: EffectScene;
}

// 11. Sparse typed changes. An absent field carries the projected value forward.
export type FieldChanges<T> = { [K in keyof T]?: T[K] };
export type ValueChange<T, E> = { kind: 'set'; value: Value<T> } | { kind: 'edit'; edit: E };
export interface CountEdit<T> {
  update?: { from: Count; count: Count }[]; // Index in the normalized before groups. A zero removes the group.
  add?: Counted<T>[]; // Groups absent from the before observation.
}
export type CountChange<T> = ValueChange<Counted<T>[], CountEdit<T>>;
export interface OrderedEdit<T, U> {
  remove?: Count[];
  update?: { from: Count; change: U }[];
  order?: Count[]; // All surviving before-indices in their resulting relative order.
  insert?: { at: Count; item: T }[]; // Index in the final resulting sequence.
}
export type OrderedChange<T, U> = ValueChange<T[], OrderedEdit<T, U>>;
export type CreatureChange = FieldChanges<Omit<EffectCreature, 'powers'>> & { powers?: CountChange<EffectPower> };
export type EnemyChange = FieldChanges<Pick<EffectEnemy, 'slot' | 'intents'>> & CreatureChange;
export type CombatChange = FieldChanges<Omit<EffectCombat, 'hand' | 'play' | 'draw' | 'discard' | 'exhaust' | 'pets'>> & {
  hand?: OrderedChange<EffectCard, FieldChanges<EffectCard>>;
  play?: OrderedChange<EffectCard, FieldChanges<EffectCard>>;
  draw?: CountChange<EffectCard>;
  discard?: CountChange<EffectCard>;
  exhaust?: CountChange<EffectCard>;
  pets?: CountChange<EffectCreature>;
};
export interface ObservationChange {
  player?: FieldChanges<EffectPlayer>;
  deck?: CountChange<EffectDeckCard>;
  relics?: CountChange<EffectRelic>;
  potions?: CountChange<EffectPotion>;
  powers?: CountChange<EffectPower>;
  combat?: ValueChange<EffectCombat, CombatChange>;
  battle?: ValueChange<EffectBattle, { round?: Value<Int>; enemies?: OrderedChange<EffectEnemy, EnemyChange> }>;
  room_type?: Value<RoomType>;
  scene?: EffectScene;
}
export interface ChangeTarget {
  schema: 'scene-action-change-v1';
  before: DecisionRef;
  after: DecisionRef;
  change: ObservationChange;
}

// 12. Fixed-cardinality target from the earlier endpoint comparison proposal.
export type EffectCountZone =
  | 'deck' | 'relics' | 'potions' | 'powers' | 'hand' | 'play'
  | 'draw' | 'discard' | 'exhaust' | 'pets' | 'orbs' | 'enemies';
export type EffectCombatScalar = 'player_turn' | 'energy' | 'max_energy' | 'stars' | 'orb_slots';
export type CompactScene = { type: Exclude<Scene['type'], 'terminal'> } | Pick<TerminalScene, 'type' | 'result'>;
export interface CompactChange {
  // Known values are after-minus-before when before is known, or the after value otherwise.
  player: Record<keyof EffectPlayer, Value<number>>;
  combat: Record<EffectCombatScalar, Value<number>>;
  battle_round: Value<number>;
  counts: Record<EffectCountZone, Value<number>>;
  combat_state: Value<EffectCombat>['state'];
  battle_state: Value<EffectBattle>['state'];
  room_type: Value<RoomType>;
  scene: CompactScene;
}
