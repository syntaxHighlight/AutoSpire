import type {
  Battle, CardGroup, CardUse, Count, CrystalCell, DecisionRef, Enemy, MapState, Pet, PlayerCombat,
  PlayerState, Potion, Power, Relic, RewardEntry, Scene, SelectionContract, ShopEntry, ShopScene,
  TerminalScene, Value,
} from './schema';

export type PlayerNumberField =
  | 'hp' | 'max_hp' | 'block' | 'gold' | 'max_potion_count' | 'act' | 'floor' | 'total_floor';
export type CombatNumberField = 'energy' | 'max_energy' | 'stars' | 'player_turn' | 'orb_slots';
export type CreatureNumberField = 'hp' | 'max_hp' | 'block';
export type CombatPile = 'draw' | 'discard' | 'exhaust';

type KnownValue<Field> = Field extends { state: 'known'; value: infer T } ? T : never;

export type SceneValue =
  | { readonly type: Exclude<Scene['type'], 'terminal'> }
  | Readonly<Pick<TerminalScene, 'type' | 'result'>>;

export interface PotionSlotRecord {
  readonly position: Count;
  readonly definition: Value<KnownValue<Potion['definition']> | null>;
}

export interface ShopOfferRecord<Kind extends 'card' | 'relic' | 'potion'> {
  readonly shelf: Extract<`${Kind}s`, keyof ShopScene['slots']>;
  readonly ordinal: Count;
  readonly offer: Extract<ShopEntry, { kind: Kind }>;
}

/** Rows from the authoritative Observation, before model input encoding. */
export interface SceneDifferenceRows {
  readonly player: Required<Pick<PlayerState, PlayerNumberField>>;
  readonly combat: Pick<PlayerCombat, CombatNumberField>;
  readonly battle: Pick<Battle, 'round' | 'phase'>;
  readonly pile_counts: Pick<PlayerCombat['pile_counts'], CombatPile>;
  readonly deck_groups: CardGroup;
  readonly draw_groups: CardGroup;
  readonly discard_groups: CardGroup;
  readonly exhaust_groups: CardGroup;
  readonly hand: KnownValue<PlayerCombat['hand']>[number];
  readonly play: KnownValue<PlayerCombat['play']>[number];
  readonly relics: Relic;
  readonly potion_slots: PotionSlotRecord;
  readonly enemies: Enemy;
  readonly pets: Pet;
  readonly player_powers: Power;
  readonly scene: SceneValue;
  readonly map: MapState;
  readonly shop_cards: ShopOfferRecord<'card'>;
  readonly shop_relics: ShopOfferRecord<'relic'>;
  readonly shop_potions: ShopOfferRecord<'potion'>;
  readonly reward_entries: RewardEntry;
  readonly selection: SelectionContract;
  readonly card_reward_candidates: CardUse;
  readonly crystal_cells: CrystalCell;
}

/** Field values use the row's observation schema, including availability states. */
export type RecordPatch<Row> = Readonly<Partial<Row>>;

export type RemoveRecord = { readonly kind: 'remove' };

export type ObservedRecordUpdate<Row> = { readonly row: Count } & (
  | { readonly kind: 'patch'; readonly fields: RecordPatch<Row> }
  | RemoveRecord
);

type RecordInsert<Row> = { readonly at: Count; readonly record: Row };
type TableReplacement<Row> = { readonly kind: 'replace'; readonly after: Value<readonly Row[]> };

export type ObservedTableChange<Row> =
  | {
      readonly kind: 'edit';
      readonly updates: readonly ObservedRecordUpdate<Row>[];
      readonly inserts: readonly RecordInsert<Row>[];
    }
  | TableReplacement<Row>;

/** A partial diff of authoritative scenes. Omission makes no claim about a field. */
export interface ObservedChange {
  readonly schema: 'scene-content-difference-draft';
  readonly before: DecisionRef;
  readonly after: DecisionRef;
  readonly tables: { readonly [Table in keyof SceneDifferenceRows]?: ObservedTableChange<SceneDifferenceRows[Table]> };
}

/** A historical patch carries the after-record. A removal carries the before-record. */
export type HistoryRecordUpdate<Row> =
  | { readonly kind: 'patch'; readonly record: Row; readonly fields: readonly (keyof Row)[] }
  | { readonly kind: 'remove'; readonly record: Row };

export type HistoryTableChange<Row> =
  | {
      readonly kind: 'edit';
      readonly updates: readonly HistoryRecordUpdate<Row>[];
      readonly inserts: readonly RecordInsert<Row>[];
    }
  | TableReplacement<Row>;

export type HistoryChange<Tables> = { readonly [Table in keyof Tables]?: HistoryTableChange<Tables[Table]> };

/** Flatten completed [A_i, D_i] pairs and append the authoritative S_n. */
export interface ModelInput<Tables, ActionInput, SceneInput> {
  readonly history: readonly (readonly [action: ActionInput, difference: HistoryChange<Tables>])[];
  readonly scene: SceneInput;
}

/** The parallel representation of a known after-value or an unchanged field. */
export type ChangeSlot<T> = { readonly kind: 'unchanged' } | { readonly kind: 'set'; readonly value: T };

export type EffectSlot<T> = { readonly kind: 'absent' } | { readonly kind: 'occurred'; readonly value: T };

export type FieldChangeSlots<Row> = {
  readonly [Field in keyof Row]-?: ChangeSlot<KnownValue<Row[Field]>>;
};

export interface ModelRecordChangeSlots {
  readonly player: FieldChangeSlots<SceneDifferenceRows['player']>;
  readonly combat: FieldChangeSlots<SceneDifferenceRows['combat'] & Pick<SceneDifferenceRows['battle'], 'round'>>;
  readonly pile_counts: FieldChangeSlots<SceneDifferenceRows['pile_counts']>;
  readonly deck_groups: readonly (ChangeSlot<SceneDifferenceRows['deck_groups']['count']> | RemoveRecord)[];
  readonly relics: readonly FieldChangeSlots<Pick<SceneDifferenceRows['relics'], 'counter' | 'definition'>>[];
  readonly potion_slots: readonly ChangeSlot<KnownValue<SceneDifferenceRows['potion_slots']['definition']>>[];
  readonly creatures: readonly {
    readonly fields: FieldChangeSlots<Pick<Enemy, CreatureNumberField>>;
    readonly removed: boolean;
  }[];
  readonly powers: readonly FieldChangeSlots<Pick<Power, 'amount'>>[];
  readonly next_scene: ChangeSlot<SceneDifferenceRows['scene']>;
  readonly map_current: ChangeSlot<KnownValue<SceneDifferenceRows['map']['current']>>;
  readonly map_visited: readonly boolean[]; // Newly visited nodes in the same public layout.
  readonly remove_shop_offers: readonly boolean[];
  readonly remove_rewards: readonly boolean[];
}

export interface ModelEffectSlots {
  readonly remove_selected_deck_cards: boolean;
  readonly copy_deck: Readonly<Record<'all' | 'clone_enchantment', boolean>>;
  readonly added_bad_luck: boolean;
  readonly move_selected_to_hand: EffectSlot<CombatPile>;
  readonly upgrade_eligible_cards: Readonly<Record<'hand' | 'combat', boolean>>;
  readonly nightmare_copies: boolean;
  readonly wriggler_additions: readonly boolean[]; // Public additions attributed to the input enemy.
  readonly close_combat: boolean;
  readonly selection: EffectSlot<'parent' | 'deck_removal'>;
  readonly add_card_removal_rewards: Count;
  readonly reveal_crystal_cells: boolean;
}

export type EffectEvent =
  | 'shuffle'
  | 'draw'
  | 'generate_random_cards'
  | 'transform_random_cards'
  | 'upgrade_random_cards'
  | 'reroll_card_reward'
  | 'restock_shop'
  | 'reveal_room'
  | 'reveal_encounter'
  | 'reveal_treasure'
  | 'reveal_crystal_contents';

/** One parallel output, after the action. Effects and events summarize supported public changes. */
export interface ModelChange {
  readonly records: ModelRecordChangeSlots;
  readonly effects: ModelEffectSlots;
  readonly events: Readonly<Record<EffectEvent, boolean>>;
}

export type DifferencePresence = 0 | 1;

export type ChangePresence<T> =
  T extends readonly (infer Row)[] ? readonly ChangePresence<Row>[] :
  T extends { readonly kind: 'unchanged' | 'set' | 'remove' | 'absent' | 'occurred' } ? DifferencePresence :
  T extends object ? { readonly [Key in keyof T]: ChangePresence<T[Key]> } :
  DifferencePresence;

/** CPU label metadata. Presence and the after revision are available only for supervision. */
export interface ModelChangeLabel {
  readonly difference_schema: ObservedChange['schema'];
  readonly before: DecisionRef;
  readonly after: DecisionRef;
  readonly input_version: string;
  readonly change: ModelChange;
  readonly present: ChangePresence<ModelChange>;
}
