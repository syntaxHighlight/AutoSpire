import type { Card, CardGroup, Count, Enemy, GroupedCardZone, Pet, PlayerState, Power, Relic } from './schema';
import type { PotionSlotRecord, SceneDifferenceRows } from './model-change-draft';

export interface PowerOwner {
  readonly table: 'player' | 'enemies' | 'pets';
  readonly row: Count;
}

interface EntitySource {
  player: SceneDifferenceRows['player'] & Pick<PlayerState, 'character' | 'ascension'>;
  card_group: CardGroup & { readonly zone: GroupedCardZone };
  card: Card;
  enemy: Enemy;
  pet: Pet;
  power: Power & { readonly owner: PowerOwner };
  relic: Relic;
  potion_slot: PotionSlotRecord;
}

/** Ordered logical fields, shared by scene records and change records. */
export const entityLayouts = {
  player: ['character', 'ascension', 'hp', 'max_hp', 'block', 'gold', 'max_potion_count', 'act', 'floor', 'total_floor'],
  card_group: ['zone', 'description', 'count', 'views'],
  card: ['zone', 'description'],
  enemy: ['definition', 'hp', 'max_hp', 'block', 'position', 'slot', 'intents', 'intends_attack'],
  pet: ['definition', 'hp', 'max_hp', 'block', 'alive'],
  power: ['owner', 'definition', 'stack_type', 'power_type', 'amount', 'parameters'],
  relic: ['definition', 'status', 'counter', 'wax', 'melted', 'parameters'],
  potion_slot: ['position', 'definition'],
} as const satisfies { readonly [Type in keyof EntitySource]: readonly (keyof EntitySource[Type])[] };

export type EntityType = keyof typeof entityLayouts;
export type EntityFields<Type extends EntityType> = Readonly<Pick<
  EntitySource[Type],
  Extract<(typeof entityLayouts)[Type][number], keyof EntitySource[Type]>
>>;

export type EntityRecord<Type extends EntityType = EntityType> = {
  [Kind in Type]: { readonly type: Kind; readonly fields: EntityFields<Kind> };
}[Type];
