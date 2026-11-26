import type {
  ActiveDecisionSnapshot,
  CompleteAction,
  ContentId,
  DecisionRef,
  Divine,
  Leave,
  ObjectKey,
  Operation,
  Travel,
} from './schema';

/** Canonical CPU encoding of the public action contract. See action-encoding.md. */
export type ActionEncodingVersion = 'action-prefix-v1';

export type ActionObjectRole =
  | 'source'
  | 'target'
  | 'shop_entry'
  | 'choice_item'
  | 'selected_card'
  | 'argument_card'
  | 'reward';

export type OperationToken = { kind: 'operation'; operation: Operation };
export type ActionArgumentToken =
  | { kind: 'object'; role: ActionObjectRole; key: ObjectKey }
  | { kind: 'implicit_target' }
  | { kind: 'cancel' }
  | { kind: 'list_end' }
  | { kind: 'map_position'; destination: Travel['destination'] }
  | { kind: 'divination_tool'; tool: Divine['tool'] }
  | ({ kind: 'crystal_cell' } & Pick<Divine, 'x' | 'y'>)
  | { kind: 'leave_scope'; scope: Leave['scope'] };

export type ActionToken = OperationToken | ActionArgumentToken;
export type ActionTokens = readonly [OperationToken, ...ActionArgumentToken[]];
export type ActionPrefix = readonly [] | ActionTokens;

export interface EncodedAction {
  readonly codec: ActionEncodingVersion;
  readonly decision: DecisionRef;
  readonly catalog_id: ContentId;
  readonly publication_id: ContentId;
  readonly tokens: ActionTokens;
}

export type ActionPrefixState =
  | { kind: 'branch'; legal_next: readonly [ActionToken, ...ActionToken[]] }
  | { kind: 'complete'; action: CompleteAction }
  | { kind: 'invalid' };

/** All three operations use the same language, derived from the current public snapshot. */
export interface ActionCodec {
  readonly version: ActionEncodingVersion;
  inspect_prefix(snapshot: ActiveDecisionSnapshot, prefix: ActionPrefix): ActionPrefixState;
  encode(snapshot: ActiveDecisionSnapshot, action: CompleteAction): EncodedAction | null;
  decode(snapshot: ActiveDecisionSnapshot, encoded: EncodedAction): CompleteAction | null;
}
