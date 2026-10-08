"""Match source combat-start counters to the exact native hook snapshot.

This proves only the RNG counters at this boundary. It is neither an entry
certificate nor permission to skip source callbacks, initialize RNG, or export
a restored combat. Creature/deck identity and source lineage remain separate.
"""

from dataclasses import dataclass

RUN_RNG_STREAMS = (
    "up_front", "shuffle", "unknown_map_point", "combat_card_generation",
    "combat_potion_generation", "combat_card_selection", "combat_energy_costs",
    "combat_targets", "monster_ai", "niche", "combat_orbs", "treasure_room_relics",
)
PLAYER_RNG_STREAMS = ("rewards", "shops", "transformations")
SOURCE_RNG_STREAMS = RUN_RNG_STREAMS + tuple("player_" + n for n in PLAYER_RNG_STREAMS)


def _require(ok, message):
    if not ok:
        raise ValueError('opening RNG: ' + message)


@dataclass(frozen=True)
class OpeningRngValidation:
    source_sequence: int
    combat_ref: str
    player_ref: str
    pcs_ref: str
    run_ref: str
    owner_ref: str
    counters: tuple[tuple[str, int], ...]


def validate_opening_rng(state, source, *, player_kind):
    """Assert a first native BeforeCombatStart snapshot against one source row."""
    evidence = state.get('replay_evidence', {})
    _require(type(evidence.get('opening_rng_history_version')) is int
             and evidence['opening_rng_history_version'] == 1, 'unsupported capability')
    _require(state.get('decision') == 'combat_play' and type(state.get('round')) is int
             and state['round'] == 1, 'not an opening decision')
    row = evidence.get('opening_rng')
    keys = {'stage', 'combat_ref', 'run_ref', 'owner_ref', 'player_ref', 'player_kind',
            'pcs_ref', 'act', 'floor', 'act_floor', 'round', 'room_type', 'room_kind',
            'rng_state', 'error', 'capture_count'}
    _require(type(row) is dict and row.keys() == keys, 'missing or unsupported snapshot fields')
    _require(row['stage'] == 'before_combat_start_prefix' and row['error'] is None
             and type(row['capture_count']) is int and row['capture_count'] == 1
             and type(row['round']) is int and row['round'] == 1,
             'invalid snapshot stage or repeated capture')
    for key, anchors in {
        'combat_ref': ('creature_combat_ref', 'energy_combat_ref'),
        'player_ref': ('energy_player_ref', 'potion_use_player_ref'),
        'pcs_ref': ('energy_pcs_ref',), 'run_ref': ('potion_use_run_ref',),
        'owner_ref': ('potion_use_owner_ref',),
    }.items():
        _require(type(row[key]) is str and bool(row[key])
                 and all(evidence.get(anchor) == row[key] for anchor in anchors),
                 'native owner/domain mismatch: ' + key)
    _require(type(player_kind) is str and player_kind.startswith('CHARACTER.')
             and row['player_kind'] == player_kind, 'player kind mismatch')
    _require(type(source) is dict and source.get('t') == 'combat_start'
             and type(source.get('s')) is int and source['s'] >= 0,
             'invalid source combat boundary')
    context = state.get('context', {})
    _require(all(type(row[k]) is int and row[k] > 0 for k in ('act', 'floor', 'act_floor'))
             and row['floor'] >= row['act_floor']
             and all(type(source.get(k)) is int and source[k] == row[k] for k in ('act', 'floor'))
             and type(context.get('act')) is int and context['act'] == row['act']
             and type(context.get('floor')) is int and context['floor'] == row['act_floor'],
             'source/native location mismatch')
    encounter = source.get('encounter')
    _require(type(encounter) is str and bool(encounter)
             and row['room_kind'] == 'ENCOUNTER.' + encounter
             and row['room_type'] in {'Monster', 'Elite', 'Boss'}
             and source.get('combat_id') == f"{row['act']}.{row['floor']}:{encounter}",
             'source/native encounter mismatch')
    native, supplied = row['rng_state'], source.get('rng_state')
    _require(type(native) is dict and type(supplied) is dict
             and native.keys() == supplied.keys() == set(SOURCE_RNG_STREAMS),
             'missing or unsupported streams')
    for name in SOURCE_RNG_STREAMS:
        _require(type(native[name]) is int and 0 <= native[name] <= 2**31 - 1
                 and type(supplied[name]) is int and supplied[name] == native[name],
                 'counter mismatch: ' + name)
    return OpeningRngValidation(source['s'], row['combat_ref'], row['player_ref'], row['pcs_ref'],
                                row['run_ref'], row['owner_ref'],
                                tuple((key, native[key]) for key in SOURCE_RNG_STREAMS))
