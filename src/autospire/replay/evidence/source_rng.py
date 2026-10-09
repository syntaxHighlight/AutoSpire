"""Recorder RNG stream names shared by source plans and native save validation."""

RUN_RNG_STREAMS = (
    "up_front", "shuffle", "unknown_map_point", "combat_card_generation",
    "combat_potion_generation", "combat_card_selection", "combat_energy_costs",
    "combat_targets", "monster_ai", "niche", "combat_orbs", "treasure_room_relics",
)
PLAYER_RNG_STREAMS = ("rewards", "shops", "transformations")
SOURCE_RNG_STREAMS = RUN_RNG_STREAMS + tuple("player_" + n for n in PLAYER_RNG_STREAMS)
