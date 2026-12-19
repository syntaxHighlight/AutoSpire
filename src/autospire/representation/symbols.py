"""Closed alphabets used to embed recipe action operands and relationships."""

from collections.abc import Sequence

from autospire.recipes import RecipeError

ROLES = ("col", "map_node", "row", "source", "target", "target_preview")
CATEGORIES: tuple[str, ...] = ()
RELATIONS = (
    "bundle_card", "effect", "intent", "known_draw_before", "map_child", "map_origin", "orb", "owner",
    "parameter", "pet", "potion", "power", "previous_intent", "preview_target", "relic", "reward_card",
    "selected", "target", "target_damage",
)

# Each native control keeps its own scoring identity, including finish_selection and cancel.
NATIVE_VERBS = """
BUY_ITEM CANCEL CHOOSE_EVENT_OPTION CHOOSE_REST_OPTION CHOOSE_REWARD_ALTERNATIVE
DISCARD_POTION DIVINE_CELL END_TURN FINISH_SELECTION LEAVE_REWARDS LEAVE_ROOM MOVE_TO_NODE
OPEN_CHEST PLAY_CARD SELECT_BUNDLE SELECT_ONE TAKE_CARD_REWARD TAKE_REWARD TAKE_TREASURE_RELIC USE_POTION
""".split()
NATIVE_OPERATIONS: dict[str, str] = {verb: "travel" if verb == "MOVE_TO_NODE" else verb.lower() for verb in NATIVE_VERBS}
OPERATIONS = tuple(dict.fromkeys(NATIVE_OPERATIONS.values()))


def validate_symbols(values: Sequence[str]) -> dict[str, int]:
    """Map unique nonempty symbol names to dense integer indices."""
    result = {value: index for index, value in enumerate(values)}
    if len(result) != len(values) or "" in result:
        raise RecipeError("Recipe policy vocabulary must contain unique nonempty symbols")
    return result
