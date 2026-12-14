"""Closed alphabets and control indices used to embed recipe action operands and relationships."""

from collections.abc import Sequence

from autospire.recipes import RecipeError

OPERATIONS = ("buy", "choose", "discard", "divine", "end_turn", "leave", "open_chest",
              "skip_reward", "take_reward", "travel", "use")
ROLES = ("bundle", "choice", "col", "leave_scope", "map_node", "reward", "reward_alternative",
         "reward_card", "row", "shop_entry", "source", "target", "target_preview", "tool", "x", "y")
CATEGORIES = ("big", "rewards", "room", "small")
RELATIONS = ("affliction", "alternative", "boss", "bundle_card", "candidate", "card_group", "choice_candidate",
             "choice_card", "choice_cell", "enchantment", "enchantment_preview", "event", "held_card", "hover_card", "intent",
             "map_child", "orb", "parameter", "pet", "potion", "power", "preview_target", "relic", "reward_card",
             "sly_gold_candidate", "target_damage", "target_highlight", "transform_preview", "unupgraded_preview",
             "upgrade_preview")

# Each native control keeps its own scoring identity, including empty submit and cancel.
NATIVE_VERBS = """
BUY_ITEM CANCEL CHOOSE_EVENT_OPTION CHOOSE_REST_OPTION CHOOSE_REWARD_ALTERNATIVE
DISCARD_POTION DIVINE_CELL END_TURN FINISH_SELECTION LEAVE_REWARDS LEAVE_ROOM MOVE_TO_NODE
OPEN_CHEST PLAY_CARD SELECT_BUNDLE SELECT_ONE TAKE_CARD_REWARD TAKE_REWARD TAKE_TREASURE_RELIC USE_POTION
""".split()
NATIVE_OPERATIONS: dict[str, str] = {verb: "travel" if verb == "MOVE_TO_NODE" else verb.lower() for verb in NATIVE_VERBS}
OPERATIONS = tuple(dict.fromkeys((*OPERATIONS, *NATIVE_OPERATIONS.values())))
RELATIONS += ("effect", "map_origin", "known_draw_before", "owner", "selected", "target")

CANCEL_CONTROL = 1
SUBMIT_CONTROL = 2
ADD_TARGET_CONTROL = 3
COMPLETION_CONTROLS = {"cancel": CANCEL_CONTROL, "submit": SUBMIT_CONTROL}


def validate_symbols(values: Sequence[str]) -> dict[str, int]:
    """Map unique nonempty symbol names to dense integer indices."""
    result = {value: index for index, value in enumerate(values)}
    if len(result) != len(values) or "" in result:
        raise RecipeError("Recipe policy vocabulary must contain unique nonempty symbols")
    return result
