"""Closed alphabets used to embed recipe action operands and relationships."""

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
