"""Definition, category, and mechanism-tag vocabulary for recipe embeddings."""

from __future__ import annotations

from dataclasses import dataclass

from autospire.json_types import JSONObject, JSONValue


class ModelInputError(ValueError):
    """The entity vocabulary cannot be constructed."""


def _member(value: JSONValue, name: str) -> JSONValue:
    return value.get(name) if isinstance(value, dict) else None


def _string(value: JSONValue) -> str | None:
    return value if isinstance(value, str) else None


def _strings(value: JSONValue, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ModelInputError(f"Expected {description}")
    return tuple(item for item in value if isinstance(item, str))


_ACTION_ROLES = (
    "source", "target", "reward", "shop_entry", "choice_item", "selected_card",
    "argument_card", "map_position", "crystal_cell",
)


_RECORD_KINDS = frozenset("""
scene player combat battle map map_node selection
card card_group deck.order draw.order discard.order exhaust.order
power relic potion potion_slot orb pet enemy retained_enemy_body
scene_entry event_option reward reward_alternative bundle crystal_cell inspection
action_token role difference_symbol difference.add difference.remove difference.replace
difference.replace_collection difference.collection_member
""".split())

_CLOSED_VALUES = frozenset("""
known unknown not_applicable not_provided unavailable inline reference integer decimal

Boss Elite Event Map Monster RestSite Shop Treasure Unassigned Unknown Ancient
Attack Curse None Power Quest Skill Status Basic Common Uncommon Rare Token Starter
AllAllies AllEnemies AnyAlly AnyEnemy AnyPlayer Osty RandomEnemy Self TargetedNoCreature
Exhaust Ethereal Innate Unplayable Retain Sly Eternal Strike Defend Minion OstyAttack Shiv
Buff Debuff Escape Heal Hidden Summon Sleep Stun StatusCard CardDebuff DeathBlow
Active Disabled Normal Counter Single CombatOnly AnyTime Automatic
CLONE COOK DIG HATCH HEAL KINDLE LIFT MEND SMITH Skip REROLL SACRIFICE
EndSelectionAndDoNotCompleteReward EndSelectionAndCompleteReward DoNothing
EVENT.NEOW EVENT.DARV EVENT.NONUPEIPE EVENT.OROBAS EVENT.PAEL EVENT.TANX EVENT.TEZCATARA EVENT.VAKUU

audit_text boolean number canonical instance instance_base untargeted_preview targeted_preview
fixed x none unplayable normal multi_creature_targeting
plain highlight positive negative disabled text icon
hidden infinite_with_numbers infinite_without_numbers poison doom passive passive_and_evoke
available blocked deck draw discard exhaust hand play offer complete sparse
gold card relic potion orb power curse empty creature object resolving ended
card_group map_node top_bar_boss intent resource control hp block energy stars potion_slots orb_slots
active combat shop event rest treasure rewards card_reward card_select bundle_select map crystal terminal
player enemy victory defeat exit rest_option removal_service special_card card_removal
standard uncommon rare unopened revealed locked undiscovered visible
big small room submit cancel ordered unordered set open_selection native unverified grid enchanted_card
selected_cards native_deck_enchant_v1 definition_ordinal_v1 RELIC.ASTROLABE
detail help notice confirmation availability tooltip shop_relic_preview intent_hover orb_hover
event_option_focus potion_holder_hover potion_reward_hover potion_shop_hover current base upgrade
enchantment transform exact_preview illustration canonical_preview dialogue
RELIC.WHISPERING_EARRING RELIC.PANDORAS_BOX WHISPERING_EARRING.approval WHISPERING_EARRING.warning
relics en zh merchant_purchase_failure FailureForbidden FailureSpace card_result card_result_batch

operation use buy choose travel divine leave end_turn open_chest take_reward skip_reward divine_small divine_big
finite pending_cards purchase_cards option_cards
implicit_target list_end map_position divination_tool crystal_cell leave_scope
source target reward shop_entry choice_item selected_card argument_card before after owner

fallen pets orbs scene.entries scene.options scene.relics scene.alternatives scene.bundles scene.cells
scene.cards scene.inline_cards selection.cards card_refs inspections map.nodes
player.powers enemies.powers pets.powers inventory.relics inventory.potion_slots inventory.potions
""".split())


@dataclass(frozen=True, slots=True)
class EntityVocabulary:
    definition_catalog_id: str | None
    categories: dict[str, int]
    definitions: dict[str, int]
    mechanism_tag_names: tuple[str, ...]
    tag_ids_by_definition: dict[str, tuple[int, ...]]

    @classmethod
    def from_catalog(cls, catalog: JSONObject, catalog_id: str) -> EntityVocabulary:
        categories: set[str] = set()
        definitions: set[str] = set()
        tag_names = tuple(sorted(set(_strings(catalog.get("accepted_tag_vocabulary", []), "a tag vocabulary"))))
        tag_ids = {name: index for index, name in enumerate(tag_names, 1)}
        tag_associations: dict[str, tuple[int, ...]] = {}
        category_rows = catalog.get("categories", [])
        if not isinstance(category_rows, list):
            raise ModelInputError("Expected verified catalog categories")
        for value in category_rows:
            categories.update(_strings(_member(value, "values"), "a catalog category"))
        definition_rows = catalog.get("definitions", [])
        if not isinstance(definition_rows, list):
            raise ModelInputError("Expected verified catalog definitions")
        for definition in definition_rows:
            identifier = _string(_member(definition, "id"))
            if identifier is None:
                raise ModelInputError("Expected a verified catalog definition ID")
            definitions.add(identifier)
            tags = _member(definition, "accepted_tags")
            if _member(tags, "state") == "known":
                names = _strings(_member(tags, "value"), "a definition tag list")
                tag_associations[identifier] = tuple(sorted({tag_ids[tag] for tag in names if tag in tag_ids}))

        categories.update(_CLOSED_VALUES)
        categories.update(_RECORD_KINDS)
        categories.update(("DELETE", "IDLE", "close_combat"))
        words = {"text:" + value for value in categories}
        words.update(_RESERVED_CATEGORIES)
        return cls(
            catalog_id,
            {key: index for index, key in enumerate(sorted(words), 1)},
            {key: index for index, key in enumerate(sorted(definitions), 1)}, tag_names, tag_associations,
        )

    def to_json(self) -> JSONObject:
        tag_ids: JSONObject = {key: list[JSONValue](values) for key, values in self.tag_ids_by_definition.items()}
        result: JSONObject = {
            "categories": list[JSONValue](sorted(self.categories, key=self.categories.__getitem__)),
            "definitions": list[JSONValue](sorted(self.definitions, key=self.definitions.__getitem__)),
            "mechanismTagNames": list[JSONValue](self.mechanism_tag_names),
            "tagIDsByDefinition": tag_ids,
        }
        if self.definition_catalog_id is not None:
            result["definitionCatalogID"] = self.definition_catalog_id
        return result


_RESERVED_CATEGORIES = {
    "null", "true", "false", "array", "record", "number:integer", "number:decimal",
    "state:unknown", "state:not_provided", "state:not_applicable",
    *("text:" + symbol for symbol in (
        "operation", "use", "buy", "choose", "travel", "divine", "discard", "leave", "end_turn",
        "open_chest", "take_reward", "skip_reward", "implicit_target", "list_end", "cancel",
        "divination_tool", "small", "big", "leave_scope", "room", "rewards",
        "map_position", "crystal_cell", "object", *_ACTION_ROLES[:7],
        "DELETE", "IDLE", "close_combat",
    )),
    *("role:" + role for role in (*_ACTION_ROLES, "before", "after", "owner")),
}
