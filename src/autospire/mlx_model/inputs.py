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


_FIELD_NAMES = frozenset("""
act act_definition affliction after after_selected alive allow_repeated alternatives amount ancient_icon_id
ascension attack_summary battle before big_gold binding_kind block boss bundles can_play cancelable
candidate_display_order candidates canonical_parameters card card_argument card_refs card_type cards cells
certainty character children col combat complete confirmation content control cost count counter current
damage deck definition description description_key description_parameters discard display_order display_position
display_text divinations_remaining draw emphasis enabled enchantment encounter enemies enemy energy entries
entry event event_id event_page evoke exhaust exhaust_on_next_play face floor from_event gold grid_height
grid_width group groups hand held_card_faces hits hp hp_display icon icon_variant id index inspections instance
instance_base instruction intends_attack intents item key keywords kind label language layout lethal_cues
lethal_warning loc_key loc_table map max_energy max_hp max_potion_count maximum melted minimum native_name
native_type nodes notes numeric_labels on_sale option_identity option_kind options orb_slots orbs order ordinal
original_ref owner page page_key parameters passive per_hit pets phase pile_counts pile_inspection play player
player_turn position positions potions power_type powers previews price producer quest_markers rarity relics
resource result retain_this_turn retained_enemy_bodies room_type round row scene scope selection sequence
sequence_position shop_entry shop_relic slot slots sly_gold_candidates sly_this_turn source speaker stack_count
stack_type stage star_cost stars state status status_card_count stocked subject subjects submission
submission_order_normalization target target_highlights target_type text tips title top_bar_bosses total_damage
total_floor transform_previews transform_source type ui upgrade usage used value value_kind variant views
visibility visible_queue visited wax x y zone

destination legal operation option reward rules selected tool

accepted_tag_vocabulary accepted_tags action actions argument_base assets audit_text automatic behavior
binding_rule boolean bosses_by_act boundary_cases calculated_base canonical_source card_ref_scope case
catalog_id categories code continuity coverage_kind decision definitions detail disclosures emitter_paths end
energy_cost evidence field floors_by_act game_build generic_dynamic_types group_slot history initial
inventory_values_source key_rule length locale log_probability name_sources native native_dynamic_types
native_kind native_source native_tags next
number observation observed outcome_source parameter_sources_id path pending plan_id policy_id pool_ids
power_values_source producer_id producers progress publication_id reason receipt references request_id resolution revision rule
run_id run_ids schema scopes score sha256 sources start_id substantive symbols transitions type_inventory
type_rule unprovided_fields unresolved value_rules values

add at battle_round battle_state change combat_state counts edit from insert remove update

card_reference collection display_positions entity_kind entity_type fields location power_count role
selection_ordinal sequence_kind sequence_positions shelf shelf_position symbol
""".split())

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
big small room submit cancel ordered unordered open_selection native unverified grid enchanted_card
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

24724944 scene-action-v2 combat_decision_v1 actions observation advanced rejected interrupted
engine_failure invalid_observation unsupported_decision result_unconfirmed illegal_action stale_decision
request_id_conflict run_ended_victory run_ended_defeat player_death_completed abandoned cut
resolved partial unresolved other autospire-native-parameter-sources-v1 dynamic_var_name
current_visible_locstring_key dynamic_var localization_value producer_type_name
native_inventory_tooltip_v1 native_power_tooltip_v1 native_power_tooltip_v2 map_layout public_face
scene-action-live-run-v1 remaining-progress-v1 victory-binary-v1 scene-action-change-v1 set edit
""".split())

@dataclass(frozen=True, order=True, slots=True)
class FieldAddress:
    kind: str
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EntityVocabulary:
    definition_catalog_id: str | None
    fields: dict[FieldAddress, int]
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

        fields = {FieldAddress("", (name,)) for name in _FIELD_NAMES | {"[]"}}
        fields.update(FieldAddress(kind, ()) for kind in _RECORD_KINDS)
        categories.update(_CLOSED_VALUES)
        categories.update(_RECORD_KINDS)
        categories.update(("DELETE", "IDLE", "close_combat"))
        words = {"text:" + value for value in categories}
        words.update(_RESERVED_CATEGORIES)
        return cls(
            catalog_id, {key: index for index, key in enumerate(sorted(fields), 1)},
            {key: index for index, key in enumerate(sorted(words), 1)},
            {key: index for index, key in enumerate(sorted(definitions), 1)}, tag_names, tag_associations,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "fields": [
                {"kind": key.kind, "path": list(key.path)}
                for key in sorted(self.fields, key=self.fields.__getitem__)
            ],
            "categories": sorted(self.categories, key=self.categories.__getitem__),
            "definitions": sorted(self.definitions, key=self.definitions.__getitem__),
            "mechanismTagNames": list(self.mechanism_tag_names),
            "tagIDsByDefinition": {key: list(values) for key, values in self.tag_ids_by_definition.items()},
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
