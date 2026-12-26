import pytest

from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
)
from autospire.representation.scene_layout import scene_layout
from tests.autospire._native_support import native_decision


def _decision(
    sections: tuple[tuple[str, int], ...], relations: tuple[tuple[int, int, str], ...],
    routes: RecipeRoutes,
) -> DecisionRecipes:
    count = sum(size for _, size in sections)
    return native_decision(
        "run",
        [[i] for i in range(count)],
        sections=sections,
        relations=tuple(RecipeRelation(source, target, kind, None) for source, target, kind in relations),
        actions=routes.actions,
    )


def test_layout_helper_rejects_unknown_section_names() -> None:
    with pytest.raises(KeyError):
        _decision((("draw", 1),), (), RecipeRoutes(()))


def test_map_travel_retains_reachable_map_nodes_and_native_action_keys() -> None:
    # Node 2 is the origin; 3->5 is reachable from 2. Node 4 is a legal jump
    # operand (e.g. Flight / Boss-swap jump) so 4 is retained even when not a
    # descendant of origin, while 6 and 7 are only reachable from 4 if unanchored.
    edges = [(2, 3), (3, 5), (4, 6), (6, 7)]
    decision = native_decision(
        "map",
        [[i] for i in range(8)],
        sections=(("other", 1), ("player", 1), ("map_nodes", 6)),
        relations=tuple(RecipeRelation(src, dst, "map_child", None) for src, dst in edges),
        actions=tuple(
            RecipeAction("travel", ordinal, (
                RecipeOperand("map_node", "row", node),
                RecipeOperand("row", "scalar", floor),
                RecipeOperand("col", "scalar", col),
            )) for ordinal, (node, floor, col) in enumerate(((4, 3, 1), (3, 1, 3)))
        ),
    )
    layout = scene_layout(decision)
    layout.actor_encoding()
    # Without map_origin, roots 2 and 4 reach all 6 map nodes; all 8 rows stay visible.
    assert layout.token_count == 8
    assert layout.retained is None
    assert tuple(layout.row_position(row) for row in (0, 1, 3, 4)) == (0, 1, 3, 4)

    # Target encoding of a non-map or map row needs only itself (reverse DP lives in node features).
    player = layout.target_encoding((1,))
    assert player.input_rows is not None and tuple(player.input_rows.tolist()) == (1,)
    node_target = layout.target_encoding((3,))
    assert node_target.input_rows is not None and tuple(node_target.input_rows.tolist()) == (3,)
    assert node_target.output_rows is not None and tuple(node_target.output_rows.tolist()) == (0,)

    # With map_origin=2, only origin 2, its descendants (3, 5), and legal operand 4 stay visible.
    current = native_decision(
        "map_anchored",
        [[i] for i in range(8)],
        sections=(("other", 1), ("player", 1), ("map_nodes", 6)),
        relations=(*tuple(decision.relations), RecipeRelation(0, 2, "map_origin", None)),
        actions=decision.routes.actions if decision.routes is not None else (),
    )
    anchored = scene_layout(current)
    assert anchored.retained is not None and tuple(anchored.retained.tolist()) == (0, 1, 2, 3, 4, 5)
    assert anchored.row_position(6) == -1
    assert anchored.row_position(7) == -1
    assert current.routes is not None
    assert tuple(action.command_ordinal for action in current.routes.actions) == (0, 1)


def test_combat_hides_map_and_deck_pools_unreferenced_draw_pile_and_keeps_operand_addresses() -> None:
    sections = (
        ("other", 1),      # 0
        ("player", 1),     # 1
        ("combat", 1),     # 2
        ("deck", 1),       # 3 (hidden in combat)
        ("hand", 1),       # 4 (visible live pile)
        ("draw_pile", 3),  # 5 (pooled cold), 6 & 7 (promoted hot as action operands)
        ("enemies", 2),    # 8, 9
        ("intents", 2),    # 10, 11 (folded into enemies 8, 9)
        ("powers", 2),     # 12 (on player 1), 13 (on enemy 8) -> kept + owner_tag
        ("parameters", 2), # 14 (on hand 4), 15 (on deck 3) -> folded; 15 drops with deck 3
        ("previews", 1),   # 16 (hidden from scene, available in actor_encoding for preview_keys)
        ("map_nodes", 3),  # 17, 18, 19 (hidden in combat)
    )
    relations = (
        (8, 10, "intent"),
        (9, 11, "intent"),
        (1, 12, "power"),
        (8, 13, "power"),
        (4, 14, "parameter"),
        (3, 15, "parameter"),
        (16, 8, "preview_target"),
        (4, 16, "target_damage"),
        (0, 17, "map_origin"),
        (17, 18, "map_child"),
        (18, 19, "map_child"),
    )
    routes = RecipeRoutes((
        RecipeAction("play_card", 0, (
            RecipeOperand("source", "row", 4),
            RecipeOperand("target", "row", 8),
            RecipeOperand("target_preview", "row", 16),
        )),
        RecipeAction("select_one", 1, (RecipeOperand("source", "row", 6),)),
        RecipeAction("select_one", 2, (RecipeOperand("source", "row", 7),)),
    ))
    layout = scene_layout(_decision(sections, relations, routes))
    # Retained excludes deck(3), unreferenced draw_pile(5), intents(10,11), parameters(14,15),
    # preview(16), and map_nodes(17,18,19). The 2 draw_pile cards referenced by action operands
    # (6, 7) keep exact hot addresses while the 3rd (5) is pooled into 4 cold slots.
    assert layout.retained is not None and tuple(layout.retained.tolist()) == (0, 1, 2, 4, 6, 7, 8, 9, 12, 13)
    assert layout.row_position(6) == 4
    assert layout.row_position(7) == 5
    assert layout.row_position(5) == -1
    assert layout.cold_groups == ((0, (5,)),)
    assert layout.cold_slot_count == 4
    assert layout.token_count == 14
    # Owner tags bind player(1)<->power(12) and enemy(8)<->power(13) with distinct deterministic ids.
    tags = {row: tag for row, tag, _slot, _pos in layout.owner_tags}
    assert tags[1] == tags[12]
    assert tags[8] == tags[13]
    assert tags[1] != tags[8]

    actor = layout.actor_encoding()
    # Deck(3) and its parameter(15) and map_nodes(17..19) do not enter actor_encoding at all.
    # Unreferenced draw_pile(5) enters actor_encoding as a cold pool member, alongside intents(10,11),
    # hand parameter(14), and preview operand(16).
    assert actor.input_rows is not None and tuple(actor.input_rows.tolist()) == (
        0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16,
    )
    assert actor.cold_groups == ((0, (actor.input_position(5),)),)
    assert actor.cold_slot_count == 4
    assert actor.input_position(16) == 14
    assert layout.row_position(16) == -1
    assert {(e.source, e.target, e.kind) for e in actor.folds} == {
        (actor.input_position(4), actor.input_position(14), "parameter"),
        (actor.input_position(4), actor.input_position(16), "target_damage"),
        (actor.input_position(8), actor.input_position(10), "intent"),
        (actor.input_position(9), actor.input_position(11), "intent"),
    }

    # Target encoding for enemy 8 pulls its folded intent(10) only (owner_tag is self-contained).
    enemy_target = layout.target_encoding((8,))
    assert enemy_target.input_rows is not None and tuple(enemy_target.input_rows.tolist()) == (8, 10)
    assert enemy_target.output_rows is not None and tuple(enemy_target.output_rows.tolist()) == (0,)
    # Target encoding for live hand card 4 pulls its folded parameter(14) and target_damage(16).
    hand_target = layout.target_encoding((4,))
    assert hand_target.input_rows is not None and tuple(hand_target.input_rows.tolist()) == (4, 14, 16)
    assert hand_target.output_rows is not None and tuple(hand_target.output_rows.tolist()) == (0,)


def test_noncombat_retains_deck_folds_leaves_and_respects_map_depth() -> None:
    sections = (
        ("other", 1),      # 0
        ("player", 1),     # 1
        ("deck", 2),       # 2, 3 (retained in non-combat)
        ("selection", 1),  # 4
        ("choices", 1),    # 5
        ("previews", 1),   # 6 (folded into deck 2)
        ("parameters", 1), # 7 (folded into preview 6)
        ("map_nodes", 5),  # 8 (behind origin), 9 (origin), 10 (d=1), 11 (d=2), 12 (d=3)
    )
    routes = RecipeRoutes(tuple(
        RecipeAction("select_one", i, (RecipeOperand("source", "row", row),))
        for i, row in enumerate((4, 2))
    ))
    edges = (
        (0, 9, "map_origin"),
        (8, 9, "map_child"),
        (9, 10, "map_child"),
        (10, 11, "map_child"),
        (11, 12, "map_child"),
        (5, 4, "selected"),
        (4, 2, "owner"),
        (2, 6, "effect"),
        (6, 7, "parameter"),
    )
    decision = _decision(sections, edges, routes)

    # Default noncombat_map_depth=2 keeps origin(9), d=1(10), d=2(11); hides behind(8) & d=3(12).
    # All deck cards remain hot in non-combat so shop/reward/campfire decisions see the full deck.
    depth2 = scene_layout(decision, noncombat_map_depth=2)
    assert depth2.retained is not None and tuple(depth2.retained.tolist()) == (0, 1, 2, 3, 4, 5, 9, 10, 11)
    assert depth2.cold_groups == ()
    actor = depth2.actor_encoding()
    # 1-level fold: effect(2->6) folds 6 into 2; nested parameter(6->7) is not a 1-hop leaf of a visible node.
    assert actor.input_rows is not None and tuple(actor.input_rows.tolist()) == (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
    assert tuple((fold.source, fold.target) for fold in actor.folds) == (
        (actor.input_position(2), actor.input_position(6)),
        (actor.input_position(6), actor.input_position(7)),
    )
    # Deck card 2 target encoding pulls its 1-level fold (6).
    card_target = depth2.target_encoding((2,))
    assert card_target.input_rows is not None and tuple(card_target.input_rows.tolist()) == (2, 6, 7)
    assert card_target.output_rows is not None and tuple(card_target.output_rows.tolist()) == (0,)

    # noncombat_map_depth=0 hides all map nodes when none are action operands.
    depth0 = scene_layout(decision, noncombat_map_depth=0)
    assert depth0.retained is not None and tuple(depth0.retained.tolist()) == (0, 1, 2, 3, 4, 5)
    assert depth0.cold_groups == ()

    # Before entering Floor 1 (no map_origin), depth=2 keeps Floor 1 roots and 1 child ahead.
    no_origin_edges = tuple(edge for edge in edges if edge[2] != "map_origin")
    neow = scene_layout(_decision(sections, no_origin_edges, routes), noncombat_map_depth=2)
    # Root is 8 (depth 0), child is 9 (depth 1); 10, 11, 12 are beyond depth-1=1.
    assert neow.retained is not None and tuple(neow.retained.tolist()) == (0, 1, 2, 3, 4, 5, 8, 9)


def test_two_level_owner_chain_assigns_non_orphaned_owner_tags_and_drops_hidden_orphans() -> None:
    # Necrobinder Osty case: player(1) --pet--> osty(4) --power--> buff(5),
    # plus a hidden deck card(3) with a non-leaf child(6) in combat.
    sections = (
        ("other", 1),   # 0
        ("player", 1),  # 1
        ("combat", 1),  # 2
        ("deck", 1),    # 3 (hidden in combat)
        ("pets", 1),    # 4 (owned by player 1, owns power 5)
        ("powers", 1),  # 5 (owned by pet 4)
        ("other", 1),   # 6 (non-leaf child exclusively under hidden deck 3)
    )
    edges = (
        (1, 4, "pet"),
        (4, 5, "power"),
        (3, 6, "owner"),
    )
    routes = RecipeRoutes((RecipeAction("end_turn", 0, ()),))
    layout = scene_layout(_decision(sections, edges, routes))
    # Hidden deck card 3 and its exclusive child 6 are both dropped; pet 4 and its power 5 remain.
    assert layout.retained is not None and tuple(layout.retained.tolist()) == (0, 1, 2, 4, 5)
    # Pet 4 carries BOTH tag 0 (from player 1, child of pet) and tag 1 (owner of power 5) -> zero orphaned tags!
    assert tuple((row, tag) for row, tag, _slot, _pos in layout.owner_tags) == ((1, 0), (4, 0), (4, 1), (5, 1))
    # Target encoding for power 5 keeps its own owner_tag 1.
    power_target = layout.target_encoding((5,))
    assert power_target.input_rows is not None and tuple(power_target.input_rows.tolist()) == (5,)
    assert any(row == 0 and tag == 1 for row, tag, _slot, _pos in power_target.owner_tags)
