from struct import pack

from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.recipes import DecisionRecipes
from autospire.representation.scene_layout import scene_layout


def _decision(
    sections: tuple[tuple[str, int], ...], relations: tuple[tuple[int, int, str], ...],
    routes: wire.RecipeRouteDomain,
) -> DecisionRecipes:
    count = sum(size for _, size in sections)
    frame = wire.DecisionRecipes(
        revision="run", vocabulary_id="test",
        entities=wire.RecipeRows(
            row_count=count, offsets_u32=pack(f"<{count + 1}I", *range(count + 1)),
            indices_u32=pack(f"<{count}I", *range(count)),
        ),
        sections=[wire.RecipeSection(collection=name, count=size) for name, size in sections],
        relations=[wire.RecipeRelation(source=source, target=target, kind=kind) for source, target, kind in relations],
        routes=routes,
    )
    return DecisionRecipes.from_wire(frame, revision="run", table_size=count)


def test_map_travel_retains_reachable_map_nodes_and_native_action_keys() -> None:
    # Node 2 is the origin; 3->5 is reachable from 2. Node 4 is a legal jump
    # operand (e.g. Flight / Boss-swap jump) so 4 is retained even when not a
    # descendant of origin, while 6 and 7 are only reachable from 4 if unanchored.
    edges = [(2, 3), (3, 5), (4, 6), (6, 7)]
    frame = wire.DecisionRecipes(
        revision="map", vocabulary_id="test",
        entities=wire.RecipeRows(row_count=8, offsets_u32=pack("<9I", *range(9)), indices_u32=pack("<8I", *range(8))),
        sections=[wire.RecipeSection(collection=name, count=count)
                  for name, count in (("context", 1), ("player", 1), ("map_nodes", 6))],
        relations=[wire.RecipeRelation(source=src, target=dst, kind="map_child") for src, dst in edges],
        routes=wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="travel", command_ordinal=ordinal, operands=[
                wire.RecipeActionOperand(role=role, value=Oneof(field=field, value=value))
                for role, field, value in (("map_node", "row", node), ("row", "scalar", floor), ("col", "scalar", col))
            ]) for ordinal, (node, floor, col) in enumerate(((4, 3, 1), (3, 1, 3)))
        ]),
    )
    decision = DecisionRecipes.from_wire(frame, revision="map", table_size=8)
    layout = scene_layout(decision)
    actor = layout.actor_encoding()
    # Without map_origin, roots 2 and 4 reach all 6 map nodes; all 8 rows stay visible.
    assert layout.token_count == 8
    assert layout.retained == tuple(range(8))
    assert layout.map_hops == 3
    assert layout.map_edges == tuple(edges)
    assert tuple(layout.row_position(row) for row in (0, 1, 3, 4)) == (0, 1, 3, 4)
    assert actor.map_hops == 3
    assert actor.map_edges == tuple(edges)

    # Target encoding of a non-map row skips map propagation; target encoding of
    # a map node pulls the visible map subgraph so multi-hop propagation matches.
    player = layout.target_encoding((1,))
    assert player.input_rows == (1,)
    assert not player.map_edges
    assert player.map_hops == 0
    node_target = layout.target_encoding((3,))
    assert node_target.input_rows == (2, 3, 4, 5, 6, 7)
    assert node_target.output_rows == (1,)
    assert node_target.map_hops == 3

    # With map_origin=2, only origin 2, its descendants (3, 5), and legal operand 4 stay visible.
    frame.relations.append(wire.RecipeRelation(source=0, target=2, kind="map_origin"))
    current = DecisionRecipes.from_wire(frame, revision="map", table_size=8)
    anchored = scene_layout(current)
    assert anchored.retained == (0, 1, 2, 3, 4, 5)
    assert anchored.row_position(6) == -1
    assert anchored.row_position(7) == -1
    assert anchored.map_edges == ((2, 3), (3, 5))
    assert anchored.map_hops == 3
    assert current.routes is not None
    assert tuple(action.command_ordinal for action in current.routes.actions) == (0, 1)


def test_combat_hides_map_and_deck_folds_intents_and_assigns_owner_tags() -> None:
    sections = (
        ("context", 1),       # 0
        ("player", 1),        # 1
        ("combat", 1),        # 2
        ("deck", 1),          # 3 (hidden in combat)
        ("hand", 1),          # 4 (visible live pile)
        ("draw", 1),          # 5 (visible live pile)
        ("enemies", 2),       # 6, 7
        ("intents", 2),       # 8, 9 (folded into enemies 6, 7)
        ("powers", 2),        # 10 (on player 1), 11 (on enemy 6) -> kept + owner_tag
        ("parameters", 2),    # 12 (on hand 4), 13 (on deck 3) -> folded; 13 drops with deck 3
        ("target_previews", 1),  # 14 (hidden from scene, available in actor_encoding for preview_keys)
        ("map_nodes", 3),     # 15, 16, 17 (hidden in combat)
    )
    relations = (
        (6, 8, "intent"),
        (7, 9, "intent"),
        (1, 10, "power"),
        (6, 11, "power"),
        (4, 12, "parameter"),
        (3, 13, "parameter"),
        (14, 6, "preview_target"),
        (4, 14, "target_damage"),
        (0, 15, "map_origin"),
        (15, 16, "map_child"),
        (16, 17, "map_child"),
    )
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="play_card", operands=[
            wire.RecipeActionOperand(role="card", value=Oneof(field="row", value=4)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=6)),
            wire.RecipeActionOperand(role="target_preview", value=Oneof(field="row", value=14)),
        ]),
    ])
    layout = scene_layout(_decision(sections, relations, routes))
    # Retained excludes deck(3), intents(8,9), parameters(12,13), target_preview(14), map_nodes(15,16,17).
    assert layout.retained == (0, 1, 2, 4, 5, 6, 7, 10, 11)
    assert layout.token_count == 9
    assert layout.map_edges == ()
    assert layout.map_hops == 0
    # Owner tags bind player(1)<->power(10) and enemy(6)<->power(11) with distinct deterministic ids.
    tags = dict(layout.owner_tags)
    assert tags[1] == tags[10]
    assert tags[6] == tags[11]
    assert tags[1] != tags[6]

    actor = layout.actor_encoding()
    # Deck(3) and its parameter(13) and map_nodes(15..17) do not enter actor_encoding at all.
    # Intents(8,9), hand parameter(12), and preview operand(14) DO enter actor_encoding.
    assert actor.input_rows == (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14)
    assert actor.input_position(14) == 12
    assert layout.row_position(14) == -1
    assert len(actor.folds) == 1
    assert {(e.source, e.target, e.kind) for e in actor.folds[0]} == {
        (actor.input_position(4), actor.input_position(12), "parameter"),
        (actor.input_position(6), actor.input_position(8), "intent"),
        (actor.input_position(7), actor.input_position(9), "intent"),
    }
    # Preview edges are excluded from retained relations; power edges remain.
    assert {(e.source, e.target, e.kind) for e in actor.relations} == {
        (actor.input_position(1), actor.input_position(10), "power"),
        (actor.input_position(6), actor.input_position(11), "power"),
    }

    # Target encoding for enemy 6 pulls its folded intent(8) and 1-hop power(11), not enemy 7 or deck.
    enemy_target = layout.target_encoding((6,))
    assert enemy_target.input_rows == (6, 8, 11)
    assert enemy_target.output_rows == (0,)
    # Target encoding for live hand card 4 pulls its folded parameter(12) only.
    hand_target = layout.target_encoding((4,))
    assert hand_target.input_rows == (4, 12)
    assert hand_target.output_rows == (0,)


def test_noncombat_retains_deck_folds_leaves_and_respects_map_depth() -> None:
    sections = (
        ("context", 1),          # 0
        ("player", 1),           # 1
        ("deck", 2),             # 2, 3 (retained in non-combat)
        ("deck_aliases", 1),     # 4
        ("prompt", 1),           # 5
        ("upgrade_previews", 1), # 6 (folded into deck 2)
        ("parameters", 1),       # 7 (folded into upgrade_preview 6)
        ("map_nodes", 5),        # 8 (behind origin), 9 (origin), 10 (d=1), 11 (d=2), 12 (d=3)
    )
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="select_one", command_ordinal=i, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=row)),
        ])
        for i, row in enumerate((4, 2))
    ])
    edges = (
        (0, 9, "map_origin"),
        (8, 9, "map_child"),
        (9, 10, "map_child"),
        (10, 11, "map_child"),
        (11, 12, "map_child"),
        (5, 4, "candidate"),
        (4, 2, "card_group"),
        (2, 6, "upgrade_preview"),
        (6, 7, "parameter"),
    )
    decision = _decision(sections, edges, routes)

    # Default noncombat_map_depth=2 keeps origin(9), d=1(10), d=2(11); hides behind(8) & d=3(12).
    depth2 = scene_layout(decision, noncombat_map_depth=2)
    assert depth2.retained == (0, 1, 2, 3, 4, 5, 9, 10, 11)
    assert depth2.map_edges == ((9, 10), (10, 11))
    assert depth2.map_hops == 2
    actor = depth2.actor_encoding()
    assert actor.input_rows == (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
    assert tuple((fold[0].source, fold[0].target) for fold in actor.folds) == (
        (actor.input_position(6), actor.input_position(7)),
        (actor.input_position(2), actor.input_position(6)),
    )
    assert {(e.source, e.target, e.kind) for e in actor.relations} == {
        (actor.input_position(5), actor.input_position(4), "candidate"),
        (actor.input_position(4), actor.input_position(2), "card_group"),
    }
    # Deck card 2 target encoding pulls its 2-level fold chain (6, 7) and 1-hop card_group(4).
    card_target = depth2.target_encoding((2,))
    assert card_target.input_rows == (2, 4, 6, 7)
    assert card_target.output_rows == (0,)

    # noncombat_map_depth=0 hides all map nodes when none are action operands.
    depth0 = scene_layout(decision, noncombat_map_depth=0)
    assert depth0.retained == (0, 1, 2, 3, 4, 5)
    assert depth0.map_edges == ()
    assert depth0.map_hops == 0

    # Before entering Floor 1 (no map_origin), depth=2 keeps Floor 1 roots and 1 child ahead.
    no_origin_edges = tuple(edge for edge in edges if edge[2] != "map_origin")
    neow = scene_layout(_decision(sections, no_origin_edges, routes), noncombat_map_depth=2)
    # Root is 8 (depth 0), child is 9 (depth 1); 10, 11, 12 are beyond depth-1=1.
    assert neow.retained == (0, 1, 2, 3, 4, 5, 8, 9)
    assert neow.map_edges == ((8, 9),)


def test_two_level_owner_chain_assigns_non_orphaned_owner_tags_and_drops_hidden_orphans() -> None:
    # Necrobinder Osty case: player(1) --pet--> osty(4) --power--> buff(5),
    # plus a hidden deck card(3) with a non-leaf child(6) in combat.
    sections = (
        ("context", 1),   # 0
        ("player", 1),    # 1
        ("combat", 1),    # 2
        ("deck", 1),      # 3 (hidden in combat)
        ("pets", 1),      # 4 (owned by player 1, owns power 5)
        ("powers", 1),    # 5 (owned by pet 4)
        ("deck_meta", 1), # 6 (non-leaf child exclusively under hidden deck 3)
    )
    edges = (
        (1, 4, "pet"),
        (4, 5, "power"),
        (3, 6, "card_group"),
    )
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    layout = scene_layout(_decision(sections, edges, routes))
    # Hidden deck card 3 and its exclusive child 6 are both dropped; pet 4 and its power 5 remain.
    assert layout.retained == (0, 1, 2, 4, 5)
    # Pet 4 carries BOTH tag 0 (from player 1) and tag 1 (for its own power 5) -> zero orphaned tags!
    assert layout.owner_tags == ((1, 0), (4, 0), (4, 1), (5, 1))
    # Target encoding for power 5 pulls pet 4 and keeps pet 4's matching tag 1.
    power_target = layout.target_encoding((5,))
    assert power_target.input_rows == (4, 5)
    assert (0, 1) in power_target.owner_tags and (1, 1) in power_target.owner_tags


def test_fold_levels_do_not_retain_completed_edges() -> None:
    from weakref import ref

    from autospire.recipes import RecipeRelation
    from autospire.representation.scene_layout import _leaf_folds

    class Edge(RecipeRelation):
        pass

    edge = Edge(1, 2, "effect", None)
    reference = ref(edge)
    assert _leaf_folds([edge], set(), set()) == ((edge,),)
    del edge
    assert reference() is None
