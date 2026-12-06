from struct import pack

from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.mlx_model.scene_layout import CompressionWork, MapReadout, scene_layout
from autospire.recipes import DecisionRecipes


def test_public_map_keeps_native_action_keys_outside_scene_and_context_in_ema() -> None:
    # The first legal destination is a jump. The graph only lists the ordinary
    # child of the current node, and the two legal roots lead to different rooms.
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
    decision = DecisionRecipes.from_wire(frame, revision="map", vocabulary_id="test", table_size=8)
    layout = scene_layout(decision)
    actor = layout.actor_encoding()
    assert layout.token_count == 2
    assert tuple(layout.row_position(row) for row in (0, 1, 3, 4)) == (0, 1, -1, -1)
    assert actor.input_position(4) != actor.input_position(3)
    assert decision.entities.row_count == 8
    assert tuple((read.owner, read.nodes) for read in actor.map_reads) == (
        (0, ((2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0))),
        (3, ((5, 1),)),
        (4, ((6, 1), (7, 2))),
    )
    work = actor.compression_work
    assert (work.groups, work.rows, work.pairs, work.queries, work.readout_pairs) == (3, 12, 62, 3, 12)
    assert (work.longest, work.max_queries) == (7, 1)
    context = layout.target_encoding((0,), ())
    assert context.input_rows == (0, 2, 3, 4, 5, 6, 7)
    assert context.output_rows == (0,)
    assert [read.owner for read in context.map_reads] == [0]
    assert context.compression_work == CompressionWork(1, 7, 49, 1, 7, 7, 1, 32**2)
    player = layout.target_encoding((1,), ())
    assert player.input_rows == (1,)
    assert not player.map_reads

    frame.relations.append(wire.RecipeRelation(source=0, target=2, kind="map_origin"))
    current = DecisionRecipes.from_wire(frame, revision="map", vocabulary_id="test", table_size=8)
    anchored = scene_layout(current)
    assert anchored.map_reads == (
        MapReadout(0, ((2, 0), (3, 1), (5, 2))),
        MapReadout(3, ((5, 1),)),
        MapReadout(4, ((6, 1), (7, 2))),
    )
    assert current.routes is not None
    assert tuple(action.command_ordinal for action in current.routes.actions) == (0, 1)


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
    return DecisionRecipes.from_wire(frame, revision="run", vocabulary_id="test", table_size=count)


def test_combat_route_context_uses_public_origin_and_shortest_distances() -> None:
    sections = (("context", 1), ("player", 1), ("combat", 1), ("deck", 1), ("hand", 1), ("map_nodes", 6))
    # Row 5 is behind the current node. The last node has two routes from
    # row 6, including a direct edge published after the two longer paths.
    edges = tuple((source, target, "map_child") for source, target in (
        (5, 6), (6, 7), (6, 8), (6, 10), (7, 9), (8, 9), (9, 10),
    ))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = scene_layout(_decision(sections, (*edges, (0, 6, "map_origin")), routes))
    after = scene_layout(_decision(sections, (*edges, (0, 9, "map_origin")), routes))
    assert before.retained == (0, 1, 2, 4)
    assert before.pile_positions((0, 1, 2, 3)) == tuple(range(4, 12))
    assert before.map_reads == (MapReadout(0, ((6, 0), (7, 1), (8, 1), (10, 1), (9, 2))),)
    assert after.map_reads == (MapReadout(0, ((9, 0), (10, 1))),)
    actor = before.actor_encoding()
    assert actor.input_rows == (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
    assert actor.compression_work == CompressionWork(2, 9, 45, 3, 12, 6, 2, 2 * 32**2)
    assert len(actor.relations) == 6
    assert all(edge.kind == "map_child" for edge in actor.relations)
    context = after.target_encoding((0,), ())
    assert context.input_rows == (0, 9, 10)
    assert context.map_reads == (MapReadout(0, ((1, 0), (2, 1))),)
    assert context.compression_work == CompressionWork(1, 3, 9, 1, 3, 3, 1, 32**2)
    hand = after.target_encoding((4,), ())
    assert hand.input_rows == (4,)
    assert not hand.relations
    assert hand.compression_work == CompressionWork()


def test_noncombat_deck_pool_keeps_addressed_alias_and_card_details() -> None:
    sections = (("context", 1), ("player", 1), ("deck", 2), ("deck_aliases", 1), ("prompt", 1),
                ("upgrade_previews", 1), ("parameters", 1), ("map_nodes", 2))
    routes = wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[4, 2], maximum=1))
    edges = ((0, 8, "map_origin"), (8, 9, "map_child"), (5, 4, "candidate"), (4, 2, "card_group"),
             (2, 6, "upgrade_preview"), (6, 7, "parameter"))
    decision = _decision(sections, edges, routes)
    layout = scene_layout(decision)
    assert layout.retained == (0, 1, 4, 5)
    assert layout.token_count == 6
    assert layout.piles == (range(2, 4),)
    assert layout.pile_positions((0,)) == (4, 5)
    actor = layout.actor_encoding()
    assert actor.input_rows is None
    assert actor.input_position(4) == 4
    assert layout.row_position(4) == 2
    assert actor.input_position(2) == 2
    assert layout.row_position(2) == -1
    assert actor.compression_work == CompressionWork(2, 7, 25, 3, 11, 4, 2, 2 * 32**2)
    assert decision.routes is not None and decision.routes.choice is not None
    assert decision.routes.choice.rows == (4, 2)
    assert tuple((fold[0].source, fold[0].target) for fold in actor.folds) == ((6, 7), (2, 6))
    assert {(edge.source, edge.target, edge.kind) for edge in actor.relations} == set(edges[1:4])
    assert layout.target_encoding((1,), ()).input_rows == (1,)
    pool = layout.target_encoding((1,), (0,))
    assert pool.input_rows == (1, 2, 3, 6, 7)
    assert pool.piles == (range(1, 3),)
    assert pool.pile_positions((0,)) == (1, 2)
    assert not pool.map_reads
    assert pool.compression_work == CompressionWork(1, 4, 16, 2, 8, 4, 2, 32**2)


def test_noncombat_deck_tokens_follow_public_section_presence() -> None:
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="leave")])
    sections = (("context", 1), ("player", 1))
    no_deck = scene_layout(_decision(sections, (), routes))
    empty_deck = scene_layout(_decision((*sections, ("deck", 0)), (), routes))
    assert no_deck.token_count == 2
    assert no_deck.actor_encoding().piles == ()
    assert empty_deck.token_count == 4
    assert empty_deck.actor_encoding().piles == (range(2, 2),)
    assert no_deck.actor_encoding().compression_work == empty_deck.actor_encoding().compression_work == CompressionWork()
