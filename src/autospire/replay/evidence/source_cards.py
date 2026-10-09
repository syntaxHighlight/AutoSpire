"""Bind recorded card identities and selections to native evidence."""

from collections import Counter


def closed_deck_selection_decline(logs, index):
    """An unlabelled empty UI pick belongs to one adjacent, closed decline."""
    if not 0 < index < len(logs) - 1:
        return None
    offer, pick, outcome = logs[index - 1:index + 2]
    kind = offer.get('decision_type')
    if not (
        offer.get('t') == 'decision' and kind in {'deck_select_upgrade', 'deck_select_remove'}
        and offer.get('source') == 'deck_select' and offer.get('decline_available') is True
        and type(offer.get('decision_id')) is int
        and pick.get('t') == 'pick' and pick.get('selector') == 'human'
        and type(pick.get('n_picked')) is int and pick['n_picked'] == 0
        and pick.get('cards') == []
        and 'decision_id' not in pick and 'decision_type' not in pick
        and outcome.get('t') == 'outcome' and outcome.get('outcome') == 'decline'
        and outcome.get('decision_id') == offer['decision_id']
        and outcome.get('decision_type') == kind
        and type(outcome.get('n_selected')) is int and outcome['n_selected'] == 0
        and outcome.get('selected_option_indices') == []
        and all(type(row.get('s')) is int for row in (offer, pick, outcome))
        and offer['s'] < pick['s'] < outcome['s']
        and all(type(row.get(key)) is int and row[key] == offer.get(key)
                for row in (offer, pick, outcome) for key in ('act', 'floor'))
    ):
        return None
    return index - 1, index, index + 1


def validate_declined_deck_offer(offer, observed_cards, bindings):
    """A cancelled filtered offer must still describe real, distinct deck cards."""
    def require(ok, message):
        if not ok:
            raise ValueError('declined deck selection: ' + message)

    options = offer.get('options')
    require(isinstance(options, list) and type(offer.get('n_presented')) is int
            and len(options) == offer['n_presented'], 'offer count mismatch')
    require(type(offer.get('n_selectable')) is int
            and sum(option.get('selectable') is True for option in options) == offer['n_selectable'],
            'availability count mismatch')
    require(type(offer.get('min_select')) is int and type(offer.get('max_select')) is int
            and 0 <= offer['min_select'] <= offer['max_select'] <= offer['n_selectable'],
            'invalid selection bounds')
    native = [card for card in observed_cards if card['zone'] == 'deck']
    by_ref = {card['ref']: card for card in native}
    require(len(by_ref) == len(native), 'native deck identity aliases')
    counts = Counter((card['kind'], card['upgrade']) for card in native)
    ids, refs = set(), set()
    for index, option in enumerate(options):
        cid, ref = option.get('instance_id'), bindings.get(option.get('instance_id'))
        require(type(option.get('option_index')) is int and option['option_index'] == index
                and type(cid) is int and cid > 0 and cid not in ids,
                'invalid offered identity')
        require(option.get('presented') is True and type(option.get('selectable')) is bool
                and option.get('option_kind') == offer.get('select_kind')
                and isinstance(option.get('option_id'), str) and bool(option['option_id'])
                and type(option.get('up', 0)) is int and option.get('up', 0) >= 0,
                'invalid offered card')
        signature = ('CARD.' + option['option_id'], option.get('up', 0))
        require(counts[signature] > 0, 'offered card absent from native deck')
        counts[signature] -= 1
        if ref is not None:
            card = by_ref.get(ref)
            require(ref not in refs and card is not None
                    and (card['kind'], card['upgrade']) == signature,
                    'offered card identity mismatch')
            refs.add(ref)
        ids.add(cid)


def retained_hand(event, previous_hand, card_refs):
    """AfterFlush describes all retained cards, not all earlier hand departures."""
    groups = []
    for field in ("flushed_c", "retained_c"):
        values = event.get(field)
        if (
            not isinstance(values, list)
            or any(type(cid) is not int for cid in values)
            or len(set(values)) != len(values)
            or any(cid not in card_refs or cid not in previous_hand for cid in values)
        ):
            raise ValueError(f"invalid flush boundary: {field}")
        groups.append(set(values))
    if groups[0] & groups[1]:
        raise ValueError("overlapping flush boundary")
    return list(event["retained_c"])


def native_retained_hand(event, previous_hand, card_refs, before_cards):
    """Bind native flush partitions to the earlier checked hand, never a final snapshot."""

    def require(ok, message):
        if not ok:
            raise ValueError("native flush: " + message)

    require(
        len(set(previous_hand)) == len(previous_hand)
        and all(cid in card_refs for cid in previous_hand),
        "unknown or duplicate source hand identities",
    )
    old_refs = [card_refs[cid] for cid in previous_hand]
    require(len(set(old_refs)) == len(old_refs), "source hand aliases native identities")
    partitions = []
    for key in ("flushed", "retained"):
        group = event.get(key)
        require(isinstance(group, list), "missing partition")
        refs = []
        for card in group:
            ref = card.get("ref")
            previous = before_cards.get(ref)
            require(
                previous is not None
                and card.get("kind") == previous["kind"]
                and card.get("upgrade") == previous["upgrade"],
                "card metadata or identity changed",
            )
            refs.append(ref)
        require(len(refs) == len(set(refs)), "duplicate partition identities")
        partitions.append(set(refs))
    require(not partitions[0] & partitions[1], "overlapping partitions")
    require(partitions[0] | partitions[1] == set(old_refs), "previous hand not fully partitioned")
    # Playing a card that returns to hand can change its position. The
    # AfterFlush receipt preserves the actual retained order; the earlier
    # hand proves membership, not the order after those movements.
    source_ids = {card_refs[cid]: cid for cid in previous_hand}
    return [source_ids[card["ref"]] for card in event["retained"]]


def deck_pick_indices(pick, offer, candidates, observed_cards, *, bindings=None):
    """Use recorded indices only after validating the complete native selection surface."""

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(
        offer is not None
        and offer.get("decision_id") == pick.get("decision_id")
        and offer.get("decision_type") == pick.get("decision_type"),
        "missing deck selection offer",
    )
    options = offer.get("options", [])
    deck = [c for c in observed_cards if c.get("zone") == "deck"]
    require(len(options) == offer.get("n_presented"), "deck selection offer count mismatch")
    indices = [option.get('option_index') for option in options]
    require(all(type(index) is int for index in indices)
            and set(indices) == set(range(len(options))), 'invalid deck selection option index')
    if bindings is not None:
        by_ref = {card['ref']: card for card in deck}
        require(len(by_ref) == len(deck), 'native deck offer identity mismatch')
        source_ids = [option.get('instance_id') for option in options]
        require(all(type(cid) is int for cid in source_ids)
                and len(set(source_ids)) == len(source_ids), 'invalid deck selection instance')
        refs = [bindings.get(cid) for cid in source_ids]
        require(all(isinstance(ref, str) and ref in by_ref for ref in refs)
                and len(set(refs)) == len(refs),
                'native deck offer identity mismatch')
        by_index = {option['option_index']: by_ref[ref] for option, ref in zip(options, refs)}
        deck = [by_index[index] for index in range(len(options))]
    elif len(options) != len(deck):
        # Some recorder hooks capture only the filtered selector candidates;
        # others capture the full deck including disabled cards.
        require(
            len(options) == len(candidates) and all(o.get("selectable") is True for o in options),
            "deck selection offer count mismatch",
        )
        by_ref = {c["ref"]: c for c in observed_cards}
        deck = [by_ref[ref] for ref, _ in sorted(candidates.items(), key=lambda item: item[1])]
    offered = {}
    instances = set()
    selectable_refs = set()
    for option in options:
        i = option["option_index"]
        require(type(i) is int and i not in offered, "invalid deck selection option index")
        require(
            option.get("presented") is True and type(option.get("selectable")) is bool,
            "unsupported deck selection availability",
        )
        card = deck[i]
        require(
            card["kind"] == "CARD." + option["option_id"]
            and card["upgrade"] == option.get("up", 0),
            "deck selection offer mismatch",
        )
        cid = option.get("instance_id")
        require(type(cid) is int and cid not in instances, "invalid deck selection instance")
        instances.add(cid)
        offered[i] = option
        if option["selectable"]:
            selectable_refs.add(card["ref"])
    require(
        selectable_refs == set(candidates) and len(candidates) == offer.get("n_selectable"),
        "deck selection availability mismatch",
    )
    indices = []
    picked_options = set()
    for card in pick["cards"]:
        i = card.get("option_index")
        require(
            type(i) is int and i in offered and i not in picked_options,
            "invalid picked option index",
        )
        option = offered[i]
        require(
            card["c"] == option["instance_id"]
            and card["id"] == option["option_id"]
            and card.get("up", 0) == option.get("up", 0),
            "picked option identity mismatch",
        )
        require(option["selectable"], "picked disabled deck option")
        picked_options.add(i)
        indices.append(candidates[deck[i]["ref"]])
    require(
        len(indices) == pick["n_picked"]
        and offer["min_select"] <= len(indices) <= offer["max_select"],
        "pick count mismatch",
    )
    return indices


def opening_card_refs(event, deck, native, upgrades=None):
    """Bind the recorder's ordered combat handles at the same native hook boundary."""
    ids, origins = event["order_c"], event["order_deck_c"]
    if len(ids) != len(origins) or len(ids) != len(native):
        raise ValueError("opening card count mismatch")
    if (
        any(type(cid) is not int or cid <= 0 for cid in ids + origins)
        or len(set(ids)) != len(ids)
        or len(set(origins)) != len(origins)
        or len({c["ref"] for c in native}) != len(native)
    ):
        raise ValueError("opening card identity mismatch")
    result = {}
    for cid, origin, card in zip(ids, origins, native):
        recorded = deck.get(origin)
        upgraded = (upgrades or {}).get(cid, {"count": 0})
        if (
            recorded is None
            or card["kind"] != "CARD." + recorded["id"]
            or card["upgrade"] != recorded.get("up", 0) + upgraded["count"]
            or (upgraded["count"] and upgraded["id"] != recorded["id"])
        ):
            raise ValueError("opening card metadata mismatch")
        result[cid] = card["ref"]
    return result


def track_selected_combat_cards(selected, after_cards, card_refs, hand):
    """A recorded pick can move its existing instance without a draw/discard event."""
    actual_hand = {c["ref"] for c in after_cards if c["zone"] == "hand"}
    for cid, before in selected:
        if before["zone"] not in {"hand", "draw", "discard", "exhaust", "play"}:
            continue  # Generated offers are bound by their separate generate record.
        ref = before["ref"]
        if (cid in card_refs and card_refs[cid] != ref) or any(
            other != cid and value == ref for other, value in card_refs.items()
        ):
            raise ValueError("selected card identity mismatch")
        card_refs[cid] = ref
        if ref in actual_hand:
            if cid not in hand:
                hand.append(cid)
        elif cid in hand:
            hand.remove(cid)
