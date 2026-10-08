"""Recorded reward completion and ambiguous-offer evidence."""


def equivalent_potion_choices(choices, action):
    """Only the two duplicate cases verified on the pinned native build.

    Identity and list position may differ; every exposed property must agree.
    Other potion kinds remain ambiguous until their native behavior is verified.
    """
    field, kind = {
        "take_reward": ("model_id", "POTION.WEAK_POTION"),
        "use_potion": ("kind", "POTION.DEXTERITY_POTION"),
    }[action]
    if len(choices) != 2 or any(c.get(field) != kind for c in choices):
        return False
    if action == "take_reward" and not all(c.get("enabled") for c in choices):
        return False
    if len({c["ref"] for c in choices}) != 2 or len({c["index"] for c in choices}) != 2:
        return False
    return all(
        {k: v for k, v in c.items() if k not in {"ref", "index"}}
        == {k: v for k, v in choices[0].items() if k not in {"ref", "index"}}
        for c in choices[1:]
    )


def equivalent_gold_rewards(state, rewards):
    """Prove ordinary, populated GoldReward instances have identical select effects."""
    evidence = state.get("replay_evidence", {})
    if (
        len(rewards) < 2
        or state.get("decision") != "reward_screen"
        or evidence.get("gold_reward_offers_version") != 1
    ):
        return False
    offers = evidence.get("gold_reward_offers")
    if not isinstance(offers, list):
        return False
    proofs = []
    for reward in rewards:
        if (
            reward.get("kind") != "gold"
            or reward.get("enabled") is not True
            or type(reward.get("amount")) is not int
            or reward["amount"] < 0
            or not isinstance(reward.get("ref"), str)
            or not reward["ref"]
            or type(reward.get("index")) is not int
            or reward["index"] < 0
        ):
            return False
        matches = [
            offer
            for offer in offers
            if isinstance(offer, dict) and offer.get("ref") == reward["ref"]
        ]
        if len(matches) != 1:
            return False
        proof = matches[0]
        if (
            proof.get("exact_gold_reward") is not True
            or proof.get("local_player") is not True
            or proof.get("selected") is not False
            or proof.get("native_reward_scope") is not False
            or "linked_set_ref" not in proof
            or proof["linked_set_ref"] is not None
            or type(proof.get("was_stolen_back")) is not bool
            or type(proof.get("amount")) is not int
            or proof["amount"] != reward["amount"]
            or not isinstance(proof.get("player_ref"), str)
            or not proof["player_ref"]
        ):
            return False
        proofs.append({k: v for k, v in proof.items() if k != "ref"})
    public = [{k: v for k, v in reward.items() if k not in {"ref", "index"}} for reward in rewards]
    indices = sorted(r["index"] for r in rewards)
    return (
        len({r["ref"] for r in rewards}) == len(rewards)
        and indices == list(range(indices[0], indices[0] + len(rewards)))
        and all(p == proofs[0] for p in proofs[1:])
        and all(p == public[0] for p in public[1:])
    )


def check_gold_reward_removal(before, after, chosen):
    """An equivalent choice must consume exactly its instance and no other reward."""
    expected = [dict(reward) for reward in before if reward["ref"] != chosen["ref"]]
    for index, reward in enumerate(expected):
        reward["index"] = index
    if after != expected:
        raise ValueError("equivalent gold reward changed remaining offers")


def event_reward_instance_offer(event, offers, room):
    """Recover a reward-labelled instance from a stale event acquisition label."""
    if (
        event.get("source") != "event"
        or room is None
        or type(event.get("c")) is not int
        or event["c"] <= 0
    ):
        return None
    matches = [
        offer
        for offer in offers.values()
        if offer.get("decision_type") == "card_reward"
        and offer.get("source") == "reward"
        and type(offer.get("s")) is int
        and type(room.get("s")) is int
        and type(event.get("s")) is int
        and room["s"] < offer["s"] < event["s"]
        and all(
            all(type(row.get(k)) is int for row in (event, room, offer))
            and event[k] > 0
            and event[k] == room[k] == offer[k]
            for k in ("act", "floor")
        )
        and any(
            type(option.get("instance_id")) is int
            and option["instance_id"] == event["c"]
            and option.get("option_kind") == "card"
            for option in offer.get("options", [])
        )
    ]
    if len(matches) > 1:
        raise ValueError("ambiguous event reward instance")
    return matches[0] if matches else None


def special_card_reward_completion(logs, index, room):
    """Bind a granted card to its completion across recorded counter callbacks."""

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    acquired = logs[index]
    boundary = next(
        (
            row
            for row in reversed(logs[:index])
            if row.get("t")
            in {
                "room",
                "room_exit",
                "header",
                "resume",
                "replay_resume",
                "gap",
                "act",
                "replay_pause",
                "end",
            }
        ),
        None,
    )
    check(
        room is not None
        and boundary is room
        and room.get("t") == "room"
        and all(
            type(room.get(k)) is int
            and room[k] > 0
            and type(acquired.get(k)) is int
            and acquired[k] == room[k]
            for k in ("act", "floor")
        ),
        "special card reward outside active source room",
    )
    check(
        acquired.get("t") == "acquire"
        and acquired.get("source") == "granted"
        and type(acquired.get("c")) is int
        and acquired["c"] > 0,
        "invalid special card reward acquisition",
    )
    for offset in range(index + 1, len(logs)):
        event = logs[offset]
        check(
            all(
                type(event.get(k)) is int
                and type(acquired.get(k)) is int
                and event[k] == acquired[k]
                for k in ("act", "floor")
            )
            and type(event.get("s")) is int
            and type(logs[offset - 1].get("s")) is int
            and event["s"] > logs[offset - 1]["s"],
            "special card reward source boundary changed",
        )
        if event.get("t") == "resolve" and event.get("reward_kind") == "SpecialCardReward":
            return offset
        check(
            event.get("t") == "relic_counter"
            and type(event.get("id")) is str
            and type(event.get("n")) is int,
            "unsupported special card reward callback",
        )
    raise ValueError("special card reward missing completion")


def reward_completion(logs, index, kind, decision_id, model_id=None):
    """Bind an input to its completion within this room, including nested rewards."""
    if decision_id is None:
        return None
    for event in logs[index + 1 :]:
        if event["t"] in {
            "room",
            "room_exit",
            "header",
            "resume",
            "gap",
            "console",
            "end",
            "replay_pause",
        }:
            break
        if (
            event["t"] == "resolve"
            and event.get("reward_kind") == kind
            and event.get("decision_id") == decision_id
            and (model_id is None or event.get("id") == model_id)
        ):
            return event["s"]
    return None
