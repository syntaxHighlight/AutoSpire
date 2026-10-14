"""Compare preserved model inputs across native recovery epochs."""

import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from typing import Any

_LOCAL_COORDINATES = {"execution_ordinal", "submission_index", "source_index"}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("sample projection: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def preserves_sample_prefix(previous: list[dict[str, Any]], following: list[dict[str, Any]],
                            *, ascension: int) -> bool:
    """Require the same committed labels, model information and source order."""
    return sample_prefix_difference(previous, following, ascension=ascension) is None


def sample_prefix_difference(previous: list[dict[str, Any]], following: list[dict[str, Any]],
                             *, ascension: int) -> dict[str, Any] | None:
    """Match committed labels in source order across fresh native identities.

    Repeated source sequences match by occurrence. Execution coordinates are
    local to each replay; model information, actions and validation scope must
    remain equal. Unprojectable samples raise instead of being treated as equal.
    """
    if not previous:
        return None
    grouped: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    offsets: dict[int, int] = defaultdict(int)
    for position, sample in enumerate(following):
        grouped[sample['sequence']].append((position, sample))
    previous_position = -1
    for old in previous:
        sequence = old['sequence']
        ordinal = offsets[sequence]
        offsets[sequence] += 1
        location = {"sequence": sequence, "occurrence": ordinal}
        matches = grouped[sequence]
        if ordinal >= len(matches):
            return {**location, "field": "sequence"}
        position, new = matches[ordinal]
        if position <= previous_position:
            return {**location, "field": "source_order"}
        previous_position = position
        for key in sorted((old.keys() | new.keys()) - _LOCAL_COORDINATES
                          - {"observation", "action"}):
            if key not in old or key not in new or frozen(old[key]) != frozen(new[key]):
                return {**location, "field": key}
        if sample_projection([old], ascension=ascension) != sample_projection([new], ascension=ascension):
            fields = ("sequence", "observation.entities", "observation.relations", "action",
                      "observation.legal_actions", "observation.selection", "observation.terminal",
                      "decoded_action", "metadata")
            before = _projection_rows([old], ascension=ascension)[0]
            after = _projection_rows([new], ascension=ascension)[0]
            field = next(name for name, a, b in zip(fields, before, after, strict=True)
                         if frozen(a) != frozen(b))
            return {**location, "field": field}
    return None


def sample_projection(samples: list[dict[str, Any]], *, ascension: int) -> str:
    """Hash full model graphs using public physical order, never GUID sorting."""
    return hashlib.sha256(frozen(_projection_rows(samples, ascension=ascension)).encode()).hexdigest()


def boundary_projection(observation: dict[str, Any], *, ascension: int) -> str:
    """Bind a public decision boundary without inventing a legal action label."""
    rows = _projection_rows([dict(sequence=0, observation=observation, action=None)],
                            ascension=ascension, boundary=True)
    return hashlib.sha256(frozen(rows).encode()).hexdigest()


def _projection_rows(samples: list[dict[str, Any]], *, ascension: int,
                     boundary: bool = False) -> list[Any]:
    """Compare full model graphs using public physical order, never GUID sorting."""
    from autospire.game.actions import ActionSpace
    from autospire.game.observation import ObservationAdapter

    result = []
    for sample in samples:
        raw = deepcopy(sample['observation'])
        # Trial's Chaotic RNG changes a decorative label, not the offered effect.
        # Normalize only this proven display field; preserve the caller's observation.
        for choice in raw['autospire'].get('choices', []):
            if (choice.get('context', '').startswith('EVENT.TRIAL:')
                    and choice.get('kind', '').startswith('TRIAL.pages.')):
                (choice.get('stats') or {}).pop('entrantnumber', None)
        observation = ObservationAdapter(game_build="24724944", ascension=ascension).encode(raw)
        extension = raw["autospire"]
        space = ActionSpace.from_response(raw)
        selection_indices = space.selection.candidates if space.selection is not None else {}
        names = {name: name for name in ("context", "player", "prompt", "terminal")}
        for collection in (
            "cards",
            "enemies",
            "relics",
            "potions",
            "effects",
            "pets",
            "orbs",
            "choices",
            "rewards",
            "map",
        ):
            items = list(extension.get(collection) or [])
            if collection == "cards":
                # Native intentionally hides draw order by sorting opaque refs.
                # Its visible multiset, including every property, is the model
                # information; deck/hand/discard and selectors retain order.
                def visible(value: Any) -> Any:
                    if type(value) is dict:
                        return {k: visible(v) for k, v in value.items() if k != "ref"}
                    if type(value) is list:
                        return [visible(v) for v in value]
                    return value

                draw = iter(
                    sorted(
                        (item for item in items if item["zone"] == "draw"),
                        key=lambda item: (
                            frozen(visible(item)),
                            selection_indices.get(item["ref"], -1),
                        ),
                    )
                )
                items = [next(draw) if item["zone"] == "draw" else item for item in items]
            for i, item in enumerate(items):
                require(item["ref"] not in names, "aliased public model reference")
                names[item["ref"]] = f"{collection}:{i}"
                if collection == "cards":
                    for kind in ("enchantment", "affliction"):
                        effect = item.get(kind)
                        if effect is not None:
                            require(effect["ref"] not in names, "aliased card effect reference")
                            names[effect["ref"]] = f"{collection}:{i}:{kind}"
        prompt = extension.get("prompt") or {}
        if prompt.get("kind") == "bundle_select":
            for i, item in enumerate(prompt["candidates"]):
                require(item["ref"] not in names, "aliased bundle reference")
                names[item["ref"]] = f"bundle:{i}"
        for i, alternative in enumerate(prompt.get("alternatives") or []):
            require(alternative["ref"] not in names, "aliased reward alternative reference")
            names[alternative["ref"]] = f"alternative:{i}"

        def name(ref: str) -> str:
            if ref in names:
                return names[ref]
            prefixes = [key for key in names if ref.startswith(key + ":")]
            require(bool(prefixes), "unbound public model reference")
            prefix = max(prefixes, key=len)
            return names[prefix] + ref[len(prefix) :]

        entities = sorted(
            (
                name(entity.ref),
                entity.entity_type,
                entity.categories,
                {k: (str(v.value), str(v.status)) for k, v in entity.numbers.items()},
            )
            for entity in observation.entities
        )
        relations = sorted((name(r.source), r.kind, name(r.target)) for r in observation.relations)
        action = None if boundary else [names.get(token, token) for token in sample["action"]]
        commands = sorted(
            (tuple(names.get(token, token) for token in tokens), command)
            for tokens, command in space.commands.items()
        )
        selection = (
            None
            if space.selection is None
            else (
                sorted((names[ref], index) for ref, index in space.selection.candidates.items()),
                space.selection.minimum,
                space.selection.maximum,
                space.selection.cancelable,
            )
        )
        decoded = None if boundary else space.command(tuple(sample["action"]), revision=space.revision)
        result.append(
            (
                sample["sequence"],
                entities,
                relations,
                action,
                commands,
                selection,
                space.terminal,
                decoded,
                {
                    k: v for k, v in sample.items()
                    if k not in _LOCAL_COORDINATES | {"observation", "action"}
                },
            )
        )
    return result
