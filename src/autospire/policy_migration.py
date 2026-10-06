"""Explicit additive vocabulary migration for exported imitation policies."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from autospire.observation import ProtocolError
from autospire.policy import PolicyConfig, PolicyModel
from autospire.rl_policy import load_policy
from autospire.rl_training import source_path
from autospire.tensors import IDENTITY_FIELDS


def _copy_rows(
    old: Tensor, new: Tensor, old_names: tuple[str, ...], new_names: tuple[str, ...],
    *, directions: int = 1,
) -> None:
    if len(set(old_names)) != len(old_names) or len(set(new_names)) != len(new_names):
        raise ProtocolError("duplicate vocabulary row names")
    if (
        old.shape != (max(1, directions * len(old_names)), *new.shape[1:])
        or new.shape[0] != max(1, directions * len(new_names))
        or old.dtype != new.dtype
    ):
        raise ProtocolError("incompatible semantic embedding shape or dtype")
    indices = {name: i for i, name in enumerate(new_names)}
    if not set(old_names) <= indices.keys():
        raise ProtocolError("vocabulary migration must retain every old value")
    # Empty embeddings have one unused padding row. Preserve it if still empty.
    if not old_names and not new_names:
        new.copy_(old)
    for i, name in enumerate(old_names):
        j = indices[name]
        new[directions * j:directions * (j + 1)].copy_(
            old[directions * i:directions * (i + 1)])


@torch.no_grad()
def copy_semantic_weights(source: PolicyModel, target: PolicyModel) -> None:
    """Copy every parameter, remapping vocabulary rows by semantic value.

    New rows keep the target model's normal initialization. Unknown parameter
    changes fail closed instead of silently retaining random weights.
    """
    old_vocab, new_vocab = source.vocabulary, target.vocabulary
    if (old_vocab.protocol, old_vocab.game_build, source.policy_config.tensor_schema) != (
        new_vocab.protocol, new_vocab.game_build, target.policy_config.tensor_schema,
    ):
        raise ProtocolError("migration cannot change protocol, game build or tensor schema")
    old_state, new_state = source.state_dict(), target.state_dict()
    if old_state.keys() != new_state.keys():
        raise ProtocolError("migration parameter keys differ")
    row_names = {
        "entities.category_embeddings.identity.weight":
            (old_vocab.identities, new_vocab.identities, 1),
        "entities.relation_embedding.weight": (old_vocab.relations, new_vocab.relations, 1),
        "relation_bias.edges.weight": (old_vocab.relations, new_vocab.relations, 2),
    }
    for field in old_vocab.categories.keys() | new_vocab.categories.keys():
        if field not in IDENTITY_FIELDS:
            row_names[f"entities.category_embeddings.{field}.weight"] = (
                old_vocab.categories.get(field, ()), new_vocab.categories.get(field, ()), 1,
            )
    # Validate all keys/shapes on copies before changing the target model.
    result = {key: value.clone() for key, value in new_state.items()}
    for key, old in old_state.items():
        new = result[key]
        if key in row_names:
            old_names, new_names, directions = row_names[key]
            _copy_rows(old, new, old_names, new_names, directions=directions)
        else:
            if old.shape != new.shape or old.dtype != new.dtype:
                raise ProtocolError(f"migration parameter shape or dtype differs: {key}")
            new.copy_(old)
    target.load_state_dict(result, strict=True)


def _source_hashes(source: Path) -> dict[str, str]:
    if source.is_file():
        files = [source]
    else:
        files = [source / "config.json"]
        files += sorted(source.glob("*.safetensors"))
        files += sorted(source.glob("pytorch_model*.bin"))
        files += sorted(source.glob("*.index.json"))
        if len(files) < 2:
            raise ProtocolError("exported policy has no local weight files")
    result = {}
    for file in files:
        with file.open("rb") as stream:
            result[str(file.resolve())] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _validate_output(requested: Path, source: Path, output: Path) -> None:
    roots = [path for path in (requested, source) if path.is_dir()]
    if output in (requested, source) or any(
        output.is_relative_to(root) or root.is_relative_to(output) for root in roots
    ):
        raise ValueError("migration output must be separate from the source")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("migration output must be absent or an empty directory")


def migrate_policy(
    source: Path, catalog: dict[str, Any], output: Path, seed: int = 42,
    max_entities: int | None = None,
) -> dict[str, Any]:
    """Expand a policy into a new directory without altering source or caller RNG.

    PPO optimizer/critic snapshots are intentionally unsupported; export their
    policy first, then start a new experiment using the migrated policy.
    """
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("migration seed must be an integer in [0, 2**64)")
    if max_entities is not None and (type(max_entities) is not int or max_entities < 1):
        raise ValueError("migration max_entities must be a positive integer or null")
    requested = source.resolve()
    source, output = source_path(requested).resolve(), output.resolve()
    _validate_output(requested, source, output)
    hashes = _source_hashes(source)
    with torch.random.fork_rng(devices=[]):
        if source.is_file():
            snapshot = torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(snapshot, dict) and "actor" in snapshot:
                raise ProtocolError(
                    "PPO actor checkpoint cannot be migrated directly; export its policy "
                    "and start a new experiment (optimizer/critic migration is unsupported)"
                )
        old = load_policy(source)
        if max_entities is not None and max_entities < old.policy_config.max_entities:
            raise ValueError("migration max_entities cannot reduce the source entity limit")
        vocabulary = old.vocabulary.with_catalog(catalog)
        config = old.policy_config.to_dict()
        config["vocabulary"] = asdict(vocabulary)
        if max_entities is not None:
            config["max_entities"] = max_entities
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        migrated = PolicyModel(PolicyConfig(**config))
        torch.nn.Module.to(migrated, dtype=old.dtype)
        copy_semantic_weights(old, migrated)
        migrated.eval()  # type: ignore[no-untyped-call]
    if _source_hashes(source) != hashes:
        raise ValueError("migration source changed while loading; retry with a fixed snapshot")
    additions = {
        field: {"count": len(values), "values": values}
        for field in vocabulary.categories
        if (values := sorted(set(vocabulary.categories[field])
                             - set(old.vocabulary.categories.get(field, ()))))
    }
    manifest: dict[str, Any] = {
        "schema": "autospire-policy-migration-v1",
        "source": str(source),
        "source_requested": str(requested),
        "source_sha256": hashes,
        "seed": seed,
        "protocol": vocabulary.protocol,
        "game_build": vocabulary.game_build,
        "old_vocabulary_fingerprint": old.vocabulary.fingerprint(),
        "new_vocabulary_fingerprint": vocabulary.fingerprint(),
        "old_tensor_schema": old.policy_config.tensor_schema,
        "new_tensor_schema": migrated.policy_config.tensor_schema,
        "old_max_entities": old.policy_config.max_entities,
        "new_max_entities": migrated.policy_config.max_entities,
        "added_categories": additions,
        "added_identities": sorted(set(vocabulary.identities) - set(old.vocabulary.identities)),
        "optimizer_migrated": False,
    }
    _validate_output(requested, source, output)
    output.mkdir(parents=True, exist_ok=True)
    migrated.save_pretrained(output)
    (output / "migration.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
