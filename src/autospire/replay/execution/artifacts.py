"""Bind cached conversion results to all executable artifacts."""

import hashlib
from pathlib import Path

import autospire.game.engine as engine_client_adapter
import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.evidence.creatures as creature_adapter
import autospire.replay.evidence.deck_identity as deck_identity_adapter
import autospire.replay.evidence.effect_cleanup as effect_cleanup_adapter
import autospire.replay.evidence.effect_potion as effect_potion_adapter
import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.gold as gold_adapter
import autospire.replay.evidence.opening_rng as opening_rng_adapter
import autospire.replay.evidence.potion_input as potion_input_adapter
import autospire.replay.evidence.potion_marker as potion_marker_adapter
import autospire.replay.evidence.potion_selection as potion_selection_adapter
import autospire.replay.evidence.potion_use as potion_use_adapter
import autospire.replay.evidence.power_potion as power_potion_adapter
import autospire.replay.evidence.preplay as preplay_adapter
import autospire.replay.evidence.saved_properties as saved_properties_adapter
import autospire.replay.evidence.shop_relic as shop_relic_adapter
import autospire.replay.evidence.terminal as terminal_adapter
import autospire.replay.evidence.turn_end_cards as turn_end_card_adapter
import autospire.replay.evidence.v6_hp as hp_adapter
import autospire.replay.recovery.checkpoint as checkpoint_adapter
import autospire.replay.recovery.checkpoint_execution as checkpoint_execution_adapter
import autospire.replay.recovery.checkpoint_plan as checkpoint_plan_adapter
import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
import autospire.replay.recovery.recovery_session as recovery_session_adapter
import autospire.replay.recovery.remap_candidates as remap_candidates_adapter
import autospire.replay.recovery.reward_checkpoint as reward_checkpoint_adapter
import autospire.replay.recovery.reward_checkpoint_chain as reward_checkpoint_chain_adapter
import autospire.replay.recovery.reward_checkpoint_execution as reward_checkpoint_execution_adapter
import autospire.replay.recovery.reward_restart_plan as reward_checkpoint_plan_adapter


def module_fingerprint(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def potion_adapter_fingerprint(adapter):
    """Invalidate cached potion proofs when either adapter or shared input changes."""
    parts = [
        hashlib.sha256(Path(module.__file__).read_bytes()).digest()
        for module in (adapter, potion_input_adapter)
    ]
    return hashlib.sha256(b"potion_input_v1\0" + b"".join(parts)).hexdigest()


def converter_fingerprint():
    """Invalidate results when replay or simulator-client Python implementation changes."""
    package = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256(b"replay_execution_v3\0")
    paths = [path for group in ("replay", "game") for path in (package / group).rglob("*.py")]
    for path in sorted(paths):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def engine_fingerprint(engine):
    binary = engine / "src/Sts2Headless/bin/Debug/net9.0"
    return {
        name: hashlib.sha256(
            ((engine / "lib" if name == "sts2.dll" else binary) / name).read_bytes()
        ).hexdigest()
        for name in ("Sts2Headless.dll", "GodotSharp.dll", "sts2.dll")
    }


def _conversion_artifacts(args):
    checkpoint_execution_fingerprint = {
        name: module_fingerprint(module)
        for name, module in (
            ("execution", checkpoint_execution_adapter),
            ("checkpoint", checkpoint_adapter),
            ("plan", checkpoint_plan_adapter),
            ("opening_rng", opening_rng_adapter),
            ("client", engine_client_adapter),
        )
    }
    reward_checkpoint_execution_fingerprint = {
        name: module_fingerprint(module)
        for name, module in (
            ("execution", reward_checkpoint_execution_adapter),
            ("chain", reward_checkpoint_chain_adapter),
            ("validator", reward_checkpoint_adapter),
            ("plan", reward_checkpoint_plan_adapter),
            ("remap_candidates", remap_candidates_adapter),
            ("client", engine_client_adapter),
            ("session", recovery_session_adapter),
            ("cleanup", effect_cleanup_adapter),
            ("saved_properties", saved_properties_adapter),
        )
    }
    in_process_checkpoint_execution_fingerprint = {
        name: module_fingerprint(module)
        for name, module in (
            ("execution", in_process_checkpoint_adapter),
            ("client", engine_client_adapter),
            ("session", recovery_session_adapter),
            ("cleanup", effect_cleanup_adapter),
            ("saved_properties", saved_properties_adapter),
        )
    }
    fingerprint = engine_fingerprint(args.engine)
    return {
        "converter_sha256": converter_fingerprint(),
        "legacy_hp_adapter_sha256": module_fingerprint(hp_adapter),
        "terminal_adapter_sha256": module_fingerprint(terminal_adapter),
        "gold_adapter_sha256": module_fingerprint(gold_adapter),
        "energy_adapter_sha256": module_fingerprint(energy_adapter),
        "shop_relic_adapter_sha256": module_fingerprint(shop_relic_adapter),
        "potion_selection_adapter_sha256": potion_adapter_fingerprint(potion_selection_adapter),
        "creature_adapter_sha256": module_fingerprint(creature_adapter),
        "potion_use_adapter_sha256": potion_adapter_fingerprint(potion_use_adapter),
        "power_potion_adapter_sha256": potion_adapter_fingerprint(power_potion_adapter),
        "preplay_adapter_sha256": module_fingerprint(preplay_adapter),
        "potion_marker_adapter_sha256": module_fingerprint(potion_marker_adapter),
        "turn_end_card_adapter_sha256": module_fingerprint(turn_end_card_adapter),
        "blocked_auto_adapter_sha256": module_fingerprint(blocked_auto_adapter),
        "deck_identity_adapter_sha256": module_fingerprint(deck_identity_adapter),
        "checkpoint_execution_fingerprint": checkpoint_execution_fingerprint,
        "checkpoint_recovery": args.checkpoint_recovery,
        "reward_checkpoint_execution_fingerprint": reward_checkpoint_execution_fingerprint,
        "reward_checkpoint_recovery": args.reward_checkpoint_recovery,
        "reward_checkpoint_reload_limit": args.reward_checkpoint_reload_limit,
        "in_process_checkpoint_recovery": args.in_process_checkpoint_recovery,
        "in_process_checkpoint_execution_fingerprint": in_process_checkpoint_execution_fingerprint,
        "external_combat_checkpoint_recovery": args.external_combat_checkpoint_recovery,
        "recovery_session": args.recovery_session,
        "checkpoint_reload_limit": args.checkpoint_reload_limit
        if args.external_combat_checkpoint_recovery
        else None,
        "external_combat_checkpoint_execution_fingerprint": in_process_checkpoint_execution_fingerprint,
        "effect_potion_adapter_sha256": potion_adapter_fingerprint(effect_potion_adapter),
        "allow_unknown_environment": args.allow_unknown_environment,
        "sample_scope": "combat_and_checked_noncombat_v1" if args.include_noncombat else "combat",
        "engine_fingerprint": fingerprint,
    }
