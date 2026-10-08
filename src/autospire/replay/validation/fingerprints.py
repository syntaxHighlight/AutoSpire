"""Require one converter, engine and adapter configuration across an accepted batch."""

import json

OPTIONAL_FINGERPRINTS = (
    "legacy_hp_adapter_sha256",
    "terminal_adapter_sha256",
    "checkpoint_execution_fingerprint",
    "gold_adapter_sha256",
    "energy_adapter_sha256",
    "shop_relic_adapter_sha256",
    "potion_selection_adapter_sha256",
    "creature_adapter_sha256",
    "potion_use_adapter_sha256",
    "power_potion_adapter_sha256",
    "preplay_adapter_sha256",
    "potion_marker_adapter_sha256",
    "effect_potion_adapter_sha256",
    "turn_end_card_adapter_sha256",
    "deck_identity_adapter_sha256",
    "reward_checkpoint_execution_fingerprint",
    "in_process_checkpoint_execution_fingerprint",
    "external_combat_checkpoint_execution_fingerprint",
)
JSON_FINGERPRINTS = frozenset(
    {
        "external_combat_checkpoint_execution_fingerprint",
        "engine_fingerprint",
        "reward_checkpoint_execution_fingerprint",
        "checkpoint_execution_fingerprint",
        "in_process_checkpoint_execution_fingerprint",
    }
)


def version_evidence(row):
    values = {key: row.get(key) for key in OPTIONAL_FINGERPRINTS}
    values.update(
        converter_sha256=row["converter_sha256"],
        engine_fingerprint=row["engine_fingerprint"],
        admission_policy_sha256=row.get("source_admission", {}).get("policy_sha256"),
        reward_checkpoint_reload_limit=row.get("reward_checkpoint_reload_limit", 1),
        recovery_session=row.get("recovery_session", False),
        checkpoint_reload_limit=row.get("checkpoint_reload_limit"),
        external_combat_checkpoint_recovery=row.get("external_combat_checkpoint_recovery", False),
    )
    return {
        key: json.dumps(value, sort_keys=True) if key in JSON_FINGERPRINTS else value
        for key, value in values.items()
    }


class BatchVersions:
    def __init__(self):
        self.versions = None

    def include(self, row):
        evidence = version_evidence(row)
        if self.versions is None:
            self.versions = {key: {value} for key, value in evidence.items()}
        else:
            for key, value in evidence.items():
                self.versions[key].add(value)

    def checked(self):
        if self.versions is None or any(len(values) != 1 for values in self.versions.values()):
            raise ValueError(
                "Mixed converter, engine, admission, HP, terminal, gold, energy, shop relic, "
                "potion selection, creature, potion use, power potion, turn-end card, deck "
                "identity, reward checkpoint or in-process checkpoint adapter versions"
            )
        values = {key: next(iter(versions)) for key, versions in self.versions.items()}
        return {
            key: json.loads(value) if key in JSON_FINGERPRINTS else value
            for key, value in values.items()
        }
