"""Rebuild a settled policy episode from its authenticated native archive."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine import LINUX_X86_64_GAME_SHA256, ORIGINAL_GAME_SHA256
from autospire.identity import canonical_json, content_id, digest_bytes
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.mlx_model.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    ScoredChoicePrefix,
    bind_choice_prefixes,
)
from autospire.publication import NativeMilestones
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.rollouts.critic_replay import CriticReplay
from autospire.rollouts.native_archive import (
    NativeArchiveAction,
    NativePublicArchiveError,
    iter_native_archive_packets,
)
from autospire.rollouts.recipe_collection import RecipeEpisode, RecipeSample, _Ledger
from autospire.rollouts.trajectory import (
    OBSERVATION_WIRE,
    ArchiveOutcome,
)

type _PrepareDecision = Callable[[DecisionRecipes], PreparedRecipeDecision]


@dataclass(frozen=True, slots=True)
class RecipePrefix:
    run_id: str
    stop: str
    current: DecisionRecipes
    trusted_successors: int
    steps: tuple[RecipeStep, ...]
    behavior_logps: tuple[float, ...]
    outcome: ArchiveOutcome | None
    progress: NativeMilestones | None
    ascension: int
    policy_id: str
    catalog_id: str

    def episode(self) -> RecipeEpisode:
        if self.stop != "terminal" or self.outcome is None:
            raise NativePublicArchiveError("Recipe episode lacks a verified terminal")
        return RecipeEpisode(self.run_id, self.steps, self.behavior_logps, self.outcome, self.progress,
                             self.ascension, self.policy_id, self.catalog_id)


def _authenticated(path: Path, digest: JSONValue) -> bytes:
    payload = path.read_bytes()
    if digest_bytes(payload) != digest:
        raise NativePublicArchiveError(f"Archive digest mismatch for {path.name}")
    return payload


def _archive_vocabulary(output: Path, manifest: JSONObject) -> RecipeVocabulary:
    binding = json_object(manifest.get("recipe_vocabulary"), "archive recipe vocabulary")
    if binding.get("file") != "recipe-vocabulary.pb":
        raise NativePublicArchiveError("Invalid archive vocabulary filename")
    payload = _authenticated(output / "recipe-vocabulary.pb", binding.get("sha256"))
    message = wire.RecipeVocabulary.from_binary(payload)
    if manifest.get("vocabulary_id") != message.vocabulary_id:
        raise NativePublicArchiveError("Archive vocabulary does not match the manifest")
    return RecipeVocabulary(message, 4096 + 3 + len(message.definitions) + len(message.categories) + len(message.mechanism_tags))


def _rows(manifest: JSONObject) -> Iterator[JSONObject]:
    lanes = manifest.get("lanes")
    if not isinstance(lanes, list):
        raise NativePublicArchiveError("Missing archive lanes")
    for lane in lanes:
        episodes = json_object(lane, "archive lane").get("episodes")
        if not isinstance(episodes, list):
            raise NativePublicArchiveError("Missing archive episodes")
        for episode in episodes:
            yield json_object(episode, "archive episode")


def _accepted(
    decision: DecisionRecipes, command: JSONObject, witness: NativeArchiveAction,
) -> tuple[int, RecipeSelection, tuple[ScoredChoicePrefix, ...]]:
    routes = decision.routes
    assert routes is not None
    ordinal = command.get("route")
    selection = command.get("selection")
    if type(ordinal) is not int or not 0 <= ordinal < len(routes.actions) + int(routes.choice is not None):
        raise NativePublicArchiveError("Invalid archived recipe route")
    choice = routes.actions[ordinal].choice if ordinal < len(routes.actions) else routes.choice
    if selection is not None and (not isinstance(selection, list) or any(type(pick) is not int for pick in selection)):
        raise NativePublicArchiveError("Invalid archived recipe selection")
    picks = tuple(pick for pick in selection if type(pick) is int) if isinstance(selection, list) else None
    if (witness.revision != decision.revision or witness.ordinal != ordinal or witness.selection != picks):
        raise NativePublicArchiveError("Archived behavior differs from the action accepted by the native engine")
    domains = command.get("choice_domains")
    if choice is None or command.get("behavior_logp") is None:
        if domains != [] or (choice is None and picks is not None):
            raise NativePublicArchiveError("Archived action has unexpected choice evidence")
        return ordinal, picks, ()
    if not isinstance(domains, list):
        raise NativePublicArchiveError("Archived choice domains must be an ordered list")
    published: list[tuple[RecipeChoiceToken, ...]] = []
    for domain in domains:
        if not isinstance(domain, list):
            raise NativePublicArchiveError("Archived choice domain must be an ordered list")
        tokens: list[RecipeChoiceToken] = []
        for token in domain:
            if token == "cancel" or token == "submit" or type(token) is int and 0 <= token < len(choice.rows):
                tokens.append(token)
            else:
                raise NativePublicArchiveError("Archived choice domain contains an invalid action")
        if len(set(tokens)) != len(tokens):
            raise NativePublicArchiveError("Archived choice domain repeats a legal action")
        published.append(tuple(tokens))
    return ordinal, picks, bind_choice_prefixes(picks, published)


def _prefix(
    archive: RecipeArchive, row: JSONObject, *,
    critic: CriticReplay | None = None, prepare_decision: _PrepareDecision | None = None,
) -> tuple[RecipePrefix, _Ledger]:
    output, manifest, vocabulary = archive.directory, archive._manifest, archive.vocabulary
    stop = row.get("stop")
    if (not isinstance(stop, str)
            or stop == "terminal" and (row.get("failure") is not None or row.get("native_archive_recovery") is not None)):
        raise NativePublicArchiveError("Invalid archive collection stop")
    binding = json_object(row.get("native_archive"), "native archive binding")
    lane, episode = row.get("lane"), row.get("episode")
    if type(lane) is not int or lane < 1 or type(episode) is not int or episode < 1:
        raise NativePublicArchiveError("Invalid recipe archive lane or episode")
    base = f"lane-{lane}-run-{episode}.public"
    if binding.get("file") != base + ".pb" or binding.get("actions") != base + ".actions.json":
        raise NativePublicArchiveError("Invalid recipe archive filenames")
    evidence = json_object(load_json(_authenticated(output / (base + ".actions.json"), binding.get("actions_sha256"))),
                           "recipe behavior evidence")
    policy, catalog_id = archive.policy_id, archive.catalog_id
    run_id = row.get("run_id")
    actions = evidence.get("actions")
    archive_digest = binding.get("prefix_sha256")
    start = json_object(row.get("start"), "native start")
    publication_id = digest_bytes(canonical_json([
        start.get("engine"), start.get("game"), OBSERVATION_WIRE, start.get("locale"), start.get("act_pool"),
        catalog_id, row.get("crystal_cache_sha256"),
    ]))
    start_id = content_id("cli_start", start)
    if (not isinstance(run_id, str) or not isinstance(archive_digest, str)
            or evidence.get("type") != "recipe_behavior" or evidence.get("run_id") != run_id
            or evidence.get("policy_id") != policy or evidence.get("catalog_id") != catalog_id
            or evidence.get("start_id") != start_id or row.get("start_id") != start_id
            or row.get("publication_id") != publication_id or evidence.get("publication_id") != publication_id
            or evidence.get("native_archive_sha256") != archive_digest or not isinstance(actions, list)
            or vocabulary.message.vocabulary_id != evidence.get("vocabulary_id")
            or start.get("game") not in (ORIGINAL_GAME_SHA256, LINUX_X86_64_GAME_SHA256)
            or start.get("rng_mode") != manifest.get("rng_mode")
            or start.get("rng_implementation") != manifest.get("rng_implementation")
            or row.get("reuse_started") is True and row.get("progress_scope") != "per_run_v1"):
        raise NativePublicArchiveError("Recipe evidence disagrees with its archive identity")
    size, count = binding.get("byte_count"), binding.get("frame_count")
    if type(size) is not int or type(count) is not int:
        raise NativePublicArchiveError("Invalid recipe archive sizes")
    packets = iter_native_archive_packets(output / (base + ".pb"), byte_count=size, frame_count=count,
                                          prefix_sha256=archive_digest)
    ledger: _Ledger | None = None
    records = iter(actions)
    private = iter(critic.runs[run_id]) if critic is not None else None
    sequence = -1
    interrupted = False
    for _, reply, witnesses in packets:
        if reply is None or interrupted or any(s.recovered_from for s in reply.successors):
            raise NativePublicArchiveError("Archive lacks an eligible confirmed recipe reply")
        interrupted = reply.failure is not None or any(s.collection_issues for s in reply.successors)
        if ledger is None:
            if reply.kind != wire.RecipeReply.Kind.DECISION:
                raise NativePublicArchiveError("Archive does not begin at a native run start")
            opening, = reply.successors
            native = opening.run_start
            if (native is None or opening.revision != evidence.get("initial_revision")
                    or any(getattr(native, key) != start.get(key) for key in
                           ("seed", "character", "ascension", "act_pool", "rng_mode", "rng_implementation"))):
                raise NativePublicArchiveError("Recipe archive opening disagrees with the native start")
            initial, = reply.bind(vocabulary)
            ledger = _Ledger(initial, archive=False, collect_critic_inputs=private is not None)
            continue
        if ledger.outcome is not None or reply.kind == wire.RecipeReply.Kind.ADVANCE:
            raise NativePublicArchiveError("Unexpected recipe archive continuation")
        for index, ((after, proof), receipt, witness) in enumerate(zip(
            reply.bind_with_continuity(vocabulary, ledger.current), reply.successors, witnesses, strict=True,
        )):
            record = json_object(next(records, None), "recipe behavior record")
            entry_sequence = record.get("sequence")
            automatic_index = index - 1 if index else None
            if (record.get("before") != ledger.current.revision or record.get("after") != after.revision
                    or type(entry_sequence) is not int or (entry_sequence != sequence if index else entry_sequence <= sequence)
                    or record.get("automatic_index") != automatic_index or record.get("completed") is not receipt.completed):
                raise NativePublicArchiveError("Archived action does not bind the confirmed execution boundary")
            sequence = entry_sequence
            route, picks, choice_prefixes = _accepted(ledger.current, record, witness)
            probability = record.get("behavior_logp")
            sample: RecipeSample | None = None
            if ledger.forced is None:
                if (index or not isinstance(probability, (int, float)) or isinstance(probability, bool)
                        or not isfinite(probability) or probability > 0):
                    raise NativePublicArchiveError("Invalid archived behavior probability")
                if private is not None:
                    assert critic is not None
                    message = next(private, None)
                    if message is None:
                        raise NativePublicArchiveError("Private Critic inputs do not cover the archived substantive decisions")
                    if message.revision != ledger.current.revision:
                        raise NativePublicArchiveError("Private Critic inputs do not match the archived decision revision")
                    ledger.current_critic_inputs = CriticInputs._bind(
                        message, ledger.current, vocabulary, critic.move_count,
                    )
                if prepare_decision is None:
                    sample = route, picks, probability
                else:
                    sample = route, picks, probability, prepare_decision(ledger.current)
            elif (route, picks) != ledger.forced or probability is not None:
                raise NativePublicArchiveError("Archived forced action disagrees with its native route")
            ledger.commit(after, receipt, proof, sample, sequence, automatic_index, choice_prefixes=choice_prefixes)
    if (ledger is None or next(records, None) is not None
            or stop == "terminal" and (interrupted or ledger.outcome is None)
            or row.get("last_verified_native_step") != {"revision": ledger.count, "native_revision": ledger.current.revision}):
        raise NativePublicArchiveError("Recipe archive does not cover the reported execution")
    if private is not None and next(private, None) is not None:
        raise NativePublicArchiveError("Private Critic inputs exceed the archived substantive decisions")
    ascension = start.get("ascension")
    if type(ascension) is not int:
        raise NativePublicArchiveError("Invalid recipe archive ascension")
    return RecipePrefix(run_id, stop, ledger.current, ledger.count, tuple(ledger.steps), tuple(ledger.logps), ledger.outcome,
                        ledger.progress.total(), ascension, policy, catalog_id), ledger


@dataclass(frozen=True, slots=True)
class RecipeArchive:
    """Own the authenticated manifest and vocabulary for reads of one archive."""

    directory: Path
    vocabulary: RecipeVocabulary
    policy_id: str
    catalog_id: str
    _manifest: JSONObject

    @classmethod
    def open(cls, directory: Path, manifest_sha256: str) -> RecipeArchive:
        manifest = json_object(load_json(_authenticated(directory / "summary.json", manifest_sha256)), "recipe manifest")
        if manifest.get("type") != "recipe_collection_summary":
            raise NativePublicArchiveError("Expected a recipe archive manifest")
        policy = json_object(manifest.get("model"), "recipe archive policy").get("policy_id")
        catalog_id = json_object(manifest.get("catalog"), "archive catalog").get("id")
        if not isinstance(policy, str) or not isinstance(catalog_id, str):
            raise NativePublicArchiveError("Recipe archive manifest lacks policy or catalog identity")
        return cls(directory, _archive_vocabulary(directory, manifest), policy, catalog_id, manifest)

    def read_prefix(self, run_id: str) -> RecipePrefix:
        matches = [row for row in _rows(self._manifest) if row.get("run_id") == run_id]
        if len(matches) != 1:
            raise NativePublicArchiveError("Expected one selected run in the recipe archive")
        prefix, _ = _prefix(self, matches[0])
        return prefix

    def read_group(
        self, run_ids: Sequence[str], *, critic: CriticReplay | None = None,
        prepare_decision: _PrepareDecision | None = None,
    ) -> tuple[RecipeEpisode, ...]:
        selected = set(run_ids)
        if len(selected) < 2 or len(run_ids) != len(selected):
            raise NativePublicArchiveError("An RLOO profile needs at least two distinct runs")
        if critic is not None and critic.runs.keys() != selected:
            raise NativePublicArchiveError("Private Critic inputs must cover exactly the selected archive runs")
        rows: dict[str, JSONObject] = {}
        for row in _rows(self._manifest):
            run_id = row.get("run_id")
            if isinstance(run_id, str) and run_id in selected:
                if run_id in rows:
                    raise NativePublicArchiveError("Duplicate selected run in the recipe archive")
                rows[run_id] = row
        if rows.keys() != selected:
            raise NativePublicArchiveError("Missing selected run in the recipe archive")
        first = rows[run_ids[0]]
        if any(row.get(key) != first.get(key) for row in rows.values() for key in ("start_id", "publication_id")):
            raise NativePublicArchiveError("An RLOO profile requires a shared native start and publication")
        episodes = []
        for run_id in run_ids:
            prefix, ledger = _prefix(self, rows[run_id], critic=critic, prepare_decision=prepare_decision)
            episode = prefix.episode()
            if critic is not None:
                assert ledger.critic_inputs is not None
                episode = replace(
                    episode, critic_inputs=tuple(ledger.critic_inputs), critic_move_vocabulary_id=critic.move_vocabulary_id,
                    critic_move_count=critic.move_count,
                    critic_credit=None if ledger.critic_credit is None else tuple(ledger.critic_credit),
                )
            episodes.append(episode)
        return tuple(episodes)
