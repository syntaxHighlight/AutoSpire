"""Atomic RLOO checkpoints and the exclusive experiment lock."""

from __future__ import annotations

import errno
import fcntl
import gzip
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO, Self

from autospire.json_types import JSONObject, JSONValue, _sync_directory, load_json, write_json

if TYPE_CHECKING:
    from torch import Tensor

_FORMAT = "autospire-checkpoint-v5"
MANIFEST_NAME = _MANIFEST = "checkpoint.json"
WEIGHTS_NAME = _WEIGHTS = "model.pt"
OPTIMIZER_NAME = _OPTIMIZER = "optimizer.pt"
_ROUND_NAME = re.compile(r"round-(0|[1-9][0-9]*)")
_DEFAULT_VOCAB_BASELINES_DIR = Path(__file__).resolve().parents[3] / "data" / "static" / "vocab-baselines"
_ENTITY_EMBEDDING_KEYS = frozenset({"entities.embedding.weight", "successor_target.entities.embedding.weight"})
_CRITIC_MOVE_KEY = "critic.enemy_move.weight"


@dataclass(frozen=True, slots=True)
class VocabMigrationReport:
    migrated: bool
    old_table_size: int
    new_table_size: int
    preserved: int
    added: tuple[str, ...]
    dropped: tuple[str, ...]
    moves_preserved: int = 0
    moves_added: tuple[str, ...] = ()
    moves_dropped: tuple[str, ...] = ()


def _load_source_vocabulary(
    old_vocabulary: Mapping[str, JSONValue],
    *,
    baselines_dir: Path | None = None,
    source_vocabulary_path: Path | None = None,
) -> tuple[list[str], list[str] | None]:
    raw_symbols = old_vocabulary.get("symbols")
    raw_moves = old_vocabulary.get("moves")
    if isinstance(raw_symbols, list) and all(isinstance(s, str) for s in raw_symbols):
        moves = [str(m) for m in raw_moves] if isinstance(raw_moves, list) and all(isinstance(m, str) for m in raw_moves) else None
        return [str(s) for s in raw_symbols], moves

    old_vocab_id = old_vocabulary.get("recipeVocabularyID")
    old_table_size = old_vocabulary.get("tableSize")
    candidate_paths: list[Path] = []
    if source_vocabulary_path is not None:
        candidate_paths.append(source_vocabulary_path)
    elif isinstance(old_vocab_id, str) and old_vocab_id:
        root = baselines_dir if baselines_dir is not None else _DEFAULT_VOCAB_BASELINES_DIR
        candidate_paths.append(root / f"{old_vocab_id}.json.gz")
        candidate_paths.append(root / f"{old_vocab_id}.json")

    for path in candidate_paths:
        if not path.is_file():
            continue
        raw_bytes = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        doc = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(doc, dict):
            raise CheckpointError(f"Invalid source vocabulary file: {path}")
        if isinstance(old_vocab_id, str) and doc.get("recipeVocabularyID") not in (None, old_vocab_id):
            raise CheckpointError(
                f"Source vocabulary ID mismatch in {path}: got {doc.get('recipeVocabularyID')!r}, expected {old_vocab_id!r}"
            )
        syms = doc.get("symbols")
        if not isinstance(syms, list) or not all(isinstance(s, str) for s in syms):
            raise CheckpointError(f"Source vocabulary file missing symbols list: {path}")
        if isinstance(old_table_size, int) and len(syms) + 1 != old_table_size:
            raise CheckpointError(
                f"Source vocabulary tableSize mismatch in {path}: {len(syms) + 1} != {old_table_size}"
            )
        mvs = doc.get("moves")
        moves = [str(m) for m in mvs] if isinstance(mvs, list) and all(isinstance(m, str) for m in mvs) else None
        return [str(s) for s in syms], moves

    raise CheckpointError(
        f"Cannot migrate checkpoint vocabulary {old_vocab_id!r} (tableSize={old_table_size}): "
        "checkpoint.json has no embedded 'symbols' list and no matching baseline was found in "
        f"{baselines_dir or _DEFAULT_VOCAB_BASELINES_DIR}"
    )


def _remap_2d_rows(
    src: Tensor,
    *,
    new_rows: int,
    index_pairs: Sequence[tuple[int, int]],
    copy_row_zero: bool,
) -> Tensor:
    import torch

    dst = torch.zeros((new_rows, src.shape[1]), dtype=src.dtype, device=src.device)
    if copy_row_zero and src.shape[0] > 0 and new_rows > 0:
        dst[0] = src[0]
    if index_pairs:
        old_idx = torch.tensor([o for o, _ in index_pairs], dtype=torch.long, device=src.device)
        new_idx = torch.tensor([n for _, n in index_pairs], dtype=torch.long, device=src.device)
        dst[new_idx] = src[old_idx]
    return dst


def remap_checkpoint_vocabulary(
    weights: Mapping[str, Tensor],
    optimizer_state: Mapping[str, Tensor] | None,
    *,
    old_vocabulary: Mapping[str, JSONValue],
    new_symbols: Sequence[str],
    new_moves: Sequence[str] | None = None,
    new_move_id: str | None = None,
    expected_weights: Mapping[str, Tensor] | None = None,
    baselines_dir: Path | None = None,
    source_vocabulary_path: Path | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, VocabMigrationReport]:
    """Remap entity and critic-move embedding rows by symbol name across vocabulary expansions.

    Newly added symbols are zero-initialized (and their AdamW moments zeroed) so a warm-resumed
    EmbeddingBag model has identical initial activations on existing entities while immediately
    receiving gradients for new tokens.
    """
    new_sym_list = list(new_symbols)
    new_table_size = len(new_sym_list) + 1
    new_move_list = list(new_moves) if new_moves is not None else None

    old_table_size_raw = old_vocabulary.get("tableSize")
    old_table_size = old_table_size_raw if isinstance(old_table_size_raw, int) else (
        int(weights["entities.embedding.weight"].shape[0]) if "entities.embedding.weight" in weights else new_table_size
    )

    old_symbols, old_moves = _load_source_vocabulary(
        old_vocabulary, baselines_dir=baselines_dir, source_vocabulary_path=source_vocabulary_path,
    )
    if len(old_symbols) + 1 != old_table_size:
        raise CheckpointError(
            f"Old vocabulary symbol count ({len(old_symbols)}) does not match tableSize - 1 ({old_table_size - 1})"
        )

    symbols_changed = old_symbols != new_sym_list
    if new_move_list is not None and old_moves is None:
        old_move_id = old_vocabulary.get("criticMoveVocabularyID")
        old_move_count = old_vocabulary.get("criticMoveCount")
        weight_move_count = int(weights[_CRITIC_MOVE_KEY].shape[0]) if _CRITIC_MOVE_KEY in weights else None
        if (
            (new_move_id is not None and old_move_id is not None and old_move_id != new_move_id)
            or (isinstance(old_move_count, int) and old_move_count != len(new_move_list))
            or (weight_move_count is not None and weight_move_count != len(new_move_list))
        ):
            raise CheckpointError(
                "Cannot remap critic move vocabulary: source checkpoint vocabulary is missing critic move symbols"
            )
    moves_changed = (
        new_move_list is not None
        and old_moves is not None
        and old_moves != new_move_list
    )
    if not symbols_changed and not moves_changed:
        report = VocabMigrationReport(
            migrated=False,
            old_table_size=old_table_size,
            new_table_size=new_table_size,
            preserved=len(new_sym_list),
            added=(),
            dropped=(),
            moves_preserved=len(new_move_list) if new_move_list is not None else 0,
        )
        return dict(weights), (dict(optimizer_state) if optimizer_state is not None else None), report

    old_sym_index = {sym: idx for idx, sym in enumerate(old_symbols, start=1)}
    new_sym_set = set(new_sym_list)
    sym_pairs: list[tuple[int, int]] = []
    added_syms: list[str] = []
    for new_idx, sym in enumerate(new_sym_list, start=1):
        old_idx = old_sym_index.get(sym)
        if old_idx is not None:
            sym_pairs.append((old_idx, new_idx))
        else:
            added_syms.append(sym)
    dropped_syms = [sym for sym in old_symbols if sym not in new_sym_set]

    out_weights = dict(weights)
    out_opt = dict(optimizer_state) if optimizer_state is not None else None

    if symbols_changed:
        for key, tensor in list(out_weights.items()):
            if key in _ENTITY_EMBEDDING_KEYS or key.endswith(".entities.embedding.weight"):
                if tensor.ndim != 2 or tensor.shape[0] != old_table_size:
                    raise CheckpointError(
                        f"Expected {key} to have shape ({old_table_size}, D), got {tuple(tensor.shape)}"
                    )
                if expected_weights is not None and key in expected_weights:
                    exp_shape = expected_weights[key].shape
                    if exp_shape != (new_table_size, tensor.shape[1]):
                        raise CheckpointError(
                            f"Target model {key} shape {tuple(exp_shape)} != ({new_table_size}, {tensor.shape[1]})"
                        )
                out_weights[key] = _remap_2d_rows(
                    tensor, new_rows=new_table_size, index_pairs=sym_pairs, copy_row_zero=True,
                )
                if out_opt is not None:
                    for slot in ("exp_avg", "exp_avg_sq"):
                        opt_key = f"adamw.{key}.{slot}"
                        if opt_key in out_opt:
                            out_opt[opt_key] = _remap_2d_rows(
                                out_opt[opt_key], new_rows=new_table_size, index_pairs=sym_pairs, copy_row_zero=True,
                            )
                    ema_key = f"scene_encoder_ema.{key}"
                    if ema_key in out_opt:
                        ema_src = out_opt[ema_key]
                        if ema_src.ndim != 2 or ema_src.shape[0] != old_table_size:
                            raise CheckpointError(
                                f"Expected {ema_key} to have shape ({old_table_size}, D), got {tuple(ema_src.shape)}"
                            )
                        out_opt[ema_key] = _remap_2d_rows(
                            ema_src, new_rows=new_table_size, index_pairs=sym_pairs, copy_row_zero=True,
                        )

    moves_preserved = len(new_move_list) if new_move_list is not None else 0
    moves_added: list[str] = []
    moves_dropped: list[str] = []
    if moves_changed and old_moves is not None and new_move_list is not None:
        old_move_index = {m: idx for idx, m in enumerate(old_moves)}
        new_move_set = set(new_move_list)
        move_pairs: list[tuple[int, int]] = []
        for new_idx, mv in enumerate(new_move_list):
            old_idx = old_move_index.get(mv)
            if old_idx is not None:
                move_pairs.append((old_idx, new_idx))
            else:
                moves_added.append(mv)
        moves_dropped = [mv for mv in old_moves if mv not in new_move_set]
        moves_preserved = len(move_pairs)
        if _CRITIC_MOVE_KEY in out_weights:
            src_mv = out_weights[_CRITIC_MOVE_KEY]
            if src_mv.ndim != 2 or src_mv.shape[0] != len(old_moves):
                raise CheckpointError(
                    f"Expected {_CRITIC_MOVE_KEY} to have {len(old_moves)} rows, got {tuple(src_mv.shape)}"
                )
            out_weights[_CRITIC_MOVE_KEY] = _remap_2d_rows(
                src_mv, new_rows=len(new_move_list), index_pairs=move_pairs, copy_row_zero=False,
            )
            if out_opt is not None:
                for slot in ("exp_avg", "exp_avg_sq"):
                    opt_key = f"adamw.{_CRITIC_MOVE_KEY}.{slot}"
                    if opt_key in out_opt:
                        out_opt[opt_key] = _remap_2d_rows(
                            out_opt[opt_key], new_rows=len(new_move_list), index_pairs=move_pairs, copy_row_zero=False,
                        )

    report = VocabMigrationReport(
        migrated=True,
        old_table_size=old_table_size,
        new_table_size=new_table_size,
        preserved=len(sym_pairs),
        added=tuple(added_syms),
        dropped=tuple(dropped_syms),
        moves_preserved=moves_preserved,
        moves_added=tuple(moves_added),
        moves_dropped=tuple(moves_dropped),
    )
    return out_weights, out_opt, report


class CheckpointError(ValueError):
    """Checkpoint metadata, compatibility, or tensor loading failed."""


class CheckpointExistsError(CheckpointError):
    """The requested round already has an entry."""


class ExperimentLockedError(CheckpointError):
    """Another trainer is operating on the experiment."""


class ExperimentLock:
    """Keep one trainer in control from startup through shutdown."""

    def __init__(self, experiment_directory: Path) -> None:
        self.directory = experiment_directory
        self._descriptor: int | None = None

    def __enter__(self) -> Self:
        if self._descriptor is not None:
            raise RuntimeError("The experiment lock is already held by this context")
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "train.lock"
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise CheckpointError(f"Experiment lock is not a regular file: {path}")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ExperimentLockedError(f"Another trainer holds the experiment lock: {path}") from error
        except BaseException:
            os.close(descriptor)
            raise
        self._descriptor = descriptor
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    directory: Path
    completed_rounds: int
    model_configuration: JSONObject
    vocabulary: JSONObject
    optimizer_configuration: JSONObject
    optimizer_updates: int
    curriculum_state: JSONObject | None = None
    online_policy_id: str | None = None
    evaluated_round: int = 0
    evaluation_receipts: JSONObject | None = None
    act_clear_rates: JSONObject | None = None
    adaptive_entropy_state: JSONObject | None = None
    adaptive_schedule_state: JSONObject | None = None
    format: str = _FORMAT


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    metadata: CheckpointMetadata
    weights: dict[str, Tensor]
    optimizer_state: dict[str, Tensor]


def round_directory(checkpoints_directory: Path, completed_rounds: int) -> Path:
    if type(completed_rounds) is not int or completed_rounds < 0:
        raise CheckpointError("Checkpoint round must be a nonnegative integer")
    return checkpoints_directory / f"round-{completed_rounds}"


_round_directory = round_directory


def _open_regular(path: Path) -> BinaryIO:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise CheckpointError(f"Checkpoint entry is not a regular file: {path}")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _write_arrays(path: Path, arrays: Mapping[str, Tensor]) -> None:
    import torch

    payload = {name: tensor.detach().cpu().contiguous() for name, tensor in arrays.items()}
    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _load_arrays(path: Path) -> dict[str, Tensor]:
    import torch

    try:
        with _open_regular(path) as stream:
            loaded = torch.load(stream, map_location="cpu", weights_only=True)
    except CheckpointError:
        raise
    except Exception as error:
        raise CheckpointError(f"Could not load checkpoint tensors: {path}") from error
    if not isinstance(loaded, dict) or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in loaded.items()
    ):
        raise CheckpointError(f"Invalid checkpoint tensor mapping: {path}")
    return loaded


@contextmanager
def stage_checkpoint(directory: Path) -> Generator[Path]:
    """Commit a new round by a single rename, keeping unfinished copies out of discovery."""
    if os.path.lexists(directory):
        raise CheckpointExistsError(f"Checkpoint already exists: {directory}")
    stage = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=directory.parent))
    try:
        yield stage
        _sync_directory(stage)
        try:
            os.replace(stage, directory)
        except OSError as error:
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise CheckpointExistsError(f"Checkpoint already exists: {directory}") from error
            raise
        _sync_directory(directory.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_checkpoint_compatibility(
    metadata: CheckpointMetadata,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> None:
    """Verify checkpoint format version compatibility."""
    del model_configuration, vocabulary
    if metadata.format != _FORMAT:
        raise CheckpointError(
            f"Checkpoint format mismatch (checkpoint={metadata.format!r}, expected={_FORMAT!r}): {metadata.directory}"
        )


def valid_checkpoint_values(value: Tensor, *, nonnegative: bool = False) -> bool:
    """Check CPU checkpoint values in one reduction without allocating a tensor-sized mask."""
    if not value.is_floating_point() or not value.numel():
        return True
    low, high = value.aminmax()
    minimum = float(low.item())
    return isfinite(minimum) and isfinite(float(high.item())) and (not nonnegative or minimum >= 0)


def verify_checkpoint_tensors(
    tensors: Mapping[str, Tensor], expected: Mapping[str, Tensor], *, prefix: str = "",
) -> None:
    """Check layout and values before PyTorch can copy a partial state or implicitly cast weights."""
    for name, target in expected.items():
        value = tensors.get(name)
        if value is None:
            raise CheckpointError(f"Missing checkpoint tensor {prefix}{name}")
        if value.shape != target.shape or value.dtype != target.dtype:
            raise CheckpointError(
                f"Checkpoint tensor {prefix}{name} has {value.dtype} {tuple(value.shape)}, "
                f"expected {target.dtype} {tuple(target.shape)}"
            )
        if not valid_checkpoint_values(value):
            raise CheckpointError(f"Nonfinite checkpoint tensor {prefix}{name}")
    if extra := tensors.keys() - expected.keys():
        raise CheckpointError(f"Unexpected checkpoint tensor {prefix}{min(extra)}")


def parse_checkpoint_metadata(directory: Path, completed_rounds: int, manifest: JSONValue) -> CheckpointMetadata:
    def malformed() -> CheckpointError:
        return CheckpointError(f"Invalid checkpoint metadata: {directory}")

    if not isinstance(manifest, dict) or not isinstance(fmt := manifest.get("format"), str) or fmt != _FORMAT:
        raise malformed()
    declared_round = manifest.get("completed_rounds")
    model_configuration = manifest.get("model")
    vocabulary = manifest.get("vocabulary")
    optimizer = manifest.get("optimizer")
    if (
        type(declared_round) is not int or declared_round != completed_rounds
        or not isinstance(model_configuration, dict)
        or not isinstance(vocabulary, dict)
        or not isinstance(optimizer, dict)
    ):
        raise malformed()
    optimizer_configuration = optimizer.get("configuration")
    optimizer_updates = optimizer.get("updates")
    if (
        not isinstance(optimizer_configuration, dict)
        or type(optimizer_updates) is not int or optimizer_updates < 0 or (completed_rounds == 0 and optimizer_updates > 0)
    ):
        raise malformed()
    curriculum_state = None
    if "curriculum_state" in manifest:
        curriculum_state = manifest["curriculum_state"]
        if not isinstance(curriculum_state, dict):
            raise malformed()
    online_policy_id = manifest.get("online_policy_id")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise malformed()
    evaluated_round = manifest.get("evaluated_round", 0)
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise malformed()
    receipts = manifest.get("evaluation_receipts")
    if receipts is not None and not isinstance(receipts, dict):
        raise malformed()
    _validate_receipts(receipts, completed_rounds, evaluated_round, online_policy_id)
    act_clear_rates = manifest.get("actClearRates")
    if act_clear_rates is not None and not isinstance(act_clear_rates, dict):
        raise malformed()
    adaptive_entropy_state = manifest.get("adaptiveEntropyState")
    if adaptive_entropy_state is not None and not isinstance(adaptive_entropy_state, dict):
        raise malformed()
    adaptive_schedule_state = manifest.get("adaptiveScheduleState")
    if adaptive_schedule_state is not None and not isinstance(adaptive_schedule_state, dict):
        raise malformed()
    return CheckpointMetadata(
        directory, completed_rounds, model_configuration, vocabulary,
        optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round, receipts,
        act_clear_rates=act_clear_rates, adaptive_entropy_state=adaptive_entropy_state,
        adaptive_schedule_state=adaptive_schedule_state, format=fmt,
    )


def _manifest(metadata: CheckpointMetadata) -> JSONObject:
    manifest: JSONObject = {
        "format": _FORMAT,
        "completed_rounds": metadata.completed_rounds,
        "model": metadata.model_configuration,
        "vocabulary": metadata.vocabulary,
        "optimizer": {
            "configuration": metadata.optimizer_configuration,
            "updates": metadata.optimizer_updates,
        },
    }
    if metadata.curriculum_state is not None:
        manifest["curriculum_state"] = metadata.curriculum_state
    if metadata.online_policy_id is not None:
        manifest["online_policy_id"] = metadata.online_policy_id
    if metadata.evaluated_round > 0:
        manifest["evaluated_round"] = metadata.evaluated_round
    if metadata.evaluation_receipts is not None:
        manifest["evaluation_receipts"] = metadata.evaluation_receipts
    if metadata.act_clear_rates is not None:
        manifest["actClearRates"] = metadata.act_clear_rates
    if metadata.adaptive_entropy_state is not None:
        manifest["adaptiveEntropyState"] = metadata.adaptive_entropy_state
    if metadata.adaptive_schedule_state is not None:
        manifest["adaptiveScheduleState"] = metadata.adaptive_schedule_state
    return manifest


def _validate_receipts(
    receipts: JSONObject | None, completed: int, evaluated: int, policy_id: str | None,
) -> None:
    if receipts is None:
        return
    if evaluated == completed or policy_id is None or not receipts:
        raise CheckpointError("Only a pending policy evaluation can carry receipts")
    for report in receipts.values():
        if (not isinstance(report, dict) or report.get("status") != "completed"
                or report.get("policy_id") != policy_id or report.get("round") != completed):
            raise CheckpointError("Evaluation receipt does not match the checkpoint policy and round")


def _validate_progress(completed_rounds: int, curriculum_state: JSONObject | None, evaluated_round: int) -> None:
    if curriculum_state is not None and not isinstance(curriculum_state, dict):
        raise CheckpointError("Checkpoint curriculum state must be an object")
    if type(evaluated_round) is not int or not 0 <= evaluated_round <= completed_rounds:
        raise CheckpointError("Checkpoint evaluated round must be between zero and the completed round")


def verify_checkpoint_progress_update(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    """Only evaluation and curriculum may change for a published policy and round."""
    if (
        previous.completed_rounds != updated.completed_rounds
        or previous.online_policy_id is None or previous.online_policy_id != updated.online_policy_id
        or type(updated.optimizer_updates) is not int or previous.optimizer_updates != updated.optimizer_updates
    ):
        raise CheckpointError(f"Checkpoint round, policy ID or optimizer updates mismatch: {previous.directory}")
    verify_checkpoint_compatibility(
        previous, model_configuration=updated.model_configuration, vocabulary=updated.vocabulary,
    )
    if previous.optimizer_configuration != updated.optimizer_configuration:
        raise CheckpointError(f"Checkpoint optimizer configuration mismatch: {previous.directory}")
    _validate_progress(updated.completed_rounds, updated.curriculum_state, updated.evaluated_round)
    _validate_receipts(
        updated.evaluation_receipts, updated.completed_rounds, updated.evaluated_round, updated.online_policy_id,
    )
    if updated.evaluated_round < previous.evaluated_round:
        raise CheckpointError(f"Checkpoint evaluated round cannot go backwards: {previous.directory}")


def publish_progress(previous: CheckpointMetadata, updated: CheckpointMetadata) -> None:
    verify_checkpoint_progress_update(previous, updated)
    if not all((previous.directory / name).is_file(follow_symlinks=False) for name in (_WEIGHTS, _OPTIMIZER)):
        raise CheckpointError(f"Missing checkpoint tensors: {previous.directory}")
    write_json(previous.directory / _MANIFEST, _manifest(updated), durable=True, overwrite=True, sort_keys=True)


def update_checkpoint_progress(
    checkpoints_directory: Path, completed_rounds: int, *,
    online_policy_id: str, optimizer_updates: int, curriculum_state: JSONObject | None, evaluated_round: int,
    evaluation_receipts: JSONObject | None = None,
    act_clear_rates: JSONObject | None = None,
    adaptive_entropy_state: JSONObject | None = None,
    adaptive_schedule_state: JSONObject | None = None,
) -> CheckpointMetadata:
    """Commit evaluation and curriculum under the experiment lock without rewriting tensors."""
    previous = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    updated = replace(
        previous, online_policy_id=online_policy_id, optimizer_updates=optimizer_updates,
        curriculum_state=curriculum_state, evaluated_round=evaluated_round, evaluation_receipts=evaluation_receipts,
        act_clear_rates=act_clear_rates if act_clear_rates is not None else previous.act_clear_rates,
        adaptive_entropy_state=(
            adaptive_entropy_state if adaptive_entropy_state is not None else previous.adaptive_entropy_state
        ),
        adaptive_schedule_state=(
            adaptive_schedule_state if adaptive_schedule_state is not None else previous.adaptive_schedule_state
        ),
    )
    publish_progress(previous, updated)
    return updated


def save_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject,
    vocabulary: JSONObject,
    optimizer_configuration: JSONObject,
    weights: Mapping[str, Tensor],
    optimizer_state: Mapping[str, Tensor],
    optimizer_updates: int = 0,
    curriculum_state: JSONObject | None = None,
    online_policy_id: str | None = None,
    evaluated_round: int = 0,
    evaluation_receipts: JSONObject | None = None,
    act_clear_rates: JSONObject | None = None,
    adaptive_entropy_state: JSONObject | None = None,
    adaptive_schedule_state: JSONObject | None = None,
) -> CheckpointMetadata:
    """Atomically publish one round directory (tensors first, manifest last) under the experiment lock."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    if not isinstance(model_configuration, dict) or not isinstance(vocabulary, dict):
        raise CheckpointError("Checkpoint model configuration and vocabulary must be objects")
    if not isinstance(optimizer_configuration, dict):
        raise CheckpointError("Checkpoint optimizer configuration must be an object")
    if type(optimizer_updates) is not int or optimizer_updates < 0 or (completed_rounds == 0 and optimizer_updates > 0):
        raise CheckpointError("Checkpoint optimizer updates must be a non-negative integer (and zero at round 0)")
    if online_policy_id is not None and (not isinstance(online_policy_id, str) or not online_policy_id):
        raise CheckpointError("Invalid online policy identifier")
    _validate_progress(completed_rounds, curriculum_state, evaluated_round)
    _validate_receipts(evaluation_receipts, completed_rounds, evaluated_round, online_policy_id)
    metadata = CheckpointMetadata(
        directory, completed_rounds, model_configuration, vocabulary,
        optimizer_configuration, optimizer_updates, curriculum_state, online_policy_id, evaluated_round, evaluation_receipts,
        act_clear_rates=act_clear_rates, adaptive_entropy_state=adaptive_entropy_state,
        adaptive_schedule_state=adaptive_schedule_state,
    )
    checkpoints_directory.mkdir(parents=True, exist_ok=True)
    with stage_checkpoint(directory) as stage:
        _write_arrays(stage / _WEIGHTS, weights)
        _write_arrays(stage / _OPTIMIZER, optimizer_state)
        write_json(stage / _MANIFEST, _manifest(metadata), durable=True, overwrite=True, sort_keys=True)
    return metadata


def read_checkpoint_metadata(checkpoints_directory: Path, completed_rounds: int) -> CheckpointMetadata:
    """Read and validate the manifest without opening PyTorch or the tensor files."""
    directory = _round_directory(checkpoints_directory, completed_rounds)
    try:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise CheckpointError(f"Checkpoint is not a directory: {directory}")
        with _open_regular(directory / _MANIFEST) as stream:
            manifest = load_json(stream.read())
    except (OSError, ValueError) as error:
        raise CheckpointError(f"Could not read checkpoint manifest: {directory}") from error
    return parse_checkpoint_metadata(directory, completed_rounds, manifest)


def load_checkpoint_tensors(metadata: CheckpointMetadata) -> LoadedCheckpoint:
    """Load tensors using already validated checkpoint metadata."""
    return LoadedCheckpoint(
        metadata,
        _load_arrays(metadata.directory / _WEIGHTS),
        _load_arrays(metadata.directory / _OPTIMIZER),
    )


def load_checkpoint(
    checkpoints_directory: Path,
    completed_rounds: int,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint:
    metadata = read_checkpoint_metadata(checkpoints_directory, completed_rounds)
    verify_checkpoint_compatibility(
        metadata,
        model_configuration=model_configuration,
        vocabulary=vocabulary,
    )
    return load_checkpoint_tensors(metadata)


def checkpoint_rounds(checkpoints_directory: Path) -> list[int]:
    return [
        int(match[1])
        for entry in checkpoints_directory.iterdir()
        if (match := _ROUND_NAME.fullmatch(entry.name)) is not None and entry.is_dir()
    ]


def prune_checkpoints(checkpoint: CheckpointMetadata, *, keep_rounds: Collection[int] = ()) -> None:
    """Retire earlier checkpoints after durable publication, under the experiment lock."""
    parent = checkpoint.directory.parent
    protected = frozenset(keep_rounds)
    earlier = [
        round_index
        for round_index in checkpoint_rounds(parent)
        if round_index < checkpoint.completed_rounds and round_index not in protected
    ]
    for round_index in earlier:
        shutil.rmtree(_round_directory(parent, round_index))
    if earlier:
        _sync_directory(parent)


def load_latest_checkpoint(
    checkpoints_directory: Path,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
) -> LoadedCheckpoint | None:
    """Recover the latest published round. Abandoned stages are ignored."""
    try:
        rounds = checkpoint_rounds(checkpoints_directory)
    except FileNotFoundError:
        return None
    if not rounds:
        return None
    return load_checkpoint(
        checkpoints_directory,
        max(rounds),
        model_configuration=model_configuration,
        vocabulary=vocabulary,
    )
