"""Cross-vocabulary checkpoint row remapping and AdamW/EMA moment migration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from autospire.json_types import JSONValue

if TYPE_CHECKING:
    from torch import Tensor

_ENTITY_EMBEDDING_KEYS = frozenset({"entities.embedding.weight", "successor_target.entities.embedding.weight"})
_CRITIC_MOVE_KEY = "critic.enemy_move.weight"


class CheckpointError(ValueError):
    """Checkpoint metadata, compatibility, or tensor loading failed."""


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
) -> tuple[list[str], list[str] | None]:
    raw_symbols = old_vocabulary.get("symbols")
    raw_moves = old_vocabulary.get("moves")
    if isinstance(raw_symbols, list) and all(isinstance(s, str) for s in raw_symbols):
        moves = (
            [str(m) for m in raw_moves]
            if isinstance(raw_moves, list) and all(isinstance(m, str) for m in raw_moves)
            else None
        )
        return [str(s) for s in raw_symbols], moves

    old_vocab_id = old_vocabulary.get("recipeVocabularyID")
    old_table_size = old_vocabulary.get("tableSize")
    raise CheckpointError(
        f"Cannot migrate checkpoint vocabulary {old_vocab_id!r} (tableSize={old_table_size}): "
        "checkpoint.json must contain an embedded 'symbols' list"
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

    old_symbols, old_moves = _load_source_vocabulary(old_vocabulary)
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
