"""Small dense entity policy with HF blocks and prefix-conditioned pointer decisions."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import BertConfig, LlamaConfig, PretrainedConfig, PreTrainedModel
from transformers.models.bert.modeling_bert import BertEncoder
from transformers.models.llama.modeling_llama import LlamaMLP

from autospire.encoding.tensors import (
    DISCRETE_NUMBER_LIMITS,
    IDENTITY_FIELDS,
    IDENTITY_SCHEMA,
    LAYOUTS,
    RATIO_FIELDS,
    RELATION_ROUNDS,
    SCALES,
    EntityBatch,
    EntityEncoder,
    Vocabulary,
)
from autospire.game.actions import ActionSpace
from autospire.game.numbers import SCALAR_BUCKET_BOUNDARIES
from autospire.game.observation import ProtocolError

SYMBOLS = (
    "buy_card",
    "buy_potion",
    "buy_relic",
    "choose_option",
    "discard_potion",
    "end_turn",
    "finish",
    "leave_room",
    "leave_rewards",
    "take_reward",
    "skip_reward",
    "play_card",
    "remove_card",
    "select_bundle",
    "select_card_reward",
    "select_cards",
    "select_map_node",
    "select_reward_alternative",
    "use_potion",
)


def schema_fingerprint() -> str:
    payload = {
        "identity": {"schema": IDENTITY_SCHEMA, "fields": IDENTITY_FIELDS},
        "relations": {"rounds": RELATION_ROUNDS, "message": "mlp-gelu-sum-gru-v2"},
        "action_head": "symbol-classifier-entity-pointer-v3",
        "backbone": "bert-post-ln-swiglu-4x-v1",
        "attention_relations": "per-head-directed-additive-shared-v1",
        "layouts": {k: asdict(v) for k, v in LAYOUTS.items()},
        "scales": SCALES,
        "symbols": SYMBOLS,
        "integers": "int32-sign-digits10-v1",
        "decimals": "dotnet96-sign-digits29-scale28-v1",
        "numeric_embedding": {
            "version": "semantic-buckets-continuous-silu-v1",
            "discrete_limits": DISCRETE_NUMBER_LIMITS,
            "scalar_boundaries": SCALAR_BUCKET_BOUNDARIES,
            "ratios": RATIO_FIELDS,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class PolicyConfig(PretrainedConfig):  # type: ignore[no-untyped-call]
    model_type = "autospire"

    def __init__(
        self,
        vocabulary: Vocabulary | dict[str, Any] | None = None,
        dimension: int = 64,
        encoder_layers: int = 2,
        decoder_layers: int = 1,
        heads: int = 4,
        max_entities: int = 4096,
        max_action_tokens: int = 512,
        tensor_schema: str | None = None,
        identity_embedding_dim: int = 8,
        category_embedding_dim: int = 8,
        number_embedding_dim: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if (
            dimension <= 0
            or heads <= 0
            or dimension % heads
            or min(encoder_layers, decoder_layers) < 1
        ):
            raise ProtocolError("invalid policy dimensions")
        if max_entities < 1 or max_action_tokens < 2:
            raise ProtocolError("invalid policy resource limits")
        if any(type(width) is not int or width < 1 for width in (
            identity_embedding_dim, category_embedding_dim, number_embedding_dim,
        )):
            raise ProtocolError("embedding dimensions must be positive integers")
        if tensor_schema is not None and tensor_schema != schema_fingerprint():
            raise ProtocolError("incompatible tensor schema")
        self.vocabulary = (
            asdict(vocabulary)
            if isinstance(vocabulary, Vocabulary)
            else vocabulary or asdict(Vocabulary({}, ()))
        )
        self.dimension = dimension
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.heads = heads
        self.max_entities = max_entities
        self.max_action_tokens = max_action_tokens
        self.identity_embedding_dim = identity_embedding_dim
        self.category_embedding_dim = category_embedding_dim
        self.number_embedding_dim = number_embedding_dim
        self.tensor_schema = schema_fingerprint()

    def to_diff_dict(self) -> dict[str, Any]:
        data = super().to_diff_dict()
        data["tensor_schema"] = self.tensor_schema
        return data


@dataclass(frozen=True)
class PolicyMemory:
    hidden: Tensor
    mask: Tensor
    references: tuple[tuple[str, ...], ...]

    def select(self, indices: Sequence[int]) -> "PolicyMemory":
        tensor = torch.tensor(indices, device=self.hidden.device)
        return PolicyMemory(
            self.hidden.index_select(0, tensor),
            self.mask.index_select(0, tensor),
            tuple(self.references[i] for i in indices),
        )


@dataclass(frozen=True)
class ActionScores:
    logits: Tensor
    tokens: tuple[tuple[str, ...], ...]


class RelationAttentionBias(nn.Module):
    """Graphormer-style per-head edge bias, with distinct reading directions.

    For source -> target, [target, source] reads the incoming edge and
    [source, target] reads its inverse. Parallel relations add, rather than
    overwriting each other. Non-neighbors remain globally visible.
    """

    def __init__(self, relations: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.edges = nn.Embedding(max(1, 2 * relations), heads)

    def forward(self, mask: Tensor, relations: Tensor) -> Tensor:
        batch, length = mask.shape
        bias = self.edges.weight.new_zeros((batch * length * length, self.heads))
        if relations.numel():
            b, source, kind, target = relations.unbind(1)
            incoming = (b * length + target) * length + source
            outgoing = (b * length + source) * length + target
            indices = torch.cat((incoming, outgoing))
            values = self.edges(torch.cat((2 * kind, 2 * kind + 1)))
            bias = bias.index_add(0, indices, values)
        bias = bias.reshape(batch, length, length, self.heads).permute(0, 3, 1, 2)
        return bias.masked_fill(~mask[:, None, None, :], torch.finfo(bias.dtype).min)


class PolicyModel(PreTrainedModel):  # type: ignore[no-untyped-call]
    config_class = PolicyConfig
    _supports_sdpa = True

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__(config)
        self.policy_config = config
        raw = config.vocabulary
        if raw.get("protocol") != "autospire-v1" or raw.get("game_build") != "24724944":
            raise ProtocolError("incompatible vocabulary version")
        self.vocabulary = Vocabulary(
            {k: tuple(v) for k, v in raw["categories"].items()},
            tuple(raw["relations"]),
            raw["protocol"],
            raw["game_build"],
            raw.get("catalog_fingerprint"),
        )
        self.entities = EntityEncoder(
            self.vocabulary, config.dimension,
            identity_embedding_dim=config.identity_embedding_dim,
            category_embedding_dim=config.category_embedding_dim,
            number_embedding_dim=config.number_embedding_dim,
        )

        def backbone(layers: int, decoder: bool) -> BertEncoder:
            cfg = BertConfig(
                hidden_size=config.dimension,
                num_hidden_layers=layers,
                num_attention_heads=config.heads,
                intermediate_size=4 * config.dimension,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                is_decoder=decoder,
                add_cross_attention=decoder,
                use_cache=False,
            )
            cfg._attn_implementation = "sdpa"
            # Use the transformer stack directly: no BERT word or position embeddings.
            stack = BertEncoder(cfg)  # type: ignore[no-untyped-call]
            # Reuse HF's SwiGLU implementation and BERT's residual/LayerNorm.
            # BertOutput receives the unexpanded state and applies the whole FFN.
            mlp_config = LlamaConfig(
                hidden_size=config.dimension, intermediate_size=4 * config.dimension,
                num_attention_heads=config.heads, num_key_value_heads=config.heads,
                hidden_act="silu", mlp_bias=False,
            )
            for layer in stack.layer:
                layer.intermediate = nn.Identity()
                cast(Any, layer).output.dense = LlamaMLP(mlp_config)  # type: ignore[no-untyped-call]
            return stack

        self.encoder = backbone(config.encoder_layers, False)
        self.decoder = backbone(config.decoder_layers, True)
        self.relation_bias = RelationAttentionBias(len(self.vocabulary.relations), config.heads)
        self.symbols = nn.Embedding(len(SYMBOLS) + 1, config.dimension)  # last = BOS
        self.positions = nn.Embedding(config.max_action_tokens, config.dimension)
        self.pointer_query = nn.Linear(config.dimension, config.dimension, bias=False)
        self.pointer_key = nn.Linear(config.dimension, config.dimension, bias=False)
        self.symbol_head = nn.Linear(config.dimension, len(SYMBOLS))
        self.post_init()  # type: ignore[no-untyped-call]
        # Begin with unbiased global attention; relation parameters learn from CE.
        nn.init.zeros_(self.relation_bias.edges.weight)

    def compile_backbones(self, backend: str = "inductor") -> None:
        """Compile tensor-only stacks in place, preserving state_dict names.

        Compilation is lazy and errors are not suppressed. The action protocol,
        entity assembly remain outside the compiled stacks.
        """
        self.encoder.compile(backend=backend, dynamic=True)
        self.decoder.compile(backend=backend, dynamic=True)

    def encode(self, batch: EntityBatch) -> PolicyMemory:
        if batch.vocabulary_fingerprint != self.vocabulary.fingerprint():
            raise ProtocolError("batch vocabulary mismatch")
        if batch.mask.shape[1] > self.policy_config.max_entities:
            raise ProtocolError("entity resource limit exceeded")
        if any(not refs for refs in batch.references):
            raise ProtocolError("empty observation")
        batch = batch.to(self.device)
        embedded = self.entities(batch)
        mask = self.relation_bias(batch.mask, batch.relations).to(embedded.dtype)
        hidden = self.encoder(embedded, attention_mask=mask, use_cache=False).last_hidden_state
        hidden = hidden * batch.mask.unsqueeze(-1)
        return PolicyMemory(hidden, batch.mask, batch.references)

    def score(
        self,
        memory: PolicyMemory,
        prefixes: Sequence[tuple[str, ...]],
        spaces: Sequence[ActionSpace],
    ) -> ActionScores:
        if len(prefixes) != len(memory.references) or len(spaces) != len(prefixes) or not prefixes:
            raise ProtocolError("action batch size mismatch")
        options = tuple(
            space.options(prefix) for space, prefix in zip(spaces, prefixes, strict=True)
        )
        if any(not choices for choices in options):
            raise ProtocolError("cannot score a completed action")
        length = max(map(len, prefixes)) + 1
        if length > self.policy_config.max_action_tokens:
            raise ProtocolError("action prefix resource limit exceeded")
        rows = []
        sizes = []
        for b, prefix in enumerate(prefixes):
            items = [len(SYMBOLS)]
            for token in prefix:
                if token in SYMBOLS:
                    items.append(SYMBOLS.index(token))
                elif token in memory.references[b]:
                    items.append(len(SYMBOLS) + 1 + memory.references[b].index(token))
                else:
                    raise ProtocolError("unknown action reference")
            sizes.append(len(items))
            rows.append(items + [len(SYMBOLS)] * (length - len(items)))
        bank = torch.cat(
            (self.symbols.weight[None].expand(len(prefixes), -1, -1), memory.hidden), dim=1
        )
        indices = torch.tensor(rows, device=self.device)
        embedded = bank.gather(1, indices[..., None].expand(-1, -1, self.policy_config.dimension))
        embedded = embedded + self.positions(torch.arange(length, device=self.device))
        sizes_tensor = torch.tensor(sizes, device=self.device)
        valid = torch.arange(length, device=self.device)[None, :] < sizes_tensor[:, None]
        causal = torch.ones((length, length), device=self.device, dtype=torch.bool).tril()
        mask = torch.zeros((len(prefixes), 1, length, length), device=self.device)
        mask = mask.masked_fill(
            ~(causal[None, None] & valid[:, None, None]), torch.finfo(embedded.dtype).min
        )
        cross_mask = torch.zeros((len(prefixes), 1, 1, memory.mask.shape[1]), device=self.device)
        cross_mask = cross_mask.masked_fill(
            ~memory.mask[:, None, None], torch.finfo(embedded.dtype).min
        )
        decoded = self.decoder(
            embedded,
            attention_mask=mask,
            encoder_hidden_states=memory.hidden,
            encoder_attention_mask=cross_mask,
            use_cache=False,
        ).last_hidden_state
        query = decoded[torch.arange(len(prefixes), device=self.device), sizes_tensor - 1]
        entity_logits = torch.einsum(
            "bd,bnd->bn", self.pointer_query(query), self.pointer_key(memory.hidden)
        ) / math.sqrt(self.policy_config.dimension)
        # Symbols (including finish) and entities still compete in one legal softmax.
        candidate_logits = torch.cat((self.symbol_head(query), entity_logits), dim=1)
        score_indices = []
        score_masks = []
        width = max(map(len, options))
        for b, tokens in enumerate(options):
            row = []
            for token in tokens:
                if token in SYMBOLS:
                    row.append(SYMBOLS.index(token))
                elif token in memory.references[b]:
                    row.append(len(SYMBOLS) + memory.references[b].index(token))
                else:
                    raise ProtocolError("legal option lacks an encoded entity")
            score_indices.append(row + [0] * (width - len(row)))
            score_masks.append([True] * len(row) + [False] * (width - len(row)))
        logits = candidate_logits.gather(
            1, torch.tensor(score_indices, device=self.device)
        )
        logits = logits.masked_fill(~torch.tensor(score_masks, device=self.device), -math.inf)
        return ActionScores(logits, options)

    def loss(
        self,
        memory: PolicyMemory,
        spaces: Sequence[ActionSpace],
        actions: Sequence[tuple[str, ...]],
    ) -> Tensor:
        if len(actions) != len(spaces) or len(actions) != len(memory.references) or not actions:
            raise ProtocolError("training batch size mismatch")
        for space, action in zip(spaces, actions, strict=True):
            space.command(action, revision=space.revision)
        losses = []
        for step in range(max(map(len, actions))):
            active = [i for i, action in enumerate(actions) if step < len(action)]
            scores = self.score(
                memory.select(active),
                [actions[i][:step] for i in active],
                [spaces[i] for i in active],
            )
            targets = torch.tensor(
                [scores.tokens[b].index(actions[i][step]) for b, i in enumerate(active)],
                device=self.device,
            )
            losses.append(F.cross_entropy(scores.logits, targets, reduction="sum"))
        return torch.stack(losses).sum() / sum(map(len, actions))

    @torch.no_grad()
    def act(self, memory: PolicyMemory, spaces: Sequence[ActionSpace]) -> list[tuple[str, ...]]:
        if len(spaces) != len(memory.references):
            raise ProtocolError("inference batch size mismatch")
        prefixes: list[tuple[str, ...]] = [() for _ in spaces]
        for _ in range(self.policy_config.max_action_tokens):
            active = [i for i, space in enumerate(spaces) if space.options(prefixes[i])]
            if not active:
                return prefixes
            scores = self.score(
                memory.select(active), [prefixes[i] for i in active], [spaces[i] for i in active]
            )
            choices = scores.logits.argmax(-1).tolist()
            for b, i in enumerate(active):
                prefixes[i] += (scores.tokens[b][choices[b]],)
        raise ProtocolError("action decoding resource limit exceeded")
