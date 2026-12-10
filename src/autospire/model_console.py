"""Model parameter and structure summaries for the `model-info` CLI command."""

from pathlib import Path

from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from autospire.config import ModelConfig, read_config
from autospire.json_types import JSONObject, json_object


def model_panel(
    model: JSONObject, parameters: int, *details: RenderableType, vocabulary_bound: bool = True,
    active_parameters: int | None = None,
) -> Panel:
    layers = json_object(model["critic"], "Critic configuration")["layers"]
    parameter_label = "parameters" if vocabulary_bound else "known parameters"
    summary_parts: list[str | tuple[str, str]] = [(f"{parameters:,} {parameter_label}", "bold")]
    if active_parameters is not None:
        summary_parts.append(f" ({active_parameters:,} active/char)")
    summary_parts.append(f" · {model['precision']}")
    lines: list[RenderableType] = [
        Text.assemble(*summary_parts),
        Text(f"Scene · width {model['width']} · {model['heads']} heads · {model['sceneLayers']}"),
    ]
    if (raw_experts := model.get("characterExperts")) is not None:
        experts = json_object(raw_experts, "Character experts configuration")
        chars = experts["characters"]
        char_count = len(chars) if isinstance(chars, list) else 0
        lines.append(Text(
            f"Experts · layers {experts['layers']} · shared {experts['sharedWidth']}"
            f" + expert {experts['expertWidth']} × {char_count} chars"
        ))
    lines.append(Text(
        f"MinGRU · slots {model['historySlots']} · depth {model['historyLayers']}"
        f" · width {model.get('historyWidth', model['width'])}  |  Critic · depth {layers}"
    ))
    return Panel(
        Group(*lines, *details),
        title="Model", title_align="left", border_style="blue",
    )


def print_model_info(path: Path, vocabulary_from: Path | None) -> None:
    from autospire.representation.preview import preview_vocabulary_sizes
    from autospire.representation.preview_parameters import parameter_breakdown

    config = ModelConfig.from_json(read_config(path))
    vocabulary_bound = vocabulary_from is not None
    vocabulary_size, critic_move_count = (
        preview_vocabulary_sizes(vocabulary_from, include_critic=True)
        if vocabulary_from is not None else (0, 0)
    )
    counts = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size,
                                 critic_move_count=critic_move_count)
    total = sum(counts.values())
    active_total = (
        sum(parameter_breakdown(
            config, training=True, vocabulary_size=vocabulary_size,
            critic_move_count=critic_move_count, active_only=True,
        ).values())
        if config.character_experts is not None else None
    )
    labels = {
        "embedding": "Entity embeddings", "scene_encoding": "Scene encoding", "history": "MinGRU history",
        "action_slots": "Action slots", "actor_scene": "Actor scene", "action_scoring": "Action scoring",
        "successor_scene": "Successor-only scene", "critic": "Critic",
    }
    table = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    table.add_column("Module")
    table.add_column("Parameters", justify="right")
    table.add_column("Share", justify="right")
    for module, count in counts.items():
        if count:
            table.add_row(labels[module], f"{count:,}", f"{count / total:.2%}")
        elif module == "embedding" and not vocabulary_bound:
            table.add_row(labels[module], "unbound", "—")

    workdir = Path.cwd()
    display_path = path.relative_to(workdir) if path.is_relative_to(workdir) else path
    source = Text(f"Configuration {display_path}", style="dim")
    visibility = Text(f"Visibility · scene-scoped · noncombatMapDepth {config.noncombat_map_depth}"
                      f" · norm {config.embedding_normalization}")
    if vocabulary_bound:
        vocabulary = Text(f"Vocabulary · {vocabulary_size:,} entity rows · {critic_move_count:,} enemy moves",
                          style="dim")
    else:
        vocabulary = Text("Add --vocabulary-from CHECKPOINT to include vocabulary-dependent parameters.", style="dim")
    Console().print(model_panel(config.to_json(), total, source, visibility, table, vocabulary,
                                vocabulary_bound=vocabulary_bound, active_parameters=active_total))
