"""Model summaries shared by the CLI and the training terminal."""

from pathlib import Path

from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from autospire.config import ModelConfig, read_config
from autospire.json_types import JSONObject, json_object


def model_panel(
    model: JSONObject, parameters: int, *details: RenderableType,
    optimizer: str | None = None, vocabulary_bound: bool = True,
) -> Panel:
    critic = model.get("critic")
    if critic is None:
        critic_label = "Critic off"
    else:
        layers = json_object(critic, "Critic configuration")["layers"]
        critic_label = f"Critic · depth {layers}" if layers else "Critic · pooling"
    parameter_label = "parameters" if vocabulary_bound else "known parameters"
    optimizer_label = f" · {optimizer}" if optimizer is not None else ""
    return Panel(
        Group(
            Text.assemble((f"{parameters:,} {parameter_label}", "bold"),
                          f" · {model['precision']}{optimizer_label}"),
            Text(f"Scene · width {model['width']} · {model['heads']} heads · {model['sceneLayers']}"),
            Text(f"MinGRU · slots {model['historySlots']} · depth {model['historyLayers']}"
                 f" · width {model.get('historyWidth', model['width'])}  |  {critic_label}"),
            *details,
        ),
        title="Model", title_align="left", border_style="blue",
    )


def print_model_info(path: Path, vocabulary_from: Path | None) -> None:
    from autospire.mlx_model.preview import preview_vocabulary_sizes
    from autospire.mlx_model.preview_parameters import parameter_breakdown

    config = ModelConfig.from_json(read_config(path))
    vocabulary_bound = vocabulary_from is not None
    vocabulary_size, critic_move_count = (
        preview_vocabulary_sizes(vocabulary_from, include_critic=config.critic is not None)
        if vocabulary_from is not None else (0, 0)
    )
    counts = parameter_breakdown(config, training=True, vocabulary_size=vocabulary_size,
                                 critic_move_count=critic_move_count)
    total = sum(counts.values())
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
    compression_width, compression_heads = config.compression.dimensions(config.width, config.heads)
    compression = Text(f"Compression · width {compression_width} · {compression_heads} heads"
                       f" · depth {config.compression.layers} · {config.compression.sharing}")
    if vocabulary_bound:
        moves = f" · {critic_move_count:,} enemy moves" if config.critic is not None else ""
        vocabulary = Text(f"Vocabulary · {vocabulary_size:,} entity rows{moves}", style="dim")
    else:
        vocabulary = Text("Add --vocabulary-from CHECKPOINT to include vocabulary-dependent parameters.", style="dim")
    Console().print(model_panel(config.to_json(), total, source, compression, table, vocabulary,
                                vocabulary_bound=vocabulary_bound))
