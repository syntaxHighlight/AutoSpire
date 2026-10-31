"""Identity and dimensions of the single query/alternating/GDN/Flow MLX model."""

from dataclasses import dataclass

MODEL_VERSION = 'query-scene-contextual-entities-mlx-v6'


@dataclass(frozen=True)
class MLXPolicyConfig:
    dimension: int = 192
    scene_heads: int = 8
    summary_queries: int = 4
    query_layers: int = 4
    scene_repeats: int = 2
    trace_dimension: int = 768
    trace_layers: int = 1
    trace_loops: int = 4
    flow_dimension: int = 192
    flow_heads: int = 8
    flow_layers: int = 2
    flow_steps: int = 8
    flow_beam_width: int = 32
    max_decisions: int = 32768

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError('MLX model dimensions and budgets must be positive integers')
        if self.dimension % self.scene_heads or self.flow_dimension % self.flow_heads:
            raise ValueError('MLX attention widths must be divisible by heads')
