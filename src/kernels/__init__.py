"""MLX numerical kernels independent of game encoding and policy routing.

Import operators from their defining modules. Arrays and packed segment metadata
are caller-owned; Metal specializations and their VJPs retain module-local lifetime.
"""
