"""PyTorch numerical kernels independent of game encoding and policy routing.

Import operators from their defining modules. Tensors and packed segment metadata
are caller-owned; Metal shader libraries retain module-local lifetime.
"""
