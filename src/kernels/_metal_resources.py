"""Metal source files installed with the Python kernel package."""

from importlib.resources import files


def metal_source(name: str) -> str:
    return files("kernels").joinpath("metal", name).read_text(encoding="utf-8")


SCENE_MMA_HEADER = metal_source("Common.h")
