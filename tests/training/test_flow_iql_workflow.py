"""Shared fixtures for the single staged MLX workflow."""

from tests.training.test_evaluation_workflow import JournaledGames
from tests.training.test_mlx_workflow_resume import fixture as _fixture

__all__ = ['_fixture', '_JournaledGames']


class _JournaledGames(JournaledGames):
    def __init__(self) -> None:
        super().__init__([])
