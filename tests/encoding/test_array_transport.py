"""Lossless CPU transport is independent of the learned array framework."""

import json
from pathlib import Path

import numpy as np

from encoding.arrays import ArrayNumber, ArraySceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import ObservationAdapter


def test_native_scene_produces_numpy_exact_cpu_columns() -> None:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    scene = SceneInputAdapter().encode(observation)
    vocabulary = Vocabulary.from_observations([observation])
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    assert isinstance(arrays.relations, np.ndarray)
    assert arrays.relations.dtype == np.int64
    assert arrays.relations.flags.c_contiguous
    hp = arrays.groups['player'].numbers['hp']
    assert isinstance(hp, ArrayNumber)
    assert hp.values.dtype == np.int32
    assert hp.status.dtype == np.uint8
