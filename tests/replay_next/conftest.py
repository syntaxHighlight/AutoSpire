"""Small valid native runtime layout for artifact and input-boundary tests."""

from pathlib import Path

import pytest


@pytest.fixture
def runtime_engine(tmp_path: Path) -> Path:
    engine = tmp_path / 'engine'
    from autospire.game.runtime import REQUIRED_RUNTIME_FILES

    # Construct a valid declared build; assertions use independent dependency names.
    names = REQUIRED_RUNTIME_FILES
    for name in names:
        path = engine / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}' if path.suffix == '.json' else 'fixture runtime')
    return engine
