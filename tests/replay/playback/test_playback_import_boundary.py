"""Fresh playback must not load compilation or its search budget machinery."""

import subprocess
import sys


def test_fresh_playback_imports_without_compilation() -> None:
    program = '''
import importlib.abc
import sys

class NoCompilation(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("replay.compilation.budget",
                                "replay.compilation.compiler",
                                "replay.compilation",
                                "replay.compilation.search_state",
                                "replay.compilation.search_cache",
                                "replay.compilation.search_reuse")):
            raise RuntimeError("forbidden playback import: " + fullname)

sys.meta_path.insert(0, NoCompilation())
from replay.playback.package import replay_package
'''
    result = subprocess.run([sys.executable, '-c', program], capture_output=True,
                            text=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
