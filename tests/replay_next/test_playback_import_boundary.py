"""Fresh playback must not load compilation or its search budget machinery."""

import subprocess
import sys


def test_fresh_playback_imports_without_compilation() -> None:
    program = '''
import importlib.abc
import sys

class NoCompilation(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("autospire.replay_next.budget",
                                "autospire.replay_next.compiler",
                                "autospire.replay_next.compilation",
                                "autospire.replay_next.search_state",
                                "autospire.replay_next.search_cache",
                                "autospire.replay_next.search_reuse")):
            raise RuntimeError("forbidden playback import: " + fullname)

sys.meta_path.insert(0, NoCompilation())
from autospire.replay_next.artifacts import replay_package
'''
    result = subprocess.run([sys.executable, '-c', program], capture_output=True,
                            text=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
