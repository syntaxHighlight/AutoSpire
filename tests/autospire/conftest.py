import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread, current_thread

import pytest

from autospire import launcher


@pytest.fixture(autouse=True)
def _isolate_remote_storage_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Prevent a developer's real .env or shell R2 credentials from leaking into unit tests."""
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    for key in list(os.environ):
        if key.startswith("RCLONE_CONFIG_"):
            monkeypatch.delenv(key, raising=False)

    load_dotenv = launcher.load_dotenv

    def load_test_dotenv(path: Path) -> None:
        if path.resolve().is_relative_to(tmp_path_factory.getbasetemp()):
            load_dotenv(path)

    monkeypatch.setattr(launcher, "load_dotenv", load_test_dotenv)


@pytest.fixture
def record_workers(monkeypatch: pytest.MonkeyPatch) -> Callable[[ThreadPoolExecutor], list[Thread]]:
    """Record the worker running each job submitted to a specific pool."""
    def record(executor: ThreadPoolExecutor) -> list[Thread]:
        workers: list[Thread] = []
        submit = executor.submit

        def tracked(work, /, *args, **kwargs):
            def run():
                workers.append(current_thread())
                return work(*args, **kwargs)

            return submit(run)

        monkeypatch.setattr(executor, "submit", tracked)
        return workers

    return record
