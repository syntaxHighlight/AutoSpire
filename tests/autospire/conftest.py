import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Thread, current_thread

import pytest


@pytest.fixture(autouse=True)
def _isolate_remote_storage_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent a developer's real .env or shell R2 credentials from leaking into unit tests."""
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    for key in list(os.environ):
        if key.startswith("RCLONE_CONFIG_"):
            monkeypatch.delenv(key, raising=False)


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
