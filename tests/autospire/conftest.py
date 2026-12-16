from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Thread, current_thread

import pytest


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
