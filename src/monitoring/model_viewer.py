"""Launch the optional Netron viewer on the loopback interface."""

import importlib
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class NetronBackend(Protocol):
    def start(self, file: str, *, address: tuple[str, int], browse: bool) -> object: ...

    def wait(self) -> None: ...

    def stop(self, address: tuple[str, int]) -> None: ...


def netron_backend() -> NetronBackend:
    try:
        backend = importlib.import_module("netron")
    except ModuleNotFoundError as error:
        if error.name != "netron":
            raise
        raise RuntimeError(
            "Netron is optional. Run with `uv run --project . --extra inspect python "
            "-m cli.train --inspect`, or use --inspect --export-only."
        ) from error
    if not isinstance(backend, NetronBackend):
        raise TypeError("installed Netron does not expose start/wait/stop")
    return backend


def launch_model_viewer(path: Path, *, port: int) -> None:
    backend = netron_backend()
    address = ("127.0.0.1", port)
    try:
        backend.start(str(path.resolve()), address=address, browse=True)
        backend.wait()
    finally:
        backend.stop(address)
