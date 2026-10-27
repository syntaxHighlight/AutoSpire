"""Local experiment tracking with durable identity and best-effort delivery.

Trackio is imported lazily, after its local storage directory is selected. Its
environment-based remote destinations are explicitly disabled. Metrics use a
global update step; separate calls at the same step may add different keys.
Replayed (metric, step) pairs are skipped when resuming an older checkpoint.
System metrics instead use Trackio timestamps and are never update-step deduplicated.
"""

import importlib
import json
import os
import socket
import sys
import tempfile
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable


def read_json(path: Path) -> dict[str, object]:
    """Read optional status, without trusting its JSON shape."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {key: value for key, value in raw.items() if isinstance(key, str)}


def atomic_json(path: Path, values: Mapping[str, object]) -> None:
    """Replace a status snapshot only after the new JSON is fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(values, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class RunStatus:
    """Saved observations of a run, never a claim that a process is alive."""

    def __init__(self, output: Path) -> None:
        self.path = output / "training-status.json"
        self.values = read_json(self.path)

    def update(self, **values: object) -> None:
        self.values.update(values)
        self.values["updated_at"] = datetime.now(UTC).isoformat()
        atomic_json(self.path, self.values)


@runtime_checkable
class TrackioHandle(Protocol):
    id: str

    def log(self, metrics: dict[str, object], step: int | None = None) -> None: ...

    def log_system(self, metrics: dict[str, object]) -> None: ...

    def finish(self) -> None: ...


@runtime_checkable
class TrackioBackend(Protocol):
    def init(self, **kwargs: object) -> object: ...

    def show(self, **kwargs: object) -> object: ...


@runtime_checkable
class TrackioMediaBackend(Protocol):
    def Table(self, *, columns: list[str], data: list[list[object]]) -> object: ...

    def Markdown(self, text: str) -> object: ...


_REMOTE_VARIABLES = (
    "TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_WEBHOOK_URL",
    "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID", "TRACKIO_WRITE_TOKEN",
)


def _local_backend(directory: Path) -> TrackioBackend:
    loaded = sys.modules.get("trackio")
    if loaded is not None:
        current: object = getattr(loaded, "TRACKIO_DIR", None)
        if not isinstance(current, Path) or current.resolve() != directory.resolve():
            raise RuntimeError("Trackio was already imported with a different storage directory")
    os.environ["TRACKIO_DIR"] = str(directory.resolve())
    for key in _REMOTE_VARIABLES:
        os.environ.pop(key, None)
    # Trackio must not inherit a remote destination or create a sharing tunnel.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ.setdefault("TRACKIO_PLOT_ORDER", "train/*,validation/*,evaluation/*,optimization/*,optimizer/*")
    backend = importlib.import_module("trackio")
    if not isinstance(backend, TrackioBackend):
        raise TypeError("installed Trackio does not expose init/show")
    return backend


class TrackingRun:
    """Trackio lifecycle, isolated from training/checkpoint error handling.

    ``config`` holds resolved training configuration and parameter-group counts.
    ``log`` accepts flattened names (train/loss, train/grad_norm,
    evaluation/win_rate, resources/mps_allocated_bytes, etc.). Keep global update
    steps monotonic across epochs. An older checkpoint may replay already logged
    steps; identical metric keys at those steps are deliberately not rewritten.
    """

    def __init__(self, output: Path, *, enabled: bool = True, project: str = "autospire",
                 name: str | None = None, directory: Path | str | None = None,
                 config: Mapping[str, object] | None = None, resume: bool = False,
                 warning: Callable[[str], None] | None = None,
                 backend: TrackioBackend | None = None) -> None:
        self.path = output / "tracking-state.json"
        self.directory = Path(directory) if directory is not None else output / "trackio"
        self.project = project
        self.name = name or output.name
        self.enabled = enabled
        self.error: str | None = None
        self._warning = warning
        self._backend: TrackioBackend | None = None
        self._run: TrackioHandle | None = None
        self._initialized = False
        self._state = read_json(self.path) if resume else {}
        self._steps: dict[str, int] = {}
        saved_steps = self._state.get("metric_steps", {})
        if isinstance(saved_steps, dict):
            self._steps = {key: value for key, value in saved_steps.items()
                           if isinstance(key, str) and isinstance(value, int)
                           and not isinstance(value, bool)}
        saved_id = self._state.get("run_id")
        self.run_id = saved_id if isinstance(saved_id, str) else None
        saved_name = self._state.get("backend_name")
        self.backend_name = (saved_name if isinstance(saved_name, str)
                             else f"{self.name}-{uuid.uuid4().hex[:12]}")
        if not enabled:
            return
        try:
            if self.path.exists() and not resume:
                raise ValueError("tracking state already exists; resume the run or use a new output")
            if self._state and (self._state.get("project") != project or
                                self._state.get("directory") != str(self.directory.resolve())):
                raise ValueError("tracking project/directory changed during resume")
            backend = backend or _local_backend(self.directory)
            self._backend = backend
            run = backend.init(project=project, name=self.backend_name, config=dict(config or {}),
                               resume="must" if self.run_id else "allow", space_id=None,
                               server_url=None, embed=False, auto_log_gpu=False)
            if not isinstance(run, TrackioHandle) or not isinstance(run.id, str):
                raise TypeError("Trackio returned an invalid run handle")
            if self.run_id is not None and self.run_id != run.id:
                run.finish()
                raise ValueError("Trackio resumed a different run_id")
            self._run = run
            self.run_id = run.id
            self._persist("running")
            self._initialized = True
        except Exception as exc:
            # A third-party monitoring backend may raise arbitrary exceptions;
            # never turn an otherwise saved training update into a failed one.
            self._fail("initialization", exc)

    @property
    def last_step(self) -> int:
        return max(self._steps.values(), default=-1)

    def _fail(self, operation: str, exc: Exception) -> None:
        self.error = f"Trackio {operation} failed: {exc}"
        self.enabled = False
        if self._warning is not None:
            self._warning(self.error)
        else:
            warnings.warn(self.error, RuntimeWarning, stacklevel=2)

    def _persist(self, status: str) -> None:
        self._state.update(project=self.project, name=self.name, backend_name=self.backend_name,
                           directory=str(self.directory.resolve()), run_id=self.run_id,
                           metric_steps=self._steps, status=status,
                           updated_at=datetime.now(UTC).isoformat())
        atomic_json(self.path, self._state)

    def log(self, metrics: Mapping[str, object], step: int) -> bool:
        if step < 0:
            raise ValueError("tracking step must be nonnegative")
        if not self.enabled or self._run is None:
            return False
        fresh = {key: value for key, value in metrics.items() if step > self._steps.get(key, -1)}
        if not fresh:
            return False
        try:
            self._run.log(fresh, step=step)
            self._steps.update(dict.fromkeys(fresh, step))
            self._persist("running")
            return True
        except Exception as exc:
            self._fail("logging", exc)
            return False

    def log_system(self, metrics: Mapping[str, object]) -> bool:
        """Record measured performance/progress by time, independently of updates."""
        if not self.enabled or self._run is None or not metrics:
            return False
        try:
            self._run.log_system(dict(metrics))
            return True
        except Exception as exc:
            self._fail("system logging", exc)
            return False

    def _log_media(self, name: str, create: Callable[[TrackioMediaBackend], object],
                   step: int) -> bool:
        if step < 0:
            raise ValueError("tracking step must be nonnegative")
        if not self.enabled or self._run is None or step <= self._steps.get(name, -1):
            return False
        try:
            if not isinstance(self._backend, TrackioMediaBackend):
                raise TypeError("installed Trackio does not expose Table/Markdown")
            content = create(self._backend)
        except Exception as exc:
            self._fail("media construction", exc)
            return False
        return self.log({name: content}, step)

    def log_table(self, name: str, *, columns: Sequence[str],
                  rows: Sequence[Sequence[object]], step: int) -> bool:
        """Construct a native Media & Tables entry only at the backend boundary."""
        return self._log_media(name, lambda backend: backend.Table(
            columns=list(columns), data=[list(row) for row in rows]), step)

    def log_report(self, name: str, markdown: str, *, step: int) -> bool:
        """Construct a native Alerts & Reports entry without importing Trackio upstream."""
        return self._log_media(name, lambda backend: backend.Markdown(markdown), step)

    def finish(self, status: str = "completed") -> None:
        try:
            if self._run is not None:
                self._run.finish()
            if self._initialized:
                self._persist(status)
        except Exception as exc:
            self._fail("finalization", exc)
        finally:
            self.enabled = False
            self._run = None
            self._initialized = False


def dashboard_url(host: str, port: int) -> str:
    """Return a browser address, using loopback for wildcard listeners."""
    if not host or any(character.isspace() for character in host):
        raise ValueError("dashboard host must be nonempty and contain no whitespace")
    address = host.removeprefix("[").removesuffix("]")
    if address == "0.0.0.0":
        address = "127.0.0.1"
    elif address == "::":
        address = "::1"
    if ":" in address:
        address = f"[{address}]"
    return f"http://{address}:{port}"


def launch_dashboard(*, project: str = "autospire", directory: Path | str,
                     host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True,
                     block_thread: bool = True, backend: TrackioBackend | None = None) -> object:
    """Start a dashboard on the configured interface, without a sharing tunnel."""
    if not 1 <= port <= 65535:
        raise ValueError("dashboard port must be between 1 and 65535")
    dashboard_url(host, port)
    backend = backend or _local_backend(Path(directory))
    address = host.removeprefix("[").removesuffix("]")
    return backend.show(project=project, host=address, server_port=port, share=False,
                        open_browser=open_browser, block_thread=block_thread, mcp_server=False)


@runtime_checkable
class DashboardHandle(Protocol):
    def close(self) -> None: ...


def _dashboard_port_available(host: str, port: int) -> bool:
    address = host.removeprefix("[").removesuffix("]")
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((address, port))
        except OSError:
            return False
    return True


@contextmanager
def training_dashboard(*, enabled: bool, directory: Path | str,
                       project: str = "autospire", host: str = "127.0.0.1", port: int = 7860,
                       message: Callable[[str], None],
                       backend: TrackioBackend | None = None) -> Iterator[None]:
    """Own only the nonblocking dashboard started for this training process."""
    if not enabled:
        yield
        return
    if not 1 <= port <= 65535:
        raise ValueError("dashboard port must be between 1 and 65535")
    url = dashboard_url(host, port)
    if not _dashboard_port_available(host, port):
        message(f"Trackio 看板地址 {host}:{port} 不可用，跳过启动；已有服务保持运行。")
        yield
        return
    handle: DashboardHandle | None = None
    try:
        result = launch_dashboard(project=project, directory=directory, host=host, port=port,
                                  open_browser=False, block_thread=False, backend=backend)
        if not isinstance(result, tuple) or not result or not isinstance(result[0], DashboardHandle):
            raise TypeError("Trackio returned an invalid dashboard handle")
        handle = result[0]
        message(f"Trackio 看板：{url}（监听 {host}:{port}，随训练退出关闭）")
    except Exception as exc:
        # Monitoring must not prevent training, including when a port is claimed
        # between our availability check and the third-party server startup.
        message(f"Trackio 看板启动失败，继续训练：{exc}")
    try:
        yield
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception as exc:
                message(f"Trackio 看板关闭失败：{exc}")
