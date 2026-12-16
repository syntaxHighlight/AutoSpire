"""Relay dashboard events over the existing Colab execution stream."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from textwrap import indent

_REPO = Path(__file__).resolve().parents[1]
_ROOT = _REPO / ".local/colab/bench"
_PREFIX = "AUTOSPIRE_EVENT "


def _relay_events(stop, root, sides, prefix):
    """Self-contained code sent to the VM. Only advance past complete lines."""
    import sys
    from pathlib import Path

    offsets = dict.fromkeys(sides, 0)
    markers = (b'"rloo_started"', b'"rloo_round_committed"', b'"rloo_evaluation"', b'"rloo_checkpoint_synced"')
    while True:
        done = stop.wait(2)
        for side in sides:
            path = Path(root) / side / "events.jsonl"
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                stream.seek(offsets[side])
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    offsets[side] += len(line)
                    if any(marker in line for marker in markers):
                        sys.stdout.write(prefix + side + " " + line.decode("utf-8"))
                        sys.stdout.flush()
        if done:
            break


def _sides(mode: str) -> tuple[str, ...]:
    return ("base", "cand") if mode == "ab" else (".",)


def wrap_remote(script: str, run_id: str, mode: str) -> str:
    # train and eval already write the journal events to stdout. Bench only
    # prints human-readable progress, including when comparing older revisions.
    if mode in ("train", "resume", "eval"):
        return script
    root = f"/content/runs/{run_id}"
    return f"""import threading
{inspect.getsource(_relay_events)}
_relay_stop = threading.Event()
_relay_thread = threading.Thread(target=_relay_events, args=(_relay_stop, {root!r}, {_sides(mode)!r}, {_PREFIX!r}), daemon=True)
_relay_thread.start()
try:
{indent(script, '    ')}
finally:
    _relay_stop.set()
    _relay_thread.join()
"""


def _command(directory: Path) -> list[str]:
    return [str(_REPO / ".venv/bin/autospire"), "dashboard", "--dir", str(directory), "--open"]


def dashboard() -> None:
    subprocess.run(_command(_ROOT), check=True)


@contextmanager
def monitor(run_id: str, mode: str) -> Iterator[Callable[[str], bool]]:
    root = _ROOT / run_id

    def receive(line: str) -> bool:
        if mode in ("train", "resume", "eval") and line.startswith("{"):
            side, payload = ".", line
        elif line.startswith(_PREFIX):
            side, _, payload = line[len(_PREFIX):].partition(" ")
        else:
            return False
        if side not in _sides(mode):
            return False
        try:
            event = json.loads(payload)
            if not isinstance(event, dict) or event.get("type") not in (
                "rloo_started", "rloo_round_committed", "rloo_evaluation", "rloo_checkpoint_synced",
            ):
                return False
            directory = root / side
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(payload.rstrip() + "\n")
        except (ValueError, OSError) as exc:
            print(f"[dashboard] Skipped live event: {exc}", file=sys.stderr)
        return True

    server = None
    try:
        server = subprocess.Popen([*_command(root), "--port", "0"])
    except OSError as exc:
        print(f"[dashboard] Cannot start local dashboard: {exc}", file=sys.stderr)
    try:
        yield receive
    finally:
        if server is not None:
            server.terminate()
            server.wait()
