"""Local live inference and human-spectator server (`autospire play ...`)."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from autospire.cli.common import _run_directory, add_storage_option

if TYPE_CHECKING:
    from autospire.storage import StorageLocation

_MAX_POST_BYTES = 4 * 1024 * 1024
_REQUEST_TIMEOUT_SECONDS = 15.0

_SPECTATOR_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>AutoSpire Live Spectator</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f1117; color: #e6edf3; margin: 24px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .row { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; }
  button { background: #238636; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
  button.sec { background: #30363d; }
  .bar { background: #21262d; border-radius: 4px; overflow: hidden; height: 18px; margin: 4px 0; }
  .fill { background: #58a6ff; height: 100%; }
  .muted { color: #8b949e; font-size: 13px; }
</style>
</head>
<body>
<h2>AutoSpire Live Spectator</h2>
<div class="card row">
  <button onclick="ctrl({paused: !window._paused})" id="btnPause">Pause</button>
  <button class="sec" onclick="ctrl({step: true})">Single Step</button>
  <label class="muted">Delay (ms): <input id="delay" type="number" value="600" style="width:72px" onchange="ctrl({step_delay_ms: Number(this.value)})" /></label>
  <span id="status" class="muted">Waiting for game...</span>
</div>
<div class="card" id="summary">No decisions yet.</div>
<div class="card" id="topk"></div>
<script>
window._paused = false;
function esc(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function fmtCriticValue(v) {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : '—';
}
async function ctrl(body) {
  await fetch('/control', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  refresh();
}
async function refresh() {
  const r = await fetch('/state');
  const d = await r.json();
  window._paused = !!d.paused;
  document.getElementById('btnPause').textContent = d.paused ? 'Resume' : 'Pause';
  const delayInput = document.getElementById('delay');
  if (document.activeElement !== delayInput) delayInput.value = d.step_delay_ms;
  document.getElementById('status').textContent = d.paused
    ? 'PAUSED'
    : (d.bridge_paused ? ('GAME PAUSED' + (d.bridge_pause_reason ? ': ' + d.bridge_pause_reason : '')) : 'RUNNING');
  if (!d.latest) return;
  const p = d.latest.progress || {};
  const c = d.latest.critic || {};
  document.getElementById('summary').innerHTML =
    `<b>${esc(p.character || '?')}</b> A${esc(p.ascension ?? 0)} · Act ${esc(p.act ?? 1)} Floor ${esc(p.floor ?? 0)} · HP ${esc(p.hp ?? 0)}/${esc(p.max_hp ?? 0)} · Gold ${esc(p.gold ?? 0)}<br>` +
    `<span class="muted">Chosen: <b>${esc(d.latest.action_label)}</b> | Critic value: ${esc(fmtCriticValue(c.value))}</span>`;
  document.getElementById('topk').innerHTML = '<b>Top-K Candidates</b>' + (d.latest.top_k || []).map(it => {
    const pct = Math.max(0, Math.min(100, (Number(it.prob) || 0) * 100)).toFixed(1);
    return `<div>${esc(it.label)} (${pct}%)<div class="bar"><div class="fill" style="width:${pct}%"></div></div></div>`;
  }).join('');
}
setInterval(refresh, 750);
refresh();
</script>
</body>
</html>"""


def score_public_frame(
    model: Any, frame: Any, character: str | None, *, ext: Any = None
) -> tuple[list[float], float | None]:
    """Run real SamplingPolicy inference on an encoded PyFrame."""
    import torch

    from autospire.engine.native_frame import BorrowedFrame

    decision = frame if hasattr(frame, "routes") else BorrowedFrame(frame, owner=None, ext=ext).decision("live")
    with torch.inference_mode():
        prepared = model.prepare_decision(decision, character=character)
        (decision_out,) = model.decisions((prepared,), online=True)
        logits = decision_out.root_log_probs.detach().float().cpu().tolist()
    return [float(x) for x in logits], None


class LivePlayController:
    """Thread-safe inference and spectator control state for `autospire play`."""

    def __init__(
        self,
        ext: Any,
        vocab: Any,
        decide_fn: Any,
        *,
        greedy: bool = True,
        temperature: float = 1.0,
        step_delay_ms: int = 600,
        paused: bool = False,
    ) -> None:
        self._ext = ext
        self._vocab = vocab
        self._decide_fn = decide_fn
        self._lock = threading.Lock()
        self.greedy = greedy
        self.temperature = max(1e-4, float(temperature))
        self.step_delay_ms = max(0, int(step_delay_ms))
        self.paused = bool(paused)
        self._pause_generation = 1 if self.paused else 0
        self._step_tokens = 0
        self._next_step_id = 0
        self._outstanding_step_ids: dict[str, int] = {}
        self.bridge_paused = False
        self.bridge_pause_reason: str | None = None
        self.latest: dict[str, Any] | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=64)

    def _record_outstanding_step_unlocked(self, step_id: str, generation: int) -> None:
        self._outstanding_step_ids[step_id] = generation
        while len(self._outstanding_step_ids) > 64:
            oldest = next(iter(self._outstanding_step_ids))
            del self._outstanding_step_ids[oldest]

    def control(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "paused" in payload:
                next_paused = bool(payload["paused"])
                if next_paused != self.paused:
                    self.paused = next_paused
                    self._pause_generation += 1
                    self._step_tokens = 0
                    self._outstanding_step_ids.clear()
            if "step_delay_ms" in payload:
                self.step_delay_ms = max(0, int(payload["step_delay_ms"]))
            if "greedy" in payload:
                self.greedy = bool(payload["greedy"])
            if payload.get("step") and self.paused:
                self._step_tokens += 1
            refund_id = payload.get("refund_step_id")
            if isinstance(refund_id, str) and refund_id in self._outstanding_step_ids:
                gen = self._outstanding_step_ids.pop(refund_id)
                if self.paused and gen == self._pause_generation:
                    self._step_tokens += 1
            return self._status_unlocked()

    def _status_unlocked(self) -> dict[str, Any]:
        return {
            "paused": self.paused,
            "pause_generation": self._pause_generation,
            "bridge_paused": self.bridge_paused,
            "bridge_pause_reason": self.bridge_pause_reason,
            "step_delay_ms": self.step_delay_ms,
            "greedy": self.greedy,
            "pending_step_tokens": self._step_tokens,
            "latest": self.latest,
            "history_count": len(self.history),
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def decide(self, public_state: dict[str, Any]) -> dict[str, Any]:
        used_step_token = False
        token_generation = 0
        bridge_paused = public_state.get("paused") is True
        pause_reason = public_state.get("pause_reason") if isinstance(public_state.get("pause_reason"), str) else None
        with self._lock:
            delay_ms = self.step_delay_ms
            if bridge_paused:
                self.bridge_paused = True
                self.bridge_pause_reason = pause_reason
                return {
                    "action_index": -1,
                    "action_label": f"PAUSED ({pause_reason})" if pause_reason else "PAUSED",
                    "step_delay_ms": delay_ms,
                    "paused": True,
                    "pause_reason": pause_reason,
                    "execute": False,
                    "step_granted": False,
                    "step_id": None,
                    "top_k": [],
                    "critic": {"value": None},
                    "progress": public_state.get("progress") or {},
                }
            self.bridge_paused = False
            self.bridge_pause_reason = None
            if self.paused and self._step_tokens <= 0:
                return {
                    "action_index": -1,
                    "action_label": "PAUSED",
                    "step_delay_ms": delay_ms,
                    "paused": True,
                    "execute": False,
                    "step_granted": False,
                    "step_id": None,
                    "top_k": [],
                    "critic": {"value": None},
                    "progress": public_state.get("progress") or {},
                }
            if self.paused and self._step_tokens > 0:
                self._step_tokens -= 1
                used_step_token = True
                token_generation = self._pause_generation
            greedy = self.greedy
            temperature = self.temperature

        try:
            candidates = public_state.get("candidates") or []
            if not isinstance(candidates, list) or not candidates:
                raise ValueError("Public state payload contains no legal candidates")

            frame = self._ext.encode_public_frame(self._vocab._raw, json.dumps(public_state, ensure_ascii=False))
            progress = public_state.get("progress") or {}
            character = progress.get("character") if isinstance(progress, dict) else None
            logits, value = self._decide_fn(frame, len(candidates), character)
            import torch

            scores = torch.as_tensor(logits, dtype=torch.float32)[: len(candidates)]
            probs = torch.softmax(scores / temperature, dim=0)
            if greedy:
                chosen = int(torch.argmax(probs).item())
            else:
                chosen = int(torch.multinomial(probs, 1).item())

            order = torch.argsort(probs, descending=True)[: min(5, len(candidates))]
            top_k = [
                {
                    "index": int(i.item()),
                    "label": str(candidates[int(i.item())].get("label", f"action_{int(i.item())}")),
                    "prob": float(probs[int(i.item())].item()),
                }
                for i in order
            ]
            with self._lock:
                same_pause_gen = used_step_token and self.paused and self._pause_generation == token_generation
                if self.paused and not same_pause_gen:
                    return {
                        "action_index": -1,
                        "action_label": "PAUSED",
                        "step_delay_ms": delay_ms,
                        "paused": True,
                        "execute": False,
                        "step_granted": False,
                        "step_id": None,
                        "top_k": [],
                        "critic": {"value": None},
                        "progress": progress,
                    }
                step_id: str | None = None
                step_granted = same_pause_gen
                if step_granted:
                    self._next_step_id += 1
                    step_id = f"step-{self._next_step_id}"
                    self._record_outstanding_step_unlocked(step_id, token_generation)
                result = {
                    "action_index": chosen,
                    "action_label": str(candidates[chosen].get("label", f"action_{chosen}")),
                    "top_k": top_k,
                    "critic": {"value": None if value is None else float(value)},
                    "progress": progress,
                    "paused": self.paused,
                    "execute": True,
                    "step_granted": step_granted,
                    "step_id": step_id,
                    "step_delay_ms": delay_ms,
                    "timestamp": time.time(),
                }
                self.latest = result
                self.history.append(result)
            return result
        except BaseException:
            if used_step_token:
                with self._lock:
                    if self.paused and self._pause_generation == token_generation:
                        self._step_tokens += 1
            raise


def make_play_server(controller: LivePlayController, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    allowed_hosts = {"127.0.0.1", "localhost", "::1", host}

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.request.settimeout(_REQUEST_TIMEOUT_SECONDS)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _origin_allowed(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            parsed = urlparse(origin)
            if parsed.scheme not in ("http", "https") or parsed.hostname not in allowed_hosts:
                return False
            server_port = server.server_port
            if parsed.port is None:
                return (parsed.scheme == "http" and server_port == 80) or (
                    parsed.scheme == "https" and server_port == 443
                )
            return parsed.port == server_port

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                raw = _SPECTATOR_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/state":
                self._send_json(200, controller.status())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._origin_allowed():
                self._send_json(403, {"error": "forbidden origin"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "negative Content-Length"})
                return
            if length > _MAX_POST_BYTES:
                self._send_json(413, {"error": "payload too large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                if self.path == "/decide":
                    self._send_json(200, controller.decide(body))
                    return
                if self.path == "/control":
                    self._send_json(200, controller.control(body))
                    return
                self._send_json(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def resolve_local_play_checkpoint(checkpoint: str, storage: StorageLocation | None) -> Path:
    """Resolve a local play checkpoint root using the same rules as train/resume/eval."""
    from autospire.storage import validate_experiment_name

    if storage is not None:
        if storage.is_remote:
            raise ValueError("resolve_local_play_checkpoint requires local or unset storage")
        assert storage.path is not None
        experiment = validate_experiment_name(checkpoint)
        return storage.path / experiment / "checkpoints"
    ckpt_root = _run_directory("train", checkpoint)
    if (ckpt_root / "checkpoints").is_dir():
        return ckpt_root / "checkpoints"
    return ckpt_root


def _run_play(args: argparse.Namespace) -> int:
    import tempfile
    from contextlib import ExitStack

    import torch

    from autospire.engine.native import load_native_extension
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.storage import S3Backend, parse_storage, validate_experiment_name
    from autospire.training.checkpoint import CheckpointError, select_latest_complete_checkpoint
    from autospire.training.checkpoint_store import restore_remote_checkpoint
    from autospire.training.evaluate import load_sampling_policy

    fork = Path("vendor/spire-sim")
    ext = load_native_extension(fork)

    loc = parse_storage(args.storage)
    with ExitStack() as cleanup:
        if loc is not None and loc.is_remote:
            experiment = validate_experiment_name(args.checkpoint)
            tmp_dir = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="autospire-play-"))
            restore_root = Path(tmp_dir) / "restored"
            metadata = restore_remote_checkpoint(S3Backend(loc), experiment, restore_root, purpose="play").metadata
        else:
            ckpt_root = resolve_local_play_checkpoint(args.checkpoint, loc)
            metadata = select_latest_complete_checkpoint(ckpt_root, require_optimizer=False)
            if metadata is None:
                raise CheckpointError(f"No readable checkpoint in {ckpt_root}")

        vocab = InstalledVocabulary.load(ext, Path("."), fork)
        model = load_sampling_policy(metadata, vocab, device=torch.device(args.device))
        del metadata
        model.eval()
        model.publish_compute_weights("all")

    def decide_fn(frame: Any, _n_actions: int, character: str | None) -> tuple[list[float], float | None]:
        return score_public_frame(model, frame, character, ext=ext)

    controller = LivePlayController(
        ext, vocab, decide_fn,
        greedy=args.greedy, temperature=args.temperature,
        step_delay_ms=args.step_delay_ms, paused=args.paused,
    )
    server = make_play_server(controller, args.host, args.port)
    print(f"AutoSpire live spectator listening on http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


def register(subparsers: Any) -> None:
    play = subparsers.add_parser(
        "play",
        help="serve a checkpoint over localhost HTTP for live Steam STS2 play and spectating",
        allow_abbrev=False,
    )
    play.add_argument("checkpoint", help="experiment name (with --storage) or local checkpoint directory")
    add_storage_option(play)
    play.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    play.add_argument("--port", type=int, default=8765, help="bind port (default: 8765)")
    play.add_argument("--greedy", action="store_true", default=True, help="pick argmax action (default: true)")
    play.add_argument("--sample", dest="greedy", action="store_false", help="sample actions from policy distribution")
    play.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (default: 1.0)")
    play.add_argument("--step-delay-ms", type=int, default=600, help="delay between actions in ms (default: 600)")
    play.add_argument("--paused", action="store_true", help="start in paused state for single-step spectating")
    play.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    play.set_defaults(handler=_run_play)
