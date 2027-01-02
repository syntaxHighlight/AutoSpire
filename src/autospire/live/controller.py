"""Thread-safe inference controller and pause/single-step state machine for live STS2 play."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any


def score_public_frame(
    model: Any, frame: Any, character: str | None, *, ext: Any = None,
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
