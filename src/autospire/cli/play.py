"""Thin CLI entry point for local live inference and spectating (`autospire play ...`)."""

from __future__ import annotations

import argparse
from typing import Any

from autospire.cli.common import add_storage_option, resolve_storage_backends
from autospire.live import (
    SPECTATOR_HTML as _SPECTATOR_HTML,
)
from autospire.live import (
    LivePlayController,
    make_play_server,
    score_public_frame,
)

__all__ = [
    "_SPECTATOR_HTML",
    "LivePlayController",
    "make_play_server",
    "register",
    "score_public_frame",
]


def _run_play(args: argparse.Namespace) -> int:
    import torch

    from autospire.engine.native import load_native_extension
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.launcher import ROOT as project_root
    from autospire.training.checkpoint_store import open_readonly_checkpoint
    from autospire.training.evaluate import load_sampling_policy

    fork = project_root / "vendor" / "spire-sim"
    ext = load_native_extension(fork)
    ctx = resolve_storage_backends(args.storage, "none")

    with open_readonly_checkpoint(
        args.checkpoint,
        remote=ctx.archive_remote,
        local_root=ctx.local_root,
        purpose="play",
    ) as metadata:
        vocab = InstalledVocabulary.load(ext, project_root, fork)
        model = load_sampling_policy(metadata, vocab, device=torch.device(args.device))
        model.eval()
        model.publish_compute_weights("all")

    def decide_fn(frame: Any, _n_actions: int, character: str | None) -> tuple[list[float], float | None]:
        return score_public_frame(model, frame, character, ext=ext)

    controller = LivePlayController(
        ext,
        vocab,
        decide_fn,
        greedy=args.greedy,
        temperature=args.temperature,
        step_delay_ms=args.step_delay_ms,
        paused=args.paused,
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
    play.add_argument(
        "checkpoint",
        help="experiment name, <experiment>/round-N, or local checkpoint directory",
    )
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
