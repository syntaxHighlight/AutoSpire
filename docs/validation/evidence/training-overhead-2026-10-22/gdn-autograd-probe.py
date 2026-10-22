"""Bounded autograd metadata diagnostic; FakeTensor bytes are not measured peaks.

Run from the repository root:
UV_CACHE_DIR=/tmp/autospire-uv-cache uv run --project . --no-sync python \
docs/validation/evidence/training-overhead-2026-10-22/gdn-autograd-probe.py
"""

import json
import subprocess
import types
from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor
from torch._ops import OpOverload
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from policy.gdn2 import ForwardResult, _metal_forward

BASELINE = "634a95d70379faa267d635033fcfb9266f4f86ba"
type Forward = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, int],
    ForwardResult,
]


# PyTorch's diagnostic dispatch base leaves these two lifecycle methods untyped.
class _Recorder(TorchDispatchMode):  # type: ignore[no-untyped-call]
    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.zeros: list[dict[str, object]] = []

    def __torch_dispatch__(
        self, function: OpOverload, types: tuple[type[object], ...],
        args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None,
    ) -> object:
        result: object = function(*args, **(kwargs or {}))
        if "zero" in str(function) and isinstance(result, Tensor):
            self.zeros.append({"operation": str(function), "shape": list(result.shape),
                               "bytes": result.numel() * result.element_size()})
        return result


def _baseline() -> Forward:
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:src/policy/gdn2.py"], text=True,
    ).replace("autospire::", "autospire_overhead_probe_baseline::")
    module = types.ModuleType("autospire_overhead_probe_baseline")
    exec(compile(source, "<gdn-baseline>", "exec"), module.__dict__)
    # The pinned source exports the exact custom-op signature declared above.
    return cast(Forward, module._metal_forward)


def _case(forward: Forward, checkpointed: bool) -> dict[str, object]:
    saved: list[tuple[bool, int]] = []
    with FakeTensorMode():
        q = torch.empty((1, 4096, 8, 32), requires_grad=True)
        k, v, decay, erase, write = [torch.empty_like(q, requires_grad=True) for _ in range(5)]
        initial = torch.empty((1, 8, 32, 32), requires_grad=True)
        padding = torch.zeros((1, 4096), dtype=torch.bool)

        def run(*values: Tensor) -> ForwardResult:
            q, k, v, decay, erase, write, initial = values
            return forward(q, k, v, decay, erase, write, initial, padding, 32**-0.5, 32)

        def pack(value: Tensor) -> Tensor:
            saved.append((value is decay, value.numel() * value.element_size()))
            return value

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            inputs = (q, k, v, decay, erase, write, initial)
            outputs = (checkpoint(run, *inputs, use_reentrant=False)
                       if checkpointed else run(*inputs))
        with _Recorder() as recorder:
            torch.autograd.grad(outputs[0].sum() + outputs[1].sum(), inputs)
    return {"checkpointed": checkpointed, "saved_tensor_bytes": sum(n for _, n in saved),
            "saved_decay_bytes": sum(n for is_decay, n in saved if is_decay),
            "backward_zero_allocations": recorder.zeros}


def main() -> None:
    baseline = _baseline()
    result = {
        "measurement": "FakeTensor autograd metadata; no actual allocation/peak measurement",
        "baseline_commit": BASELINE,
        "shape": {"batch": 1, "time": 4096, "heads": 8, "key": 32, "value": 32,
                  "chunk": 32, "dtype": "float32"},
        "before": [_case(baseline, enabled) for enabled in (False, True)],
        "after": [_case(_metal_forward, enabled) for enabled in (False, True)],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
