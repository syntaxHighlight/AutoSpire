import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from policy.mlx_gdn import GDNTrace

parser = argparse.ArgumentParser(description="Bounded production GDN compile/precision probe")
parser.add_argument("output", type=Path)
output = parser.parse_args().output
if output.exists():
    raise ValueError("compile probe output already exists; choose a fresh path")

mx.set_memory_limit(8 * 1024**3)
mx.set_cache_limit(256 * 1024**2)
mx.enable_compile()
mx.random.seed(73)
trace = GDNTrace(768, 1, 4)
events = mx.random.normal((1, 17, 768)) * 0.2
weights = mx.random.normal((1, 17, 768))
report = {}
reference = None
for name, dtype in [("fp32", mx.float32), ("bf16", mx.bfloat16)]:
    trace.set_dtype(dtype)
    values = events.astype(dtype)

    def objective(x: mx.array) -> mx.array:
        return (trace(x)[0].astype(mx.float32) * weights).mean()

    fn = mx.value_and_grad(objective)
    eager = fn(values)
    mx.eval(eager)
    compiled = mx.compile(fn)
    start = time.perf_counter()
    cold = compiled(values)
    mx.eval(cold)
    cold_s = time.perf_counter() - start
    start = time.perf_counter()
    warm = compiled(values)
    mx.eval(warm)
    warm_s = time.perf_counter() - start
    loss_error = abs(float(eager[0]) - float(warm[0]))
    a = np.asarray(eager[1].astype(mx.float32))
    b = np.asarray(warm[1].astype(mx.float32))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(float(eager[0]), float(warm[0]), atol=1e-6, rtol=1e-4)
    np.testing.assert_allclose(
        a, b, atol=2e-5 if name == "fp32" else 3e-4, rtol=2e-4 if name == "fp32" else 0.03
    )
    row = dict(
        loss=float(eager[0]),
        compile_loss=float(warm[0]),
        loss_absolute_error=loss_error,
        gradient_max_absolute_error=float(np.max(np.abs(a - b))),
        gradient_relative_l2_error=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        first_call_seconds=cold_s,
        steady_call_seconds=warm_s,
    )
    if reference is None:
        reference = (float(eager[0]), a.copy())
    else:
        row["fp32_loss_absolute_error"] = abs(float(eager[0]) - reference[0])
        row["fp32_gradient_relative_l2_error"] = float(
            np.linalg.norm(a - reference[1]) / np.linalg.norm(reference[1])
        )
        assert row["fp32_loss_absolute_error"] < 1e-3
        assert row["fp32_gradient_relative_l2_error"] < 0.05
    report[name] = row
    print(name, row, flush=True)
report["scope"] = (
    "Actual mx.compile of production 768-wide, four-loop native GDN 17-event scalar objective and input gradient; model parameters captured immutable within each precision transform. No full Scene/Flow update compilation claim."
)
output.write_text(json.dumps(report, indent=2) + "\n")
