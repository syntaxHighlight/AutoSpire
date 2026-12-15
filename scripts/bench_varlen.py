"""Compare CUDA attention forward + VJP on the same synthetic packed 20M policy inputs."""

from __future__ import annotations

import json
from itertools import accumulate
from statistics import median
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn

from kernels._triton_cuda import AttentionTile, PackedAttention, prepare_tiled_attention
from kernels.torch_scene_attention import _bucketed_self_attention


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(76312640)
    lengths = (20, 31, 33, 38, 42, 44, 46, 49, 53, 55, 67, 99) * 100
    starts = tuple(accumulate(lengths, initial=0))
    offsets = torch.tensor(starts, device=device, dtype=torch.int32)
    packed = torch.randn((starts[-1], 3, 8, 32), dtype=torch.bfloat16, device=device, requires_grad=True)
    inputs = packed.unbind(1)
    cotangent = torch.randn_like(inputs[0])

    def execute(fn: PackedAttention) -> tuple[torch.Tensor, torch.Tensor]:
        out = fn(*inputs)
        grad, = torch.autograd.grad(out, packed, grad_outputs=cotangent)
        return out.detach(), grad

    ref = prepare_tiled_attention(starts, starts, device=device, tile=AttentionTile())()
    y, g = execute(ref)
    g = g.double().flatten()

    def measure(fn: PackedAttention) -> dict[str, float]:
        for _ in range(4):
            execute(fn)
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(10):
                execute(fn)
            torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 100)
        out, grad = execute(fn)
        grad = grad.double().flatten()
        norm = grad.norm() * g.norm()
        return {
            "median_ms": median(samples),
            "max_output_abs": (out.float() - y.float()).abs().max().item(),
            "grad_rel_l2": ((grad - g).norm() / g.norm()).item(),
            "grad_cosine": (grad.dot(g) / norm).item(),
        }

    longest = max(lengths)

    def native(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = varlen_attn(q, k, v, offsets, offsets, longest, longest)
        assert isinstance(out, torch.Tensor)
        return out

    results = {}
    for tile in (
        AttentionTile(), AttentionTile(32, 32, 1, 2), AttentionTile(32, 32, 2, 2),
        AttentionTile(32, 32, 4, 2), AttentionTile(64, 32, 2, 2), AttentionTile(32, 64, 2, 2),
        AttentionTile(64, 64, 4, 2), AttentionTile(64, 64, 4, 3), AttentionTile(64, 64, 2, 2),
    ):
        results[str(tile)] = measure(prepare_tiled_attention(starts, starts, device=device, tile=tile)())
    for name, backend, fn in (
        ("varlen_flash", SDPBackend.FLASH_ATTENTION, native),
        ("varlen_cudnn", SDPBackend.CUDNN_ATTENTION, native),
        ("bucketed_sdpa_cudnn", SDPBackend.CUDNN_ATTENTION, _bucketed_self_attention(starts, device=device)),
    ):
        with sdpa_kernel(backend):
            try:
                results[name] = measure(fn)
            except RuntimeError as exc:
                results[name] = {"error": str(exc)}
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        doc_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=device, dtype=torch.int32),
            torch.tensor(lengths, device=device, dtype=torch.int32),
        )
        total_tokens = starts[-1]

        def doc_mask(_b: torch.Tensor, _h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
            return doc_ids[q_idx] == doc_ids[kv_idx]

        block_mask = create_block_mask(doc_mask, B=1, H=None, Q_LEN=total_tokens, KV_LEN=total_tokens, device=device)
        compiled_flex = torch.compile(flex_attention)

        def flex_steady(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            qb = q.transpose(0, 1).unsqueeze(0)
            kb = k.transpose(0, 1).unsqueeze(0)
            vb = v.transpose(0, 1).unsqueeze(0)
            out = compiled_flex(qb, kb, vb, block_mask=block_mask)
            assert isinstance(out, torch.Tensor)
            return out.squeeze(0).transpose(0, 1)

        def flex_with_mask(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            bm = create_block_mask(doc_mask, B=1, H=None, Q_LEN=total_tokens, KV_LEN=total_tokens, device=device)
            qb = q.transpose(0, 1).unsqueeze(0)
            kb = k.transpose(0, 1).unsqueeze(0)
            vb = v.transpose(0, 1).unsqueeze(0)
            out = compiled_flex(qb, kb, vb, block_mask=bm)
            assert isinstance(out, torch.Tensor)
            return out.squeeze(0).transpose(0, 1)

        results["flex_compiled_steady"] = measure(flex_steady)
        results["flex_compiled_with_mask"] = measure(flex_with_mask)
    except Exception as exc:  # noqa: BLE001
        results["flex_compiled"] = {"error": str(exc)}
    print(json.dumps({"tokens": starts[-1], "scenes": len(lengths), "results": results}, allow_nan=False))


if __name__ == "__main__":
    main()
