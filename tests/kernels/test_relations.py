"""CUDA parity for bidirectional scene messages and their shared parameters."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("edges,width,edge_grads", [(0, 7, True), (3, 0, True), (1, 67, True), (39, 67, True), (513, 256, False)])
def test_relations_match_eager_with_shared_kinds_and_endpoints(
    dtype: torch.dtype, edges: int, width: int, edge_grads: bool,
) -> None:
    from kernels._triton_actor import relations

    torch.manual_seed(141)
    rows = 31
    # Packed columns can start at different alignments. Include self-loops, repeated
    # pairs, a run of equal kinds and interleaved kinds spanning block boundaries.
    indices = torch.empty(3 * edges + 1, device="cuda", dtype=torch.long)
    src, tgt, kinds = indices[1:].view(3, edges)
    i = torch.arange(edges, device="cuda")
    src.copy_((i // 3) % rows)
    tgt.copy_(torch.where(i % 5 == 0, src, (i // 2 + 1) % rows))
    kinds.copy_(torch.where(i % 23 < 11, 4, i % 3))
    values = torch.randn(3 * edges + 1, device="cuda") / 4
    values[::9] = 0
    pos, ss, ts = values[1:].view(3, edges).requires_grad_(edge_grads)

    def matrix(n: int) -> torch.Tensor:
        return torch.randn(width, n, device="cuda", dtype=dtype).T.requires_grad_()

    x, y, embedding = matrix(rows), matrix(rows), matrix(6)
    weight = torch.randn(width, device="cuda", dtype=dtype, requires_grad=True)
    reverse = torch.randn_like(weight, requires_grad=True)
    # The scene encoder keeps the message-passing residual in FP32, including
    # when activations and model parameters arrive in BF16.
    source, target = x.float(), y.float()
    actual = relations(source, target, src, tgt, kinds, pos, ss, ts, embedding, weight, reverse)
    bias = embedding.float()[kinds] + pos[:, None] * weight.float()
    a = (source[src] + target[tgt] + bias).tanh()
    b = (source[tgt] + target[src] + bias + reverse.float()).tanh()
    expected = torch.zeros_like(x, dtype=torch.float32).index_add(0, src, a * ss[:, None])
    expected = expected.index_add(0, tgt, b * ts[:, None])
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    variables = [x, y, embedding, weight, reverse]
    if edge_grads:
        variables.extend((pos, ss, ts))
    grad = torch.randn(width, rows, device="cuda").T / 4
    gradients = torch.autograd.grad(actual, variables, grad)
    reference = torch.autograd.grad(expected, variables, grad)
    for got, want in zip(gradients, reference, strict=True):
        if got.dtype == torch.bfloat16:
            torch.testing.assert_close(got, want)
        else:
            torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-5)
