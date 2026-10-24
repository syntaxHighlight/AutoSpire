"""Pinned Metal scalar ABI, buffer order, and shape/grid binding integration."""

import pytest
import torch


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS required')
def test_dynamic_dimensions_reorder_buffers_and_bind_scalar_struct() -> None:
    pytest.importorskip('tilelang')
    import tilelang.language as T  # type: ignore[import-untyped]

    from encoding.tilelang_metal import compile_metal

    rows, columns = T.dynamic('rows'), T.dynamic('columns')

    @T.prim_func  # type: ignore[untyped-decorator]
    def probe(z: T.Tensor((rows, columns), 'float32'),  # type: ignore[valid-type]
              a: T.Tensor((rows + 1, columns), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(T.ceildiv(rows, 4), threads=32) as block:
            for local, column in T.Parallel(4, columns):
                row = block * 4 + local
                if row < rows:
                    a[row, column] = z[row, column] + T.cast(rows + columns, 'float32')

    kernel = compile_metal(probe, pass_configs={'tirx.disable_vectorize': True})
    source = kernel.get_kernel_source()
    for count, width in ((1, 3), (2, 37), (7, 17), (0, 5), (9, 1)):
        inputs = torch.randn((count, width), device='mps')
        output = torch.full((count + 1, width), -99., device='mps')
        kernel(inputs, output)
        torch.testing.assert_close(output[:-1], inputs + count + width)
        torch.testing.assert_close(output[-1], torch.full_like(output[-1], -99.))
        assert kernel.get_kernel_source() == source
