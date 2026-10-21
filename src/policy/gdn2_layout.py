"""Physical WY tile sizes shared by native execution and fake/meta kernels."""


def tile_dimensions(time: int, key: int, value: int, chunk: int) -> tuple[int, int, int, int]:
    """Keep logical chunk boundaries while padding matrix tiles for Metal GEMM."""
    return (
        (time + chunk - 1) // chunk,
        max(16, 1 << (chunk - 1).bit_length()),
        max(16, 1 << (key - 1).bit_length()),
        max(16, 1 << (value - 1).bit_length()),
    )


def workspace_shapes(batch: int, time: int, heads: int, key: int, value: int,
                     chunk: int) -> tuple[tuple[int, ...], ...]:
    """Shapes of prefix decays, inverse, scores, residuals, and boundary states."""
    n, c, k, v = tile_dimensions(time, key, value, chunk)
    bh = batch * heads
    return ((bh, n, c, k), (bh, n, c, c), (bh, n, c, c),
            (bh, n, c, v), (bh, n + 1, k, v))
