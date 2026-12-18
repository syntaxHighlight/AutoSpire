"""Capture joint shapes in actor order from a single frozen benchmark."""

import sys
from collections import Counter, OrderedDict
from pathlib import Path
from unittest.mock import patch

from autospire.bench_frozen import ProbeActor
from autospire.benchmark import main, save
from autospire.representation.packing import scene_capacity
from autospire.torch_model.layers import _ATTN_TILE_BLOCK, _max_cuda_graphs, cuda_graph_key, graph_tile_capacity
from autospire.torch_model.recipe_policy import RecipePolicy


def simulate(rows, capacity=scene_capacity, tiles=None, limit=32):
    cache = OrderedDict()
    counts = Counter()
    hits = padded = used = tile_used = tile_slots = 0
    for row in rows:
        size = capacity(row["starts"][-1])
        cap = graph_tile_capacity(size, row["tiles"]) if tiles is None else tiles(row["tiles"])
        key = cuda_graph_key(
            bucket_len=size,
            tile_cap=cap,
            layer_order=tuple(row["order"]),
            normalize=False,
            device_index=0,
        )
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            cache[key] = True
            if len(cache) > limit:
                cache.popitem(last=False)
        counts[key] += 1
        padded += size
        used += row["starts"][-1]
        tile_used += row["tiles"]
        tile_slots += cap
    return dict(
        keys=len(counts),
        combinations=len({k[0] for k in counts}) * len({k[1] for k in counts}),
        singleton=sum(n == 1 for n in counts.values()),
        top5=sum(n for _, n in counts.most_common(5)),
        hits=hits,
        batches=len(rows),
        row_extra=padded / used - 1,
        tile_extra=tile_slots / tile_used - 1,
    )


def analyze(rows):
    def rounded(n):
        return lambda x: ((x + n - 1) // n) * n

    return {
        name: simulate(rows, cap, tile, _max_cuda_graphs())
        for name, cap, tile in [
            ("exact", int, int),
            ("current", scene_capacity, None),
            ("256", rounded(256), None),
            ("512", rounded(512), None),
            ("512x64", rounded(512), rounded(64)),
        ]
    }


def segments(rows):
    """Independent dimension proxies, excluding route details and non-tensor guards."""
    stages = {
        "history": ([tuple(r["history"]) for r in rows if r["history"][0]], (8, 8, 128)),
        "entities": ([(r["entities"], r["terms"]) for r in rows], (128, 1024)),
        "actions": ([(r["width"], sum(r["actions"])) for r in rows], (8, 32)),
        "sampling": ([(r["width"], max(r["actions"])) for r in rows], (8, 4)),
    }
    result = {}
    for name, (dims, units) in stages.items():
        rounded = [tuple((x + n - 1) // n * n for x, n in zip(row, units, strict=True)) for row in dims]
        if not dims:
            continue

        def volume(row, name=name):
            return row[0] * row[1] if name == "sampling" else row[-1]

        result[name] = dict(
            active=len(dims),
            raw=len(set(dims)),
            coarse=len(set(rounded)),
            extra=sum(map(volume, rounded)) / sum(map(volume, dims)) - 1,
        )
    return result


def run():
    rows = []
    original = RecipePolicy._scene_forward_packed
    sample = ProbeActor._sample
    current = {}

    def forward(model, pack, **kw):
        slices = pack.character_slices
        mode = ("grouped", len(slices)) if len(slices) > 1 else ("single", slices[0][0])
        tiles = sum(
            (b - a + _ATTN_TILE_BLOCK - 1) // _ATTN_TILE_BLOCK for a, b in zip(pack.starts, pack.starts[1:], strict=False)
        )
        assert len(pack.tokens) == scene_capacity(pack.starts[-1])
        current.update(mode=mode, starts=pack.starts, order=model._actor_order, tiles=tiles, slices=slices)
        return original(model, pack, **kw)

    def observe(actor, batch, packed, **kwargs):
        current.clear()
        result = sample(actor, batch, packed, **kwargs)
        items = [root.prepared for root in packed.roots]
        if items:
            history = packed.root_plan.settled
            rows.append(
                dict(
                    current,
                    width=len(items),
                    actions=[len(x.actions.operations) for x in items],
                    entities=sum(x.entities.row_count for x in items),
                    terms=sum(x.entities.indices.size for x in items),
                    history=(len(history[0]), sum(history[1]), history[2].batch.row_count) if history else (0, 0, 0),
                )
            )
        return result

    with patch.object(ProbeActor, "_sample", observe), patch.object(RecipePolicy, "_scene_forward_packed", forward):
        main()
    save(Path(sys.argv[2]) / "shapes.json", dict(rows=rows, simulation=analyze(rows), segments=segments(rows)))


if __name__ == "__main__":
    run()
