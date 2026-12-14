"""Cross-thread publication and host buffer lifetime on real CUDA streams."""

import numpy as np
import pytest
import torch

from kernels import torch_device
from kernels.torch_device import DeviceExecutor, _pinned, pack_floats_to_device, pack_indices_to_device, to_device


def test_cpu_executor_does_not_initialize_cuda() -> None:
    with DeviceExecutor("cpu", torch.device("cpu")) as owner:
        assert owner.submit(owner.ready).result() is None


@pytest.mark.parametrize("backend", ["cpu", "mps", "cuda"])
def test_boolean_sequence_transfer(backend: str) -> None:
    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS required")
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(backend)
    values = [True, False]
    torch.testing.assert_close(to_device(values, device).cpu(), torch.tensor(values))
    torch.testing.assert_close(to_device(values, device, dtype=torch.long).cpu(), torch.tensor([1, 0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_eight_pending_medium_copies_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    # Make every slot look busy even on hardware that finishes a copy immediately.
    monkeypatch.setattr(torch_device, "_pinned", torch_device._PinnedPool())
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    waits = []
    synchronize = torch.cuda.Event.synchronize

    def wait(event):
        waits.append(event)
        synchronize(event)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", wait)
    copies = [to_device(np.full(65536, i, np.int32), torch.device("cuda")) for i in range(8)]
    assert not waits
    copies.append(to_device(np.full(65536, 8, np.int32), torch.device("cuda")))
    assert len(waits) == 1
    torch.testing.assert_close(torch.stack(copies).cpu(), torch.arange(9, dtype=torch.int32)[:, None].expand(-1, 65536))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_concurrent_snapshot_and_pinned_ring() -> None:
    device = torch.device("cuda")
    with DeviceExecutor("actor", device) as actor, DeviceExecutor("learner", device) as learner:
        streams = [owner.submit(torch.cuda.current_stream).result() for owner in (actor, learner)]
        assert streams[0] != streams[1] and torch.cuda.default_stream() not in streams
        weight = learner.submit(torch.ones, (32, 32), device=device, requires_grad=True).result()
        snapshot = learner.submit(lambda: weight.detach().clone()).result()
        published = learner.ready()
        assert published is not None

        def infer():
            published.wait()
            snapshot.record_stream(torch.cuda.current_stream())
            rows = []
            for i in range(80):
                values = np.arange(i, i + 64, dtype=np.int32)[::2]
                values.flags.writeable = False
                a, b = pack_indices_to_device([values[:10], values[10:]], device)
                x, empty = pack_floats_to_device([values, values[:0]], device)
                assert not empty.numel()
                rows.append((torch.cat((a, b)) + x + to_device(values, device)) @ snapshot)
            assert all(len(slots) <= 16 and all(buf.is_pinned() for buf, _ in slots) for slots in _pinned.slots.values())
            assert _pinned.slots
            return torch.stack(rows).cpu()

        def train():
            (weight @ weight).sum().backward()
            with torch.no_grad():
                weight.sub_(weight.grad)
            return weight.detach().cpu()

        draw = actor.submit(infer)
        torch.testing.assert_close(learner.submit(train).result(), torch.full((32, 32), -63.0))
        torch.testing.assert_close(draw.result(), ((torch.arange(80.) + 31) * 96)[:, None].expand(-1, 32))


def test_executor_releases_without_cyclic_gc() -> None:
    from weakref import ref

    with DeviceExecutor("cpu", torch.device("cpu")) as owner:
        reference = ref(owner)
        owner.submit(int).result()
    del owner
    assert reference() is None
