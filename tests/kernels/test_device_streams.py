"""Cross-thread publication and host buffer lifetime on real CUDA streams."""

import numpy as np
import pytest
import torch

from kernels import torch_device
from kernels.torch_device import DeviceExecutor, _pinned, pack_indices_to_device, to_device


def test_default_device_prefers_cuda_and_honors_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert torch_device.default_device() == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert torch_device.default_device() == torch.device("cuda")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    assert torch_device.default_device() == torch.device("cpu")


def test_cpu_executor_does_not_initialize_cuda() -> None:
    with DeviceExecutor("cpu", torch.device("cpu")) as owner:
        assert owner.submit(owner.ready).result() is None


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_boolean_sequence_transfer(backend: str) -> None:
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(backend)
    values = [True, False]
    torch.testing.assert_close(to_device(values, device).cpu(), torch.tensor(values))
    torch.testing.assert_close(to_device(values, device, dtype=torch.long).cpu(), torch.tensor([1, 0]))


def test_cpu_index_columns_preserve_empty_and_strided_inputs() -> None:
    values = np.arange(12, dtype=np.int32)[::-2]
    values.flags.writeable = False
    singleton = np.array([4], dtype=np.int64)[::-1]
    first, empty, last = pack_indices_to_device((values, (), singleton), torch.device("cpu"))
    torch.testing.assert_close(first, torch.tensor([11, 9, 7, 5, 3, 1]))
    torch.testing.assert_close(empty, torch.empty(0, dtype=torch.long))
    torch.testing.assert_close(last, torch.tensor([4]))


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
    with DeviceExecutor("actor", device, priority=-1) as actor, DeviceExecutor("learner", device) as learner:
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
                a, empty, b = pack_indices_to_device([values[:10], values[:0], values[10:]], device)
                x = to_device(values, device, dtype=torch.float32)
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


def test_stream_priority_is_explicit_and_defaults_to_normal(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock, call

    stream = Mock()
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    device = torch.device("cuda")
    with DeviceExecutor("actor", device, priority=-1), DeviceExecutor("learner", device):
        assert stream.call_args_list == [call(device=device, priority=-1), call(device=device, priority=0)]


def test_column_bind_uses_one_preconverted_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    indices = np.arange(8, dtype=np.int32)[::2]
    rows = (1, 3)
    weights = np.array([[0.5, -2]], np.float32)
    transfer = torch_device.ColumnTransfer([indices, None, rows], [weights])
    indices[:] = -1
    weights[:] = 0
    copy = Mock(wraps=torch_device.copy_from_host_)
    monkeypatch.setattr(torch_device, "copy_from_host_", copy)
    monkeypatch.setattr(torch_device._pinned, "acquire", lambda target: (torch.empty_like(target), Mock()))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
    with monkeypatch.context() as patch:
        patch.setattr(np, "concatenate", Mock(side_effect=AssertionError("late concatenate")))
        columns = transfer.bind(torch.device("cpu"))
    copy.assert_called_once()
    torch.testing.assert_close(columns[indices], torch.arange(0, 8, 2))
    torch.testing.assert_close(columns[rows], torch.tensor(rows))
    torch.testing.assert_close(columns[weights], torch.tensor([0.5, -2]))


def test_column_transfer_adopts_host_slab_without_copy() -> None:
    slab = torch.empty(64, dtype=torch.uint8)
    indices = slab[:32].view(torch.long).reshape(2, 2).numpy()
    weights = slab[32:48].view(torch.float32).numpy()
    indices[:] = [[1, 2], [3, 4]]
    weights[:] = 0.25
    transfer = torch_device.ColumnTransfer([indices], [weights], slab=slab)
    columns = transfer.bind(torch.device("cpu"))
    assert columns[indices].data_ptr() == slab.data_ptr()
    assert columns[weights].data_ptr() == slab.data_ptr() + 32
    torch.testing.assert_close(columns[indices], torch.arange(1, 5))
    torch.testing.assert_close(columns[weights], torch.full((4,), 0.25))
    with pytest.raises(ValueError, match="slab"):
        torch_device.ColumnTransfer([indices], [weights], slab=slab[:47])


def test_pinned_slab_allocation_waits_for_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, allocated = Event(), Event()
    empty = torch.empty

    def allocate(size, **kwargs):
        assert kwargs.pop("pin_memory") and kwargs["device"] == "cpu"
        allocated.set()
        return empty(size, **kwargs)

    def prepare():
        entered.set()
        return torch_device.host_slab(128, torch.device("cuda:0"))

    monkeypatch.setattr(torch_device, "pinned_slabs", torch_device.PinnedSlabPool())
    monkeypatch.setattr(torch, "empty", allocate)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with torch_device.cuda_capture_lock:
            result = executor.submit(prepare)
            assert entered.wait(2)
            assert not allocated.wait(.05)
        assert np.asarray(result.result(timeout=2)).size == 128 and allocated.is_set()


def test_slab_reuse_waits_for_replay_and_last_host_view(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    # Use real CPU storage and manually control completion on two logical streams.
    pool = torch_device.PinnedSlabPool()
    device = torch.device("cpu")
    event = Mock()
    event.query.return_value = False
    first, second = Mock(), Mock()
    monkeypatch.setattr(torch_device, "_allocate_pinned", lambda n: torch.empty(n, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(side_effect=[first, second]))
    lease = pool.acquire(4097, device)
    address = lease.data_ptr()
    view = np.asarray(lease)[:16].view(np.int64)
    view[:] = (11, 12)
    transfer = torch_device.ColumnTransfer([view], [], slab=lease)
    del lease
    one = transfer.bind(device)[view]
    two = transfer.bind(device)[view]
    assert one.data_ptr() != two.data_ptr()
    second.wait_event.assert_called_once_with(event)
    assert event.record.call_count == 2
    event.record.assert_called_with(second)
    del transfer
    live = pool.acquire(8192, device)
    assert live.data_ptr() != address
    event.query.assert_not_called()
    del view
    busy = pool.acquire(5000, device)
    assert busy.data_ptr() != address
    event.query.assert_called_once_with()
    event.query.return_value = True
    reused = pool.acquire(5010, device)
    assert reused.data_ptr() == address
    np.asarray(reused).fill(0)
    assert one.tolist() == two.tolist() == [11, 12]
    assert pool.stats() == dict(acquisitions=4, allocations=3, allocated_bytes=3 * 8192)


def test_slab_pool_concurrent_writers_reuse_without_capture_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    pool = torch_device.PinnedSlabPool()
    device = torch.device("cuda:0")
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda n, **kwargs: empty(n, dtype=torch.uint8))
    barrier = Barrier(4)

    def fill(i: int) -> int:
        slab = pool.acquire(4000 + i, device)
        raw = np.asarray(slab)
        raw.fill(i)
        barrier.wait(timeout=5)
        assert (raw == i).all()
        return slab.data_ptr()

    with ThreadPoolExecutor(max_workers=4) as workers:
        addresses = set(workers.map(fill, range(4)))
        assert len(addresses) == 4
        with torch_device.cuda_capture_lock:
            assert set(workers.map(fill, range(4), timeout=5)) == addresses
    assert pool.stats()["allocations"] == 4


def test_graph_capture_excludes_event_queries_on_pool_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unittest.mock import Mock

    pool = torch_device.PinnedSlabPool()
    monkeypatch.setattr(torch_device, "pinned_slabs", pool)
    monkeypatch.setattr(torch_device, "_allocate_pinned", lambda n: torch.empty(n, dtype=torch.uint8))
    device = torch.device("cuda:0")
    entered, queried = Event(), Event()
    lease = pool.acquire(32, device)
    lease._slot.event = Mock(query=lambda: queried.set() or True)
    del lease

    def reuse():
        entered.set()
        return pool.acquire(16, device)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with torch_device.cuda_graph_capture():
            result = executor.submit(reuse)
            assert entered.wait(2)
            assert not queried.wait(.05)
        assert result.result(timeout=2).tensor.numel() == 16
    assert queried.is_set() and pool.stats()["allocations"] == 1
