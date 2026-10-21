"""The model viewer remains local and closes its server on exit."""

from pathlib import Path

import pytest

from monitoring import model_viewer


@pytest.mark.parametrize('interrupt_during_start', [False, True])
def test_viewer_binds_loopback_and_stops_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_during_start: bool,
) -> None:
    calls: list[object] = []

    class Backend:
        def start(self, file: str, *, address: tuple[str, int], browse: bool) -> object:
            calls.append((file, address, browse))
            if interrupt_during_start:
                raise KeyboardInterrupt
            return address

        def wait(self) -> None:
            raise KeyboardInterrupt

        def stop(self, address: tuple[str, int]) -> None:
            calls.append(address)

    monkeypatch.setattr(model_viewer, 'netron_backend', lambda: Backend())
    graph = tmp_path / 'model.pt2'
    with pytest.raises(KeyboardInterrupt):
        model_viewer.launch_model_viewer(graph, port=8081)
    assert calls == [(str(graph.resolve()), ('127.0.0.1', 8081), True), ('127.0.0.1', 8081)]
