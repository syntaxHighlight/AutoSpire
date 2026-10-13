"""Complete UTF-8 frames remain readable at the Stream / engine-client seams."""

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def output_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    sdk = shutil.which("dotnet")
    if sdk is None:
        pytest.skip("requires .NET SDK")
    runtime = os.environ.get("AUTOSPIRE_DOTNET", sdk)
    installed = subprocess.run(
        [runtime, "--list-runtimes"], capture_output=True, text=True, check=True, timeout=10
    )
    if "Microsoft.NETCore.App 9.0." not in installed.stdout:
        pytest.skip("requires .NET 9 runtime")
    engine = tmp_path_factory.mktemp("utf8-output")
    target = engine / "src/Sts2Headless/bin/Debug/net9.0"
    build = subprocess.run(
        [sdk, "build", str(ROOT / "vendor/sts2-cli/tests/Output.Checks/Output.Checks.csproj"),
         "--artifacts-path", str(engine / "build"), "-o", str(target), "--nologo", "-v:q"],
        capture_output=True, text=True, timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, runtime


@pytest.fixture
def configured_output_runtime(
    output_harness: tuple[Path, str], monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    engine, runtime = output_harness
    monkeypatch.setenv("AUTOSPIRE_DOTNET", runtime)
    yield engine


def test_complete_frames_and_failed_serialization_preserve_the_stream(
    output_harness: tuple[Path, str],
) -> None:
    engine, runtime = output_harness
    result = subprocess.run(
        [runtime, str(engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"), "--checks"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "serialization failure and concurrent logging passed" in result.stdout


def test_client_reads_non_ascii_large_continuous_frames(configured_output_runtime: Path) -> None:
    with EngineClient(configured_output_runtime, timeout=10) as client:
        for _ in range(3):
            response = client.request({"cmd": "get_map"})
            assert response == {
                "type": "response", "text": '中文🙂\nquoted"', "payload": "界" * 100_000,
            }


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_native_catalogue_frames_remain_complete_and_repeatable() -> None:
    expected = json.loads((ROOT / "data/catalog-24724944.json").read_text())
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        started = client.request({"cmd": "start_run", "character": "Ironclad", "seed": "输出🙂"})
        assert started["type"] == "decision"
        first_map = client.request({"cmd": "get_map"})
        assert client.request({"cmd": "get_map"}) == first_map
        for _ in range(3):
            response = client.request({"cmd": "autospire_catalog"})
            assert response["categories"] == expected["categories"]
            assert response["localization_sha256"] == expected["localization_sha256"]
