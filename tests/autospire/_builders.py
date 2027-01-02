"""Shared test builders, fixtures, and in-memory S3 client for `tests/autospire`."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from autospire.config import CriticConfig, ModelConfig, Precision, RLOOOptions, TrainingConfig
from autospire.json_types import JSONObject, JSONValue
from tests.autospire._support_fields import base_training_fields

if TYPE_CHECKING:
    import torch

    from autospire.storage import S3Backend
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.checkpoint import CheckpointMetadata

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FORK = _REPO_ROOT / "vendor" / "spire-sim"


def _client_error(code: str, message: str, status: int, operation: str) -> Exception:
    from botocore.exceptions import ClientError

    return ClientError(
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        operation,
    )


def _parse_byte_range(header: str, total_size: int) -> tuple[int, int]:
    """Parse an HTTP `Range: bytes=...` header into inclusive `(start, end)` offsets."""
    if not header.startswith("bytes="):
        raise ValueError(f"Unsupported Range header: {header!r}")
    spec = header.removeprefix("bytes=").strip()
    if "," in spec or "-" not in spec:
        raise ValueError(f"Unsupported Range header: {header!r}")
    start_s, end_s = spec.split("-", 1)
    if total_size == 0:
        raise IndexError("empty object")
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            raise IndexError("invalid suffix length")
        start = max(0, total_size - suffix)
        end = total_size - 1
    else:
        start = int(start_s)
        end = total_size - 1 if not end_s else min(int(end_s), total_size - 1)
        if start < 0 or start >= total_size or end < start:
            raise IndexError("range out of bounds")
    return start, end


class InMemoryS3Client:
    """Thread-safe in-memory S3 client stand-in supporting pagination, Range reads, and error injection."""

    def __init__(self, *, page_size: int | None = None) -> None:
        self._lock = threading.Lock()
        self.page_size = page_size
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[str] = []
        self.batch_deletes: list[list[str]] = []
        self.delete_errors: dict[str, dict[str, str]] = {}
        self.fail_upload_keys: set[str] = set()
        self.fail_get_keys: set[str] = set()
        self.fail_head_keys: set[str] = set()

    def put_dir(self, bucket: str, prefix: str, local_dir: Path) -> None:
        """Populate objects under `<prefix>/...` from all files in `local_dir`."""
        cleaned = prefix.strip("/")
        with self._lock:
            for path in sorted(local_dir.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(local_dir).as_posix()
                    key = f"{cleaned}/{rel}" if cleaned else rel
                    self.objects[(bucket, key)] = path.read_bytes()

    def get_paginator(self, operation: str) -> _InMemoryPaginator:
        assert operation == "list_objects_v2", f"Unsupported paginator operation: {operation}"
        return _InMemoryPaginator(self)

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        Delimiter: str = "",
        MaxKeys: int = 1000,
        ContinuationToken: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        limit = MaxKeys if self.page_size is None else min(MaxKeys, self.page_size)
        offset = int(ContinuationToken) if ContinuationToken is not None else 0

        if not Delimiter:
            page_keys = keys[offset : offset + limit]
            next_offset = offset + len(page_keys)
            truncated = next_offset < len(keys)
            result: dict[str, Any] = {
                "Contents": [{"Key": k, "Size": len(self.objects.get((Bucket, k), b""))} for k in page_keys],
                "IsTruncated": truncated,
            }
            if truncated:
                result["NextContinuationToken"] = str(next_offset)
            return result

        # Collect distinct CommonPrefixes and direct Contents in sorted order, then paginate across entries.
        entries: list[tuple[str, str]] = []
        seen_dirs: set[str] = set()
        for k in keys:
            rest = k.removeprefix(Prefix)
            if Delimiter in rest:
                head = rest.split(Delimiter, 1)[0]
                cp = f"{Prefix}{head}{Delimiter}"
                if cp not in seen_dirs:
                    seen_dirs.add(cp)
                    entries.append(("prefix", cp))
            else:
                entries.append(("key", k))

        page_entries = entries[offset : offset + limit]
        next_offset = offset + len(page_entries)
        truncated = next_offset < len(entries)
        dirs = [{"Prefix": val} for kind, val in page_entries if kind == "prefix"]
        contents = [{"Key": val} for kind, val in page_entries if kind == "key"]
        result = {
            "CommonPrefixes": dirs,
            "Contents": contents,
            "IsTruncated": truncated,
        }
        if truncated:
            result["NextContinuationToken"] = str(next_offset)
        return result

    def upload_file(self, Filename: str, Bucket: str, Key: str, Config: Any = None) -> None:
        del Config
        with self._lock:
            if Key in self.fail_upload_keys:
                raise _client_error("InternalError", f"injected upload failure: {Key}", 500, "UploadFile")
        data = Path(Filename).read_bytes()
        with self._lock:
            self.objects[(Bucket, Key)] = data
            self.uploads.append(Key)

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> None:
        del ContentType
        with self._lock:
            if Key in self.fail_upload_keys:
                raise _client_error("InternalError", f"injected upload failure: {Key}", 500, "PutObject")
            self.objects[(Bucket, Key)] = bytes(Body)
            self.uploads.append(Key)

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            if Key in self.fail_head_keys:
                raise _client_error("InternalError", f"injected head failure: {Key}", 500, "HeadObject")
            if (Bucket, Key) in self.objects:
                return {"ContentLength": len(self.objects[(Bucket, Key)])}
        raise _client_error("404", "Not Found", 404, "HeadObject")

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None) -> dict[str, Any]:
        with self._lock:
            if Key in self.fail_get_keys:
                raise _client_error("InternalError", f"injected get failure: {Key}", 500, "GetObject")
            data = self.objects.get((Bucket, Key))
        if data is None:
            raise _client_error("NoSuchKey", "Not Found", 404, "GetObject")
        if Range is None:
            return {"Body": BytesIO(data), "ContentLength": len(data)}
        try:
            start, end = _parse_byte_range(Range, len(data))
        except (ValueError, IndexError) as exc:
            raise _client_error("InvalidRange", str(exc), 416, "GetObject") from exc
        sliced = data[start : end + 1]
        return {
            "Body": BytesIO(sliced),
            "ContentLength": len(sliced),
            "ContentRange": f"bytes {start}-{end}/{len(data)}",
        }

    def download_file(self, Bucket: str, Key: str, Filename: str, Config: Any = None) -> None:
        del Config
        with self._lock:
            if Key in self.fail_get_keys:
                raise _client_error("InternalError", f"injected download failure: {Key}", 500, "DownloadFile")
            data = self.objects.get((Bucket, Key))
        if data is None:
            raise _client_error("404", "Not Found", 404, "DownloadFile")
        Path(Filename).write_bytes(data)

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        with self._lock:
            self.objects.pop((Bucket, Key), None)

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        keys = [str(obj["Key"]) for obj in Delete.get("Objects", ())]
        errors: list[dict[str, str]] = []
        with self._lock:
            self.batch_deletes.append(keys)
            for key in keys:
                err = self.delete_errors.get(key)
                if err is not None:
                    errors.append({"Key": key, **err})
                else:
                    self.objects.pop((Bucket, key), None)
        return {"Errors": errors} if errors else {}


class _InMemoryPaginator:
    def __init__(self, client: InMemoryS3Client) -> None:
        self._client = client

    def paginate(self, **kwargs: Any) -> list[dict[str, Any]]:
        pages: list[dict[str, Any]] = []
        token: str | None = None
        while True:
            call_kwargs = dict(kwargs)
            if token is not None:
                call_kwargs["ContinuationToken"] = token
            page = self._client.list_objects_v2(**call_kwargs)
            pages.append(page)
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
            if token is None:
                break
        return pages


def make_s3_backend(
    uri: str = "s3://autospire",
    *,
    client: InMemoryS3Client | None = None,
) -> tuple[S3Backend, InMemoryS3Client]:
    """Build a real `S3Backend` backed by `InMemoryS3Client`."""
    from autospire.storage import S3Backend, parse_storage

    location = parse_storage(uri)
    assert location is not None and location.is_remote
    s3 = InMemoryS3Client() if client is None else client
    return S3Backend(location, client=s3), s3


def make_local_checkpoint(
    base: Path,
    round_number: int,
    *,
    model_configuration: JSONObject | None = None,
    vocabulary: JSONObject | None = None,
    optimizer_configuration: JSONObject | None = None,
    optimizer_updates: int | None = None,
    online_policy_id: str | None = None,
    archived: bool = False,
    training_configuration: JSONObject | None = None,
) -> CheckpointMetadata:
    """Save a lightweight local checkpoint with empty tensor dictionaries."""
    from autospire.training.checkpoint import save_checkpoint

    return save_checkpoint(
        base,
        round_number,
        model_configuration={"width": 256, "layers": 12} if model_configuration is None else model_configuration,
        vocabulary={"recipeVocabularyID": "vocab-1", "tableSize": 100} if vocabulary is None else vocabulary,
        optimizer_configuration={"learningRate": 0.0003}
        if optimizer_configuration is None
        else optimizer_configuration,
        weights={},
        optimizer_state={},
        optimizer_updates=round_number if optimizer_updates is None else optimizer_updates,
        online_policy_id=f"sess:{round_number}" if online_policy_id is None else online_policy_id,
        archived=archived,
        training_configuration=training_configuration,
    )


def make_model_config(
    *,
    width: int = 16,
    heads: int = 2,
    scene_schedule: str = "A",
    precision: Precision = "float32",
    critic: CriticConfig | None = None,
    **overrides: Any,
) -> ModelConfig:
    """Build a compact `ModelConfig` with overridable fields."""
    return ModelConfig(
        width=width,
        heads=heads,
        scene_schedule=scene_schedule,
        precision=precision,
        critic=CriticConfig(layers=1) if critic is None else critic,
        **overrides,
    )


def make_training_config(**overrides: JSONValue) -> TrainingConfig:
    """Build a `TrainingConfig` from minimal base fields with JSON overrides."""
    return TrainingConfig.from_json(base_training_fields(**overrides))


def make_rloo_options(**overrides: Any) -> RLOOOptions:
    """Build `RLOOOptions` with optional field overrides."""
    return RLOOOptions(**overrides)


def make_policy(
    table_size: int,
    model_config: ModelConfig | None = None,
    *,
    critic_move_count: int = 12,
    device: str | torch.device = "cpu",
    numeric_symbol_ids: Sequence[int] | None = None,
    seed: int | None = None,
) -> RecipePolicy:
    """Build a `RecipePolicy` from a compact or overridden `ModelConfig`."""
    import torch

    from autospire.torch_model.recipe_runtime import recipe_policy

    if seed is not None:
        torch.manual_seed(seed)
    cfg = make_model_config() if model_config is None else model_config
    return recipe_policy(
        table_size,
        cfg,
        critic_move_count=critic_move_count,
        device=torch.device(device),
        numeric_symbol_ids=numeric_symbol_ids,
    )


def require_native_ext(fork: Path | None = None) -> Any:
    """Skip the current test if the compiled Rust `_spire_native` extension is unavailable, else load it."""
    from autospire.engine.native import default_extension_path, load_native_extension

    target = _DEFAULT_FORK if fork is None else fork
    if not default_extension_path(target).is_file():
        pytest.skip("compiled _spire_native extension not present")
    return load_native_extension(target)


def install_stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace checkpoint tensor read/write helpers with fast in-memory filename markers."""
    from autospire.training import checkpoint
    from autospire.training.checkpoint import CheckpointError

    def write(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode("utf-8"))

    def load(path: Path) -> dict[str, object]:
        data = path.read_bytes()
        if data != path.name.encode("utf-8"):
            raise CheckpointError(f"Could not load checkpoint tensors: {path}")
        return {}

    monkeypatch.setattr(checkpoint, "_write_arrays", write)
    monkeypatch.setattr(checkpoint, "_load_arrays", load)


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pytest fixture stubbing checkpoint tensor serialization for metadata/store tests."""
    install_stub_tensor_io(monkeypatch)
