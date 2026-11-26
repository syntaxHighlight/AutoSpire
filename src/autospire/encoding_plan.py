"""Offline acceptance boundary for a pure C# public-record preparer.

The production owner of model encoding remains Python. This probe deliberately
charges an external backend for input serialization, IPC and result decoding;
it never starts a game or prolongs an engine lease for post-action records.
"""

from __future__ import annotations

import hashlib
import math
import resource
import statistics
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from protobuf import Oneof

from . import preparation_pb as pb
from .identity import canonical_json, digest_bytes
from .json_types import JSONObject, JSONValue, json_object, load_json

if TYPE_CHECKING:
    from .mlx_model.inputs import (
        EntityTokenPreparation,
        EntityVocabulary,
        ModelToken,
        PreparedEntityTokens,
    )

SCHEMA_ID = "autospire-public-record-facts-v1"
RULES_ID = "entity-eight-columns-asinh-f32-v1"
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024


class PreparationPlanError(ValueError):
    """The installed plan or public result does not satisfy the encoding contract."""


def encoding_plan(
    vocabulary: EntityVocabulary, *, canonical_card_parameters: Mapping[str, JSONValue] | None = None,
) -> pb.EncodingPlan:
    """Freeze a finite plan with the vocabulary's existing ordered ID tables."""
    if not vocabulary.definition_catalog_id:
        raise PreparationPlanError("A preparation plan requires a catalog identity")
    for table in (vocabulary.fields, vocabulary.categories, vocabulary.definitions):
        if sorted(table.values()) != list(range(1, len(table) + 1)):
            raise PreparationPlanError("Vocabulary IDs must be contiguous and one-based")
    plan = pb.EncodingPlan(
        schema_id=SCHEMA_ID, catalog_id=vocabulary.definition_catalog_id,
        vocabulary_id=digest_bytes(canonical_json(vocabulary.to_json())), rules_id=RULES_ID,
        fields=[pb.EncodingField(kind=address.kind, path=list(address.path)) for address in
                sorted(vocabulary.fields, key=vocabulary.fields.__getitem__)],
        categories=sorted(vocabulary.categories, key=vocabulary.categories.__getitem__),
        definitions=sorted(vocabulary.definitions, key=vocabulary.definitions.__getitem__),
        mechanism_tags=list(vocabulary.mechanism_tag_names),
        definition_tags=[pb.DefinitionTags(definition=key, tag=list(values)) for key, values in
                         sorted(vocabulary.tag_ids_by_definition.items())],
    )
    if canonical_card_parameters is not None:
        for definition, wrapper in sorted(canonical_card_parameters.items()):
            if not isinstance(wrapper, dict):
                raise PreparationPlanError("Invalid canonical card parameter wrapper")
            fields = wrapper.get("value") if wrapper.get("state") == "known" else []
            if not isinstance(fields, list):
                raise PreparationPlanError("Invalid canonical card parameter list")
            rows = []
            for field in fields:
                if not isinstance(field, dict):
                    raise PreparationPlanError("Invalid canonical card parameter")
                value = field.get("value")
                if not isinstance(value, dict):
                    raise PreparationPlanError("Invalid canonical card parameter")
                state = value.get("state")
                name, native_type = field.get("native_name"), field.get("native_type")
                if not isinstance(name, str) or not isinstance(native_type, str) or not isinstance(state, str):
                    raise PreparationPlanError("Invalid canonical card parameter identity")
                exact = None
                if state == "known":
                    raw = value.get("value")
                    if isinstance(raw, dict):
                        raw = raw.get("value")
                    if isinstance(raw, bool):
                        exact = "1" if raw else "0"
                    elif isinstance(raw, (int, str)):
                        exact = str(raw)
                    else:
                        raise PreparationPlanError("Invalid canonical card exact value")
                rows.append(pb.CanonicalModelCardField(
                    native_name=name, native_type=native_type, state=state, exact_value=exact,
                ))
            plan.source_card_parameters.append(pb.CanonicalModelCardDefinition(definition=definition, parameters=rows))
    plan.plan_id = hashlib.sha256(plan.to_binary()).hexdigest()
    return plan


def _fact(path: tuple[str, ...], kind: pb.PublicFieldFact.Kind, field: str | None = None,
          value: bool | int | float | str | None = None) -> pb.PublicFieldFact:
    if field is None:
        return pb.PublicFieldFact(path=list(path), kind=kind)
    if field == "boolean" and isinstance(value, bool):
        return pb.PublicFieldFact(path=list(path), kind=kind, value=Oneof(field="boolean", value=value))
    if field == "number" and isinstance(value, float):
        return pb.PublicFieldFact(path=list(path), kind=kind, value=Oneof(field="number", value=value))
    if field == "text" and isinstance(value, str):
        return pb.PublicFieldFact(path=list(path), kind=kind, value=Oneof(field="text", value=value))
    if field == "count" and isinstance(value, int):
        return pb.PublicFieldFact(path=list(path), kind=kind, value=Oneof(field="count", value=value))
    if field == "integer" and isinstance(value, int):
        return pb.PublicFieldFact(path=list(path), kind=kind, value=Oneof(field="integer", value=value))
    raise PreparationPlanError("Field payload does not match its declared kind")


def _integer(value: JSONValue) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _facts(value: JSONValue, path: tuple[str, ...] = (), *, root: bool = False) -> Iterator[pb.PublicFieldFact]:
    kind = pb.PublicFieldFact.Kind
    if value is None:
        yield _fact(path, kind.NULL_VALUE)
    elif isinstance(value, bool):
        yield _fact(path, kind.BOOLEAN, "boolean", value)
    elif isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise PreparationPlanError("Public numeric field must be finite")
        yield _fact(path, kind.NUMBER, "number", numeric)
    elif isinstance(value, str):
        yield _fact(path, kind.TEXT, "text", value)
    elif isinstance(value, list):
        yield _fact(path, kind.ARRAY, "count", len(value))
        for index, item in enumerate(value):
            yield from _facts(item, (*path, str(index)))
    elif isinstance(value, dict):
        state = value.get("state")
        if not root and isinstance(state, str):
            states = {"unknown": kind.UNKNOWN, "not_provided": kind.NOT_PROVIDED,
                      "not_applicable": kind.NOT_APPLICABLE}
            if len(value) == 1 and state in states:
                yield _fact(path, states[state])
                return
            if state == "known" and set(value) == {"state", "value"}:
                payload = value["value"]
                if not isinstance(payload, (dict, list)):
                    yield from _facts(payload, path)
                    return
                if isinstance(payload, dict) and set(payload) == {"kind", "value"}:
                    raw = payload["value"]
                    integer = _integer(raw)
                    if payload["kind"] == "integer" and integer is not None and -(2**63) <= integer < 2**63:
                        yield _fact(path, kind.EXACT_INTEGER, "integer", integer)
                        return
                    if payload["kind"] == "decimal" and isinstance(raw, str):
                        try:
                            finite = math.isfinite(float(raw))
                        except ValueError:
                            finite = False
                        if finite:
                            yield _fact(path, kind.EXACT_DECIMAL, "text", raw)
                            return
        yield _fact(path, kind.RECORD)
        for key in sorted(value):
            yield from _facts(value[key], (*path, key))
    else:
        raise PreparationPlanError("Unsupported public field value")


def public_record_input(plan: pb.EncodingPlan, tokens: Sequence[ModelToken]) -> pb.PreparationInput:
    """Publish raw field facts; leave ID lookup and asinh to the backend."""
    rows: list[pb.PublicRecordToken] = []
    for token in tokens:
        components: list[pb.PublicRecordComponent] = []
        for component in token.components:
            record = component.record
            components.append(pb.PublicRecordComponent(
                kind=record.kind, role=component.role, primary_definition=record.primary_definition_id,
                facts=list(_facts(record.fields, root=True)),
            ))
        rows.append(pb.PublicRecordToken(components=components))
    return pb.PreparationInput(plan_id=plan.plan_id, tokens=rows)


def _array(column: pb.PackedColumn | None, dtype: np.dtype, length: int) -> NDArray:
    if column is None:
        raise PreparationPlanError("Missing packed column")
    expected = {np.dtype("<i4"): pb.PackedColumn.DType.INT32_LE,
                np.dtype("<f4"): pb.PackedColumn.DType.FLOAT32_LE,
                np.dtype("bool"): pb.PackedColumn.DType.BOOL8}[dtype]
    if column.dtype != expected or column.length != length or len(column.data) != length * dtype.itemsize:
        raise PreparationPlanError("Packed column dtype or byte length mismatch")
    if dtype == np.dtype("bool") and any(value > 1 for value in column.data):
        raise PreparationPlanError("Packed presence column contains a non-boolean byte")
    result = np.frombuffer(column.data, dtype=dtype)
    if dtype == np.dtype("<f4") and not np.isfinite(result).all():
        raise PreparationPlanError("Packed column contains a non-finite number")
    # The protobuf bytes own this readonly view, including after the reply is gone.
    result.setflags(write=False)
    return result


def prepared_records(plan: pb.EncodingPlan, result: pb.PreparedPublicRecords, *,
                     expected_token_count: int, expected_record_count: int) -> PreparedEntityTokens:
    """Validate every external byte block and routing range before consumption."""
    from .mlx_model.inputs import PreparedEntityTokens, PreparedRecordColumns

    if result.plan_id != plan.plan_id or result.vocabulary_id != plan.vocabulary_id:
        raise PreparationPlanError("Prepared result uses another encoding identity")
    rows, count = result.record_count, result.token_count
    if count != expected_token_count or rows != expected_record_count:
        raise PreparationPlanError("Prepared result shape does not match the requested public facts")
    if len(result.columns) != 8 or rows > 1_000_000 or count > 1_000_000:
        raise PreparationPlanError("Invalid prepared result shape")
    columns = tuple(_array(column, np.dtype("<f4" if index in (3, 7) else "<i4"), rows)
                    for index, column in enumerate(result.columns))
    present = _array(result.present, np.dtype("bool"), rows * 8).reshape(rows, 8)
    owners = _array(result.field_owners, np.dtype("<i4"), rows)
    counts = _array(result.field_counts, np.dtype("<f4"), count)
    if rows and (owners.min() < 0 or owners.max() >= count or np.any(owners[1:] < owners[:-1])):
        raise PreparationPlanError("Prepared field owner is out of range or order")
    if not np.array_equal(counts, np.maximum(np.bincount(owners, minlength=count), 1).astype(np.float32)):
        raise PreparationPlanError("Prepared field counts do not match owners")
    maxima = (len(plan.fields), len(plan.fields), len(plan.fields), None,
              len(plan.categories), len(plan.definitions), len(plan.categories), None)
    for index, (column, maximum) in enumerate(zip(columns, maxima, strict=True)):
        if maximum is not None and (np.any(column < 0) or np.any(column > maximum)):
            raise PreparationPlanError("Prepared categorical ID is out of range")
        if np.any(column.view(np.uint32)[~present[:, index]] != 0):
            raise PreparationPlanError("Absent field contains nonzero data")
    tags = result.tag_rows.length if result.tag_rows is not None else 0
    components = result.tag_counts.length if result.tag_counts is not None else 0
    tag_rows = _array(result.tag_rows, np.dtype("<i4"), tags)
    tag_components = _array(result.tag_components, np.dtype("<i4"), tags)
    tag_counts = _array(result.tag_counts, np.dtype("<f4"), components)
    tagged_positions = _array(result.tagged_token_positions, np.dtype("<i4"), components)
    if tags and (np.any(tag_rows <= 0) or np.any(tag_rows > len(plan.mechanism_tags))
                 or np.any(tag_components < 0) or np.any(tag_components >= components)
                 or np.any(tag_components[1:] < tag_components[:-1])):
        raise PreparationPlanError("Prepared tag route is out of range")
    if components and (np.any(tagged_positions < 0) or np.any(tagged_positions >= count)):
        raise PreparationPlanError("Prepared tagged token is out of range")
    if not np.array_equal(tag_counts, np.bincount(tag_components, minlength=components).astype(np.float32)):
        raise PreparationPlanError("Prepared tag counts do not match routes")
    if np.any(tag_counts <= 0):
        raise PreparationPlanError("Prepared tag component is empty")
    return PreparedEntityTokens(plan.vocabulary_id, PreparedRecordColumns(columns, present), owners, counts,
                                tag_rows, tag_components, tag_counts, tagged_positions)


@dataclass(frozen=True, slots=True)
class PreparationMeasurement:
    input_encode_ns: int
    exchange_ns: int
    output_decode_ns: int
    native_prepare_ns: int
    native_allocated_bytes: int
    request_bytes: int
    reply_bytes: int
    native_peak_working_set_bytes: int
    native_input_decode_ns: int

    @property
    def total_ns(self) -> int:
        return self.input_encode_ns + self.exchange_ns + self.output_decode_ns


def _frame(payload: bytes) -> bytes:
    length = len(payload)
    if length > MAX_PAYLOAD_BYTES:
        raise PreparationPlanError("Preparation payload exceeds 64 MiB")
    prefix = bytearray()
    while length >= 128:
        prefix.append((length & 127) | 128)
        length >>= 7
    prefix.append(length)
    return bytes(prefix) + payload


class PreparationProbe:
    """Resident offline probe, installed once and reusable for fixed public frames."""

    def __init__(self, executable: Path, plan: pb.EncodingPlan, *, dotnet: str | Path = "dotnet") -> None:
        started = perf_counter_ns()
        self._process = subprocess.Popen([str(dotnet), str(executable)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.plan = plan
        request = _frame(pb.PreparationRequest(request=Oneof(field="install", value=plan)).to_binary())
        try:
            reply, reply_bytes = self._exchange(request)
        except BaseException:
            self.close()
            raise
        if reply.result is None or reply.result.field != "installed_plan_id" or reply.result.value != plan.plan_id:
            self.close()
            raise PreparationPlanError("Pure preparer rejected its encoding plan")
        self.install_ns = perf_counter_ns() - started
        self.install_request_bytes = len(request)
        self.install_reply_bytes = reply_bytes

    def _exchange(self, request: bytes) -> tuple[pb.PreparationReply, int]:
        process = self._process
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(request)
        process.stdin.flush()
        length = 0
        prefix = 0
        for shift in range(0, 35, 7):
            raw = process.stdout.read(1)
            if not raw or (shift == 28 and raw[0] > 15):
                raise PreparationPlanError("Pure preparer returned a truncated or invalid frame")
            prefix += 1
            length |= (raw[0] & 127) << shift
            if raw[0] < 128:
                break
        if length > MAX_PAYLOAD_BYTES:
            raise PreparationPlanError("Pure preparer result exceeds 64 MiB")
        body = process.stdout.read(length)
        if len(body) != length:
            raise PreparationPlanError("Pure preparer returned a truncated body")
        reply = pb.PreparationReply.from_binary(body)
        if reply.result is not None and reply.result.field == "error":
            raise PreparationPlanError(reply.result.value)
        return reply, prefix + length

    def prepare(self, tokens: Sequence[ModelToken]) -> tuple[PreparedEntityTokens, PreparationMeasurement]:
        started = perf_counter_ns()
        facts = public_record_input(self.plan, tokens)
        record_count = sum(len(component.facts) for token in facts.tokens for component in token.components)
        request = pb.PreparationRequest(request=Oneof(field="prepare", value=facts))
        wire = _frame(request.to_binary())
        encoded = perf_counter_ns()
        reply, reply_bytes = self._exchange(wire)
        received = perf_counter_ns()
        if reply.result is None or reply.result.field != "prepared":
            raise PreparationPlanError("Pure preparer returned no prepared result")
        prepared = prepared_records(self.plan, reply.result.value, expected_token_count=len(tokens),
                                    expected_record_count=record_count)
        ended = perf_counter_ns()
        return prepared, PreparationMeasurement(encoded - started, received - encoded, ended - received,
                                                reply.prepare_nanoseconds, reply.allocated_bytes,
                                                len(wire), reply_bytes, reply.peak_working_set_bytes,
                                                reply.input_decode_nanoseconds)

    def close(self) -> None:
        process = self._process
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()

    def sampled_resident_bytes(self) -> int | None:
        """Sample this child only; .NET PeakWorkingSet64 is unavailable on macOS."""
        try:
            sampled = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(self._process.pid)],
                                     check=False, capture_output=True, text=True)
        except (FileNotFoundError, PermissionError):
            return None
        value = sampled.stdout.strip()
        return int(value) * 1024 if sampled.returncode == 0 and value.isdecimal() else None

    def __enter__(self) -> PreparationProbe:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def assert_prepared_equal(left: PreparedEntityTokens, right: PreparedEntityTokens) -> None:
    """Compare CPU bit patterns, including signed zero and masked values."""
    arrays_left = (*left.records.columns, left.records.present, left.field_owners, left.field_counts,
                   left.tag_rows, left.tag_components, left.tag_counts, left.tagged_token_positions)
    arrays_right = (*right.records.columns, right.records.present, right.field_owners, right.field_counts,
                    right.tag_rows, right.tag_components, right.tag_counts, right.tagged_token_positions)
    if left.vocabulary_id != right.vocabulary_id:
        raise PreparationPlanError("CPU vocabulary identities differ")
    for index, (a, b) in enumerate(zip(arrays_left, arrays_right, strict=True)):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise PreparationPlanError(f"CPU column {index} differs at the bit level")


def compare_preparation(probe: PreparationProbe, baseline: EntityTokenPreparation,
                        batches: Sequence[Sequence[ModelToken]], *, rounds: int = 4) -> JSONObject:
    """Forward/reverse fixed-input comparison, charged through final CPU consumption.

    Common public-domain publication and Python scene normalization precede both
    arms. The B arm additionally transports its public record facts to this
    offline process. Post-action records never use a game process.
    """
    if rounds < 2 or not batches:
        raise ValueError("Use at least two rounds and one fixed public batch")
    python_times: list[int] = []
    native_times: list[int] = []
    encode_times: list[int] = []
    exchange_times: list[int] = []
    decode_times: list[int] = []
    allocation_bytes: list[int] = []
    native_peak_bytes: list[int] = []
    native_prepare_times: list[int] = []
    native_decode_times: list[int] = []
    request_bytes = reply_bytes = column_bytes = 0
    for iteration in range(rounds):
        selected = batches if iteration % 2 == 0 else tuple(reversed(batches))
        for tokens in selected:
            candidates = ("python", "csharp") if iteration % 2 == 0 else ("csharp", "python")
            outputs: dict[str, PreparedEntityTokens] = {}
            for candidate in candidates:
                if candidate == "python":
                    started = perf_counter_ns()
                    outputs[candidate] = baseline.prepare(tokens)
                    python_times.append(perf_counter_ns() - started)
                else:
                    outputs[candidate], measured = probe.prepare(tokens)
                    native_times.append(measured.total_ns)
                    encode_times.append(measured.input_encode_ns)
                    exchange_times.append(measured.exchange_ns)
                    decode_times.append(measured.output_decode_ns)
                    allocation_bytes.append(measured.native_allocated_bytes)
                    native_peak_bytes.append(measured.native_peak_working_set_bytes)
                    native_prepare_times.append(measured.native_prepare_ns)
                    native_decode_times.append(measured.native_input_decode_ns)
                    request_bytes += measured.request_bytes
                    reply_bytes += measured.reply_bytes
                    column_bytes += outputs[candidate].estimated_packed_bytes
            assert_prepared_equal(outputs["python"], outputs["csharp"])
    p50 = statistics.median
    def p95(values: list[int]) -> int:
        return sorted(values)[max(0, math.ceil(len(values) * .95) - 1)]
    return {
        "scope": "offline_public_scene_records", "production_backend": "python",
        "bitwise_equal": True, "samples": len(python_times),
        "plan_install_ns": probe.install_ns, "plan_request_bytes": probe.install_request_bytes,
        "plan_reply_bytes": probe.install_reply_bytes,
        "python_p50_ns": p50(python_times), "python_p95_ns": p95(python_times),
        "csharp_total_p50_ns": p50(native_times), "csharp_total_p95_ns": p95(native_times),
        "csharp_input_encode_p50_ns": p50(encode_times), "csharp_exchange_p50_ns": p50(exchange_times),
        "csharp_output_decode_p50_ns": p50(decode_times),
        "csharp_allocated_bytes_max": max(allocation_bytes),
        "csharp_prepare_p50_ns": p50(native_prepare_times),
        "csharp_prepare_warm_p50_ns": p50(native_prepare_times[len(batches):]),
        "csharp_prepare_warm_p95_ns": p95(native_prepare_times[len(batches):]),
        "python_warm_p50_ns": p50(python_times[len(batches):]),
        "python_warm_p95_ns": p95(python_times[len(batches):]),
        "csharp_total_warm_p50_ns": p50(native_times[len(batches):]),
        "csharp_total_warm_p95_ns": p95(native_times[len(batches):]),
        "csharp_input_decode_p50_ns": p50(native_decode_times),
        "csharp_peak_working_set_bytes": max(native_peak_bytes) or None,
        "csharp_sampled_resident_bytes": probe.sampled_resident_bytes(),
        "python_process_peak_rss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "extra_request_bytes": request_bytes, "extra_reply_bytes": reply_bytes,
        "prepared_column_bytes": column_bytes,
        "csharp_repeated_total_wins": all(b < a for a, b in zip(python_times, native_times, strict=True)),
        "common_publication_cost_included": False,
    }


def compare_publication(probe: PreparationProbe, baseline: EntityTokenPreparation,
                        batches: Sequence[Sequence[ModelToken]], *, rounds: int = 4) -> JSONObject:
    """Compare when the producer already owns the same immutable public facts.

    Fixtures are installed once before either arm. Each measured request names
    a fixture; A returns authoritative facts then prepares in Python, while B
    returns those same facts plus C# columns. A reuses the corresponding Python
    ModelTokens, so it is a conservative baseline without fact-to-token rebuild.
    This measures a public-record publisher, not game-to-record normalization.
    """
    if rounds < 2 or not batches:
        raise ValueError("Use at least two rounds and one fixed public batch")
    installed: list[tuple[str, int, int]] = []
    installation_started = perf_counter_ns()
    installation_request_bytes = installation_reply_bytes = 0
    for tokens in batches:
        facts = public_record_input(probe.plan, tokens)
        source = facts.to_binary()
        identifier = hashlib.sha256(source).hexdigest()
        fixture = pb.PublicFixture(fixture_id=identifier, facts=facts)
        request = _frame(pb.PreparationRequest(request=Oneof(field="install_fixture", value=fixture)).to_binary())
        reply, received_bytes = probe._exchange(request)
        if reply.result is None or reply.result.field != "installed_fixture_id" or reply.result.value != identifier:
            raise PreparationPlanError("Pure publisher did not install the public fixture")
        installation_request_bytes += len(request)
        installation_reply_bytes += received_bytes
        installed.append((identifier, len(source), sum(
            len(component.facts) for token in facts.tokens for component in token.components)))
    installation_ns = perf_counter_ns() - installation_started
    python_times: list[int] = []
    csharp_times: list[int] = []
    pure_times: list[int] = []
    python_reply_bytes = csharp_reply_bytes = authoritative_bytes = 0
    native_allocated_bytes = 0
    native_peak_bytes = 0
    for iteration in range(rounds):
        indices = range(len(batches)) if iteration % 2 == 0 else reversed(range(len(batches)))
        for index in indices:
            identifier, fact_bytes, record_count = installed[index]
            candidates = (False, True) if iteration % 2 == 0 else (True, False)
            outputs: dict[bool, PreparedEntityTokens] = {}
            for native in candidates:
                started = perf_counter_ns()
                command = pb.PublishFixture(fixture_id=identifier, prepare=native)
                request = _frame(pb.PreparationRequest(request=Oneof(field="publish_fixture", value=command)).to_binary())
                reply, received_bytes = probe._exchange(request)
                if reply.result is None or reply.result.field != "publication":
                    raise PreparationPlanError("Pure publisher returned no public record publication")
                publication = reply.result.value
                if (publication.fixture_id != identifier or publication.facts is None
                    or publication.facts.plan_id != probe.plan.plan_id
                    or len(publication.facts.tokens) != len(batches[index])):
                    raise PreparationPlanError("Pure publisher returned different authoritative facts")
                authoritative_bytes += fact_bytes
                if native:
                    if publication.prepared is None:
                        raise PreparationPlanError("Pure publisher returned no prepared columns")
                    outputs[native] = prepared_records(probe.plan, publication.prepared,
                        expected_token_count=len(batches[index]), expected_record_count=record_count)
                    csharp_times.append(perf_counter_ns() - started)
                    csharp_reply_bytes += received_bytes
                    pure_times.append(reply.prepare_nanoseconds)
                    native_allocated_bytes = max(native_allocated_bytes, reply.allocated_bytes)
                    native_peak_bytes = max(native_peak_bytes, reply.peak_working_set_bytes)
                else:
                    if publication.prepared is not None:
                        raise PreparationPlanError("Baseline publisher unexpectedly prepared columns")
                    outputs[native] = baseline.prepare(batches[index])
                    python_times.append(perf_counter_ns() - started)
                    python_reply_bytes += received_bytes
            assert_prepared_equal(outputs[False], outputs[True])
    warm = len(batches)
    def p95(values: list[int]) -> int:
        return sorted(values)[max(0, math.ceil(len(values) * .95) - 1)]
    return {
        "scope": "resident_public_record_publication", "bitwise_equal": True,
        "samples": len(python_times), "production_backend": "python",
        "plan_install_ns": probe.install_ns, "plan_request_bytes": probe.install_request_bytes,
        "plan_reply_bytes": probe.install_reply_bytes,
        "fixture_install_ns": installation_ns,
        "fixture_request_bytes": installation_request_bytes,
        "fixture_reply_bytes": installation_reply_bytes,
        "python_publish_consume_p50_ns": statistics.median(python_times),
        "python_publish_consume_p95_ns": p95(python_times),
        "csharp_publish_consume_p50_ns": statistics.median(csharp_times),
        "csharp_publish_consume_p95_ns": p95(csharp_times),
        "python_warm_p50_ns": statistics.median(python_times[warm:]),
        "python_warm_p95_ns": p95(python_times[warm:]),
        "csharp_warm_p50_ns": statistics.median(csharp_times[warm:]),
        "csharp_warm_p95_ns": p95(csharp_times[warm:]),
        "csharp_prepare_warm_p50_ns": statistics.median(pure_times[warm:]),
        "python_reply_bytes": python_reply_bytes, "csharp_reply_bytes": csharp_reply_bytes,
        "authoritative_fact_bytes_both_arms": authoritative_bytes,
        "csharp_extra_reply_bytes": csharp_reply_bytes - python_reply_bytes,
        "csharp_native_allocated_bytes_max": native_allocated_bytes,
        "csharp_peak_resident_bytes": native_peak_bytes or None,
        "csharp_sampled_resident_bytes": probe.sampled_resident_bytes(),
        "csharp_repeated_total_wins": all(b < a for a, b in zip(python_times, csharp_times, strict=True)),
        "game_normalization_measured": False,
        "fact_publication_cost_included": True,
    }


def read_public_fixture(path: Path, expected_sha256: str) -> tuple[EntityVocabulary, tuple[tuple[ModelToken, ...], ...]]:
    """Load a small explicitly identified public-record fixture exactly once."""
    from .mlx_model.inputs import (
        EntityRecord,
        EntityVocabulary,
        ModelToken,
        TokenComponent,
    )

    raw = path.read_bytes()
    if len(raw) > MAX_PAYLOAD_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PreparationPlanError("Public fixture size or content identity mismatch")
    fixture = json_object(load_json(raw), "public preparation fixture")
    vocabulary = EntityVocabulary.from_json(json_object(fixture.get("vocabulary"), "fixture vocabulary"))
    if fixture.get("catalog_id") != vocabulary.definition_catalog_id:
        raise PreparationPlanError("Public fixture catalog identity mismatch")
    frames = fixture.get("frames")
    if not isinstance(frames, list) or not 0 < len(frames) <= 64:
        raise PreparationPlanError("Public fixture requires 1 to 64 frames")
    batches: list[tuple[ModelToken, ...]] = []
    for raw_frame in frames:
        frame = json_object(raw_frame, "public fixture frame")
        rows = frame.get("tokens")
        if not isinstance(rows, list):
            raise PreparationPlanError("Public fixture frame has no token records")
        tokens: list[ModelToken] = []
        for raw_token in rows:
            token = json_object(raw_token, "public fixture token")
            raw_components = token.get("components")
            if not isinstance(raw_components, list):
                raise PreparationPlanError("Public fixture token has no components")
            components: list[TokenComponent] = []
            for raw_component in raw_components:
                component = json_object(raw_component, "public fixture component")
                kind, role = component.get("kind"), component.get("role")
                if not isinstance(kind, str) or (role is not None and not isinstance(role, str)):
                    raise PreparationPlanError("Public fixture component has invalid kind or role")
                fields = json_object(component.get("fields"), "public fixture component fields")
                components.append(TokenComponent(EntityRecord(kind, fields), role))
            tokens.append(ModelToken(components=tuple(components)))
        batches.append(tuple(tokens))
    return vocabulary, tuple(batches)


def _main() -> None:
    import argparse
    import json

    from .mlx_model.inputs import EntityTokenPreparation

    parser = argparse.ArgumentParser(description="Compare source-owned public publication and CPU preparation")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--probe", type=Path, default=Path(
        "vendor/sts2-cli/tests/Preparation.Checks/bin/Release/net9.0/Preparation.Checks.dll"))
    parser.add_argument("--dotnet", type=Path, default=Path(".local/runtime/dotnet/dotnet"))
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--mode", choices=("source-owned", "offline", "both"), default="source-owned")
    args = parser.parse_args()
    vocabulary, batches = read_public_fixture(args.fixture, args.sha256)
    with PreparationProbe(args.probe, encoding_plan(vocabulary), dotnet=args.dotnet) as probe:
        baseline = EntityTokenPreparation(vocabulary)
        if args.mode == "both":
            result: JSONObject = {
                "offline": compare_preparation(probe, baseline, batches, rounds=args.rounds),
                "source_owned": compare_publication(probe, baseline, batches, rounds=args.rounds),
            }
        elif args.mode == "offline":
            result = compare_preparation(probe, baseline, batches, rounds=args.rounds)
        else:
            result = compare_publication(probe, baseline, batches, rounds=args.rounds)
    result["fixture_sha256"] = args.sha256
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    _main()
