"""Atomically retain one privacy-projected native trace outcome.

The writer accepts collector results, never caller-built projected bytes. It
persists one deterministic safe envelope and has no driver, RCA, or SUT role.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import importlib
import json
import os
import re
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Protocol, cast

_SCHEMA: Final = "native-media-trace-artifact-v1"
_ARTIFACT_NAME: Final = "native-media-trace.safe.json.gz"
_CAPTURE_ARTIFACT_NAME: Final = "capture-observation.json.gz"
_METADATA_ALLOWANCE: Final = 16 * 1024
_SAFE_INTEGER: Final = 2**53
_RUN_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_KNOWN_COLLECTOR_FAILURES: Final = {
    "bridge_expose",
    "bridge_poll",
    "chunk_limit",
    "completion_duplicate",
    "completion_missing",
    "completion_wait",
    "configuration",
    "data_loss",
    "deadline",
    "decoded_size_limit",
    "empty_non_eof",
    "invalid_base64",
    "invalid_json",
    "invalid_schema",
    "invalid_utf8",
    "malformed_chunk",
    "malformed_completion",
    "malformed_stream",
    "poll_evaluate",
    "stream_read",
    "tracing_end",
    "tracing_start",
    "unsupported_compression",
    "unsupported_format",
}


class NativeTraceMetadata(Protocol):
    @property
    def completion_count(self) -> object: ...

    @property
    def chunks_read(self) -> object: ...

    @property
    def decoded_bytes(self) -> object: ...

    @property
    def eof_received(self) -> object: ...

    @property
    def data_loss_occurred(self) -> object: ...

    @property
    def schema(self) -> object: ...

    @property
    def cleanup_errors(self) -> object: ...

    @property
    def failure_category(self) -> object: ...

    @property
    def failure_message(self) -> object: ...

    @property
    def sha256(self) -> object: ...


class NativeTraceResult(Protocol):
    @property
    def raw_json(self) -> object: ...

    @property
    def metadata(self) -> NativeTraceMetadata: ...


class ProjectionLimits(Protocol):
    max_input_bytes: int
    max_output_bytes: int
    max_events: int
    max_aliases: int
    max_omission_details: int
    max_id2_depth: int
    max_id2_nodes: int
    max_key_length: int
    max_canonical_id2_bytes: int


class ProjectionMetadata(Protocol):
    policy_version: str
    limits: ProjectionLimits
    input_sha256: str
    output_sha256: str | None
    input_bytes: int
    output_bytes: int
    input_count: int
    valid_count: int
    marker_count: int
    schema_hole_count: int
    omitted_count: int
    sink_alias_count: int
    counter_alias_count: int
    root_extra_count: int
    marker_args_omitted_count: int
    failure_category: str | None
    failure_message: str | None


class _ProjectionResult(Protocol):
    safe_json: bytes | None
    metadata: ProjectionMetadata


class _ProjectionLimitsFactory(Protocol):
    def __call__(self, **kwargs: object) -> ProjectionLimits: ...


class _Project(Protocol):
    def __call__(
        self,
        raw_json: bytes,
        *,
        marker_names: tuple[str, ...],
        limits: ProjectionLimits,
    ) -> _ProjectionResult: ...


class _ProjectorModule(Protocol):
    ProjectionLimits: _ProjectionLimitsFactory
    project_native_media_trace: _Project


_PROJECTOR = cast(
    "_ProjectorModule",
    importlib.import_module("tests.utils.native_media_trace_projection"),
)


@dataclass(frozen=True, slots=True)
class PersistedNativeTrace:
    """Immutable path and size accounting for one published safe envelope."""

    outcome: str
    available: bool
    run_directory: Path = field(repr=False)
    artifact_path: Path = field(repr=False)
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int


@dataclass(frozen=True, slots=True)
class _PublishedArtifact:
    """Private filename-neutral publication accounting."""

    run_directory: Path = field(repr=False)
    artifact_path: Path = field(repr=False)
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int


@dataclass(slots=True)
class _OwnedFd:
    """Track one descriptor's identity and whether its close was already consumed."""

    descriptor: int = -1
    identity: tuple[int, int, int] | None = None
    close_attempted: bool = False
    retired: bool = False


@dataclass(frozen=True, slots=True)
class _CollectorFacts:
    admitted: bool
    completion_count: int
    chunks_read: int
    decoded_bytes: int
    eof_received: bool
    data_loss_occurred: bool | None
    schema: str | None
    cleanup_error_count: int
    failure_category: str | None
    failure_category_omitted: bool
    failure_message: str | None
    failure_message_omitted: bool

    def json(self) -> dict[str, object]:
        return {
            "admitted": self.admitted,
            "completion_count": self.completion_count,
            "chunks_read": self.chunks_read,
            "decoded_bytes": self.decoded_bytes,
            "eof_received": self.eof_received,
            "data_loss_occurred": self.data_loss_occurred,
            "schema": self.schema,
            "cleanup_error_count": self.cleanup_error_count,
            "failure_category": self.failure_category,
            "failure_category_omitted": self.failure_category_omitted,
            "failure_message": self.failure_message,
            "failure_message_omitted": self.failure_message_omitted,
        }


def persist_native_media_trace(
    trace_result: NativeTraceResult,
    *,
    marker_names: tuple[str, ...],
    artifact_root: Path,
    run_id: str,
    limits: ProjectionLimits | None = None,
) -> PersistedNativeTrace:
    """Project and atomically publish one bounded safe native-trace envelope.

    Args:
        trace_result: Ephemeral collector result. Raw bytes, when present, are
            projected internally and are never written or returned.
        marker_names: Exact caller-owned markers passed to the verified projector.
        artifact_root: Existing trusted current-user-owned artifact directory.
        run_id: Unique bounded ASCII path segment for the owned run directory.
        limits: Optional tighten-only projector limits.

    Returns:
        Frozen path, outcome, hash, and size accounting. ``available`` is true
        only for an admitted collector result with an available projection.

    Raises:
        ValueError: Caller configuration or collector metadata is invalid.
        FileExistsError: The run directory or final artifact already exists.
        NotImplementedError: Required POSIX no-follow/dir-fd primitives are absent.
        OSError: Root validation, creation, write, sync, publication, or cleanup
            fails. Cleanup never replaces the primary exception.

    Example:
        ``saved = persist_native_media_trace(result, marker_names=markers, artifact_root=root, run_id="run-1")``
    """
    _validate_run_id(run_id)
    _require_posix_primitives()
    selected_limits = _validated_limits(limits)
    facts = _collector_facts(trace_result)
    raw_json = cast("bytes | None", trace_result.raw_json)

    projection = None
    safe_projection: object | None = None
    projection_metadata: dict[str, object] | None = None
    if raw_json is not None:
        projection = _PROJECTOR.project_native_media_trace(
            raw_json,
            marker_names=marker_names,
            limits=selected_limits,
        )
        if projection.safe_json is not None:
            decoded: object = json.loads(projection.safe_json)
            if not isinstance(decoded, dict):
                raise ValueError("projection safe_json is not an object")
            raw_projection = cast("dict[object, object]", decoded)
            if not all(isinstance(key, str) for key in raw_projection):
                raise ValueError("projection safe_json has non-string keys")
            safe_projection = cast("dict[str, object]", raw_projection)
        projection_metadata = _projection_metadata(projection.metadata)

    if raw_json is None:
        outcome = "collector_unavailable"
    elif not facts.admitted:
        outcome = "collector_unavailable"
    elif projection is None or projection.safe_json is None:
        outcome = "projection_unavailable"
    else:
        outcome = "projected"

    envelope: dict[str, object] = {
        "schema": _SCHEMA,
        "outcome": outcome,
        "collector": facts.json(),
        "safe_projection": safe_projection,
        "projection_metadata": projection_metadata,
    }
    encoded = json.dumps(
        envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(encoded) > selected_limits.max_output_bytes + _METADATA_ALLOWANCE:
        raise ValueError("artifact envelope exceeds bounded output allowance")
    compressed = gzip.compress(encoded, compresslevel=6, mtime=0)
    published = _publish(
        compressed,
        uncompressed_bytes=len(encoded),
        artifact_root=artifact_root,
        run_id=run_id,
    )
    return PersistedNativeTrace(
        outcome=outcome,
        available=outcome == "projected",
        run_directory=published.run_directory,
        artifact_path=published.artifact_path,
        artifact_sha256=published.artifact_sha256,
        compressed_bytes=published.compressed_bytes,
        uncompressed_bytes=published.uncompressed_bytes,
    )


def _collector_facts(trace_result: NativeTraceResult) -> _CollectorFacts:
    """Validate and curate collector metadata without retaining private text."""
    metadata = trace_result.metadata
    completion_count = _bounded_count("completion_count", metadata.completion_count)
    chunks_read = _bounded_count("chunks_read", metadata.chunks_read)
    decoded_bytes = _bounded_count("decoded_bytes", metadata.decoded_bytes)
    eof_received = metadata.eof_received
    data_loss_occurred = metadata.data_loss_occurred
    schema = metadata.schema
    cleanup_errors = metadata.cleanup_errors
    failure_category = metadata.failure_category
    failure_message = metadata.failure_message
    sha256 = metadata.sha256
    if not isinstance(eof_received, bool):
        raise ValueError("eof_received must be bool")
    if data_loss_occurred is not None and not isinstance(data_loss_occurred, bool):
        raise ValueError("data_loss_occurred must be bool or None")
    if schema is not None and not isinstance(schema, str):
        raise ValueError("schema must be str or None")
    if schema not in {None, "traceEvents"}:
        raise ValueError("schema must be traceEvents or None")
    if not isinstance(cleanup_errors, tuple):
        raise ValueError("cleanup_errors must be a tuple of strings")
    cleanup_values = cast("tuple[object, ...]", cleanup_errors)
    if not all(isinstance(error, str) for error in cleanup_values):
        raise ValueError("cleanup_errors must be a tuple of strings")
    if failure_category is not None and not isinstance(failure_category, str):
        raise ValueError("failure_category must be str or None")
    if failure_message is not None and not isinstance(failure_message, str):
        raise ValueError("failure_message must be str or None")
    if sha256 is not None and not isinstance(sha256, str):
        raise ValueError("sha256 must be str or None")

    raw_json = trace_result.raw_json
    if raw_json is not None and not isinstance(raw_json, bytes):
        raise ValueError("raw_json must be bytes or None")
    cleanup_count = len(cleanup_values)
    admitted = False
    if raw_json is not None:
        if failure_category is not None:
            raise ValueError("failure_category must be None when raw_json is present")
        if failure_message is not None:
            raise ValueError("failure_message must be None when raw_json is present")
        if data_loss_occurred is not False:
            raise ValueError(
                "data_loss_occurred must be False when raw_json is present"
            )
        if eof_received is not True:
            raise ValueError("eof_received must be True when raw_json is present")
        if schema != "traceEvents":
            raise ValueError("schema must be traceEvents when raw_json is present")
        if decoded_bytes != len(raw_json):
            raise ValueError("decoded_bytes must equal raw_json length")
        if chunks_read <= 0:
            raise ValueError("chunks_read must be positive when raw_json is present")
        if completion_count != 1:
            raise ValueError("completion_count must be one when raw_json is present")
        digest = hashlib.sha256(raw_json).hexdigest()
        if sha256 != digest:
            raise ValueError("sha256 must match raw_json")
        admitted = cleanup_count == 0
    elif sha256 is not None:
        raise ValueError("sha256 must be None when raw_json is absent")

    category_omitted = False
    category = failure_category
    if category is not None and category not in _KNOWN_COLLECTOR_FAILURES:
        category = "unsupported_failure"
        category_omitted = True
    message_omitted = failure_message is not None
    message = "collector_reported_failure" if message_omitted else None
    return _CollectorFacts(
        admitted=admitted,
        completion_count=completion_count,
        chunks_read=chunks_read,
        decoded_bytes=decoded_bytes,
        eof_received=eof_received,
        data_loss_occurred=data_loss_occurred,
        schema=schema,
        cleanup_error_count=cleanup_count,
        failure_category=category,
        failure_category_omitted=category_omitted,
        failure_message=message,
        failure_message_omitted=message_omitted,
    )


def _bounded_count(name: str, value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= _SAFE_INTEGER
    ):
        raise ValueError(f"{name} must be a nonnegative safe integer")
    return value


def _projection_metadata(metadata: ProjectionMetadata) -> dict[str, object]:
    limits = metadata.limits
    return {
        "policy_version": metadata.policy_version,
        "limits": {
            "max_input_bytes": limits.max_input_bytes,
            "max_output_bytes": limits.max_output_bytes,
            "max_events": limits.max_events,
            "max_aliases": limits.max_aliases,
            "max_omission_details": limits.max_omission_details,
            "max_id2_depth": limits.max_id2_depth,
            "max_id2_nodes": limits.max_id2_nodes,
            "max_key_length": limits.max_key_length,
            "max_canonical_id2_bytes": limits.max_canonical_id2_bytes,
        },
        "input_sha256": metadata.input_sha256,
        "output_sha256": metadata.output_sha256,
        "input_bytes": metadata.input_bytes,
        "output_bytes": metadata.output_bytes,
        "input_count": metadata.input_count,
        "valid_count": metadata.valid_count,
        "marker_count": metadata.marker_count,
        "schema_hole_count": metadata.schema_hole_count,
        "omitted_count": metadata.omitted_count,
        "sink_alias_count": metadata.sink_alias_count,
        "counter_alias_count": metadata.counter_alias_count,
        "root_extra_count": metadata.root_extra_count,
        "marker_args_omitted_count": metadata.marker_args_omitted_count,
        "failure_category": metadata.failure_category,
        "failure_message": metadata.failure_message,
    }


def _validated_limits(limits: ProjectionLimits | None) -> ProjectionLimits:
    """Reconstruct limits through the verified class to reject structural forgeries."""
    if limits is None:
        return _PROJECTOR.ProjectionLimits()
    return _PROJECTOR.ProjectionLimits(
        max_input_bytes=limits.max_input_bytes,
        max_output_bytes=limits.max_output_bytes,
        max_events=limits.max_events,
        max_aliases=limits.max_aliases,
        max_omission_details=limits.max_omission_details,
        max_id2_depth=limits.max_id2_depth,
        max_id2_nodes=limits.max_id2_nodes,
        max_key_length=limits.max_key_length,
        max_canonical_id2_bytes=limits.max_canonical_id2_bytes,
    )


def _validate_run_id(run_id: object) -> None:
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("run_id must be a bounded ASCII path segment")


def _require_posix_primitives() -> None:
    for name in ("O_NOFOLLOW", "O_DIRECTORY", "link"):
        if not hasattr(os, name):
            raise NotImplementedError(f"required primitive {name} is unavailable")
    for operation in (os.open, os.mkdir, os.link, os.unlink, os.rmdir, os.stat):
        if operation not in os.supports_dir_fd:
            raise NotImplementedError(
                f"required primitive {getattr(operation, '__name__', 'dir_fd')} lacks dir_fd"
            )
    if os.link not in os.supports_follow_symlinks:
        raise NotImplementedError("required primitive link lacks follow_symlinks")


def _publish(
    compressed: bytes,
    *,
    uncompressed_bytes: int,
    artifact_root: Path,
    run_id: str,
    artifact_name: Literal[
        "native-media-trace.safe.json.gz", "capture-observation.json.gz"
    ] = _ARTIFACT_NAME,
) -> _PublishedArtifact:
    """Publish complete bytes through held no-follow directory descriptors."""
    if artifact_name not in {_ARTIFACT_NAME, _CAPTURE_ARTIFACT_NAME}:
        raise ValueError("unsupported fixed artifact name")
    root = _OwnedFd()
    run = _OwnedFd()
    temporary = _OwnedFd()
    temp_name: str | None = None
    published = False
    run_created = False
    try:
        root.descriptor = os.open(
            artifact_root,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        root_stat = os.fstat(root.descriptor)
        root.identity = _identity(root_stat)
        if not stat.S_ISDIR(root_stat.st_mode):
            raise NotADirectoryError("artifact_root is not a directory")
        if root_stat.st_uid != os.geteuid():
            raise PermissionError("artifact_root owner does not match current user")
        if stat.S_IMODE(root_stat.st_mode) & 0o022:
            raise PermissionError("artifact_root must not be group/world writable")

        os.mkdir(run_id, 0o700, dir_fd=root.descriptor)
        run_created = True
        run.descriptor = os.open(
            run_id,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=root.descriptor,
        )
        run_stat = os.fstat(run.descriptor)
        if not stat.S_ISDIR(run_stat.st_mode) or run_stat.st_uid != os.geteuid():
            raise PermissionError("run directory owner/type validation failed")
        os.fchmod(run.descriptor, 0o700)
        run.identity = _identity(os.fstat(run.descriptor))

        temp_name = f".{artifact_name}.{secrets.token_hex(8)}.tmp"
        temporary.descriptor = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=run.descriptor,
        )
        os.fchmod(temporary.descriptor, 0o600)
        temporary.identity = _identity(os.fstat(temporary.descriptor))
        _write_all(temporary.descriptor, compressed)
        os.fsync(temporary.descriptor)
        close_error, close_cleanup_failed = _close_owned((temporary,))
        if close_error is not None:
            if close_cleanup_failed:
                _add_cleanup_note(close_error)
            raise close_error

        os.link(
            temp_name,
            artifact_name,
            src_dir_fd=run.descriptor,
            dst_dir_fd=run.descriptor,
            follow_symlinks=False,
        )
        published = True
        os.unlink(temp_name, dir_fd=run.descriptor)
        temp_name = None
        os.fsync(run.descriptor)
        os.fsync(root.descriptor)
    except BaseException as primary:
        cleanup_failed = _rollback(
            root=root,
            run=run,
            run_id=run_id,
            temp_name=temp_name,
            published=published,
            run_created=run_created,
            artifact_name=artifact_name,
        )
        close_error, close_cleanup_failed = _close_owned((temporary, run, root))
        if cleanup_failed or close_cleanup_failed or close_error is not None:
            _add_cleanup_note(primary)
        raise

    close_error, close_cleanup_failed = _close_owned((run, root))
    if close_error is not None:
        if close_cleanup_failed:
            _add_cleanup_note(close_error)
        raise close_error

    run_directory = artifact_root / run_id
    artifact_path = run_directory / artifact_name
    return _PublishedArtifact(
        run_directory=run_directory,
        artifact_path=artifact_path,
        artifact_sha256=hashlib.sha256(compressed).hexdigest(),
        compressed_bytes=len(compressed),
        uncompressed_bytes=uncompressed_bytes,
    )


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.write(descriptor, view[written:])
        if count <= 0:
            raise OSError("artifact write made no progress")
        written += count


def _identity(status: os.stat_result) -> tuple[int, int, int]:
    return status.st_dev, status.st_ino, status.st_mode


def _close_owned(
    descriptors: tuple[_OwnedFd, ...],
) -> tuple[BaseException | None, bool]:
    """Close owned descriptors without touching an ambiguous reused number."""
    first_error: BaseException | None = None
    cleanup_failed = False
    for owned in descriptors:
        error, secondary_failed = _close_one(owned)
        cleanup_failed = cleanup_failed or secondary_failed
        if first_error is None and error is not None:
            first_error = error
        elif first_error is not None and error is not None:
            cleanup_failed = True
    return first_error, cleanup_failed


def _close_one(owned: _OwnedFd) -> tuple[BaseException | None, bool]:
    """Consume one owned close, probing identity before every repeated attempt."""
    if owned.descriptor < 0 or owned.retired:
        return None, False
    secondary_failed = False
    if owned.close_attempted:
        matches, probe_failed = _probe_owned(owned)
        secondary_failed = secondary_failed or probe_failed
        if matches is not True:
            if matches is False:
                owned.retired = True
            return None, secondary_failed
    elif owned.identity is None:
        _matches, probe_failed = _probe_owned(owned)
        secondary_failed = secondary_failed or probe_failed

    owned.close_attempted = True
    try:
        os.close(owned.descriptor)
        owned.retired = True
        return None, secondary_failed
    except BaseException as error:
        primary = error

    matches, probe_failed = _probe_owned(owned)
    secondary_failed = secondary_failed or probe_failed
    if matches is False:
        owned.retired = True
        return primary, secondary_failed
    if matches is not True:
        return primary, True
    try:
        os.close(owned.descriptor)
        owned.retired = True
    except BaseException:
        secondary_failed = True
        matches_after, final_probe_failed = _probe_owned(owned)
        secondary_failed = secondary_failed or final_probe_failed
        if matches_after is False:
            owned.retired = True
    return primary, secondary_failed


def _probe_owned(owned: _OwnedFd) -> tuple[bool | None, bool]:
    """Probe at most twice; a one-shot probe failure cannot mask close ownership."""
    probe_failed = False
    for _attempt in range(2):
        try:
            current = _identity(os.fstat(owned.descriptor))
        except OSError as error:
            if error.errno == errno.EBADF:
                return False, probe_failed
            probe_failed = True
            continue
        except BaseException:
            probe_failed = True
            continue
        if owned.identity is None:
            owned.identity = current
        return current == owned.identity, probe_failed
    return None, True


def _add_cleanup_note(primary: BaseException) -> None:
    notes = getattr(primary, "__notes__", ())
    if "artifact cleanup failed" not in notes:
        primary.add_note("artifact cleanup failed")


def _rollback(
    *,
    root: _OwnedFd,
    run: _OwnedFd,
    run_id: str,
    temp_name: str | None,
    published: bool,
    run_created: bool,
    artifact_name: Literal[
        "native-media-trace.safe.json.gz", "capture-observation.json.gz"
    ] = _ARTIFACT_NAME,
) -> bool:
    """Best-effort rollback; return whether any cleanup operation failed."""
    failed = False
    if run.descriptor >= 0 and not run.retired:
        if published:
            try:
                os.unlink(artifact_name, dir_fd=run.descriptor)
            except BaseException:
                failed = True
        if temp_name is not None:
            try:
                os.unlink(temp_name, dir_fd=run.descriptor)
            except BaseException:
                failed = True
        try:
            os.fsync(run.descriptor)
        except BaseException:
            failed = True
    if run_created and root.descriptor >= 0 and not root.retired:
        try:
            os.rmdir(run_id, dir_fd=root.descriptor)
        except BaseException:
            failed = True
        try:
            os.fsync(root.descriptor)
        except BaseException:
            failed = True
    return failed
