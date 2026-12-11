"""Contracts for atomically retaining privacy-projected native trace outcomes."""

from __future__ import annotations

import ast
import errno
import gzip
import hashlib
import importlib
import importlib.util
import json
import os
import stat
from dataclasses import FrozenInstanceError, asdict, dataclass, is_dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest

_MODULE = "tests.utils.native_trace_artifact"
_TRACE_MODULE = "tests.utils.native_trace"
_PROJECTOR_MODULE = "tests.utils.native_media_trace_projection"
_ARTIFACT_NAME = "native-media-trace.safe.json.gz"
_MARKERS = ("owned-start", "owned-end")


class _CollectorMetadataFactory(Protocol):
    def __call__(self, **kwargs: object) -> object: ...


class _TraceResultFactory(Protocol):
    def __call__(self, *, raw_json: bytes | None, metadata: object) -> object: ...


class _TraceModule(Protocol):
    NativeTraceMetadata: _CollectorMetadataFactory
    NativeTraceResult: _TraceResultFactory


class _LimitsView(Protocol):
    max_input_bytes: int
    max_output_bytes: int
    max_events: int
    max_aliases: int
    max_omission_details: int
    max_id2_depth: int
    max_id2_nodes: int
    max_key_length: int
    max_canonical_id2_bytes: int


class _LimitsFactory(Protocol):
    def __call__(self, **kwargs: object) -> _LimitsView: ...


class _DirectProjection(Protocol):
    safe_json: bytes | None
    metadata: object


class _DirectProject(Protocol):
    def __call__(
        self,
        raw_json: bytes,
        *,
        marker_names: tuple[str, ...],
        limits: object | None = None,
    ) -> _DirectProjection: ...


class _ProjectorModule(Protocol):
    ProjectionLimits: _LimitsFactory
    project_native_media_trace: _DirectProject


class _Persisted(Protocol):
    outcome: str
    available: bool
    run_directory: Path
    artifact_path: Path
    artifact_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int


class _Persist(Protocol):
    def __call__(
        self,
        trace_result: object,
        *,
        marker_names: tuple[str, ...],
        artifact_root: Path,
        run_id: str,
        limits: object | None = None,
    ) -> _Persisted: ...


class _ArtifactModule(Protocol):
    persist_native_media_trace: _Persist


class _Link(Protocol):
    def __call__(
        self,
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None: ...


class _Fsync(Protocol):
    def __call__(self, descriptor: int) -> None: ...


class _Geteuid(Protocol):
    def __call__(self) -> int: ...


class _Unlink(Protocol):
    def __call__(self, path: str, *, dir_fd: int | None = None) -> None: ...


class _Close(Protocol):
    def __call__(self, descriptor: int) -> None: ...


class _Open(Protocol):
    def __call__(
        self,
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int: ...


class _Fstat(Protocol):
    def __call__(self, descriptor: int) -> os.stat_result: ...


class _Fchmod(Protocol):
    def __call__(self, descriptor: int, mode: int) -> None: ...


class _OsModule(Protocol):
    link: _Link
    fsync: _Fsync
    geteuid: _Geteuid
    unlink: _Unlink
    close: _Close
    open: _Open
    fstat: _Fstat
    fchmod: _Fchmod
    supports_dir_fd: set[object]
    supports_follow_symlinks: set[object]


class _ArtifactInternals(Protocol):
    os: _OsModule


@dataclass(frozen=True, slots=True)
class _ForgedLimits:
    max_input_bytes: int
    max_output_bytes: int
    max_events: int
    max_aliases: int
    max_omission_details: int
    max_id2_depth: int
    max_id2_nodes: int
    max_key_length: int
    max_canonical_id2_bytes: int


def _artifact_raw_module() -> ModuleType:
    """Import lazily so feature absence is a test failure, not collection error."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    return importlib.import_module(_MODULE)


def _artifact_module() -> _ArtifactModule:
    return cast("_ArtifactModule", _artifact_raw_module())


def _patch_dirfd_callable(
    monkeypatch: pytest.MonkeyPatch,
    os_module: _OsModule,
    name: str,
    replacement: object,
) -> None:
    """Replace a public OS call while preserving its dir-fd capability identity."""
    original = getattr(os_module, name)
    supported = set(os_module.supports_dir_fd)
    supported.discard(original)
    supported.add(replacement)
    follow_supported = set(os_module.supports_follow_symlinks)
    if original in follow_supported:
        follow_supported.discard(original)
        follow_supported.add(replacement)
    monkeypatch.setattr(os_module, name, replacement)
    monkeypatch.setattr(os_module, "supports_dir_fd", supported)
    monkeypatch.setattr(os_module, "supports_follow_symlinks", follow_supported)


def _emergency_close_opened(
    descriptors: list[int], real_fstat: _Fstat, real_close: _Close
) -> list[int]:
    """Close only test-observed live descriptors and return the leaked subset."""
    leaked: list[int] = []
    for descriptor in descriptors:
        try:
            real_fstat(descriptor)
        except OSError:
            continue
        leaked.append(descriptor)
        real_close(descriptor)
    return leaked


def _trace_module() -> _TraceModule:
    return cast("_TraceModule", importlib.import_module(_TRACE_MODULE))


def _projector_module() -> _ProjectorModule:
    return cast("_ProjectorModule", importlib.import_module(_PROJECTOR_MODULE))


def _trace(
    raw_json: bytes | None,
    *,
    failure_category: object = None,
    failure_message: object = None,
    **overrides: object,
) -> object:
    """Build a real collector result with safe defaults and controlled deviations."""
    module = _trace_module()
    defaults: dict[str, object] = {
        "categories": ("disabled-by-default-mediastream", "blink.user_timing"),
        "transfer_mode": "ReturnAsStream",
        "stream_format": "json",
        "stream_compression": "none",
        "native_buffer_size_kb": 32 * 1024,
        "read_chunk_size": 65_536,
        "max_decoded_bytes": 64 * 1024 * 1024,
        "max_chunks": 2048,
        "deadline_seconds": 10.0,
        "completion_count": 1 if raw_json is not None else 0,
        "completion_timing": "after_end_return" if raw_json is not None else None,
        "data_loss_occurred": False if raw_json is not None else None,
        "buffer_usage_event_count": 1,
        "invalid_buffer_usage_event_count": 0,
        "max_buffer_percent_full": 0.5,
        "bridge_name": "PRIVATE_BRIDGE_NAME",
        "chunks_read": 1 if raw_json is not None else 0,
        "decoded_bytes": len(raw_json) if raw_json is not None else 0,
        "eof_received": raw_json is not None,
        "sha256": hashlib.sha256(raw_json).hexdigest()
        if raw_json is not None
        else None,
        "schema": "traceEvents" if raw_json is not None else None,
        "failure_category": failure_category,
        "failure_message": failure_message,
        "cleanup_errors": (),
    }
    defaults.update(overrides)
    metadata = module.NativeTraceMetadata(**defaults)
    return module.NativeTraceResult(raw_json=raw_json, metadata=metadata)


def _raw_with_private_identifier() -> bytes:
    """Return one projectable event carrying a positively witnessed private pointer."""
    payload = {
        "traceEvents": [
            {
                "pid": 7,
                "tid": 11,
                "ts": 1,
                "tts": 2,
                "ph": "X",
                "cat": "disabled-by-default-mediastream",
                "name": "WebAudioMediaStreamAudioSink::OnData",
                "dur": 1,
                "tdur": 1,
                "args": {"this": "PRIVATE_RAW_POINTER", "frames": 160},
            }
        ]
    }
    return json.dumps(payload, separators=(",", ":")).encode()


def _root(tmp_path: Path, name: str = "artifacts") -> Path:
    root = tmp_path / name
    root.mkdir(mode=0o700)
    return root


def _envelope(path: Path) -> tuple[bytes, dict[str, object]]:
    compressed = path.read_bytes()
    raw = gzip.decompress(compressed)
    value: object = json.loads(raw)
    assert isinstance(value, dict)
    mapping = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in mapping)
    return compressed, cast("dict[str, object]", mapping)


def _persist(
    tmp_path: Path,
    trace: object,
    *,
    run_id: str = "run-1",
    limits: object | None = None,
    root: Path | None = None,
) -> _Persisted:
    module = _artifact_module()
    return module.persist_native_media_trace(
        trace,
        marker_names=_MARKERS,
        artifact_root=root or _root(tmp_path),
        run_id=run_id,
        limits=limits,
    )


def test_projected_outcome_is_one_private_safe_deterministic_envelope(
    tmp_path: Path,
) -> None:
    """The wrapper projects raw internally and writes no raw identifier fallback."""
    raw = _raw_with_private_identifier()
    assert b"PRIVATE_RAW_POINTER" in raw
    projector = _projector_module()
    limits = projector.ProjectionLimits(max_output_bytes=4096)
    direct = projector.project_native_media_trace(
        raw, marker_names=_MARKERS, limits=limits
    )
    assert direct.safe_json is not None
    assert is_dataclass(direct.metadata)
    assert not isinstance(direct.metadata, type)
    persisted = _persist(tmp_path, _trace(raw), limits=limits)
    compressed, envelope = _envelope(persisted.artifact_path)

    assert persisted.outcome == "projected"
    assert persisted.available is True
    assert envelope["schema"] == "native-media-trace-artifact-v1"
    assert envelope["outcome"] == "projected"
    assert isinstance(envelope["safe_projection"], dict)
    assert isinstance(envelope["projection_metadata"], dict)
    assert envelope["safe_projection"] == json.loads(direct.safe_json)
    assert envelope["projection_metadata"] == asdict(direct.metadata)
    collector = cast("dict[str, object]", envelope["collector"])
    assert collector == {
        "admitted": True,
        "completion_count": 1,
        "chunks_read": 1,
        "decoded_bytes": len(raw),
        "eof_received": True,
        "data_loss_occurred": False,
        "schema": "traceEvents",
        "cleanup_error_count": 0,
        "failure_category": None,
        "failure_category_omitted": False,
        "failure_message": None,
        "failure_message_omitted": False,
    }
    assert b"PRIVATE_RAW_POINTER" not in compressed
    assert b"PRIVATE_RAW_POINTER" not in gzip.decompress(compressed)
    assert b"PRIVATE_BRIDGE_NAME" not in gzip.decompress(compressed)
    assert persisted.artifact_sha256 == hashlib.sha256(compressed).hexdigest()
    assert persisted.compressed_bytes == len(compressed)
    assert persisted.uncompressed_bytes == len(gzip.decompress(compressed))
    assert persisted.uncompressed_bytes <= 4096 + 16 * 1024


def test_raw_present_cleanup_failure_projects_but_keeps_collector_unavailable(
    tmp_path: Path,
) -> None:
    """Safe projection survives a legitimate raw-present cleanup failure."""
    raw = _raw_with_private_identifier()
    trace = _trace(
        raw,
        cleanup_errors=("PRIVATE_CLEANUP_DETAIL",),
    )
    persisted = _persist(tmp_path, trace)
    compressed, envelope = _envelope(persisted.artifact_path)
    collector = cast("dict[str, object]", envelope["collector"])

    assert persisted.outcome == "collector_unavailable"
    assert persisted.available is False
    assert isinstance(envelope["safe_projection"], dict)
    assert isinstance(envelope["projection_metadata"], dict)
    assert collector["admitted"] is False
    assert collector["cleanup_error_count"] == 1
    assert collector["failure_category"] is None
    assert collector["failure_message"] is None
    decompressed = gzip.decompress(compressed)
    assert b"PRIVATE_CLEANUP_DETAIL" not in decompressed


def test_gzip_bytes_are_deterministic_without_filename_or_timestamp(
    tmp_path: Path,
) -> None:
    """Identical safe input yields identical level-six gzip bytes across run paths."""
    trace = _trace(_raw_with_private_identifier())
    first = _persist(tmp_path, trace, run_id="one", root=_root(tmp_path, "root-a"))
    second = _persist(tmp_path, trace, run_id="two", root=_root(tmp_path, "root-b"))
    first_bytes = first.artifact_path.read_bytes()
    second_bytes = second.artifact_path.read_bytes()

    assert first_bytes == second_bytes
    assert first.artifact_sha256 == second.artifact_sha256
    assert first_bytes[:3] == b"\x1f\x8b\x08"
    assert first_bytes[3] & 0x08 == 0
    assert first_bytes[4:8] == b"\x00\x00\x00\x00"


def test_run_directory_and_artifact_have_private_modes_and_current_owner(
    tmp_path: Path,
) -> None:
    """The owned run directory is 0700 and the published gzip is 0600."""
    persisted = _persist(tmp_path, _trace(_raw_with_private_identifier()))
    run_stat = persisted.run_directory.stat(follow_symlinks=False)
    artifact_stat = persisted.artifact_path.stat(follow_symlinks=False)

    assert stat.S_IMODE(run_stat.st_mode) == 0o700
    assert stat.S_IMODE(artifact_stat.st_mode) == 0o600
    assert run_stat.st_uid == os.geteuid()
    assert artifact_stat.st_uid == os.geteuid()
    assert persisted.artifact_path.name == _ARTIFACT_NAME


@pytest.mark.parametrize(
    ("category", "expected", "category_omitted", "decoded_bytes"),
    [
        ("completion_missing", "completion_missing", False, 0),
        ("decoded_size_limit", "decoded_size_limit", False, 64 * 1024 * 1024 + 1),
        ("PRIVATE_UNKNOWN_CATEGORY", "unsupported_failure", True, 0),
        ("completion_missing_PRIVATE_SECRET", "unsupported_failure", True, 0),
    ],
)
def test_collector_unavailable_persists_only_curated_failure_metadata(
    tmp_path: Path,
    category: str,
    expected: str,
    category_omitted: bool,
    decoded_bytes: int,
) -> None:
    """Raw absence persists no fake trace and sanitizes category/message secrets."""
    secret = "PRIVATE_COLLECTOR_MESSAGE"
    trace = _trace(
        None,
        failure_category=category,
        failure_message=secret,
        cleanup_errors=("PRIVATE_CLEANUP_DETAIL",),
        decoded_bytes=decoded_bytes,
    )
    persisted = _persist(tmp_path, trace)
    compressed, envelope = _envelope(persisted.artifact_path)
    collector = cast("dict[str, object]", envelope["collector"])

    assert persisted.outcome == "collector_unavailable"
    assert persisted.available is False
    assert envelope["safe_projection"] is None
    assert envelope["projection_metadata"] is None
    assert collector["failure_category"] == expected
    assert collector["failure_category_omitted"] is category_omitted
    assert collector["failure_message"] == "collector_reported_failure"
    assert collector["failure_message_omitted"] is True
    assert collector["cleanup_error_count"] == 1
    decompressed = gzip.decompress(compressed)
    for private in (category, secret, "PRIVATE_CLEANUP_DETAIL", "PRIVATE_BRIDGE_NAME"):
        if category_omitted or private.startswith("PRIVATE"):
            assert private.encode() not in decompressed


def test_projection_unavailable_and_projectable_holes_are_retained_without_raw(
    tmp_path: Path,
) -> None:
    """Projection failure is metadata-only while safe schema holes remain auditable."""
    malformed = _persist(
        tmp_path,
        _trace(b"not-json"),
        run_id="malformed",
        root=_root(tmp_path, "unavailable-root"),
    )
    _, malformed_envelope = _envelope(malformed.artifact_path)
    assert malformed.outcome == "projection_unavailable"
    assert malformed_envelope["safe_projection"] is None
    metadata = cast("dict[str, object]", malformed_envelope["projection_metadata"])
    assert metadata["failure_category"] == "invalid_json"

    fifo = {
        "traceEvents": [
            {
                "pid": 1,
                "tid": 2,
                "ts": 3,
                "tts": 4,
                "ph": "I",
                "cat": "disabled-by-default-mediastream",
                "name": "WebAudioMediaStreamAudioSink::OnData FIFO full",
                "s": "t",
                "args": {"PRIVATE_FIFO_ARG": 9},
            }
        ]
    }
    raw = json.dumps(fifo, separators=(",", ":")).encode()
    retained = _persist(
        tmp_path,
        _trace(raw),
        run_id="hole",
        root=_root(tmp_path, "hole-root"),
    )
    _, retained_envelope = _envelope(retained.artifact_path)
    projection = cast("dict[str, object]", retained_envelope["safe_projection"])
    records = cast("list[dict[str, object]]", projection["records"])
    assert retained.outcome == "projected"
    assert records[0]["status"] == "schema_hole"
    assert records[0]["reason"] == "unobserved_schema"
    assert b"PRIVATE_FIFO_ARG" not in gzip.decompress(
        retained.artifact_path.read_bytes()
    )


def test_invalid_collector_metadata_fails_before_filesystem_creation(
    tmp_path: Path,
) -> None:
    """Unsafe numeric, boolean, and text metadata never opens a run directory."""
    module = _artifact_module()
    root = _root(tmp_path)
    cases: tuple[tuple[str, object], ...] = (
        ("completion_count", True),
        ("completion_count", -1),
        ("chunks_read", -1),
        ("decoded_bytes", 2**53 + 1),
        ("eof_received", "yes"),
        ("data_loss_occurred", 0),
        ("schema", 7),
        ("cleanup_errors", ["not-a-tuple"]),
        ("failure_category", 7),
        ("failure_message", 7),
    )
    for field, value in cases:
        with pytest.raises(ValueError, match=field):
            module.persist_native_media_trace(
                _trace(None, **{field: value}),
                marker_names=_MARKERS,
                artifact_root=root,
                run_id="invalid-metadata",
            )
    assert list(root.iterdir()) == []


def test_inconsistent_raw_present_collector_state_fails_before_filesystem(
    tmp_path: Path,
) -> None:
    """Raw bytes require admitted framing, loss, digest, and failure state."""
    module = _artifact_module()
    root = _root(tmp_path)
    raw = _raw_with_private_identifier()
    cases: tuple[tuple[str, object], ...] = (
        ("failure_category", "completion_missing"),
        ("data_loss_occurred", True),
        ("eof_received", False),
        ("schema", "invalid"),
        ("sha256", "0" * 64),
        ("decoded_bytes", len(raw) + 1),
    )
    for field, value in cases:
        with pytest.raises(ValueError, match=field):
            module.persist_native_media_trace(
                _trace(raw, **{field: value}),
                marker_names=_MARKERS,
                artifact_root=root,
                run_id=f"invalid-{field}",
            )
    assert list(root.iterdir()) == []


def test_invalid_run_ids_fail_before_projection_or_filesystem(
    tmp_path: Path,
) -> None:
    """Only bounded ASCII path-segment run IDs are accepted."""
    module = _artifact_module()
    root = _root(tmp_path)
    for run_id in ("", ".", "..", "../escape", "with/slash", "non-ascii-é", "x" * 65):
        with pytest.raises(ValueError, match="run_id"):
            module.persist_native_media_trace(
                _trace(_raw_with_private_identifier()),
                marker_names=_MARKERS,
                artifact_root=root,
                run_id=run_id,
            )
    assert list(root.iterdir()) == []


def test_invalid_marker_or_limit_configuration_creates_no_run_directory(
    tmp_path: Path,
) -> None:
    """Verified projector configuration errors propagate before storage."""
    module = _artifact_module()
    projector = _projector_module()
    root = _root(tmp_path)
    trace = _trace(_raw_with_private_identifier())

    with pytest.raises(ValueError, match="marker"):
        module.persist_native_media_trace(
            trace,
            marker_names=("same", "same"),
            artifact_root=root,
            run_id="bad-marker",
        )
    with pytest.raises(ValueError, match="max_output_bytes"):
        projector.ProjectionLimits(max_output_bytes=16 * 1024 * 1024 + 1)
    assert list(root.iterdir()) == []


def test_forged_structural_limits_cannot_bypass_registered_maxima(
    tmp_path: Path,
) -> None:
    """A lookalike limits object is revalidated before projection or filesystem use."""
    defaults = _projector_module().ProjectionLimits()
    forged = _ForgedLimits(
        max_input_bytes=defaults.max_input_bytes,
        max_output_bytes=defaults.max_output_bytes + 1,
        max_events=defaults.max_events,
        max_aliases=defaults.max_aliases,
        max_omission_details=defaults.max_omission_details,
        max_id2_depth=defaults.max_id2_depth,
        max_id2_nodes=defaults.max_id2_nodes,
        max_key_length=defaults.max_key_length,
        max_canonical_id2_bytes=defaults.max_canonical_id2_bytes,
    )
    root = _root(tmp_path)

    with pytest.raises(ValueError, match="max_output_bytes"):
        _persist(
            tmp_path,
            _trace(_raw_with_private_identifier()),
            root=root,
            limits=forged,
        )
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(
    "root_kind", ["symlink", "file", "world_writable", "group_writable"]
)
def test_artifact_root_hazards_are_rejected_without_writes(
    tmp_path: Path, root_kind: str
) -> None:
    """A trusted root must still be a current-user-owned real directory."""
    target = tmp_path / "target"
    if root_kind == "symlink":
        target.mkdir()
        root = tmp_path / "root-link"
        root.symlink_to(target, target_is_directory=True)
    else:
        root = tmp_path / "root-file"
        if root_kind == "file":
            root.write_text("sentinel")
        else:
            root = tmp_path / f"root-{root_kind}"
            root.mkdir(mode=0o700)
            root.chmod(0o777 if root_kind == "world_writable" else 0o770)
    if root_kind in {"world_writable", "group_writable"}:
        with pytest.raises(
            OSError, match="artifact_root must not be group/world writable"
        ):
            _artifact_module().persist_native_media_trace(
                _trace(_raw_with_private_identifier()),
                marker_names=_MARKERS,
                artifact_root=root,
                run_id="hazard",
            )
    else:
        native_errnos = {errno.ENOTDIR, errno.ELOOP}
        pattern = rf"Errno ({errno.ENOTDIR}|{errno.ELOOP})"
        with pytest.raises(OSError, match=pattern) as observed:
            _artifact_module().persist_native_media_trace(
                _trace(_raw_with_private_identifier()),
                marker_names=_MARKERS,
                artifact_root=root,
                run_id="hazard",
            )
        assert observed.value.errno in native_errnos
    if root_kind == "symlink":
        assert list(target.iterdir()) == []
    elif root_kind == "file":
        assert root.read_text() == "sentinel"
    else:
        assert list(root.iterdir()) == []


def test_foreign_owned_root_is_rejected_before_run_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root ownership is checked against the current effective user."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_uid = os.geteuid()
    monkeypatch.setattr(internals.os, "geteuid", lambda: real_uid + 1)

    with pytest.raises(PermissionError, match="owner"):
        _persist(tmp_path, _trace(_raw_with_private_identifier()), root=root)
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(
    "primitive", ["O_NOFOLLOW", "O_DIRECTORY", "link", "link_dirfd"]
)
def test_unsupported_nofollow_or_atomic_primitives_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primitive: str
) -> None:
    """The POSIX no-follow/dirfd publication contract has no silent fallback."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    if primitive == "link_dirfd":
        supported = set(internals.os.supports_dir_fd)
        supported.discard(internals.os.link)
        monkeypatch.setattr(internals.os, "supports_dir_fd", supported)
        expected = "link"
    else:
        monkeypatch.delattr(internals.os, primitive)
        expected = primitive

    with pytest.raises(NotImplementedError, match=expected):
        _persist(tmp_path, _trace(_raw_with_private_identifier()), root=root)
    assert list(root.iterdir()) == []


def test_link_without_follow_symlink_capability_fails_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dir-fd-capable link still must support explicit no-follow publication."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    assert internals.os.link in internals.os.supports_dir_fd
    supported = set(internals.os.supports_follow_symlinks)
    supported.discard(internals.os.link)
    monkeypatch.setattr(internals.os, "supports_follow_symlinks", supported)

    with pytest.raises(NotImplementedError, match="link"):
        _persist(tmp_path, _trace(_raw_with_private_identifier()), root=root)
    assert list(root.iterdir()) == []


def test_run_collision_never_overwrites_first_artifact(tmp_path: Path) -> None:
    """Exclusive run ownership makes repeated publication fail without mutation."""
    root = _root(tmp_path)
    trace = _trace(_raw_with_private_identifier())
    first = _persist(tmp_path, trace, root=root, run_id="same")
    before = first.artifact_path.read_bytes()
    with pytest.raises(FileExistsError):
        _persist(tmp_path, trace, root=root, run_id="same")
    assert first.artifact_path.read_bytes() == before
    assert hashlib.sha256(before).hexdigest() == first.artifact_sha256


def test_atomic_publication_sees_complete_temp_before_final_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final name is absent until a complete deterministic gzip is publishable."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    real_link = internals.os.link
    real_fsync = internals.os.fsync
    root = _root(tmp_path)
    run_dir = root / "atomic"
    witnessed = False
    regular_file_synced = False

    def witness_fsync(descriptor: int) -> None:
        nonlocal regular_file_synced
        real_fsync(descriptor)
        if stat.S_ISREG(os.fstat(descriptor).st_mode):
            regular_file_synced = True

    def witness_link(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal witnessed
        assert not (run_dir / _ARTIFACT_NAME).exists()
        assert src_dir_fd is not None
        assert dst_dir_fd is not None
        assert src_dir_fd == dst_dir_fd
        assert follow_symlinks is False
        assert regular_file_synced
        descriptor = os.open(source, os.O_RDONLY, dir_fd=src_dir_fd)
        try:
            with os.fdopen(descriptor, "rb", closefd=False) as source_file:
                assert json.loads(gzip.decompress(source_file.read()))["schema"]
        finally:
            os.close(descriptor)
        witnessed = True
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr(internals.os, "fsync", witness_fsync)
    _patch_dirfd_callable(monkeypatch, internals.os, "link", witness_link)
    persisted = _persist(
        tmp_path,
        _trace(_raw_with_private_identifier()),
        root=root,
        run_id="atomic",
    )
    assert witnessed
    assert persisted.artifact_path.is_file()


@pytest.mark.parametrize("stage", ["link", "file_fsync", "directory_fsync"])
def test_filesystem_failures_propagate_and_leave_no_fake_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Named I/O failures remain primary and roll back temp and publication state."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    failure = OSError(f"{stage} sentinel")
    if stage == "link":

        def fail_link(*_args: object, **_kwargs: object) -> None:
            raise failure

        _patch_dirfd_callable(monkeypatch, internals.os, "link", fail_link)
    else:
        real_fsync = internals.os.fsync
        real_link = internals.os.link
        published = False

        def observe_link(
            source: str,
            destination: str,
            *,
            src_dir_fd: int | None = None,
            dst_dir_fd: int | None = None,
            follow_symlinks: bool = True,
        ) -> None:
            nonlocal published
            real_link(
                source,
                destination,
                src_dir_fd=src_dir_fd,
                dst_dir_fd=dst_dir_fd,
                follow_symlinks=follow_symlinks,
            )
            published = True

        def fail_fsync(descriptor: int) -> None:
            mode = os.fstat(descriptor).st_mode
            if stage == "file_fsync" and stat.S_ISREG(mode):
                raise failure
            if stage == "directory_fsync" and published and stat.S_ISDIR(mode):
                raise failure
            real_fsync(descriptor)

        _patch_dirfd_callable(monkeypatch, internals.os, "link", observe_link)
        monkeypatch.setattr(internals.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match=f"{stage} sentinel") as observed:
        _persist(
            tmp_path,
            _trace(_raw_with_private_identifier()),
            root=root,
            run_id="failure",
        )
    assert observed.value is failure
    run_dir = root / "failure"
    assert not run_dir.exists()


def test_cleanup_failure_never_replaces_primary_publication_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed rollback may add only a fixed note to the original I/O exception."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    primary = OSError("PRIVATE_PRIMARY_SENTINEL")

    def fail_link(*_args: object, **_kwargs: object) -> None:
        raise primary

    def fail_unlink(_path: str, *, dir_fd: int | None = None) -> None:
        del dir_fd
        raise OSError("PRIVATE_CLEANUP_SENTINEL")

    _patch_dirfd_callable(monkeypatch, internals.os, "link", fail_link)
    _patch_dirfd_callable(monkeypatch, internals.os, "unlink", fail_unlink)
    with pytest.raises(OSError, match="PRIVATE_PRIMARY_SENTINEL") as observed:
        _persist(
            tmp_path,
            _trace(_raw_with_private_identifier()),
            root=root,
            run_id="primary",
        )
    assert observed.value is primary
    notes: object = getattr(primary, "__notes__", [])
    assert isinstance(notes, list)
    raw_notes = cast("list[object]", notes)
    assert all(isinstance(note, str) for note in raw_notes)
    assert [cast("str", note) for note in raw_notes] == ["artifact cleanup failed"]


def test_baseexception_cleanup_failure_preserves_primary_without_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even non-Exception cleanup failure cannot replace publication failure."""

    class _PrivateCleanupFailure(BaseException):
        pass

    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    primary = OSError("PRIVATE_PRIMARY_SENTINEL")
    cleanup_failure = _PrivateCleanupFailure("PRIVATE_CLEANUP_SENTINEL")

    def fail_link(*_args: object, **_kwargs: object) -> None:
        raise primary

    def fail_unlink(_path: str, *, dir_fd: int | None = None) -> None:
        del dir_fd
        raise cleanup_failure

    _patch_dirfd_callable(monkeypatch, internals.os, "link", fail_link)
    _patch_dirfd_callable(monkeypatch, internals.os, "unlink", fail_unlink)
    with pytest.raises(OSError, match="PRIVATE_PRIMARY_SENTINEL") as observed:
        _persist(
            tmp_path,
            _trace(_raw_with_private_identifier()),
            root=root,
            run_id="base-cleanup",
        )
    assert observed.value is primary
    assert not (root / "base-cleanup" / _ARTIFACT_NAME).exists()
    notes: object = getattr(primary, "__notes__", [])
    assert notes == ["artifact cleanup failed"]


def test_directory_close_failure_propagates_and_emergency_cleanup_closes_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A post-publication directory close error is explicit and leaks no descriptor."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_link = internals.os.link
    real_close = internals.os.close
    failure = OSError("directory close sentinel")
    published = False
    injected = False
    targeted_descriptors: list[int] = []

    def observe_link(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal published
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        published = True

    def fail_first_directory_close(descriptor: int) -> None:
        nonlocal injected
        if published and not injected and stat.S_ISDIR(os.fstat(descriptor).st_mode):
            injected = True
            targeted_descriptors.append(descriptor)
            raise failure
        real_close(descriptor)

    _patch_dirfd_callable(monkeypatch, internals.os, "link", observe_link)
    monkeypatch.setattr(internals.os, "close", fail_first_directory_close)
    leaked = False
    try:
        with pytest.raises(OSError, match="directory close sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id="close-failure",
            )
        assert observed.value is failure
    finally:
        for descriptor in targeted_descriptors:
            try:
                os.fstat(descriptor)
            except OSError:
                continue
            leaked = True
            real_close(descriptor)
    assert injected
    assert leaked is False


@pytest.mark.parametrize("phase", ["root_fstat", "run_fchmod", "temp_fchmod"])
def test_acquisition_failure_before_identity_still_closes_every_opened_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """Fresh descriptors remain owned even before their identity snapshot exists."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_open = internals.os.open
    real_fstat = internals.os.fstat
    real_fchmod = internals.os.fchmod
    real_close = internals.os.close
    failure = OSError(f"{phase} sentinel")
    opened: list[int] = []
    injected = False

    def observe_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(descriptor)
        return descriptor

    def fail_fstat(descriptor: int) -> os.stat_result:
        nonlocal injected
        if phase == "root_fstat" and not injected:
            injected = True
            raise failure
        return real_fstat(descriptor)

    def fail_fchmod(descriptor: int, mode: int) -> None:
        nonlocal injected
        descriptor_mode = real_fstat(descriptor).st_mode
        matches = (phase == "run_fchmod" and stat.S_ISDIR(descriptor_mode)) or (
            phase == "temp_fchmod" and stat.S_ISREG(descriptor_mode)
        )
        if matches and not injected:
            injected = True
            raise failure
        real_fchmod(descriptor, mode)

    _patch_dirfd_callable(monkeypatch, internals.os, "open", observe_open)
    monkeypatch.setattr(internals.os, "fstat", fail_fstat)
    monkeypatch.setattr(internals.os, "fchmod", fail_fchmod)
    try:
        with pytest.raises(OSError, match=f"{phase} sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id=f"acquire-{phase}",
            )
        assert observed.value is failure
    finally:
        leaked = _emergency_close_opened(opened, real_fstat, real_close)
    assert injected
    assert leaked == []


def test_close_failure_probe_baseexception_preserves_primary_and_closes_owned_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ownership-probe failure is secondary to close failure and leaks no owned FD."""

    class _PrivateProbeFailure(BaseException):
        pass

    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_open = internals.os.open
    real_link = internals.os.link
    real_close = internals.os.close
    real_fstat = internals.os.fstat
    primary = OSError("directory close sentinel")
    probe_failure = _PrivateProbeFailure("PRIVATE_PROBE_SENTINEL")
    opened: list[int] = []
    published = False
    targeted_fd: int | None = None
    probe_injected = False

    def observe_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(descriptor)
        return descriptor

    def observe_link(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal published
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        published = True

    def fail_close(descriptor: int) -> None:
        nonlocal targeted_fd
        if (
            published
            and targeted_fd is None
            and stat.S_ISDIR(real_fstat(descriptor).st_mode)
        ):
            targeted_fd = descriptor
            raise primary
        real_close(descriptor)

    def fail_probe(descriptor: int) -> os.stat_result:
        nonlocal probe_injected
        if descriptor == targeted_fd and not probe_injected:
            probe_injected = True
            raise probe_failure
        return real_fstat(descriptor)

    _patch_dirfd_callable(monkeypatch, internals.os, "open", observe_open)
    _patch_dirfd_callable(monkeypatch, internals.os, "link", observe_link)
    monkeypatch.setattr(internals.os, "close", fail_close)
    monkeypatch.setattr(internals.os, "fstat", fail_probe)
    try:
        with pytest.raises(OSError, match="directory close sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id="probe-failure",
            )
        assert observed.value is primary
        notes: object = getattr(primary, "__notes__", [])
        assert notes == ["artifact cleanup failed"]
    finally:
        leaked = _emergency_close_opened(opened, real_fstat, real_close)
    assert probe_injected
    assert leaked == []


def test_ambiguous_successful_temp_close_never_closes_reused_unrelated_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A close-success-then-error model never retries a descriptor reused elsewhere."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    sentinel_path = tmp_path / "readable-sentinel"
    sentinel_path.write_bytes(b"sentinel")
    real_open = internals.os.open
    real_close = internals.os.close
    real_fstat = internals.os.fstat
    source_fd = real_open(sentinel_path, os.O_RDONLY)
    primary = OSError("ambiguous temp close sentinel")
    reused_fd: int | None = None
    positive_read_before = False

    def close_success_then_error(descriptor: int) -> None:
        # Models the verified CPython rule: a close error is never blindly retried.
        nonlocal reused_fd, positive_read_before
        if reused_fd is None and stat.S_ISREG(real_fstat(descriptor).st_mode):
            real_close(descriptor)
            os.dup2(source_fd, descriptor)
            reused_fd = descriptor
            positive_read_before = os.read(descriptor, 1) == b"s"
            os.lseek(descriptor, 0, os.SEEK_SET)
            raise primary
        real_close(descriptor)

    monkeypatch.setattr(internals.os, "close", close_success_then_error)
    try:
        with pytest.raises(OSError, match="ambiguous temp close sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id="ambiguous-close",
            )
        assert observed.value is primary
        assert reused_fd is not None
        assert positive_read_before
        assert os.read(reused_fd, 1) == b"s"
    finally:
        for descriptor in (reused_fd, source_fd):
            if descriptor is None:
                continue
            try:
                real_close(descriptor)
            except OSError:
                pass


def test_multiple_directory_close_errors_preserve_first_and_record_secondary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run and root close errors surface the first and record one cleanup note."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_open = internals.os.open
    real_link = internals.os.link
    real_close = internals.os.close
    real_fstat = internals.os.fstat
    first = OSError("first directory close sentinel")
    second = OSError("second directory close sentinel")
    opened: list[int] = []
    failed_descriptors: dict[int, OSError] = {}
    published = False

    def observe_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(descriptor)
        return descriptor

    def observe_link(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal published
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        published = True

    def fail_each_directory_once(descriptor: int) -> None:
        if (
            published
            and descriptor not in failed_descriptors
            and stat.S_ISDIR(real_fstat(descriptor).st_mode)
        ):
            error = first if not failed_descriptors else second
            failed_descriptors[descriptor] = error
            raise error
        real_close(descriptor)

    _patch_dirfd_callable(monkeypatch, internals.os, "open", observe_open)
    _patch_dirfd_callable(monkeypatch, internals.os, "link", observe_link)
    monkeypatch.setattr(internals.os, "close", fail_each_directory_once)
    try:
        with pytest.raises(OSError, match="first directory close sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id="two-close-errors",
            )
        assert observed.value is first
        notes: object = getattr(first, "__notes__", [])
        assert notes == ["artifact cleanup failed"]
    finally:
        leaked = _emergency_close_opened(opened, real_fstat, real_close)
    assert len(failed_descriptors) == 2
    assert leaked == []


def test_eio_ownership_probe_is_secondary_and_reprobed_before_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EIO means unknown ownership, not closed ownership, and gets one bounded re-probe."""
    raw_module = _artifact_raw_module()
    internals = cast("_ArtifactInternals", raw_module)
    root = _root(tmp_path)
    real_open = internals.os.open
    real_link = internals.os.link
    real_close = internals.os.close
    real_fstat = internals.os.fstat
    primary = OSError("directory close sentinel")
    opened: list[int] = []
    published = False
    targeted_fd: int | None = None
    probe_injected = False

    def observe_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(descriptor)
        return descriptor

    def observe_link(
        source: str,
        destination: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal published
        real_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        published = True

    def fail_close(descriptor: int) -> None:
        nonlocal targeted_fd
        if (
            published
            and targeted_fd is None
            and stat.S_ISDIR(real_fstat(descriptor).st_mode)
        ):
            targeted_fd = descriptor
            raise primary
        real_close(descriptor)

    def fail_probe_once(descriptor: int) -> os.stat_result:
        nonlocal probe_injected
        if descriptor == targeted_fd and not probe_injected:
            probe_injected = True
            raise OSError(errno.EIO, "ownership probe sentinel")
        return real_fstat(descriptor)

    _patch_dirfd_callable(monkeypatch, internals.os, "open", observe_open)
    _patch_dirfd_callable(monkeypatch, internals.os, "link", observe_link)
    monkeypatch.setattr(internals.os, "close", fail_close)
    monkeypatch.setattr(internals.os, "fstat", fail_probe_once)
    try:
        with pytest.raises(OSError, match="directory close sentinel") as observed:
            _persist(
                tmp_path,
                _trace(_raw_with_private_identifier()),
                root=root,
                run_id="eio-probe",
            )
        assert observed.value is primary
        notes: object = getattr(primary, "__notes__", [])
        assert notes == ["artifact cleanup failed"]
    finally:
        leaked = _emergency_close_opened(opened, real_fstat, real_close)
    assert probe_injected
    assert leaked == []


def test_result_is_frozen_repr_private_and_returns_no_payload_bytes(
    tmp_path: Path,
) -> None:
    """The return value exposes paths/accounting only and hides local path details."""
    persisted = _persist(tmp_path, _trace(_raw_with_private_identifier()))
    for private_field in ("raw_json", "safe_json", "payload", "compressed_data"):
        assert not hasattr(persisted, private_field)
    assert str(tmp_path) not in repr(persisted)
    with pytest.raises(FrozenInstanceError):
        persisted.outcome = "replacement"


def test_artifact_surface_has_no_logging_network_sut_or_generic_writer_api() -> None:
    """Retention stays one explicit projector-owned persistence operation."""
    spec = importlib.util.find_spec(_MODULE)
    assert spec is not None, f"missing {_MODULE}"
    assert spec.origin is not None
    source = Path(spec.origin).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not imported_roots & {
        "httpx",
        "logging",
        "requests",
        "socket",
        "subprocess",
        "therapy",
    }
    public_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and not node.name.startswith("_")
    }
    assert public_names >= {"PersistedNativeTrace", "persist_native_media_trace"}
    assert not public_names & {"save", "write", "log", "upload"}
    assert "O_NOFOLLOW" in source
    assert "O_DIRECTORY" in source
    assert "dir_fd=" in source
    assert "src_dir_fd=" in source
    assert "dst_dir_fd=" in source
    assert "follow_symlinks=False" in source
    assert "fchmod(" in source
