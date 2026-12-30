"""Owner-data and local research maintenance CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import mkstemp
from typing import cast

from therapy import extensions
from therapy.control_format import (
    ControlFormatError,
    ControlFormatUnavailable,
    check_compatibility,
)
from therapy.data import (
    DataExportRetry,
    DataPartialErase,
    DataSovereignty,
    export_database_access,
)
from therapy.database import database_path
from therapy.knowledge.research import ResearchKB
from therapy.server.data_marker import (
    DataVolumeRefused,
    refuse_live_export_path,
    require_data_marker,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m therapy.memory")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("recovery-inventory", help="count unresolved observations without processing them")
    export = commands.add_parser("export", help="export all owner data and corpus")
    export.add_argument("--output", type=Path)

    restore = commands.add_parser(
        "restore",
        help=(
            "restore a complete owner export (replaces current local data; "
            "memories forgotten after that backup may return while active "
            "never-store rules still apply)"
        ),
        description=(
            "Restore a complete owner export, replacing all current local data. "
            "Memories forgotten after that backup may return, while active "
            "never-store rules still apply."
        ),
    )
    restore.add_argument("--input", type=Path, required=True)
    restore.add_argument(
        "--yes",
        action="store_true",
        help=(
            "confirm replacing current local data (including returning "
            "memories forgotten after that backup)"
        ),
    )

    delete = commands.add_parser("delete", help="delete all owner data and corpus")
    delete.add_argument("--yes", action="store_true")

    ingest = commands.add_parser("research-ingest", help="ingest/OCR one local source")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--title")
    ingest.add_argument("--ref")
    ingest.add_argument("--force", action="store_true")

    commands.add_parser("research-list", help="list local research sources")
    show = commands.add_parser("research-show", help="show extraction/OCR preview")
    show.add_argument("document_id", type=int)
    correct = commands.add_parser("research-correct", help="correct one OCR block")
    correct.add_argument("document_id", type=int)
    correct.add_argument("anchor")
    correct.add_argument("--text", required=True)
    reindex = commands.add_parser("research-reindex", help="rebuild semantic index")
    reindex.add_argument("document_id", type=int, nargs="?")
    remove = commands.add_parser("research-delete", help="delete one local source")
    remove.add_argument("document_id", type=int)
    remove.add_argument("--yes", action="store_true")

    replay = commands.add_parser(
        "distill-replay",
        help="re-distill ended sessions from the last N days under the current extractor version",
    )
    replay.add_argument(
        "--days",
        type=int,
        default=30,
        help="lookback window in days (default: 30)",
    )
    replay.add_argument(
        "--limit",
        type=int,
        default=0,
        help="maximum number of sessions to process (0 = no limit)",
    )
    replay.add_argument(
        "--dry-run",
        action="store_true",
        help="list eligible sessions without modifying data or calling LLMs",
    )
    return parser


def _eligible_replay_sessions(
    data_dir: Path,
    *,
    days: int,
    limit: int,
    extractor_version: str,
) -> list[dict[str, object]]:
    """Return ended, non-deleted, non-suppressed sessions lacking a succeeded run for `extractor_version`."""
    from therapy.memory.store import MemoryStore

    if days < 1:
        raise ValueError("--days must be >= 1")
    if limit < 0:
        raise ValueError("--limit must be >= 0")
    store = MemoryStore(data_dir)
    cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        has_state = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_artifact_state'"
            ).fetchone()
            is not None
        )
        has_runs = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'distillation_runs'"
            ).fetchone()
            is not None
        )
        rows = conn.execute(
            """
            SELECT s.id, s.started_at, s.ended_at,
                   (SELECT count(*) FROM turns t WHERE t.session_id = s.id AND t.role = 'user') AS user_turns
            FROM sessions s
            WHERE s.ended_at IS NOT NULL
              AND s.started_at >= ?
              AND s.id NOT IN (SELECT id FROM session_deletions)
              AND EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.role = 'user')
            ORDER BY s.started_at ASC, s.id ASC
            """,
            (cutoff,),
        ).fetchall()
        suppressed: set[str] = set()
        if has_state:
            suppressed = {
                str(r["session_id"])
                for r in conn.execute(
                    "SELECT session_id FROM session_artifact_state WHERE artifact = 'distill' AND status = 'suppressed'"
                )
            }
        succeeded_current: set[str] = set()
        prior_by_session: dict[str, dict[str, object]] = {}
        if has_runs:
            for r in conn.execute(
                """
                SELECT session_id, extractor_version, state
                FROM distillation_runs
                ORDER BY started_at ASC
                """
            ):
                sid = str(r["session_id"])
                ver = str(r["extractor_version"] or "")
                st = str(r["state"] or "")
                if ver == extractor_version and st == "succeeded":
                    succeeded_current.add(sid)
                prior_by_session[sid] = {"version": ver, "state": st}
    eligible: list[dict[str, object]] = []
    for row in rows:
        sid = str(row["id"])
        if sid in suppressed or sid in succeeded_current:
            continue
        prior = prior_by_session.get(sid)
        eligible.append(
            {
                "session_id": sid,
                "started_at": str(row["started_at"]),
                "ended_at": str(row["ended_at"]),
                "user_turns": int(row["user_turns"]),
                "prior_version": prior["version"] if prior else None,
                "prior_state": prior["state"] if prior else None,
            }
        )
        if limit > 0 and len(eligible) >= limit:
            break
    return eligible


def run_distill_replay(
    data_dir: Path,
    *,
    days: int = 30,
    limit: int = 0,
    dry_run: bool = False,
    extractor: object | None = None,
    judger: object | None = None,
    resolver: object | None = None,
) -> dict[str, object]:
    """Re-distill historical ended sessions oldest-first with preserved quote timestamps."""
    from therapy import extensions
    from therapy.dialogue.dispatch import background_reply_source
    from therapy.extensions import InferenceRouteUnavailable, ProviderQuotaOrAuthError
    from therapy.knowledge import distill as knowledge_distill
    from therapy.knowledge.embeddings import EmbeddingBackend, InferenceEmbeddingBackend
    from therapy.knowledge.user_model import UserModel, boundary_matches
    from therapy.memory.store import MemoryStore

    version = knowledge_distill.EXTRACTOR_VERSION
    candidates = _eligible_replay_sessions(
        data_dir, days=days, limit=limit, extractor_version=version
    )
    if dry_run:
        return {
            "dry_run": True,
            "extractor_version": version,
            "days": days,
            "eligible_count": len(candidates),
            "sessions": candidates,
        }
    if (
        candidates
        and (extractor is None or judger is None or resolver is None)
        and not extensions.worker_policies()
    ):
        extensions.load_worker_policy_extensions()

    replay_embedder: EmbeddingBackend | None = None
    if (
        os.environ.get("THERAPY_TEST_MODE") != "1"
        and not os.environ.get("THERAPY_INFERENCE_SOCKET")
    ):
        sock = data_dir / "inference.sock"
        if sock.is_socket():
            replay_embedder = InferenceEmbeddingBackend(str(sock))

    store = MemoryStore(data_dir)
    model = UserModel(data_dir)
    processed: list[str] = []
    promoted_nodes: list[int] = []
    proposed_nodes: list[int] = []
    failed: list[dict[str, str]] = []
    stopped_reason: str | None = None

    async def _run_all() -> None:
        nonlocal stopped_reason
        for item in candidates:
            sid = str(item["session_id"])
            turns = store.session_turns(sid)
            patterns = model.never_store_topics()
            eligible_turns = (
                [
                    t
                    for t in turns
                    if not any(
                        boundary_matches(p, str(t.get("text") or "")) for p in patterns
                    )
                ]
                if patterns
                else list(turns)
            )
            if not any(t.get("role") == "user" for t in eligible_turns):
                continue
            try:
                with background_reply_source(data_dir, sid):
                    res = await knowledge_distill.distill_session(
                        model,
                        eligible_turns,
                        sid,
                        extractor=cast(knowledge_distill.Extractor | None, extractor),
                        judger=cast(knowledge_distill.Judger | None, judger),
                        resolver=cast(knowledge_distill.Resolver | None, resolver),
                        embedder=replay_embedder,
                        extractor_version=version,
                        preserve_observed_at=True,
                    )
                if store.artifact_states(sid).get("distill", {}).get("status") != "suppressed":
                    store.record_artifact_state(
                        sid,
                        "distill",
                        "succeeded",
                        extractor_version=version,
                    )
                processed.append(sid)
                promoted_nodes.extend(res.promoted_nodes)
                proposed_nodes.extend(res.proposed_nodes)
            except (ProviderQuotaOrAuthError, InferenceRouteUnavailable) as exc:
                stopped_reason = type(exc).__name__
                return
            except Exception as exc:
                failed.append({"session_id": sid, "error": type(exc).__name__})

    asyncio.run(_run_all())
    return {
        "dry_run": False,
        "extractor_version": version,
        "days": days,
        "eligible_count": len(candidates),
        "processed": processed,
        "promoted_nodes": promoted_nodes,
        "proposed_nodes": proposed_nodes,
        "failed": failed,
        "stopped_reason": stopped_reason,
    }


def _private_write(path: Path, payload: bytes) -> None:
    if path.exists() and not path.is_file():
        with path.open("wb") as handle:
            handle.write(payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = mkstemp(dir=path.parent, prefix=".export-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _print_json(value: object) -> None:
    sys.stdout.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


@contextmanager
def _destructive_maintenance() -> Generator[None]:
    if not os.getenv("THERAPY_EXTENSIONS", "").strip():
        yield
        return
    from therapy.accounts.catalog import default_data_dir, deployment_root
    from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock

    record = deployment_root(default_data_dir()) / "voice-workers.json"
    owner = DataDirOwnership.take(ownership_lock(record))
    if owner is None:
        raise RuntimeError("Cannot verify data-directory ownership for maintenance")
    previous = extensions.get_extensions()
    try:
        extensions.install_extensions(extensions.load_extensions())
        yield
    finally:
        extensions.install_extensions(previous)
        owner.release()


def main(argv: list[str] | None = None) -> int:
    """Run one owner maintenance command and return a process exit code."""
    arguments = sys.argv[1:] if argv is None else argv
    exporting = arguments[:1] == ["export"]
    if not exporting:
        check_compatibility()
    try:
        if exporting:
            with export_database_access():
                check_compatibility()
        args = _parser().parse_args(arguments)
        data_dir = Path(os.environ.get("THERAPY_DATA_DIR", "data"))
        volume = require_data_marker(data_dir)
        if args.command == "recovery-inventory":
            from therapy.knowledge.recovery import inventory

            _print_json(inventory(data_dir))
            return 0
        if args.command == "export":
            output: Path | None = args.output
            if output is not None:
                refuse_live_export_path(data_dir, output)
            if volume is not None:
                if output is None:
                    raise DataVolumeRefused("Guarded export requires --output inside exports/")
                volume.sqlite_path(database_path(volume.root))
                volume.export_parent(output)
                with export_database_access():
                    payload = DataSovereignty(volume.root).export_json()
                refuse_live_export_path(data_dir, output)
                volume.write_export(output, payload)
            else:
                with export_database_access():
                    payload = DataSovereignty(data_dir).export_json()
                if output is None:
                    sys.stdout.buffer.write(payload)
                else:
                    refuse_live_export_path(data_dir, output)
                    _private_write(output, payload)
            return 0
        if args.command == "restore":
            if not args.yes:
                print(
                    "Refusing destructive restore without --yes. Restoring an older "
                    "backup replaces all current local data; memories forgotten after "
                    "that backup may return, while active never-store rules still apply.",
                    file=sys.stderr,
                )
                return 2
            snapshot_value: object = json.loads(args.input.read_text(encoding="utf-8"))
            if not isinstance(snapshot_value, dict):
                raise ValueError("restore snapshot root must be an object")
            raw_snapshot = cast(dict[object, object], snapshot_value)
            if not all(isinstance(key, str) for key in raw_snapshot):
                raise ValueError("restore snapshot field names must be strings")
            snapshot = cast(dict[str, object], snapshot_value)
            with _destructive_maintenance():
                _print_json(DataSovereignty().restore_snapshot(snapshot))
            return 0
        if args.command == "delete":
            if not args.yes:
                print(
                    "Refusing to delete personal data without --yes.", file=sys.stderr
                )
                return 2
            try:
                with _destructive_maintenance():
                    removed_exports = DataSovereignty().delete_all()
            except DataPartialErase:
                print(
                    "The erase is partial: some erased words may still be on disk. "
                    "Try again.",
                    file=sys.stderr,
                )
                return 1
            print("Deleted all TheraPy owner data and corpus.", file=sys.stderr)
            if removed_exports == "directory":
                print("Removed exports/.", file=sys.stderr)
            elif removed_exports == "symlink":
                print("Removed the exports/ symlink.", file=sys.stderr)
            return 0

        if args.command == "distill-replay":
            report = run_distill_replay(
                data_dir,
                days=args.days,
                limit=args.limit,
                dry_run=args.dry_run,
            )
            _print_json(report)
            return 1 if report.get("stopped_reason") else 0

        research = ResearchKB()
        if args.command == "research-ingest":
            payload = args.path.read_bytes()
            result = research.ingest_bytes(
                payload,
                args.path.name,
                None,
                source_title=args.title,
                source_ref=args.ref,
                force=args.force,
            )
            _print_json(result)
            return 0
        if args.command == "research-list":
            _print_json({"documents": research.documents()})
            return 0
        if args.command == "research-show":
            document = research.document(args.document_id)
            if document is None:
                raise ValueError("research document not found")
            _print_json({"document": document})
            return 0
        if args.command == "research-correct":
            current = research.document(args.document_id)
            token = current.get("edit_token") if current is not None else None
            if not research.correct_block(
                args.document_id, args.anchor, args.text,
                expected_document_token=token if isinstance(token, str) else None,
            ):
                raise ValueError("research block not found")
            _print_json({"document": research.document(args.document_id)})
            return 0
        if args.command == "research-reindex":
            _print_json({"chunks_indexed": research.reindex(args.document_id)})
            return 0
        if args.command == "research-delete":
            if not args.yes:
                print("Refusing research deletion without --yes.", file=sys.stderr)
                return 2
            if not research.delete_document(args.document_id, require_document_token=False):
                raise ValueError("research document not found")
            _print_json({"deleted": args.document_id})
            return 0
    except (ControlFormatError, ControlFormatUnavailable, DataExportRetry, DataVolumeRefused) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ControlFormatError, ControlFormatUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
