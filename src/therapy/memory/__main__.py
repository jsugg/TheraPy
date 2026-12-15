"""Owner-data and local research maintenance CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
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

    export = commands.add_parser("export", help="export all owner data and corpus")
    export.add_argument("--output", type=Path)

    restore = commands.add_parser("restore", help="restore a complete owner export")
    restore.add_argument("--input", type=Path, required=True)
    restore.add_argument("--yes", action="store_true")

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
    return parser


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
                print("Refusing destructive restore without --yes.", file=sys.stderr)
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
