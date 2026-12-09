"""Isolated-source support for the queued-clock G-14 negative control.

One-off diagnostic instrumentation. The mutation under test (the queued/held
branch of `note_synthesis_phase` no longer pauses the reply clock) is never
written into canonical `src/`: Compose mounts that tree into the dogfood
container, where a restart would import it. Instead a complete copy of the
package, carrying exactly that edit, is selected for one owned server only.

This module is the host-side, stdlib-only part: the source census and snapshot,
the manifest that proves the copy differs from canonical at one declared edit,
the plan and its authorization, and the verifier for what the in-process import
witness (`tests/utils/queued_clock_import_witness.py`) recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, cast

from tests.utils.marker_processes import primary_role
from tests.utils.queued_clock_import_witness import TARGET_SUFFIX

SCHEMA: Final = 1
PACKAGE: Final = "therapy"
PIPELINE: Final = "integrations/pipecat/pipeline.py"
BASELINE_SHA256: Final = (
    "a2453bf3636260ec61ab27a322ba0cb2550e4e82d896dadd2436a9ab1a8cb336"
)
MUTANT_SHA256: Final = (
    "5cb99a74a89e70f2de1a14c973fef75c6ac99da6ecdc46ededaea64bed1bd32d"
)
#: The declared edit, byte for byte the staged `queue-clock-mutant.patch`.
EDIT_OLD: Final = b"        else:\n            reply_clock.pause(time.monotonic())\n"
EDIT_NEW: Final = (
    b"        else:\n            pass  # G-14 control: queued/held time "
    b"deliberately spends quiet budget.\n"
)
SNAPSHOT_DIR: Final = "mutant-src"
RESTORED_DIR: Final = "restored-src"


@dataclass(frozen=True, slots=True)
class Edit:
    """One declared change to one file, pinned on both sides.

    The restored mode is the same shape with nothing to change: no `old`, no
    `new`, and the "mutant" pin equal to the baseline.
    """

    file: str
    old: bytes
    new: bytes
    baseline_sha256: str
    mutant_sha256: str
    mode: str = "mutant"
    snapshot_dir: str = SNAPSHOT_DIR


DECLARED_EDIT: Final = Edit(
    PIPELINE, EDIT_OLD, EDIT_NEW, BASELINE_SHA256, MUTANT_SHA256
)
RESTORED_EDIT: Final = Edit(
    PIPELINE,
    b"",
    b"",
    BASELINE_SHA256,
    BASELINE_SHA256,
    mode="restored",
    snapshot_dir=RESTORED_DIR,
)
EDITS: Final = {edit.mode: edit for edit in (DECLARED_EDIT, RESTORED_EDIT)}
AUTHORIZES: Final = "queued-clock-mutant-one-shot"
AUTHORIZES_RESTORED: Final = "queued-clock-restored-one-shot"
WITNESS_DIR: Final = "witness"
LAUNCH_REFUSAL_NAME: Final = "launch-refusal.json"
RECORDS_DIR: Final = "witness-records"
MANIFEST_NAME: Final = "manifest.json"
SELECTION_NAME: Final = "selection.json"
SELECTION_COMPLETION_NAME: Final = "selection-completion.json"
SESSION_CLAIM_NAME: Final = "session-claim.json"
SERVING_EVENT: Final = "models.serving"
#: The server log stamps serving to the millisecond.
_TIMESTAMP_RESOLUTION_NS: Final = 1_000_000

#: Never source: interpreter caches, and the directory metadata Finder rewrites.
_CACHE_DIRS: Final = frozenset({"__pycache__"})
_CACHE_FILES: Final = frozenset({".DS_Store"})
_BYTECODE_SUFFIXES: Final = (".pyc", ".pyo")


class IsolationRefused(RuntimeError):
    """The isolation cannot be shown to hold, so nothing proceeds."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_cache(name: str, *, directory: bool) -> bool:
    if directory:
        return name in _CACHE_DIRS
    return name in _CACHE_FILES or name.endswith(_BYTECODE_SUFFIXES)


def census(root: Path, *, strict: bool) -> dict[str, str]:
    """Hash every regular file under `root`, by POSIX path relative to it.

    The canonical tree legitimately holds caches, which are not source and are
    left out. A snapshot (`strict`) may hold none. Either way a symlink, a hard
    link or anything that is not a regular file is refused, never followed.
    """
    files: dict[str, str] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            path = Path(entry.path)
            name = path.relative_to(root).as_posix()
            if entry.is_symlink():
                raise IsolationRefused(f"{name} is a symlink")
            is_directory = entry.is_dir(follow_symlinks=False)
            if _is_cache(entry.name, directory=is_directory):
                if strict:
                    raise IsolationRefused(f"{name} is a cache or bytecode")
                continue
            if is_directory:
                pending.append(path)
                continue
            status = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(status.st_mode):
                raise IsolationRefused(f"{name} is not a regular file")
            if status.st_nlink != 1:
                raise IsolationRefused(f"{name} is a hard link")
            files[name] = _sha256(path.read_bytes())
    return dict(sorted(files.items()))


def tree_sha256(files: Mapping[str, str]) -> str:
    """One digest for a whole census."""
    lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))
    return _sha256(lines.encode())


def apply_declared_edit(baseline: bytes, edit: Edit = DECLARED_EDIT) -> bytes:
    """The source with the one declared edit, or a refusal."""
    if not edit.old and not edit.new:
        return baseline
    found = baseline.count(edit.old)
    if found != 1:
        raise IsolationRefused(
            f"the declared edit must apply exactly once to {edit.file}, found {found}"
        )
    return baseline.replace(edit.old, edit.new)


def make_snapshot(
    canonical: Path,
    packet: Path,
    *,
    expected_tree_sha256: str,
    witness_source: Path,
    edit: Edit = DECLARED_EDIT,
) -> dict[str, object]:
    """Copy the package into a new `packet`, with the declared edit and a manifest.

    `packet` must not exist: creating it is the attempt latch. Every file is
    written fresh from its bytes, so nothing links back to canonical.
    """
    before = census(canonical, strict=False)
    if tree_sha256(before) != expected_tree_sha256:
        raise IsolationRefused("canonical source is not its expected baseline")
    if before.get(edit.file) != edit.baseline_sha256:
        raise IsolationRefused(f"canonical {edit.file} is not the pinned baseline")
    mutant = apply_declared_edit((canonical / edit.file).read_bytes(), edit)
    if _sha256(mutant) != edit.mutant_sha256:
        raise IsolationRefused("the declared edit does not produce the pinned mutant")
    try:
        packet.mkdir(parents=False, exist_ok=False)
    except FileExistsError:
        raise IsolationRefused(f"{packet} already exists: a spent attempt") from None
    target = packet / edit.snapshot_dir / PACKAGE
    for name in before:
        data = (canonical / name).read_bytes()
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(mutant if name == edit.file else data)
    witness = packet / WITNESS_DIR / "sitecustomize.py"
    witness.parent.mkdir()
    with witness.open("xb") as handle:
        handle.write(witness_source.read_bytes())
    (packet / RECORDS_DIR).mkdir()
    if census(canonical, strict=False) != before:
        raise IsolationRefused("canonical source changed while it was being copied")
    snapshot = census(target, strict=True)
    manifest: dict[str, object] = {
        "schema": SCHEMA,
        "mode": edit.mode,
        "snapshot_dir": edit.snapshot_dir,
        "canonical_root": str(canonical),
        "canonical_tree_sha256": tree_sha256(before),
        "snapshot_tree_sha256": tree_sha256(snapshot),
        "files": {
            name: {"canonical": before[name], "snapshot": snapshot.get(name)}
            for name in before
        },
        "differing": sorted(
            name for name in before if before[name] != snapshot.get(name)
        ),
        "edit": {
            "file": edit.file,
            "baseline_sha256": edit.baseline_sha256,
            "mutant_sha256": edit.mutant_sha256,
            "old": edit.old.decode(),
            "new": edit.new.decode(),
        },
        "witness_sha256": _sha256(witness.read_bytes()),
    }
    with (packet / MANIFEST_NAME).open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    require_snapshot(manifest, canonical, packet, edit)
    return manifest


def load_manifest(packet: Path) -> dict[str, object]:
    """The manifest a packet was made with."""
    loaded = json.loads((packet / MANIFEST_NAME).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise IsolationRefused("the packet manifest is not an object")
    return cast("dict[str, object]", loaded)


def snapshot_problems(
    manifest: Mapping[str, object],
    canonical: Path,
    packet: Path,
    edit: Edit = DECLARED_EDIT,
) -> list[str]:
    """Every way the packet, or canonical, differs from what the manifest pins."""
    source = packet / edit.snapshot_dir
    if manifest.get("mode") != edit.mode:
        return [f"the packet declares mode {manifest.get('mode')!r}, not {edit.mode!r}"]
    try:
        now = census(canonical, strict=False)
    except IsolationRefused as refused:
        return [f"canonical source: {refused}"]
    try:
        copied = census(source / PACKAGE, strict=True)
        hook = census(packet / WITNESS_DIR, strict=True)
    except IsolationRefused as refused:
        return [f"snapshot: {refused}"]
    problems: list[str] = []
    if tree_sha256(now) != manifest.get("canonical_tree_sha256"):
        problems.append("canonical source changed since the manifest was made")
    if now.get(edit.file) != edit.baseline_sha256:
        problems.append(f"canonical {edit.file} is not the pinned baseline")
    problems += [
        f"snapshot is missing {name}" for name in sorted(now.keys() - copied.keys())
    ]
    problems += [
        f"snapshot has extra {name}" for name in sorted(copied.keys() - now.keys())
    ]
    problems += [
        f"snapshot changed {name}"
        for name in sorted(now.keys() & copied.keys())
        if name != edit.file and now[name] != copied[name]
    ]
    if copied.get(edit.file) != edit.mutant_sha256:
        problems.append(f"snapshot {edit.file} is not exactly the declared edit")
    # Anything else importable beside the package would shadow the real one.
    beside = sorted(entry.name for entry in os.scandir(source))
    if beside != [PACKAGE]:
        problems.append(f"snapshot root holds {beside}, not only {PACKAGE}")
    if hook != {"sitecustomize.py": manifest.get("witness_sha256")}:
        problems.append("the import witness is not the one the manifest pins")
    return problems


def require_snapshot(
    manifest: Mapping[str, object],
    canonical: Path,
    packet: Path,
    edit: Edit = DECLARED_EDIT,
) -> None:
    """Refuse unless the snapshot equals canonical at every file but the one edit."""
    problems = snapshot_problems(manifest, canonical, packet, edit)
    if problems:
        raise IsolationRefused("; ".join(problems))


def read_witness_records(directory: Path) -> list[dict[str, object]]:
    """Every record the in-process witnesses appended, in file then line order."""
    records: list[dict[str, object]] = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            loaded = json.loads(line)
            if not isinstance(loaded, dict):
                raise IsolationRefused(f"{path.name} holds a record that is no object")
            records.append(
                {**cast("dict[str, object]", loaded), "record_file": path.name}
            )
    return records


def parse_serving(log_text: str) -> list[dict[str, object]]:
    """The server log's `models.serving` records: who finished warming, by pid."""
    serving: list[dict[str, object]] = []
    for line in log_text.splitlines():
        if not line.startswith("{") or SERVING_EVENT not in line:
            continue
        try:
            loaded = json.loads(line)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            record = cast("dict[str, object]", loaded)
            if record.get("event.name") == SERVING_EVENT:
                serving.append(record)
    return serving


def witness_problems(
    records: Sequence[Mapping[str, object]],
    serving: Sequence[Mapping[str, object]],
    *,
    expected_path: str,
    expected_sha256: str,
    marker: str,
) -> list[str]:
    """Every reason the records do not prove which pipeline each process ran.

    A process is one pid at one start time. Each one that executed the pipeline
    must have executed the snapshot's file, those bytes, as compiled from them,
    and finished importing it. Each process the server log declares serving must
    be one of those, in its own role, before it declared it.
    """
    problems: list[str] = []
    root = expected_path.removesuffix(TARGET_SUFFIX)
    by_pid: dict[int, list[Mapping[str, object]]] = {}
    for record in records:
        pid = record.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool):
            problems.append(f"a record in {record.get('record_file')} names no pid")
            continue
        by_pid.setdefault(pid, []).append(record)
    boots = {record.get("boot_id") for record in records}
    if len(boots) > 1:
        problems.append("the records span more than one kernel boot")
    elif not all(isinstance(boot, str) and boot for boot in boots):
        problems.append("the records name no kernel boot")
    roles: dict[int, str | None] = {}
    finished: dict[int, int | None] = {}
    refused: set[int] = set()
    unwitnessed: set[int] = set()
    for pid, own in sorted(by_pid.items()):
        if all(record.get("event") == "fork" for record in own):
            # A forked child runs its parent's module: no proof, and no claim.
            unwitnessed.add(pid)
            continue
        starts = {record.get("start_ticks") for record in own}
        if len(starts) > 1:
            refused.add(pid)
            problems.append(
                f"pid {pid} was witnessed as {len(starts)} different processes"
            )
            continue
        problem, roles[pid], finished[pid] = _process_problem(
            pid,
            own,
            root=root,
            expected_path=expected_path,
            expected_sha256=expected_sha256,
            marker=marker,
        )
        if problem is not None:
            refused.add(pid)
            problems.append(problem)
    if "server" not in roles.values():
        problems.append("no main server process was witnessed")
    for component in ("inference", "worker"):
        if not any(record.get("component") == component for record in serving):
            problems.append(f"no {component} process declared serving")
    instance_of = _instances(by_pid)
    # One process, one declaration. A pid or an incarnation declared twice is
    # two processes the records cannot tell apart.
    declared_as: dict[object, set[object]] = {}
    claimed_by: dict[object, set[object]] = {}
    for record in serving:
        pid, instance = record.get("pid"), record.get("service.instance.id")
        declared_as.setdefault(pid, set()).add(instance)
        if record.get("incarnation") is not None:
            claimed_by.setdefault(record.get("incarnation"), set()).add((pid, instance))
    problems += [
        f"pid {pid} declared serving as {len(instances)} different processes"
        for pid, instances in declared_as.items()
        if len(instances) > 1
    ]
    problems += [
        f"incarnation {incarnation} is claimed by {len(claimants)} processes"
        for incarnation, claimants in claimed_by.items()
        if len(claimants) > 1
    ]
    for record in serving:
        pid = record.get("pid")
        component = record.get("component")
        instance = record.get("service.instance.id")
        expected = (
            f"worker-{record.get('index')}" if component == "worker" else component
        )
        # The process's own id, read inside it when its import finished: a pid
        # alone would let a silent replacement inherit another's witness.
        owners = [
            owner
            for owner, value in instance_of.items()
            if value == instance and owner not in unwitnessed
        ]
        if not isinstance(instance, str) or not instance:
            problems.append(f"serving {component} pid {pid} names no service instance")
        elif component == "worker" and not record.get("incarnation"):
            problems.append(f"serving worker pid {pid} names no incarnation")
        elif isinstance(pid, int) and pid in refused:
            continue
        elif not owners:
            problems.append(
                f"serving {component} pid {pid} (instance {instance}) has no "
                "import witness of its own"
            )
        elif owners != [pid] or not isinstance(pid, int):
            problems.append(
                f"serving {component} pid {pid} is instance {instance}, "
                f"witnessed as pid {owners[0]}"
            )
        elif roles[pid] != expected:
            problems.append(
                f"serving {component} pid {pid} was witnessed as {roles[pid]}, "
                f"not {expected}"
            )
        elif (done := finished[pid]) is None:
            problems.append(
                f"serving {component} pid {pid} never executed the pipeline"
            )
        elif (declared := _timestamp_ns(record.get("timestamp"))) is None:
            problems.append(f"serving {component} pid {pid} carries no timestamp")
        elif done > declared + _TIMESTAMP_RESOLUTION_NS:
            problems.append(
                f"pid {pid} finished importing the pipeline only after it "
                "declared serving"
            )
    return problems


def _instances(
    by_pid: Mapping[int, Sequence[Mapping[str, object]]],
) -> dict[int, object]:
    """The service instance id each process reported when its import finished."""
    return {
        pid: record.get("service_instance_id")
        for pid, own in by_pid.items()
        for record in own
        if record.get("event") == "imported"
    }


def witness_bindings(
    records: Sequence[Mapping[str, object]], serving: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Each process that executed the pipeline, beside what it declared serving as."""
    declared = {record.get("service.instance.id"): record for record in serving}
    instance_of = {
        record.get("pid"): record.get("service_instance_id")
        for record in records
        if record.get("event") == "imported"
    }
    return [
        {
            "pid": record.get("pid"),
            "start_ticks": record.get("start_ticks"),
            "boot_id": record.get("boot_id"),
            "role": (
                primary_role([str(part) for part in cast("list[object]", argv)])
                if isinstance(argv := record.get("argv"), list)
                else None
            ),
            "filename": record.get("filename"),
            "source_sha256": record.get("source_sha256"),
            "service_instance_id": instance_of.get(record.get("pid")),
            "serving": {
                key: declared[instance_of.get(record.get("pid"))].get(key)
                for key in ("pid", "component", "index", "incarnation", "timestamp")
            }
            if instance_of.get(record.get("pid")) in declared
            else None,
        }
        for record in records
        if record.get("event") == "exec"
    ]


def _timestamp_ns(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int(moment.timestamp() * 1_000_000_000)


def _process_problem(
    pid: int,
    own: Sequence[Mapping[str, object]],
    *,
    root: str,
    expected_path: str,
    expected_sha256: str,
    marker: str,
) -> tuple[str | None, str | None, int | None]:
    """One process's first disqualifying fact, its role, and when its import ended."""
    boots = [record for record in own if record.get("event") == "boot"]
    if len(boots) != 1:
        return f"pid {pid} has {len(boots)} boot records", None, None
    boot = boots[0]
    argv = boot.get("argv")
    role = (
        primary_role([str(part) for part in cast("list[object]", argv)])
        if isinstance(argv, list)
        else None
    )
    start = boot.get("start_ticks")
    if not isinstance(start, int) or isinstance(start, bool):
        return f"pid {pid} has no start time", role, None
    markers = {record.get("marker") for record in own}
    if markers != {marker}:
        return f"pid {pid} carries marker {sorted(map(str, markers))}", role, None
    for record in own:
        if record.get("event") == "error":
            return (
                f"pid {pid} reported a witness error: {record.get('error')}",
                role,
                None,
            )
    if boot.get("dont_write_bytecode") is not True:
        return f"pid {pid} could write bytecode", role, None
    if boot.get("already_loaded") is not False:
        return f"pid {pid} had the pipeline loaded before its witness", role, None
    if str(boot.get("pythonpath")).split(os.pathsep)[0] != root:
        return (
            f"pid {pid} did not start with the snapshot first on its path",
            role,
            None,
        )
    executed = [record for record in own if record.get("event") == "exec"]
    if not executed:
        return None, role, None
    if len(executed) != 1:
        return f"pid {pid} executed the pipeline {len(executed)} times", role, None
    seen = executed[0]
    if seen.get("filename") != expected_path:
        return (
            f"pid {pid} executed {seen.get('filename')}, not the snapshot",
            role,
            None,
        )
    if seen.get("source_sha256") != expected_sha256:
        return (
            f"pid {pid} executed source {seen.get('source_sha256')}, not the expected bytes",
            role,
            None,
        )
    digest = seen.get("code_sha256")
    if not isinstance(digest, str) or digest != seen.get("compiled_sha256"):
        return (
            f"pid {pid} executed code that is not a compile of its source file",
            role,
            None,
        )
    imported = [record for record in own if record.get("event") == "imported"]
    done = imported[0].get("time_ns") if len(imported) == 1 else None
    if (
        not isinstance(done, int)
        or isinstance(done, bool)
        or imported[0].get("module_file") != expected_path
    ):
        return (
            f"pid {pid} began executing the pipeline and never finished importing it",
            role,
            None,
        )
    return None, role, done


def plan_sha256(plan: Mapping[str, object]) -> str:
    """The digest an authorization must name."""
    return _sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())


def authorization_problems(plan: Mapping[str, object], path: Path | None) -> list[str]:
    """Every reason `path` does not authorize exactly this plan."""
    if path is None:
        return ["no authorization file was named"]
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return [f"authorization file {path} cannot be read"]
    except ValueError:
        return ["the authorization file is not JSON"]
    if not isinstance(loaded, dict):
        return ["the authorization is not an object"]
    record = cast("dict[str, object]", loaded)
    problems: list[str] = []
    if record.get("plan_sha256") != plan_sha256(plan):
        problems.append(
            f"the authorization names plan {record.get('plan_sha256')}, "
            f"not {plan_sha256(plan)}"
        )
    if record.get("authorizes") != plan.get("authorizes"):
        problems.append(f"the authorization is not for {plan.get('authorizes')}")
    return problems


def census_problems(
    report: Mapping[str, object], marker: str, token: str, snapshot: str | None = None
) -> list[str]:
    """Every reason a process census does not positively answer for `marker`.

    An empty process list means "gone" only from a scan that names this marker
    and this one-time token, found itself by that token, was denied nothing,
    failed no read, looked at something, and saw the same processes at its end
    as at its start.
    """
    problems: list[str] = []
    if report.get("schema") != 3:
        problems.append(f"the census has schema {report.get('schema')!r}")
    if report.get("marker") != marker:
        problems.append("the census answers for another marker")
    if report.get("token") != token:
        problems.append("the census carries another token")
    if report.get("snapshot") != snapshot:
        problems.append("the census looked for another snapshot")
    if report.get("probe_seen") is not True:
        problems.append("the census did not find itself by its own token")
    if report.get("denied") != 0:
        problems.append(
            f"the census was denied {report.get('denied')} process environments"
        )
    scanned = report.get("scanned")
    if not isinstance(scanned, int) or isinstance(scanned, bool) or scanned < 1:
        problems.append("the census scanned no process")
    processes = report.get("processes")
    if not isinstance(processes, list):
        problems.append("the census lists no processes")
    elif not all(
        isinstance(entry, dict)
        and isinstance(cast("dict[str, object]", entry).get("pid"), int)
        for entry in cast("list[object]", processes)
    ):
        problems.append("a census entry names no pid")
    errors = report.get("errors")
    if not isinstance(errors, list):
        problems.append("the census does not say what it could not read")
    elif errors:
        # A process that is there and unread is not a process that is gone.
        problems.append(
            f"the census could not read {len(cast('list[object]', errors))} processes"
        )
    churn = [report.get(name) for name in ("vanished", "appeared", "changed")]
    if not all(isinstance(pids, list) for pids in churn):
        problems.append("the census does not say whether its scan was complete")
    elif any(churn):
        problems.append(
            "the scan is incomplete: processes came, went or changed during it"
        )
    elif report.get("complete") is not True:
        problems.append("the scan is incomplete: not all reads were accounted for")
    return problems
