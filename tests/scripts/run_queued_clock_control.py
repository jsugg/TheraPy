#!/usr/bin/env python3
"""Plan, or with a matching authorization run once, a queued-clock G-14 attempt.

One-off diagnostic instrumentation for the carrier
`test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice`.
Canonical `src/` is never written. The default attempt is the negative control:
the mutation lives in a packet snapshot that only the carrier's own server
imports (`tests/utils/queued_clock_isolation.py`). `--restored` is its pair: the
same isolation and import witness over an unedited snapshot, naming the mutant
packet it restores from and showing that none of that run's processes survive.

`--plan` (the default) reads and prints; it writes nothing and starts nothing.
`--execute` is refused unless `--authorization` names a file carrying this
plan's hash. A run is one attempt: its packet directory is the latch.

The exit status describes the instrument, never the carrier: 0 when the
isolation, import and teardown evidence were admitted, 2 for a refusal before
anything started, 3 when the attempt ran and its evidence was not admitted. The
carrier's own exit and verdict are kept in `result.json`; what they mean for
G-14 is the parent's adjudication and is recorded as pending.

Nothing here signals or reaps a process. A server not shown gone leaves a
`recovery.json` beside the result and stops there.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.utils.queued_clock_isolation import (
    AUTHORIZES,
    AUTHORIZES_RESTORED,
    DECLARED_EDIT,
    LAUNCH_REFUSAL_NAME,
    PACKAGE,
    RECORDS_DIR,
    RESTORED_EDIT,
    SCHEMA,
    SELECTION_COMPLETION_NAME,
    SELECTION_NAME,
    SESSION_CLAIM_NAME,
    SNAPSHOT_DIR,
    Edit,
    IsolationRefused,
    apply_declared_edit,
    authorization_problems,
    census,
    census_problems,
    load_manifest,
    make_snapshot,
    parse_serving,
    plan_sha256,
    read_witness_records,
    snapshot_problems,
    tree_sha256,
    witness_bindings,
    witness_problems,
)
from tests.utils.queued_clock_process_census import PROBE_KEY

REPO: Final = Path(__file__).resolve().parents[2]
PACKET_ROOT: Final = ".e2e-tmp/queued-clock-isolation-20261121"
NODE: Final = (
    "tests/suites/e2e/"
    "test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice.py"
)
PLUGIN: Final = "tests.utils.queued_clock_isolation_pytest"
WITNESS_SOURCE: Final = "tests/utils/queued_clock_import_witness.py"
REPO_CENSUS_NAME: Final = "repo-census.json"
RECOVERY_NAME: Final = "recovery.json"
CENSUS_SCRIPT: Final = "/app/tests/utils/queued_clock_process_census.py"
MARKER_PREFIX: Final = "queued-voice-fault-"
#: Every outcome's evidence stays on disk, a passing run's included.
RUN_ENV: Final[Mapping[str, str]] = {"THERAPY_E2E_KEEP_ARTIFACTS": "1"}
TEARDOWN_PAUSE_S: Final = 2.0
#: One empty scan can be a scan that missed; two complete ones in a row agree.
CONSECUTIVE_SCANS: Final = 2
# One fixture teardown timeout (isolated_server.py) in sampling slots, then confirmation.
TEARDOWN_ATTEMPTS: Final = math.ceil(30 / TEARDOWN_PAUSE_S) + CONSECUTIVE_SCANS
# Before restored launch, the earlier teardown already drained: only confirmation.
PRELAUNCH_ATTEMPTS: Final = CONSECUTIVE_SCANS
CENSUS_TIMEOUT_S: Final = 30
_END_RECORD: Final = re.compile(
    r"^--- RUN (\d+) exit=(\d+) verdict=([A-Z_]+) server=(\S+) \S+ ---$",
    re.MULTILINE,
)
_PURPOSE: Final = {
    "mutant": (
        "G-14 negative control: the queued/held branch of note_synthesis_phase "
        "omits reply_clock.pause, in an isolated source snapshot only"
    ),
    "restored": (
        "G-14 restoration: the same isolated selection over an unedited "
        "snapshot, after the named mutant attempt"
    ),
}
_ADJUDICATION: Final = {
    "mutant": (
        "PENDING: the parent decides from the raw record whether the carrier "
        "failed for the mutation's own reason"
    ),
    "restored": ("PENDING: the parent decides whether this run is the restored GREEN"),
}


@dataclass(frozen=True, slots=True)
class Hooks:
    """What an attempt does to the world; the unit controls substitute fakes."""

    gate_lock: Callable[[], AbstractContextManager[bool]]
    preflight: Callable[[Path], int]
    run: Callable[[Sequence[str], Path, Mapping[str, str]], int]
    #: One read-only census for the marker, token and authorized container snapshot.
    census: Callable[[str, str, str], Mapping[str, object]]
    token: Callable[[], str]
    pause: Callable[[float], None]


def git_tracked(repo: Path) -> list[str]:
    """Every file git tracks or would add; ignored paths (run output) left out."""
    listed = subprocess.run(  # noqa: S603 - fixed argv, reads only
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        cwd=repo,
        capture_output=True,
        check=True,
    )
    return sorted({name for name in listed.stdout.decode().split("\0") if name})


def repo_census(repo: Path, names: Sequence[str]) -> dict[str, str]:
    """A hash for each named file, or `absent` for one that is not there."""
    return {
        name: (
            hashlib.sha256((repo / name).read_bytes()).hexdigest()
            if (repo / name).is_file()
            else "absent"
        )
        for name in names
    }


def _authorized_census(
    plan: Mapping[str, object], everything: Mapping[str, str]
) -> list[str]:
    """Why a repository census is not the one the authorization named."""
    if tree_sha256(everything) != plan["repo_tree_sha256"]:
        return ["the repository is not the one the plan authorized"]
    return []


def _source_root(repo: Path, packet: Path, snapshot_dir: str) -> str:
    # The fixture mounts the repository's ignored scratch directory at /e2e-tmp.
    return f"/e2e-tmp/{packet.relative_to(repo / '.e2e-tmp').as_posix()}/{snapshot_dir}"


def _selected_root(selection: Mapping[str, object]) -> str | None:
    added = selection.get("added")
    if not isinstance(added, dict):
        return None
    path = cast("dict[str, object]", added).get("PYTHONPATH")
    return path.partition(os.pathsep)[0] if isinstance(path, str) else None


def _mutant_reference(
    repo: Path, mutant_packet: Path | None
) -> tuple[dict[str, object], list[str]]:
    """The finished mutant attempt a restored run answers, and why it cannot."""
    if mutant_packet is None:
        return {}, ["the restored run names no mutant packet"]
    packet = mutant_packet.resolve()
    try:
        name = packet.relative_to(repo.resolve()).as_posix()
    except ValueError:
        return {}, [f"{packet} is not under this repository"]
    reference: dict[str, object] = {"packet": name}
    result_path = packet / "result.json"
    if not result_path.is_file():
        return reference, [f"{name} has no result: that attempt is not finished"]
    raw = result_path.read_bytes()
    try:
        loaded: object = json.loads(raw)
        if not isinstance(loaded, dict):
            return reference, [f"{name}'s result is not an object"]
        result = cast("dict[str, object]", loaded)
        manifest = load_manifest(packet)
    except (OSError, ValueError, IsolationRefused) as error:
        return reference, [f"{name} cannot be read: {error}"]
    if manifest.get("mode") != "mutant":
        return reference, [f"{name} is not a mutant attempt"]
    # An attempt whose teardown or isolation was not admitted has no pair yet.
    if result.get("status") != "EVIDENCE_ADMITTED":
        return reference, ["the mutant attempt's evidence was not admitted"]
    marker = result.get("marker")
    if not isinstance(marker, str) or not marker.startswith(MARKER_PREFIX):
        return reference, [f"{name} names no queued-voice server of its own"]
    # The baseline the mutant ran on, as its own packet holds it.
    plan = result.get("plan")
    if not isinstance(plan, dict) or plan_sha256(
        cast("dict[str, object]", plan)
    ) != result.get("plan_sha256"):
        return reference, [f"{name}'s result does not hash to the plan it names"]
    planned = cast("dict[str, object]", plan)
    if (
        planned.get("packet") != name
        or planned.get("mode") != "mutant"
        or planned.get("authorizes") != AUTHORIZES
    ):
        return reference, [f"{name}: its plan names another packet or mode"]
    edit = manifest.get("edit")
    if (
        manifest.get("canonical_tree_sha256") != planned.get("canonical_tree_sha256")
        or manifest.get("witness_sha256") != planned.get("witness_sha256")
        or manifest.get("snapshot_dir") != SNAPSHOT_DIR
        or not isinstance(edit, dict)
        or cast("dict[str, object]", edit).get("file") != planned.get("edit_file")
        or cast("dict[str, object]", edit).get("baseline_sha256")
        != planned.get("pipeline_baseline_sha256")
        or cast("dict[str, object]", edit).get("mutant_sha256")
        != planned.get("pipeline_expected_sha256")
    ):
        return reference, [f"{name}: its manifest does not match its authorized plan"]
    try:
        selection = _selection(packet)
        root = _source_root(repo.resolve(), packet, SNAPSHOT_DIR)
    except (OSError, ValueError, IsolationRefused) as error:
        return reference, [f"{name}'s selector evidence cannot be read: {error}"]
    if (
        selection is None
        or selection.get("marker") != marker
        or _selected_root(selection) != root
        or (packet / LAUNCH_REFUSAL_NAME).exists()
    ):
        return reference, [f"{name}: its selector names another server or source root"]
    if problems := _selection_completion_problems(packet, marker):
        return reference, problems
    try:
        saved_raw = (packet / REPO_CENSUS_NAME).read_bytes()
        saved = json.loads(saved_raw)
    except (OSError, ValueError):
        return reference, [f"{name} has no readable repository census"]
    if (
        not isinstance(saved, dict)
        or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in cast("dict[object, object]", saved).items()
        )
        or tree_sha256(cast("dict[str, str]", saved)) != planned.get("repo_tree_sha256")
    ):
        return reference, [f"{name}'s saved census is not the one its plan authorized"]
    reference.update(
        plan_sha256=result.get("plan_sha256"),
        result_sha256=hashlib.sha256(raw).hexdigest(),
        marker=marker,
        carrier=result.get("carrier"),
        canonical_tree_sha256=planned.get("canonical_tree_sha256"),
        repo_tree_sha256=planned.get("repo_tree_sha256"),
        repo_census_sha256=hashlib.sha256(saved_raw).hexdigest(),
    )
    return reference, []


def _reference_changed(
    repo: Path, mutant_packet: Path | None, plan: Mapping[str, object], when: str
) -> list[str]:
    """Why the mutant packet is no longer the one the plan pinned."""
    reference, blockers = _mutant_reference(repo, mutant_packet)
    if blockers or reference != plan.get("mutant"):
        return [f"the mutant reference changed {when}"]
    return []


def carrier_record(
    repo: Path, label: str, marker: str | None
) -> tuple[dict[str, object], list[str]]:
    """The count-one run's own exit and verdict, from the runner's raw log.

    The wrapper's exit says nothing: it ends on its own echo. The run's record
    line is the runner's reading of `make e2e`, and exactly one must exist.
    """
    latest = repo / ".e2e-tmp" / f"{label}-latest"
    if not latest.is_file():
        return {}, ["the count-one runner left no run pointer"]
    run_dir = repo / latest.read_text(encoding="utf-8").strip()
    if not run_dir.name.startswith(f"{label}-"):
        return {}, [f"the run pointer names {run_dir.name}, not this label's run"]
    run_log = run_dir / "run.log"
    if not run_log.is_file():
        return {}, ["the run left no run log"]
    raw = run_log.read_bytes()
    record: dict[str, object] = {
        "run_log": run_log.relative_to(repo).as_posix(),
        "run_log_sha256": hashlib.sha256(raw).hexdigest(),
    }
    found = _END_RECORD.findall(raw.decode("utf-8", errors="replace"))
    if len(found) != 1:
        return record, [f"the run log holds {len(found)} run records, not exactly one"]
    number, code, verdict, server = found[0]
    if number != "1":
        return record, [f"the run log's one record is run {number}, not run 1"]
    record.update(exit=int(code), verdict=verdict, server=server)
    if marker is not None and server != f".e2e-tmp/{marker}":
        return record, [f"the run used {server}, not the selected server"]
    return record, []


def await_gone(
    hooks: Hooks, marker: str, snapshot: str, attempts: int = TEARDOWN_ATTEMPTS
) -> dict[str, object]:
    """Census `marker` until it is positively empty or the bound is spent.

    Positively empty is two consecutive scans, each complete and each finding
    none. Reads only: a process that stays is reported, never signalled.
    """
    last: dict[str, object] = {}
    agreeing: list[dict[str, object]] = []
    for attempt in range(1, attempts + 1):
        token = hooks.token()
        report: dict[str, object] = {}
        try:
            report = dict(hooks.census(marker, token, snapshot))
            problems = census_problems(report, marker, token, snapshot)
        except Exception as error:  # noqa: BLE001 - a failed census confirms nothing
            problems = [f"the census failed: {type(error).__name__}: {error}"]
        survivors = report.get("processes")
        agreeing = [*agreeing, report] if not problems and survivors == [] else []
        last = {
            "marker": marker,
            "confirmed": len(agreeing) >= CONSECUTIVE_SCANS,
            "consecutive_empty_scans": len(agreeing),
            "confirming_reports": agreeing,
            "attempts": attempt,
            "problems": problems,
            "survivors": survivors,
            "report": report,
        }
        if last["confirmed"]:
            break
        if attempt < attempts:
            hooks.pause(TEARDOWN_PAUSE_S)
    return last


def build_plan(
    repo: Path,
    packet_root: str = PACKET_ROOT,
    edit: Edit = DECLARED_EDIT,
    tracked: Callable[[Path], list[str]] = git_tracked,
    mutant_packet: Path | None = None,
) -> dict[str, object]:
    """Everything the attempt would do, from reading alone."""
    blockers: list[str] = []
    everything = repo_census(repo, tracked(repo))
    canonical: dict[str, str] = {}
    try:
        canonical = census(repo / "src" / PACKAGE, strict=False)
        if canonical.get(edit.file) != edit.baseline_sha256:
            blockers.append("canonical pipeline is not the pinned baseline")
        elif (
            hashlib.sha256(
                apply_declared_edit(
                    (repo / "src" / PACKAGE / edit.file).read_bytes(), edit
                )
            ).hexdigest()
            != edit.mutant_sha256
        ):
            blockers.append("the declared edit does not produce the pinned mutant")
    except IsolationRefused as refused:
        blockers.append(str(refused))
    core: dict[str, object] = {
        "schema": SCHEMA,
        "mode": edit.mode,
        "authorizes": AUTHORIZES_RESTORED if edit.mode == "restored" else AUTHORIZES,
        "purpose": _PURPOSE[edit.mode],
        "node": NODE,
        "plugin": PLUGIN,
        "canonical_files": len(canonical),
        "canonical_tree_sha256": tree_sha256(canonical),
        "edit_file": edit.file,
        "pipeline_baseline_sha256": edit.baseline_sha256,
        "pipeline_expected_sha256": edit.mutant_sha256,
        # Every file git tracks or would add: the whole dirty tree, as it stands.
        "repo_files": len(everything),
        "repo_tree_sha256": tree_sha256(everything),
        "witness_sha256": everything.get(WITNESS_SOURCE),
        "run_env": dict(RUN_ENV),
        "stop_rule": (
            "One attempt. Any refusal, source change, extra launch, unconfirmed "
            "teardown or evidence gap stops; no retry, fill, repair or reaping."
        ),
        "adjudication": _ADJUDICATION[edit.mode],
    }
    if edit.mode == "restored":
        reference, more = _mutant_reference(repo, mutant_packet)
        core["mutant"] = reference
        blockers += more
        if not more:
            # Restored means the same tree the mutant ran on, minus the edit.
            if reference["canonical_tree_sha256"] != core["canonical_tree_sha256"]:
                blockers.append("canonical source is not the mutant attempt's")
            if reference["repo_tree_sha256"] != core["repo_tree_sha256"]:
                blockers.append("the repository is not the mutant attempt's")
    token = plan_sha256(core)
    packet = f"{packet_root}/{edit.mode}-{token[:16]}"
    label = f"queued-clock-{edit.mode}-{token[:8]}"
    return {
        **core,
        "packet": packet,
        "label": label,
        "command": [
            "tests/scripts/repeat_e2e.sh",
            label,
            "1",
            NODE,
            "-p",
            PLUGIN,
            f"--queued-clock-packet={packet}",
        ],
        "blockers": blockers,
    }


def refusals(
    plan: Mapping[str, object],
    repo: Path,
    authorization: Path | None,
    environ: Mapping[str, str],
) -> list[str]:
    """Every reason not to start; an empty list is the only permission."""
    problems = [
        *cast("list[str]", plan["blockers"]),
        *authorization_problems(plan, authorization),
    ]
    if (repo / str(plan["packet"])).exists():
        problems.append(f"{plan['packet']} exists: that attempt is spent")
    latest = repo / ".e2e-tmp" / f"{plan['label']}-latest"
    if latest.exists() or latest.is_symlink():
        problems.append(f"the run label {plan['label']} is already in use")
    if "PYTHONPATH" in environ:
        problems.append("the host environment exports PYTHONPATH")
    return problems


def _admission(
    plan: Mapping[str, object],
    repo: Path,
    packet: Path,
    edit: Edit,
    result: dict[str, object],
    tracked: Callable[[Path], list[str]],
    mutant_packet: Path | None,
) -> list[str]:
    """Every reason the attempt's isolation and import evidence is not admitted."""
    manifest = load_manifest(packet)
    problems = snapshot_problems(manifest, repo / "src" / PACKAGE, packet, edit)
    # The packet's own manifest is checked against what the authorization named.
    if manifest.get("canonical_tree_sha256") != plan["canonical_tree_sha256"]:
        problems.append("the packet was not made from the planned canonical source")
    if manifest.get("witness_sha256") != plan["witness_sha256"]:
        problems.append("the packet's import witness is not the planned one")
    before = cast(
        "dict[str, str]",
        json.loads((packet / REPO_CENSUS_NAME).read_text(encoding="utf-8")),
    )
    problems += _authorized_census(plan, before)
    if plan.get("mutant") is not None:
        problems += _reference_changed(repo, mutant_packet, plan, "during the attempt")
    after = repo_census(repo, sorted(before.keys() | set(tracked(repo))))
    changed = sorted(name for name in after if after[name] != before.get(name))
    if changed:
        problems.append(f"the repository changed during the attempt: {changed}")
    refusal = packet / LAUNCH_REFUSAL_NAME
    if refusal.exists():
        problems.append("the selector refused a launch")
        result["launch_refusal"] = json.loads(refusal.read_text(encoding="utf-8"))
    selection = _selection(packet)
    if selection is None:
        return [*problems, "no queued-voice server launch was selected"]
    marker = str(selection["marker"])
    problems += _selection_completion_problems(packet, marker)
    root = _source_root(repo, repo / str(plan["packet"]), edit.snapshot_dir)
    if _selected_root(selection) != root:
        problems.append("the selector used a source root outside the planned packet")
    server_log = repo / ".e2e-tmp" / marker / "server.log"
    serving = (
        parse_serving(server_log.read_text(encoding="utf-8", errors="replace"))
        if server_log.is_file()
        else []
    )
    records = read_witness_records(packet / RECORDS_DIR)
    result.update(
        marker=marker,
        witnessed_processes=len({record.get("pid") for record in records}),
        bindings=witness_bindings(records, serving),
    )
    return [
        *problems,
        *witness_problems(
            records,
            serving,
            expected_path=f"{root}/{PACKAGE}/{edit.file}",
            expected_sha256=str(plan["pipeline_expected_sha256"]),
            marker=marker,
        ),
    ]


def _selection(packet: Path) -> dict[str, object] | None:
    path = packet / SELECTION_NAME
    if not path.is_file():
        return None
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise IsolationRefused("the selection record is not an object")
    return cast("dict[str, object]", loaded)


def _selection_completion_problems(packet: Path, marker: str) -> list[str]:
    """Require affirmative proof from the session that wrote the selection."""
    try:
        completion: object = json.loads(
            (packet / SELECTION_COMPLETION_NAME).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        return ["the selector left no completion record"]
    except (OSError, ValueError):
        return ["the selector completion record is unreadable"]
    if not isinstance(completion, dict):
        return ["the selector completion record is not an object"]
    record = cast("dict[str, object]", completion)
    launches, refusals = record.get("launches"), record.get("refusals")
    if (
        type(launches) is not int
        or launches != 1
        or type(refusals) is not int
        or refusals != 0
    ):
        return [
            "the selector did not complete with exactly one launch and zero refusals"
        ]
    if record.get("marker") != marker:
        return ["the selector completion marker does not match the selection"]
    try:
        claim: object = json.loads(
            (packet / SESSION_CLAIM_NAME).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        return ["the selector left no session claim"]
    except (OSError, ValueError):
        return ["the selector session claim is unreadable"]
    if not isinstance(claim, dict):
        return ["the selector session claim is invalid"]
    claim_record = cast("dict[str, object]", claim)
    session_id = claim_record.get("session_id")
    pid, started_ns = claim_record.get("pid"), claim_record.get("started_ns")
    if (
        not isinstance(session_id, str)
        or not session_id
        or type(pid) is not int
        or pid <= 0
        or type(started_ns) is not int
        or started_ns <= 0
    ):
        return ["the selector session claim is invalid"]
    if record.get("session_id") != session_id:
        return ["the selector completion session does not match the claim"]
    return []


def _refuse(reasons: Sequence[str]) -> int:
    print(json.dumps({"executed": False, "refused": list(reasons)}, indent=2))
    return 2


def execute(
    repo: Path,
    authorization: Path | None,
    hooks: Hooks,
    environ: Mapping[str, str],
    packet_root: str = PACKET_ROOT,
    edit: Edit = DECLARED_EDIT,
    tracked: Callable[[Path], list[str]] = git_tracked,
    mutant_packet: Path | None = None,
) -> int:
    """Run the one authorized attempt and keep everything it produced."""
    plan = build_plan(repo, packet_root, edit, tracked, mutant_packet)
    refused = refusals(plan, repo, authorization, environ)
    if refused:
        return _refuse(refused)
    packet = repo / str(plan["packet"])
    snapshot = _source_root(repo, packet, edit.snapshot_dir)
    mutant = cast("dict[str, object] | None", plan.get("mutant"))
    mutant_snapshot = (
        _source_root(repo, repo / str(mutant["packet"]), SNAPSHOT_DIR)
        if mutant is not None
        else None
    )
    with hooks.gate_lock() as held:
        if not held:
            return _refuse(["gate lock held"])
        # Under the lock: what was authorized is what is launched.
        everything = repo_census(repo, tracked(repo))
        refused = _authorized_census(plan, everything)
        if not refused and mutant is not None:
            refused = _reference_changed(repo, mutant_packet, plan, "since the plan")
        mutant_before: dict[str, object] | None = None
        if not refused and mutant is not None and mutant_snapshot is not None:
            mutant_before = await_gone(
                hooks,
                str(mutant["marker"]),
                mutant_snapshot,
                attempts=PRELAUNCH_ATTEMPTS,
            )
            if not mutant_before["confirmed"]:
                refused = [
                    "the mutant run's processes are not shown gone: "
                    + json.dumps(mutant_before, sort_keys=True)
                ]
        if not refused:
            try:
                make_snapshot(
                    repo / "src" / PACKAGE,
                    packet,
                    expected_tree_sha256=str(plan["canonical_tree_sha256"]),
                    witness_source=repo / WITNESS_SOURCE,
                    edit=edit,
                )
            except IsolationRefused as refusal:
                refused = [str(refusal)]
        if refused:
            return _refuse(refused)
        with (packet / REPO_CENSUS_NAME).open("x", encoding="utf-8") as handle:
            json.dump(everything, handle, indent=1, sort_keys=True)
        result: dict[str, object] = {
            "plan": plan,
            "plan_sha256": plan_sha256(plan),
            "status": "RUNNING",
            "adjudication": plan["adjudication"],
        }
        if mutant_before is not None:
            result["mutant_gone_before_launch"] = mutant_before
        errors: list[str] = []
        not_admitted: list[str] = []
        try:
            ready = hooks.preflight(packet / "preflight.log")
            result["preflight_exit"] = ready
            if ready == 0:
                result["wrapper_exit"] = hooks.run(
                    cast("list[str]", plan["command"]),
                    packet / "executor.log",
                    cast("dict[str, str]", plan["run_env"]),
                )
        except Exception:  # noqa: BLE001 - kept beside whatever cleanup then finds
            errors.append("primary: " + traceback.format_exc())
        started = "wrapper_exit" in result or bool(errors)
        marker: str | None = None
        try:
            selection = _selection(packet)
            marker = None if selection is None else str(selection["marker"])
            if started:
                carrier, problems = carrier_record(repo, str(plan["label"]), marker)
                result["carrier"] = carrier
                not_admitted += problems
        except Exception:  # noqa: BLE001 - the primary error above is preserved
            errors.append("carrier record: " + traceback.format_exc())
        if "wrapper_exit" not in result:
            not_admitted.append("the carrier did not run")
        try:
            not_admitted += _teardown(
                hooks, result, marker, snapshot, mutant, mutant_snapshot, started
            )
        except Exception:  # noqa: BLE001 - the errors above are preserved
            errors.append("teardown: " + traceback.format_exc())
            not_admitted.append("teardown could not be checked")
        try:
            not_admitted += _admission(
                plan, repo, packet, edit, result, tracked, mutant_packet
            )
        except Exception:  # noqa: BLE001 - the errors above are preserved
            errors.append("closing: " + traceback.format_exc())
        admitted = not errors and not not_admitted
        result.update(
            status="EVIDENCE_ADMITTED" if admitted else "EVIDENCE_NOT_ADMITTED",
            not_admitted=not_admitted,
            errors=errors,
        )
        unconfirmed = [
            report
            for report in cast("list[dict[str, object]]", result.get("teardown", []))
            if not report["confirmed"]
        ]
        if unconfirmed or "teardown" not in result:
            _write_json(
                packet / RECOVERY_NAME,
                {
                    "state": "STOP_TEARDOWN_UNCONFIRMED",
                    "unconfirmed": unconfirmed,
                    "primary_errors": errors,
                    "instruction": (
                        "Nothing was signalled. Check each listed pid is this "
                        "marker's own before acting on it. No restored run is "
                        "planned from this packet."
                    ),
                },
            )
        _write_json(packet / "result.json", result)
    print(json.dumps({key: result[key] for key in ("status", "not_admitted")}))
    return 0 if admitted else 3


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _teardown(
    hooks: Hooks,
    result: dict[str, object],
    marker: str | None,
    snapshot: str,
    mutant: Mapping[str, object] | None,
    mutant_snapshot: str | None,
    started: bool,
) -> list[str]:
    """Census every marker this attempt answers for; why any is not shown gone."""
    reports: list[dict[str, object]] = []
    result["teardown"] = reports
    if not started:
        return []
    problems: list[str] = []
    # The selection's marker, and whatever the runner itself says it served.
    candidates = [] if marker is None else [marker]
    server = cast("dict[str, object]", result.get("carrier") or {}).get("server")
    if isinstance(server, str) and server.startswith(".e2e-tmp/"):
        named = server.removeprefix(".e2e-tmp/")
        if named not in candidates:
            candidates.append(named)
    for name in candidates:
        if name.startswith(MARKER_PREFIX):
            reports.append(await_gone(hooks, name, snapshot))
            continue
        # Never look into, let alone act on, a tree that is not this fixture's.
        reason = f"{name} is not a queued-voice server's marker"
        reports.append(_unconfirmed(name, reason))
        problems.append(reason)
    if not candidates:
        reason = "something was started and no marker is known to census"
        reports.append(_unconfirmed(None, reason))
        problems.append(reason)
    if mutant is not None and mutant_snapshot is not None:
        reports.append(await_gone(hooks, str(mutant["marker"]), mutant_snapshot))
    return problems + [
        f"teardown of {report['marker']} is not confirmed"
        for report in reports
        if not report["confirmed"] and report["attempts"]
    ]


def _unconfirmed(marker: str | None, reason: str) -> dict[str, object]:
    return {
        "marker": marker,
        "confirmed": False,
        "attempts": 0,
        "problems": [reason],
        "survivors": None,
    }


def _real_hooks(repo: Path, environ: Mapping[str, str]) -> Hooks:
    from tests.scripts import launch_context
    from tests.scripts import run_canonical_gate as canonical

    def preflight(log: Path) -> int:
        with (
            log.open("x", encoding="utf-8") as handle,
            contextlib.redirect_stdout(handle),
            contextlib.redirect_stderr(handle),
        ):
            launch = launch_context.main()
            return canonical.preflight.main() if launch == 0 else launch

    def run(argv: Sequence[str], log: Path, added: Mapping[str, str]) -> int:
        child = {
            **environ,
            "LANG": "en_US.UTF-8",
            "PYTHONUNBUFFERED": "1",
            "THERAPY_E2E_MIN_FREE_GB": "10",
            **added,
        }
        child.pop("LC_ALL", None)
        with log.open("xb") as handle:
            return subprocess.run(  # noqa: S603 - the plan's own argv
                list(argv),
                cwd=repo,
                env=child,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode

    def process_census(marker: str, token: str, snapshot: str) -> Mapping[str, object]:
        done = subprocess.run(  # noqa: S603 - fixed argv, reads only
            [  # noqa: S607
                "docker",
                "compose",
                "exec",
                "-T",
                "-e",
                f"{PROBE_KEY}={token}",
                "therapy",
                "/app/.venv/bin/python",
                "-I",
                CENSUS_SCRIPT,
                marker,
                token,
                snapshot,
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=CENSUS_TIMEOUT_S,
            check=True,
        )
        loaded = json.loads(done.stdout)
        if not isinstance(loaded, dict):
            raise ValueError("the census printed no object")
        return cast("dict[str, object]", loaded)

    return Hooks(
        gate_lock=lambda: canonical.exclusive_gate_lock(canonical.gate_lock_path()),
        preflight=preflight,
        run=run,
        census=process_census,
        token=lambda: uuid.uuid4().hex,
        pause=time.sleep,
    )


def main(
    argv: Sequence[str] | None = None,
    tracked: Callable[[Path], list[str]] = git_tracked,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Print the plan and stop (the default)."
    )
    mode.add_argument(
        "--execute", action="store_true", help="Run the one authorized attempt."
    )
    parser.add_argument(
        "--restored",
        action="store_true",
        help="Plan or run the restored pair of a finished mutant attempt.",
    )
    parser.add_argument(
        "--mutant-packet",
        type=Path,
        help="The finished mutant attempt's packet; required by --restored.",
    )
    parser.add_argument(
        "--authorization",
        type=Path,
        help="JSON file naming this plan's sha256; required by --execute.",
    )
    args = parser.parse_args(argv)
    edit = RESTORED_EDIT if args.restored else DECLARED_EDIT
    if not args.execute:
        plan = build_plan(
            REPO, edit=edit, tracked=tracked, mutant_packet=args.mutant_packet
        )
        print(
            json.dumps(
                {
                    "will_execute": False,
                    "plan_sha256": plan_sha256(plan),
                    "plan": plan,
                    "would_refuse": refusals(
                        plan, REPO, args.authorization, os.environ
                    ),
                },
                indent=2,
            )
        )
        return 0
    return execute(
        REPO,
        args.authorization,
        _real_hooks(REPO, os.environ),
        os.environ,
        edit=edit,
        tracked=tracked,
        mutant_packet=args.mutant_packet,
    )


if __name__ == "__main__":
    raise SystemExit(main())
