"""The e2e lanes refuse a host volume too full to hold their evidence."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.scripts import e2e_disk_guard

_REPO = Path(__file__).resolve().parents[3]
_GIB = 1 << 30
_GUARD_CALL = "run --locked python tests/scripts/e2e_disk_guard.py"
#: `run_e2e_shards.VOID_INFRASTRUCTURE_STATUS`, as the script exits with it.
_VOID_CLOCK = 97


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


class _Disk:
    """A `shutil.disk_usage` whose free space a test sets, recording what it was asked."""

    def __init__(self, free_gib: float) -> None:
        self.free_gib = free_gib
        self.asked: list[str] = []

    def __call__(self, path: str | os.PathLike[str]) -> _Usage:
        self.asked.append(os.fspath(path))
        return _Usage(total=4096 * _GIB, used=0, free=int(self.free_gib * _GIB))


@pytest.fixture(autouse=True)
def default_disk_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(e2e_disk_guard.MIN_FREE_GB_ENV, raising=False)


def test_the_floor_is_twenty_gib_on_the_volume_holding_the_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disk = _Disk(20)
    monkeypatch.setattr(shutil, "disk_usage", disk)

    assert e2e_disk_guard.shortfall() is None
    disk.free_gib = 19.99
    reason = e2e_disk_guard.shortfall()

    assert reason is not None
    assert "below the 20.0 GiB floor" in reason
    assert disk.asked == [str(_REPO), str(_REPO)]


def test_the_floor_moves_with_its_override(monkeypatch: pytest.MonkeyPatch) -> None:
    disk = _Disk(6)
    monkeypatch.setattr(shutil, "disk_usage", disk)
    monkeypatch.setenv(e2e_disk_guard.MIN_FREE_GB_ENV, "5")

    assert e2e_disk_guard.shortfall() is None
    disk.free_gib = 4
    assert "below the 5.0 GiB floor" in (e2e_disk_guard.shortfall() or "")


@pytest.mark.parametrize("raw", ["twenty", "-1", "nan", "inf"])
def test_an_unreadable_override_is_refused_rather_than_guessed(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", _Disk(4096))
    monkeypatch.setenv(e2e_disk_guard.MIN_FREE_GB_ENV, raw)

    with pytest.raises(ValueError, match=e2e_disk_guard.MIN_FREE_GB_ENV):
        e2e_disk_guard.shortfall()


def test_the_command_line_guard_exits_void_with_its_reason(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", _Disk(4096))
    assert e2e_disk_guard.main([]) == 0
    assert capsys.readouterr().err == ""

    monkeypatch.setattr(shutil, "disk_usage", _Disk(1))
    assert e2e_disk_guard.main([]) == e2e_disk_guard.VOID_DISK_STATUS
    assert "below the 20.0 GiB floor" in capsys.readouterr().err


def _executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _repeat_e2e(
    tmp_path: Path,
    guard_statuses: list[int],
    clock_statuses: tuple[int, ...] = (),
    make_runs: tuple[tuple[str, int], ...] = (),
    *, prior_server: bool = False,
) -> tuple[Path, Path, int, str]:
    """Run a copy of `repeat_e2e.sh` with stand-ins for `uv`, `make` and `git`.

    The `uv` stand-in answers each guard call with the next status, and each clock
    check with the next of its own, so this drives the script's control flow; the
    checks themselves are tested elsewhere. Nothing here can start a server: `make`
    records that it was asked and, for each of `make_runs`, prints that output and
    exits with that status (0 and nothing past them).
    """
    root = tmp_path / "repo"
    scripts = root / "tests" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(
        _REPO / "tests" / "scripts" / "repeat_e2e.sh", scripts / "repeat_e2e.sh"
    )
    if prior_server:
        (root / ".e2e-tmp" / "real-voice-prior").mkdir(parents=True)
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    calls = tmp_path / "calls"
    calls.mkdir()
    (calls / "answers").write_text(
        "".join(f"{status}\n" for status in guard_statuses), encoding="utf-8"
    )
    (calls / "clock_answers").write_text(
        "".join(f"{status}\n" for status in clock_statuses), encoding="utf-8"
    )
    _executable(
        stand_ins / "uv",
        '#!/bin/sh\ncase "$*" in\n'
        "  *--check-clock*) log=clock; answers=clock_answers ;;\n"
        "  *) log=uv; answers=answers ;;\n"
        "esac\n"
        'echo "$*" >> "$CALLS/$log"\n'
        'status=$(head -n 1 "$CALLS/$answers")\n'
        'tail -n +2 "$CALLS/$answers" > "$CALLS/rest" && mv "$CALLS/rest" "$CALLS/$answers"\n'
        'exit "${status:-0}"\n',
    )
    for index, (output, status) in enumerate(make_runs, start=1):
        (calls / f"make-out-{index}").write_text(output, encoding="utf-8")
        (calls / f"make-rc-{index}").write_text(f"{status}\n", encoding="utf-8")
    _executable(
        stand_ins / "make",
        "#!/bin/sh\n"
        'echo "$*" >> "$CALLS/make"\n'
        "n=$(wc -l < \"$CALLS/make\" | tr -d ' ')\n"
        '[ -f "$CALLS/make-out-$n" ] && cat "$CALLS/make-out-$n"\n'
        'exit "$(cat "$CALLS/make-rc-$n" 2>/dev/null || echo 0)"\n',
    )
    _executable(stand_ins / "git", "#!/bin/sh\necho deadbee\n")
    completed = subprocess.run(
        ["bash", str(scripts / "repeat_e2e.sh"), "lbl", "2", "tests/x.py::test_x"],
        env={
            **os.environ,
            "PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(calls),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return root, calls, completed.returncode, completed.stdout + completed.stderr


def test_repeat_e2e_refuses_to_start_on_a_full_volume(tmp_path: Path) -> None:
    """RED at HEAD: the loop started, and wrote its run dir, whatever the disk held."""
    root, calls, status, output = _repeat_e2e(tmp_path, [96])

    assert not (calls / "make").exists()
    assert status == 96
    assert "VOID_SETUP" in output
    assert not (root / ".e2e-tmp").exists()
    assert (calls / "uv").read_text(encoding="utf-8").splitlines() == [_GUARD_CALL]


def test_repeat_e2e_stops_before_the_next_run_once_the_volume_fills(
    tmp_path: Path,
) -> None:
    """RED at HEAD: every run went ahead. Mutation: drop the in-loop check -> RED."""
    root, calls, status, output = _repeat_e2e(tmp_path, [0, 96])

    assert len((calls / "make").read_text(encoding="utf-8").splitlines()) == 1
    assert status == 96
    assert "STOP before RUN 2" in output
    assert (calls / "uv").read_text(encoding="utf-8").splitlines() == [_GUARD_CALL] * 2
    (log,) = root.glob(".e2e-tmp/lbl-*/run.log")
    assert "STOP before RUN 2" in log.read_text(encoding="utf-8")


def test_repeat_e2e_refuses_to_start_on_clocks_too_far_apart(tmp_path: Path) -> None:
    """Audit F17: every repeat ran on clocks nobody had read. Mutation: drop the check
    before the loop -> RED."""
    root, calls, status, output = _repeat_e2e(tmp_path, [], (_VOID_CLOCK,))

    assert not (calls / "make").exists()
    assert status == _VOID_CLOCK
    assert "VOID_SETUP" in output
    assert not (root / ".e2e-tmp").exists()


def test_repeat_e2e_stops_before_the_next_run_once_the_clocks_drift(
    tmp_path: Path,
) -> None:
    """Measured: a 4.45 s skew read as an AC-8b product red. Mutation: drop the
    in-loop check -> RED."""
    root, calls, status, output = _repeat_e2e(tmp_path, [], (0, _VOID_CLOCK))

    assert len((calls / "make").read_text(encoding="utf-8").splitlines()) == 1
    assert status == _VOID_CLOCK
    assert "STOP before RUN 2" in output
    (log,) = root.glob(".e2e-tmp/lbl-*/run.log")
    assert "STOP before RUN 2" in log.read_text(encoding="utf-8")


_VOID_RUN = (
    'GATE_VOID {"class":"rerun","kind":"precondition","node":"tests/x.py::test_x"}\n'
    "=== run: lane=ad-hoc suites=e2e selected=1 executed=1 verdict=VALID "
    "void=1 red=0 ===\n"
    "make: *** [test-e2e] Error 98\n",
    2,
)
_RED_RUN = (
    "=== run: lane=ad-hoc suites=e2e selected=1 executed=1 verdict=VALID "
    "void=0 red=1 ===\n"
    "make: *** [test-e2e] Error 1\n",
    2,
)


def test_repeat_e2e_tells_a_declared_void_from_a_red_and_a_pass(
    tmp_path: Path,
) -> None:
    """Ruling 2026-11-08 (3): every consumer tells 98 from 0 and 1. `make` exits 2
    for both, so the run's own recipe status decides. RED at 1eeebcc: each run
    printed only `exit=2`."""
    root, _, status, output = _repeat_e2e(
        tmp_path, [0, 0], (0, 0), make_runs=(_VOID_RUN, _RED_RUN)
    )

    assert status == 0
    assert "--- RUN 1 exit=2 verdict=VOID " in output
    assert "--- RUN 2 exit=2 verdict=RED " in output
    (log,) = root.glob(".e2e-tmp/lbl-*/run.log")
    assert "--- RUN 1 exit=2 verdict=VOID " in log.read_text(encoding="utf-8")


def test_repeat_e2e_reads_a_void_beside_a_failed_marker_as_red(tmp_path: Path) -> None:
    """This script runs `-s`, so the worker left N4 to the reader: a binding marker
    that failed before the void makes the run a red, whatever pytest exited."""
    failed_marker = (
        'GATE_ASSERTION {"ac": "AC-T", "evaluated": true, "passed": false}\n'
    )
    void_output, void_status = _VOID_RUN
    _, _, _, output = _repeat_e2e(
        tmp_path,
        [0, 0],
        (0, 0),
        make_runs=((failed_marker + void_output, void_status), ("", 0)),
    )

    assert "--- RUN 1 exit=2 verdict=RED " in output
    assert "--- RUN 2 exit=0 verdict=PASS " in output


_LAUNCH_BLOCK = (
    "=== LAUNCH CONTEXT: BLOCK — priority 20 < 31 (QoS-clamped launch). "
    "Launch from an Interactive launchd job with NumberOfFiles raised "
    "(tests/scripts/launch_context.py). ===\n"
    "make: *** [test-e2e] Error 2\n",
    2,
)


def test_repeat_e2e_stops_a_refused_launch_without_counting_a_run(tmp_path: Path) -> None:
    """A pre-pytest refusal measures nothing and leaves a make-up slot uncounted."""
    served = tmp_path / "repo" / ".e2e-tmp" / "real-voice-prior"
    root, calls, status, output = _repeat_e2e(
        tmp_path, [0, 0], (0, 0),
        make_runs=((f"E2E artifacts: trimmed {served} freed=1.00MB\n", 0), _LAUNCH_BLOCK),
        prior_server=True,
    )
    assert status == 2
    assert "STOP before RUN 2: VOID, launch context refused" in output
    assert "--- RUN 1 exit=0 verdict=PASS " in output
    assert "--- RUN 2 exit=" not in output
    assert len((calls / "make").read_text().splitlines()) == 2
    (log,) = root.glob(".e2e-tmp/lbl-*/run.log")
    assert "STOP before RUN 2: VOID" in log.read_text()
    assert (log.parent / "run-1-server").is_symlink()
    assert not (log.parent / "run-2-server").is_symlink()


def test_repeat_e2e_refuses_its_first_launch_without_starting_another(tmp_path: Path) -> None:
    _, calls, status, output = _repeat_e2e(tmp_path, [], make_runs=(_LAUNCH_BLOCK,))
    assert status == 2
    assert "STOP before RUN 1: VOID, launch context refused" in output
    assert "--- RUN 1 exit=" not in output
    assert len((calls / "make").read_text().splitlines()) == 1


@pytest.mark.parametrize("started", [
    "FAILED tests/x.py::test_x\n",
    "============================= test session starts ==============================\n",
    "=== run: lane=ad-hoc suites=e2e selected=1 executed=1 verdict=VALID void=0 red=1 ===\n",
    'GATE_ASSERTION {"evaluated": true, "passed": false}\n',
])
def test_repeat_e2e_never_voids_a_started_run_for_launch_text(
    tmp_path: Path, started: str,
) -> None:
    block, code = _LAUNCH_BLOCK
    _, _, status, output = _repeat_e2e(
        tmp_path, [], make_runs=((started + block, code), ("", 0)),
    )
    assert status == 0
    assert "--- RUN 1 exit=2 verdict=RED " in output
    assert "--- RUN 2 exit=0 verdict=PASS " in output


def test_repeat_e2e_links_the_server_dir_the_run_itself_names(tmp_path: Path) -> None:
    """R4ft6d item 7c: a run's server link is the directory that run tore down.

    The c3r4ft6c hung-batch RED ran on a `supervised-fault-*` server while its
    `run-1-server` link pointed at the newest `real-voice-*`, another run's.
    Reddening values: a link to any directory but the one the run's own
    `E2E artifacts:` line names (at e481663: `real-voice-prior`), a link for a run
    that named none, or a `server=` field that says otherwise.
    """
    scratch = tmp_path / "repo" / ".e2e-tmp"
    fixture = scratch / "supervised-fault-abc123"
    fixture.mkdir(parents=True)
    named = (
        f"E2E artifacts: kept {fixture} freed=9.38MB sqlite=10.29MB->0.91MB\n",
        0,
    )
    root, _, status, output = _repeat_e2e(
        tmp_path, [0, 0], (0, 0), make_runs=(named, ("", 0)), prior_server=True
    )

    assert status == 0, output
    (out,) = root.glob(".e2e-tmp/lbl-*/")
    assert (out / "run-1-server").resolve() == fixture.resolve(), output
    assert "--- RUN 1 exit=0 verdict=PASS server=.e2e-tmp/supervised-fault-abc123 " in output
    assert not (out / "run-2-server").is_symlink(), "a run that named no server got a link"
    assert "--- RUN 2 exit=0 verdict=PASS server=none " in output
