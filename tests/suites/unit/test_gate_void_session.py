"""Real pytest sessions, serial and under xdist: certified voids, reds, and the exit.

Each case runs pytest in a subprocess on a throwaway project, with the repo's own
`tests/conftest.py` loaded as a plugin, so the run line, the `GATE_VOID` lines,
the JUnit property and the exit are the ones the lanes produce.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.utils.gate_void import VOID_EXIT_STATUS

_REPO: Final = Path(__file__).resolve().parents[3]
_SESSION_TIMEOUT_S: Final = 180.0
_RUN_LINE: Final = re.compile(r"^=== run: .* verdict=(\w+) void=(\d+) red=(\d+)", re.M)
_SIGNAL_LINE: Final = re.compile(r"^GATE_VOID (\{.*\})$", re.M)
_HERMETIC_DROP: Final = (
    "PYTEST_ADDOPTS",
    "PYTEST_XDIST_WORKER",
    "PYTEST_XDIST_WORKER_COUNT",
    "PYTEST_XDIST_TESTRUNUID",
)

_HEADER: Final = """
from pathlib import Path

import pytest

from tests.utils.gate_void import declare_void

RECORDS = Path(__file__).parent / "records"


def void(kind="precondition", **declared):
    declared.setdefault("pending", {})
    declared.setdefault("explains", {})
    declare_void(kind, "the seam let go", {"released": 1}, record_dir=RECORDS, **declared)
"""

_VOIDS: Final = (
    _HEADER
    + """

def test_passes():
    pass


def test_void_after_a_passing_claim():
    print(
        'GATE_ASSERTION {"ac":"AC-T","claim":"placed","evaluated":true,"passed":true}',
        flush=True,
    )
    void(pending={"placed": True})


@pytest.fixture
def stimulus_never_formed():
    void("stimulus")


def test_void_in_setup(stimulus_never_formed):
    pass


@pytest.mark.xfail(reason="an expected failure is never a void (N5)")
def test_xfail_that_declares_a_void():
    void()
"""
)

_REDS: Final = (
    _HEADER
    + """

def test_void():
    void()


def test_red():
    assert 1 == 2


def test_void_after_a_red():
    try:
        assert 1 == 2
    finally:
        void()


def test_void_over_a_false_conjunct():
    void(pending={"answered": False})
"""
)


@dataclass(frozen=True)
class _Session:
    returncode: int
    stdout: str
    junit: ET.Element
    records: list[Path]

    def run_line(self) -> tuple[str, int, int]:
        found = _RUN_LINE.findall(self.stdout)
        assert len(found) == 1, self.stdout
        verdict, voids, reds = found[0]
        return verdict, int(voids), int(reds)

    def signals(self) -> dict[str, dict[str, object]]:
        decoded = [json.loads(body) for body in _SIGNAL_LINE.findall(self.stdout)]
        return {str(signal["node"]): signal for signal in decoded}

    def properties(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for case in self.junit.iter("testcase"):
            values = [
                prop.get("value", "")
                for prop in case.iter("property")
                if prop.get("name") == "gate_void"
            ]
            if values:
                found[case.get("name", "")] = values
        return found


def _session(tmp_path: Path, files: dict[str, str], *args: str) -> _Session:
    for name, body in files.items():
        (tmp_path / name).write_text(textwrap.dedent(body), encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    junit = tmp_path / "junit.xml"
    env = {k: v for k, v in os.environ.items() if k not in _HERMETIC_DROP}
    env["PYTHONPATH"] = str(_REPO)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            f"--junitxml={junit}",
            *args,
            *files,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=_SESSION_TIMEOUT_S,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert junit.exists(), output
    records = sorted((tmp_path / "records").glob("*.json"))
    return _Session(completed.returncode, output, ET.parse(junit).getroot(), records)


def test_a_session_whose_only_failures_are_voids_exits_98(tmp_path: Path) -> None:
    session = _session(tmp_path, {"test_voids.py": _VOIDS})

    assert session.returncode == VOID_EXIT_STATUS, session.stdout
    assert session.run_line() == ("VALID", 2, 0)
    signals = session.signals()
    assert set(signals) == {
        "test_voids.py::test_void_after_a_passing_claim",
        "test_voids.py::test_void_in_setup",
    }
    call = signals["test_voids.py::test_void_after_a_passing_claim"]
    assert call["phase"] == "call"
    assert call["kind"] == "precondition"
    assert call["class"] == "rerun"
    assert call["markers"] == "checked"
    assert call["claims_before"] == ["AC-T: placed"]
    setup = signals["test_voids.py::test_void_in_setup"]
    assert setup["phase"] == "setup"
    assert setup["marker"] == "VOID_STIMULUS"
    # The xfail's declaration left a record too; only the certified two are signals.
    signalled = {Path(str(signal["record"])) for signal in signals.values()}
    assert len(signalled) == 2
    assert signalled < set(session.records)
    assert len(session.records) == 3
    assert {
        name: [json.loads(value) for value in values]
        for name, values in session.properties().items()
    } == {
        "test_void_after_a_passing_claim": [call],
        "test_void_in_setup": [setup],
    }


_MIS_SOURCED: Final = (
    _HEADER
    + """

@pytest.fixture
def server_on_other_source():
    void("source")


def test_served_by_it(server_on_other_source):
    pass
"""
)


def test_a_run_on_other_source_than_selected_is_a_setup_void_not_a_red(
    tmp_path: Path,
) -> None:
    """RED before the kind: the run line read `verdict=VALID void=0 red=1`, exit 1."""
    session = _session(tmp_path, {"test_source.py": _MIS_SOURCED})

    assert session.returncode == VOID_EXIT_STATUS, session.stdout
    assert session.run_line() == ("VALID", 1, 0)
    (signal,) = session.signals().values()
    assert (signal["kind"], signal["class"], signal["scope"], signal["marker"]) == (
        "source",
        "setup",
        "lane",
        "VOID_SOURCE",
    )


_SHARED: Final = (
    _HEADER
    + """

@pytest.fixture(scope="session")
def server_on_other_source():
    void("source")


def test_first(server_on_other_source):
    pass


def test_second(server_on_other_source):
    pass
"""
)


def test_every_node_a_shared_fixtures_void_fails_has_a_record_naming_it(
    tmp_path: Path,
) -> None:
    """RED at 2131c43: the second node's signal named the first node's record,
    which the shard runner reads as a red (`_certified_voids`).

    Mutation: point every node at the declaring node's record -> RED.
    """
    session = _session(tmp_path, {"test_shared.py": _SHARED})

    assert session.returncode == VOID_EXIT_STATUS, session.stdout
    assert session.run_line() == ("VALID", 2, 0)
    named = {
        node: json.loads(Path(str(signal["record"])).read_text(encoding="utf-8"))
        for node, signal in session.signals().items()
    }
    assert {node: record["node"] for node, record in named.items()} == {
        "test_shared.py::test_first": "test_shared.py::test_first",
        "test_shared.py::test_second": "test_shared.py::test_second",
    }
    assert {record["kind"] for record in named.values()} == {"source"}


def test_any_red_leaves_the_exit_and_no_void_hides_one(tmp_path: Path) -> None:
    """A plain red, a void in `finally` over a red, and ruling (1)'s red all stay red."""
    session = _session(tmp_path, {"test_reds.py": _REDS})

    assert session.returncode == 1, session.stdout
    assert session.run_line() == ("VALID", 1, 3)
    assert set(session.signals()) == {"test_reds.py::test_void"}
    assert set(session.properties()) == {"test_void"}
    assert (
        "VOID refused, read as red: test_reds.py::test_void_after_a_red: "
        "N2: declared while AssertionError was in flight"
    ) in session.stdout
    assert "RED, not VOID_PRECONDITION: the seam let go" in session.stdout
    # The refused void left its record; ruling (1)'s red left none.
    assert len(session.records) == 2


def test_voids_on_xdist_workers_reach_the_controller(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        {"test_voids.py": _VOIDS, "test_more.py": _REDS.split("def test_red")[0]},
        "-n",
        "2",
        "--dist",
        "loadfile",
    )

    assert session.returncode == VOID_EXIT_STATUS, session.stdout
    assert session.run_line() == ("VALID", 3, 0)
    assert set(session.signals()) == {
        "test_voids.py::test_void_after_a_passing_claim",
        "test_voids.py::test_void_in_setup",
        "test_more.py::test_void",
    }
    assert set(session.properties()) == {
        "test_void_after_a_passing_claim",
        "test_void_in_setup",
        "test_void",
    }


def test_with_capture_off_the_markers_are_left_to_the_reader(tmp_path: Path) -> None:
    session = _session(tmp_path, {"test_voids.py": _VOIDS}, "-s")

    assert session.returncode == VOID_EXIT_STATUS, session.stdout
    assert {signal["markers"] for signal in session.signals().values()} == {"unchecked"}


def test_a_truncated_run_keeps_its_exit(tmp_path: Path) -> None:
    session = _session(tmp_path, {"test_reds.py": _REDS}, "-x")

    assert session.returncode == 1, session.stdout
    assert session.run_line()[0] == "TRUNCATED"
