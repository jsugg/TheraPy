"""The VOID emitter, the worker-side certifier (N1-N5) and the session exit table."""

from __future__ import annotations

import ast
import json
import time
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

import tests.scripts.run_e2e_shards as runner
from tests.suites.e2e.lifecycle_carriers import void_carrier
from tests.utils import gate_void
from tests.utils.gate_void import (
    GATE_VOID_ATTR,
    KIND_RULES,
    VOID_EXIT_STATUS,
    VOID_MEMORY_MARKER,
    VOID_PRECONDITION_MARKER,
    VOID_STIMULUS_MARKER,
    Phase,
    PhaseOutcome,
    VoidDeclaration,
    VoidKind,
    certify,
    declaration_of,
    declare_void,
    session_exit,
)

_REPO = Path(__file__).resolve().parents[3]
_EVIDENCE: Mapping[str, object] = {"released": [1, 2]}
_PASSING_MARKER = (
    'GATE_ASSERTION {"ac":"AC-T","claim":"placed","evaluated":true,"passed":true}'
)
_FAILING_MARKER = (
    'GATE_ASSERTION {"ac":"AC-T","claim":"answered","evaluated":true,"passed":false}'
)


def _declare(
    record_dir: Path,
    *,
    pending: Mapping[str, bool] | None = None,
    explains: Mapping[str, str] | None = None,
) -> None:
    declare_void(
        "precondition",
        "a seam let go at its deadline",
        _EVIDENCE,
        pending={} if pending is None else pending,
        explains={} if explains is None else explains,
        node="tests/suites/e2e/test_c.py::test_c",
        record_dir=record_dir,
    )


def _void(
    record_dir: Path,
    *,
    pending: Mapping[str, bool] | None = None,
    explains: Mapping[str, str] | None = None,
) -> BaseException:
    with pytest.raises(pytest.fail.Exception) as raised:
        _declare(record_dir, pending=pending, explains=explains)
    return raised.value


def _passed(when: Phase) -> PhaseOutcome:
    return PhaseOutcome(when=when, failed=False, skipped=False, xfail=False, error=None)


def _failed(when: Phase, error: BaseException) -> PhaseOutcome:
    return PhaseOutcome(when=when, failed=True, skipped=False, xfail=False, error=error)


def _call_void(error: BaseException) -> list[PhaseOutcome]:
    return [_passed("setup"), _failed("call", error), _passed("teardown")]


def _declare_while_a_red_unwinds(record_dir: Path) -> None:
    try:
        raise AssertionError("the product answered twice")
    finally:
        _declare(record_dir)


def _declare_from_a_timeout(record_dir: Path) -> None:
    try:
        raise TimeoutError("no event")
    except TimeoutError as timeout:
        raise _void(record_dir) from timeout


# --- The emitter -------------------------------------------------------------


def test_a_precondition_void_keeps_the_carriers_message_bytes(tmp_path: Path) -> None:
    """The text a reader greps is unchanged: marker, reason, evidence, no traceback."""
    with pytest.raises(pytest.fail.Exception) as raised:
        _declare(tmp_path)

    assert raised.value.msg == (
        'VOID_PRECONDITION a seam let go at its deadline: {"released": [1, 2]}'
    )
    assert raised.value.pytrace is False


def test_a_void_writes_its_record_before_it_fails_and_carries_it(
    tmp_path: Path,
) -> None:
    failure = _void(
        tmp_path,
        pending={"seam_released": False, "placed": True},
        explains={"seam_released": "the seam timed out before the scenario formed"},
    )

    records = list(tmp_path.glob("*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8")) == {
        "v": 1,
        "kind": "precondition",
        "class": "rerun",
        "marker": VOID_PRECONDITION_MARKER,
        "scope": "node",
        "node": "tests/suites/e2e/test_c.py::test_c",
        "reason": "a seam let go at its deadline",
        "evidence": {"released": [1, 2]},
        "pending": {"seam_released": False, "placed": True},
        "explains": {"seam_released": "the seam timed out before the scenario formed"},
    }
    declaration = getattr(failure, GATE_VOID_ATTR)
    assert isinstance(declaration, VoidDeclaration)
    assert declaration.record == records[0]
    assert declaration_of(failure) is declaration


def test_each_kind_maps_to_its_marker_class_and_scope() -> None:
    assert {
        kind: (rule.marker, rule.void_class, rule.scope)
        for kind, rule in KIND_RULES.items()
    } == {
        "stimulus": (VOID_STIMULUS_MARKER, "rerun", "node"),
        "precondition": (VOID_PRECONDITION_MARKER, "rerun", "node"),
        "memory": (VOID_MEMORY_MARKER, "setup", "shard"),
        "source": ("VOID_SOURCE", "setup", "lane"),
    }


def test_a_memory_void_is_headed_by_its_own_marker(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception) as raised:
        declare_void(
            "memory",
            "H8 not held at the peak",
            {"verdict": "VOID"},
            pending={},
            explains={},
            node="n",
            record_dir=tmp_path,
        )

    assert (
        raised.value.msg == 'VOID_MEMORY H8 not held at the peak: {"verdict": "VOID"}'
    )


@pytest.mark.parametrize(
    ("kind", "headline"),
    [
        ("precondition", "VOID_PRECONDITION a seam let go"),
        ("memory", "VOID_MEMORY a seam let go"),
    ],
    ids=["precondition", "memory"],
)
def test_the_lifecycle_carriers_void_keeps_its_bytes_through_the_emitter(
    kind: VoidKind,
    headline: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`void_carrier` is the emitter now; what a reader greps is unchanged."""
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path)

    with pytest.raises(pytest.fail.Exception) as raised:
        void_carrier(
            "a seam let go", {"released": [1, 2]}, pending={}, explains={}, kind=kind
        )

    assert raised.value.msg == f'{headline}: {{"released": [1, 2]}}'
    assert raised.value.pytrace is False
    declaration = declaration_of(raised.value)
    assert declaration is not None
    assert declaration.kind == kind
    assert declaration.record.parent == tmp_path
    assert declaration.node.endswith(
        "::test_the_lifecycle_carriers_void_keeps_its_bytes_through_the_emitter"
        f"[{kind}]"
    )


def test_the_exit_status_is_the_one_the_shard_runner_reads_as_void() -> None:
    assert VOID_EXIT_STATUS == runner.VOID_STIMULUS_STATUS == 98


# --- Ruling (1): pending / explains -----------------------------------------


def test_a_false_conjunct_outside_explains_is_a_red_and_leaves_no_record(
    tmp_path: Path,
) -> None:
    """A void can never hide an own-reason failure already observed (ruling 1)."""
    with pytest.raises(AssertionError) as raised:
        declare_void(
            "precondition",
            "U was already answered",
            _EVIDENCE,
            pending={"answered": False, "placed": True, "one_attempt": False},
            explains={"one_attempt": "the stimulus never opened a second attempt"},
            node="n",
            record_dir=tmp_path,
        )

    message = str(raised.value)
    assert message.startswith("RED, not VOID_PRECONDITION: U was already answered: ")
    assert '["answered"]' in message
    assert declaration_of(raised.value) is None
    assert list(tmp_path.iterdir()) == []


def test_a_false_conjunct_inside_explains_still_voids(tmp_path: Path) -> None:
    failure = _void(
        tmp_path,
        pending={"answered": False},
        explains={"answered": "the stimulus never reached the app"},
    )

    assert declaration_of(failure) is not None


def test_explains_may_name_only_a_conjunct_it_was_given(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not in pending"):
        _void(tmp_path, pending={"answered": False}, explains={"answerd": "typo"})
    assert list(tmp_path.iterdir()) == []


def test_an_explanation_must_name_the_defect(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty explanation"):
        _void(tmp_path, pending={"answered": False}, explains={"answered": "  "})


def test_a_caller_message_must_be_headed_by_the_kinds_marker(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="headed by"):
        declare_void(
            "stimulus",
            "upstream_loss",
            {},
            pending={},
            explains={},
            node="n",
            record_dir=tmp_path,
            message="VOID_PRECONDITION n: {}",
        )
    assert list(tmp_path.iterdir()) == []


# --- The certifier: N1-N5 ----------------------------------------------------


def test_a_lone_call_void_is_certified_with_its_claims_before(tmp_path: Path) -> None:
    certification = certify(
        _call_void(_void(tmp_path)), f"{_PASSING_MARKER}\nother output\n"
    )

    assert certification.certified
    assert certification.phase == "call"
    assert certification.markers == "checked"
    assert certification.claims_before == ("AC-T: placed",)
    signal = certification.signal("tests/x.py::test_x")
    # Asked for a node other than the declaring one, so it has a record of its own.
    named = {
        json.loads(record.read_text(encoding="utf-8"))["node"]: record
        for record in tmp_path.glob("*.json")
    }
    assert len(named) == 2
    assert signal == {
        "v": 1,
        "class": "rerun",
        "claims_before": ["AC-T: placed"],
        "evidence": {"released": [1, 2]},
        "kind": "precondition",
        "marker": VOID_PRECONDITION_MARKER,
        "markers": "checked",
        "node": "tests/x.py::test_x",
        "phase": "call",
        "reason": "a seam let go at its deadline",
        "record": str(named["tests/x.py::test_x"]),
        "scope": "node",
    }


def test_a_setup_void_is_certified_in_its_phase(tmp_path: Path) -> None:
    failure = _void(tmp_path)
    outcomes = [
        _failed("setup", failure),
        _passed("teardown"),
    ]

    certification = certify(outcomes, "")

    assert certification.certified
    assert certification.phase == "setup"


def test_message_text_alone_never_declares_a_void() -> None:
    """N1 reads the exception, never its text (the 74ddf91 lesson)."""
    with pytest.raises(pytest.fail.Exception) as raised:
        pytest.fail("VOID_PRECONDITION a seam let go at its deadline: {}")

    certification = certify(_call_void(raised.value), "")

    assert certification.declaration is None
    assert not certification.certified
    assert certification.refusal is None


def test_n1_a_void_beside_another_failed_phase_is_red(tmp_path: Path) -> None:
    outcomes = [
        _passed("setup"),
        _failed("call", _void(tmp_path)),
        _failed("teardown", RuntimeError("teardown broke")),
    ]

    certification = certify(outcomes, "")

    assert not certification.certified
    assert certification.refusal is not None
    assert certification.refusal.startswith("N1: ")


def test_n2_a_void_declared_while_a_red_unwinds_is_red(tmp_path: Path) -> None:
    """A void in `finally`/`except` during a red would hide that red."""
    with pytest.raises(pytest.fail.Exception) as raised:
        _declare_while_a_red_unwinds(tmp_path)

    certification = certify(_call_void(raised.value), "")

    assert certification.refusal == "N2: declared while AssertionError was in flight"


def test_n2_a_void_chained_from_a_cause_is_red(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception) as raised:
        _declare_from_a_timeout(tmp_path)

    certification = certify(_call_void(raised.value), "")

    assert certification.refusal == "N2: declared while TimeoutError was in flight"


def test_n3_a_void_in_teardown_is_red(tmp_path: Path) -> None:
    outcomes = [
        _passed("setup"),
        _passed("call"),
        _failed("teardown", _void(tmp_path)),
    ]

    certification = certify(outcomes, "")

    assert certification.refusal is not None
    assert certification.refusal.startswith("N3: ")


def test_n4_a_failed_marker_before_the_void_is_red(tmp_path: Path) -> None:
    certification = certify(
        _call_void(_void(tmp_path)), f"{_PASSING_MARKER}\n{_FAILING_MARKER}\n"
    )

    assert certification.refusal == "N4: AC-T: answered was evaluated and failed"


def test_n4_an_unreadable_marker_is_red(tmp_path: Path) -> None:
    certification = certify(_call_void(_void(tmp_path)), "GATE_ASSERTION {not json}\n")

    assert certification.refusal is not None
    assert certification.refusal.startswith("N4: unreadable GATE_ASSERTION")


def test_n4_with_capture_off_is_left_to_the_reader(tmp_path: Path) -> None:
    certification = certify(_call_void(_void(tmp_path)), None)

    assert certification.certified
    assert certification.markers == "unchecked"
    assert certification.claims_before == ()


def test_n5_an_xfail_is_never_a_void(tmp_path: Path) -> None:
    outcomes = [
        _passed("setup"),
        PhaseOutcome(
            when="call", failed=True, skipped=False, xfail=True, error=_void(tmp_path)
        ),
        _passed("teardown"),
    ]

    certification = certify(outcomes, "")

    assert certification.refusal is not None
    assert certification.refusal.startswith("N5: ")


# --- The session table (ruling 3) -------------------------------------------


@pytest.mark.parametrize(
    ("exitstatus", "verdict", "voids", "reds", "failures", "expected"),
    [
        (pytest.ExitCode.TESTS_FAILED, "VALID", 1, 0, 1, VOID_EXIT_STATUS),
        (pytest.ExitCode.TESTS_FAILED, "VALID", 2, 0, 2, VOID_EXIT_STATUS),
        (pytest.ExitCode.TESTS_FAILED, "VALID", 1, 1, 2, pytest.ExitCode.TESTS_FAILED),
        (pytest.ExitCode.TESTS_FAILED, "VALID", 0, 1, 1, pytest.ExitCode.TESTS_FAILED),
        (pytest.ExitCode.TESTS_FAILED, "VALID", 1, 0, 2, pytest.ExitCode.TESTS_FAILED),
        (
            pytest.ExitCode.TESTS_FAILED,
            "TRUNCATED",
            1,
            0,
            1,
            pytest.ExitCode.TESTS_FAILED,
        ),
        (pytest.ExitCode.TESTS_FAILED, "VOID", 1, 0, 1, pytest.ExitCode.TESTS_FAILED),
        (pytest.ExitCode.INTERRUPTED, "VALID", 1, 0, 1, pytest.ExitCode.INTERRUPTED),
        (pytest.ExitCode.OK, "VALID", 0, 0, 0, pytest.ExitCode.OK),
    ],
)
def test_the_session_exit_table(
    exitstatus: int,
    verdict: str,
    voids: int,
    reds: int,
    failures: int,
    expected: int,
) -> None:
    """Any red leaves the exit; no red + a void + VALID exits 98 (ruling 3)."""
    assert (
        session_exit(
            exitstatus, verdict=verdict, voids=voids, reds=reds, failures=failures
        )
        == expected
    )


# --- Static contract ---------------------------------------------------------


def _signal_literals(path: Path) -> Iterator[str]:
    """Every string literal in a module that mentions the void signal."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "GATE_VOID " in node.value
        ):
            yield node.value


def _void_writer_scan() -> tuple[set[Path], list[str]]:
    unit_tests = _REPO / "tests" / "suites" / "unit"
    loaded_arm_sample = _REPO / "tests" / "suites" / "meta" / "test_loaded_arm.py"
    writers: set[Path] = set()
    stray: list[str] = []
    for root in ("src", "scripts", "tests"):
        for path in (_REPO / root).rglob("*.py"):
            if path.is_relative_to(unit_tests) or path == loaded_arm_sample:
                continue
            for literal in _signal_literals(path):
                if literal.startswith("GATE_VOID "):
                    writers.add(path)
                elif not literal.startswith("^GATE_VOID "):
                    stray.append(f"{path.relative_to(_REPO)}: {literal[:60]!r}")
    return writers, stray


def test_only_the_plugin_and_the_runner_print_the_void_signal() -> None:
    """One writer per side; all other mentions are anchored reader patterns."""
    allowed = {
        _REPO / "tests" / "utils" / "gate_void_plugin.py",
        _REPO / "tests" / "scripts" / "run_e2e_shards.py",
    }
    writers, stray = _void_writer_scan()

    assert writers <= allowed
    assert _REPO / "tests" / "utils" / "gate_void_plugin.py" in writers
    assert stray == []


def test_loaded_arm_output_fixture_is_not_counted_as_a_signal_writer() -> None:
    writers, _ = _void_writer_scan()
    assert _REPO / "tests" / "suites" / "meta" / "test_loaded_arm.py" not in writers


_DECLARERS = frozenset({"declare_void", "declare_void_stimulus", "void_carrier"})


def _declarations_while_unwinding(tree: ast.AST) -> Iterator[int]:
    """Lines of a void declared inside an `except` handler or a `finally` block."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try | ast.TryStar):
            continue
        unwinding = [*node.finalbody, *(s for h in node.handlers for s in h.body)]
        for statement in unwinding:
            for call in ast.walk(statement):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in _DECLARERS
                ):
                    yield call.lineno


def test_no_carrier_declares_a_void_while_an_exception_unwinds() -> None:
    """N2 refuses such a void, so it can only ever read red: declare it after the
    `try` instead. The negative control does it on purpose and is never in the lane."""
    controls = {_REPO / path for path in runner.CONTROL_FILES}
    offenders = [
        f"{path.relative_to(_REPO)}:{line}"
        for path in sorted((_REPO / "tests" / "suites" / "e2e").rglob("*.py"))
        if path not in controls
        for line in _declarations_while_unwinding(
            ast.parse(path.read_text(encoding="utf-8"))
        )
    ]

    assert offenders == []


def test_no_carrier_reports_a_setup_hole_any_more() -> None:
    """Ruling 2026-11-08 (2): a hole is a declared precondition void when the
    scenario never formed, and a red when the SUT misbehaved; nothing in between."""
    holes = [
        f"{path.relative_to(_REPO)}:{number}"
        for path in sorted((_REPO / "tests" / "suites" / "e2e").rglob("*.py"))
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if "SETUP_HOLE" in line or "_fail_setup(" in line
    ]

    assert holes == []


def test_an_exhausted_field_budget_is_red_over_a_false_pending_conjunct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lead ruling on the field session's budget voids: a computed, ungated AC
    conjunct that is false outlives the budget as a RED (ruling 1), never a void."""
    from tests.suites.e2e import (
        test_the_field_session_of_2026_07_28_still_works_end_to_end as field,
    )

    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path)
    expired = field._ScenarioDeadline(time.monotonic() - 1.0)  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(AssertionError, match="full_dwell_elapsed"):
        expired.seconds(5.0, pending={"full_dwell_elapsed": False})
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(pytest.fail.Exception) as raised:
        expired.milliseconds(5_000, pending={"full_dwell_elapsed": True})
    declaration = declaration_of(raised.value)
    assert declaration is not None
    assert dict(declaration.pending) == {"full_dwell_elapsed": True}
