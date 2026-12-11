"""The offer report compares only witnesses about the same request."""

import json
from pathlib import Path

import pytest

from tests.scripts.analyze_offer_attribution import (
    _report,  # pyright: ignore[reportPrivateUsage]
)


def test_reports_the_slowest_browser_leg_using_only_its_own_main_timestamps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "run.log").write_text(
        "=== RUN 1 / 1\n"
        'GATE_ASSERTION {"offer_post_to_answer_ms": 741, "offer_json_read_ms": 18, "offer_trace": "a"}\n'
        'GATE_ASSERTION {"offer_post_to_answer_ms": 133, "offer_trace": "b"}\n'
        'GATE_ASSERTION {"ac": "unrelated", "passed": true}\n',
        encoding="utf-8",
    )
    logs = tmp_path / "run-1-server"
    logs.mkdir()

    def timing(trace: str, phase: str, **fields: object) -> str:
        return json.dumps(
            {"event.name": "voice.offer_timing", "trace_id": trace, "operation": phase, **fields}
        )

    (logs / "server.log").write_text(
        "\n".join(
            [
                timing("a", "handler_complete", duration_ms=676, monotonic_ns=700_000_000),
                timing("a", "response_started", monotonic_ns=710_000_000),
                timing("a", "response_complete", duration_ms=724, monotonic_ns=721_000_000),
                # A backwards main timestamp is missing evidence, not a zero.
                timing("a", "snapshot_submitted", monotonic_ns=100_000_000),
                timing("a", "snapshot_entered", monotonic_ns=99_000_000),
                timing("b", "response_complete", duration_ms=111, monotonic_ns=200_000_000),
            ]
        ),
        encoding="utf-8",
    )

    assert _report(tmp_path) == 0
    report = capsys.readouterr().out
    row = report.splitlines()[2]
    assert row.split() == ["1", "741", "18", "724", "676", "10", "11", "-", "-", "-"]
    assert "transport =" not in report


@pytest.mark.parametrize("server_index", [2, 3])
@pytest.mark.parametrize("missing", [False, True], ids=["exact-secondary-trace", "unmatched-trace"])
def test_reports_the_matching_trace_from_each_runs_secondary_servers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], server_index: int, missing: bool,
) -> None:
    """One selected browser request joins only its own producer-named server log."""
    (tmp_path / "run.log").write_text(
        '=== RUN 1 / 1\n'
        'GATE_ASSERTION {"offer_post_to_answer_ms": 741, "offer_json_read_ms": 18, "offer_trace": "a"}\n',
        encoding="utf-8",
    )
    for index in range(1, server_index + 1):
        logs = tmp_path / ("run-1-server" if index == 1 else f"run-1-server-{index}")
        logs.mkdir()
        trace = "a" if index == server_index and not missing else "b"
        (logs / "server.log").write_text("\n".join([
            json.dumps({"event.name": "voice.offer_timing", "trace_id": trace,
                        "operation": "handler_complete", "duration_ms": 676, "monotonic_ns": 700_000_000}),
            json.dumps({"event.name": "voice.offer_timing", "trace_id": trace,
                        "operation": "response_started", "monotonic_ns": 710_000_000}),
            json.dumps({"event.name": "voice.offer_timing", "trace_id": trace,
                        "operation": "response_complete", "duration_ms": 724, "monotonic_ns": 721_000_000}),
        ]), encoding="utf-8")
    assert _report(tmp_path) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = [line.split() for line in lines if line.split() and line.split()[0].isdigit()]
    assert len(rows) == 1, "one run was reported more than once for its multiple servers"
    expected = ["1", "741", "18", "-", "-", "-", "-", "-", "-", "-"] if missing else [
        "1", "741", "18", "724", "676", "10", "11", "-", "-", "-",
    ]
    if missing:
        expected += ["[no", "matched", "trace]"]
    assert rows[0] == expected, "the selected trace on a secondary server was lost or misjoined"
