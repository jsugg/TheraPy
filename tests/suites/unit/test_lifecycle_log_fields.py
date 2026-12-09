"""Why a conversation was retired, and who replaced it, reaches the log line.

Asserted on the formatted line, not the call: `emit_event` accepting a field
is not the same as the allowlist letting it through. The step's new names are
imported inside each test, so each one reds on its own before the step.
"""

from __future__ import annotations

import io
import json
from typing import cast

from therapy.observability.logging import emit_event


def _retirements(stream: io.StringIO) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [r for r in records if r.get("event.name") == "voice.retirement"]


def test_every_retirement_cause_reaches_the_log_and_nothing_else_does(
    broad_log: io.StringIO,
) -> None:
    from therapy.observability.logging import RETIREMENT_CAUSES

    causes = sorted(RETIREMENT_CAUSES)
    for cause in [*causes, "free text"]:
        emit_event(
            "voice.retirement",
            component="voice",
            operation="retire",
            outcome="stop",
            pc_id="peer-old",
            cause=cause,
            replaced_by_pc_id="peer-new",
        )

    written = _retirements(broad_log)
    print(f"[retirement] {written}")
    assert [record.get("cause") for record in written] == [*causes, None]
    assert {record.get("replaced_by_pc_id") for record in written} == {"peer-new"}
    assert {record.get("pc_id") for record in written} == {"peer-old"}


def test_a_host_is_reported_as_an_enum_and_two_counts() -> None:
    from therapy.voice.contracts import LaneCounts

    assert LaneCounts(held=True, attempts=1, departures=2).as_readiness() == {
        "lane": "held",
        "attempts": 1,
        "departures": 2,
    }
    assert LaneCounts(held=False, attempts=0, departures=0).as_readiness() == {
        "lane": "free",
        "attempts": 0,
        "departures": 0,
    }
