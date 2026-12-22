"""The browser tests that fail today, each with its reason.

They still run. One that passes fails the lane until its entry is removed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final

import pytest

_STAMP_RULES: Final = (
    "The generated model still cuts turns by render stamps. The ledger cuts them by frames, "
    "which capture_turn_ledger_v4_dom_suite.js covers."
)

KNOWN_FAILURES: Final[Mapping[str, str]] = {
    "test_capture_admission_diagnostics.py::"
    "test_clock_refusal_behind_policy_completion_ends_a_never_admitted_gesture_at_once": (
        "A refused capture clock ends a press that heard only silence without telling the owner."
    ),
    "test_capture_first_input.py::"
    "test_a_released_sourceless_hold_cannot_keep_a_microphone_attached_later[push-to-talk]": (
        "A hold released with no microphone leaves the next one switched on until the hold's 11 s "
        "deadline. Nothing it hears is kept."
    ),
    **{
        "test_capture_turn_ledger.py::"
        f"test_generated_render_producer_follows_the_worklet_rules[{seed}-{host}]": _STAMP_RULES
        for seed in ("0xb1b8", "0x10501100", "0xc6153f4")
        for host in ("page", "worker")
    },
}


def expect_known_failures(items: Iterable[pytest.Item], known: Mapping[str, str] = KNOWN_FAILURES) -> None:
    for item in items:
        reason = known.get(item.nodeid.rpartition("/")[2])
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=True))
