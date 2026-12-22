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
_PENDING_CLOCK: Final = (
    "The page does not save when it first drew a waiting message, so a reload starts its deadline again."
)

KNOWN_FAILURES: Final[Mapping[str, str]] = {
    "test_capture_admission_diagnostics.py::"
    "test_clock_refusal_behind_policy_completion_ends_a_never_admitted_gesture_at_once": (
        "A refused capture clock ends a press that heard only silence without telling the owner."
    ),
    **{
        "test_capture_turn_ledger.py::"
        f"test_generated_render_producer_follows_the_worklet_rules[{seed}-{host}]": _STAMP_RULES
        for seed in ("0xb1b8", "0x10501100", "0xc6153f4")
        for host in ("page", "worker")
    },
    "test_voice_turn_terminal_disposition.py::"
    "test_a_reload_after_a_late_ack_keeps_my_messages_first_render_deadline": _PENDING_CLOCK,
    "test_voice_turn_terminal_disposition.py::"
    "test_a_reloads_history_keeps_the_earlier_of_my_first_render_and_the_servers_age": _PENDING_CLOCK,
}


def expect_known_failures(items: Iterable[pytest.Item], known: Mapping[str, str] = KNOWN_FAILURES) -> None:
    for item in items:
        reason = known.get(item.nodeid.rpartition("/")[2])
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=True))
