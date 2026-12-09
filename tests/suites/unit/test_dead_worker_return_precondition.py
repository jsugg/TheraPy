from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest

from tests.suites.e2e import (
    test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds as carrier,
)
from tests.utils import gate_void

_RETURNED_AT: Final = 36_016.0


@pytest.fixture(autouse=True)
def isolate_void_records(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "gate-void")


def _history(
    *, source: str = "offer", session: str = "A", turn: str = "U",
    observed_at: float = _RETURNED_AT + 104.0,
) -> Mapping[str, object]:
    return {
        "type": source,
        "session_id": session,
        "__observedAt": observed_at,
        "turns": [],
        "voice_intakes": [
            {"session_id": session, "turn_id": turn, "status": "processing"},
        ],
    }


def _require_delivery(
    history: Sequence[Mapping[str, object]], *, ends: int = 0,
) -> str | None:
    return carrier._require_post_return_delivery(  # pyright: ignore[reportPrivateUsage]
        ends, history, session="A", turn="U", returned_at=_RETURNED_AT, evidence={},
    )


@pytest.mark.parametrize("source", ["offer", "session_detail", "session"])
def test_capture_v62_history_receipt_satisfies_the_guard_with_zero_ends(source: str) -> None:
    assert _require_delivery([_history(source=source)]) == source


@pytest.mark.parametrize(
    "history",
    [
        [],
        [_history(turn="V")],
        [_history(session="B")],
        [_history(observed_at=_RETURNED_AT - 1)],
        [_history(source="transcript")],
    ],
    ids=["missing", "different-turn", "different-session", "pre-return", "not-history"],
)
def test_no_resend_or_matching_return_receipt_voids(
    history: Sequence[Mapping[str, object]],
) -> None:
    with pytest.raises(pytest.fail.Exception, match=r"^VOID_PRECONDITION ") as error:
        _require_delivery(history)

    declaration = gate_void.declaration_of(error.value)
    assert declaration is not None
    assert declaration.kind == "precondition"
    assert declaration.evidence["ends"] == 0


def test_an_end_resent_after_return_still_satisfies_the_guard() -> None:
    assert _require_delivery([], ends=1) is None
