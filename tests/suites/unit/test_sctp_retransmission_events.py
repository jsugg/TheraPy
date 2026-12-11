"""A data-channel retransmission says how late its timer fired.

Real-e2e (`.e2e-tmp/losshunt-1.pcap`): with a 0.4 s RTO floor the server's first
retransmission of a lost chunk left 1.2 s after the original. Nothing recorded
whether the timer was armed late or fired late, which are different defects.
"""

from __future__ import annotations

import pytest

from therapy.observability import sctp_events


class _Loop:
    def __init__(self) -> None:
        self.now = 100.0

    def time(self) -> float:
        return self.now


class _Association:
    def __init__(self, loop: _Loop) -> None:
        self._loop = loop
        self._rto = 0.4


def test_an_expiry_reports_its_wait_and_how_late_it_fired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window: one arm and one expiry of the retransmission timer."""
    emitted: list[tuple[str, dict[str, object]]] = []

    def record(name: str, **fields: object) -> None:
        emitted.append((name, fields))

    monkeypatch.setattr(sctp_events, "emit_event", record)

    class _Vendor:
        def _t3_start(self) -> None:
            pass

        def _t3_restart(self) -> None:
            pass

        def _t3_expired(self) -> None:
            pass

    sctp_events.observe_retransmissions(_Vendor)
    loop = _Loop()
    association = _Association(loop)
    arm, expire = (vars(_Vendor)[name] for name in ("_t3_start", "_t3_expired"))
    arm(association)
    loop.now += 1.2
    expire(association)

    assert [name for name, _ in emitted] == ["voice.sctp_retransmit"]
    fields = emitted[0][1]
    assert fields["duration_ms"] == 1200.0
    assert fields["phase_ms"] == "rto=400,late=800"
