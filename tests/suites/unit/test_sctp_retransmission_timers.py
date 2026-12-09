"""The server's data channel recovers a lost message as fast as the browser's.

aiortc ships RFC 4960's timers (RTO initial 3 s, floor 1 s). On a few-ms path the
floor is the whole story: one lost control message waits a second for its
retransmission. Real-e2e (AC-12, `.e2e-tmp/wrtclog-1.log`): the server's first
DATA chunk on a fresh association, `control_ready` (TSN 4247128201), was lost;
the next two arrived and were gap-SACKed, and the retransmission landed 1.0 s
later, failing `dc_open -> listening` (1008.9 ms against 500 ms). libwebrtc's
dcsctp uses an initial RTO of 500 ms and a floor of 400 ms.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import aiortc.rtcsctptransport as aiortc_sctp


def test_loading_the_voice_transport_sets_webrtc_sized_sctp_timers() -> None:
    """Observation window: the vendor transport as the server loads it."""
    from therapy.integrations.pipecat.runtime import load_pipecat

    load_pipecat()

    # The vendor's own RTO update, run on a 5 ms round trip; the floor is what
    # it returns, unrounded, so equality is exact.
    update_rto = cast(
        "Callable[[object, float], None]",
        vars(aiortc_sctp.RTCSctpTransport)["_update_rto"],
    )
    association = SimpleNamespace(_srtt=None, _rttvar=None, _rto=None)
    update_rto(association, 0.005)
    rto = cast("float", vars(association)["_rto"])
    assert rto == 0.4, f"a 5 ms path still waits {rto} s to retransmit a lost chunk"
    assert aiortc_sctp.SCTP_RTO_INITIAL == 0.5, (
        "a fresh association still starts from aiortc's 3 s initial RTO"
    )
