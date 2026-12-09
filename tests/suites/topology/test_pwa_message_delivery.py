"""A voice recording must survive the loss of the channel that first carried it.

Local send completion is not durable delivery. This control lets the real
browser send a complete tap-mode recording to the real server while the answer
coming back is withheld from the page, waits until the isolated journal proves
the turn is stored, then loses that unacknowledged connection. The replacement
channel must carry the same recording under the same id, receive durable
acceptance, and let the person's browser release its only retained copy without
storing their words twice.

The answer is withheld at the page's own receive path rather than at the TURN
edge. Stalling the whole return direction cannot express this failure: with no
acknowledgements coming back the transport's send window fills and the
recording never leaves the device at all, so the server would have nothing to
store and nothing to deduplicate.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import pytest
from pwa_harness import (
    PwaBrowser,
    TurnEdgeControl,
    WireMessage,
    assert_runtime_network_isolation,
    count_stored_user_turns,
    pwa_browser,
    wait_for_stored_user_turn,
)

# This runs only inside the browser container of the `pwa-message` profile, which
# is the only place the proxy, the TURN edge control file, and the isolated
# journal exist. `topology_app` is what keeps it there -- the profile selects the
# marker, the host target deselects it -- rather than a runtime skip that let the
# host lane collect it and report a skip as though the lane had run.
pytestmark = [
    pytest.mark.topology,
    pytest.mark.topology_app,
]


@pytest.fixture
def pwa() -> Iterator[PwaBrowser]:
    """Yield one isolated Chromium page running the real application."""
    yield from pwa_browser()


def _messages_by_channel(
    messages: tuple[WireMessage, ...],
    turn_id: str,
) -> dict[int, list[dict[str, object]]]:
    """Group one voice turn's ordered wire messages by carrying channel."""
    grouped: defaultdict[int, list[dict[str, object]]] = defaultdict(list)
    for message in messages:
        if message.payload.get("turn_id") == turn_id:
            grouped[message.channel_id].append(message.payload)
    return dict(grouped)


def test_a_held_voice_message_survives_losing_the_connection_that_carried_it(
    pwa: PwaBrowser,
) -> None:
    """My held recording must reconnect under one id and be stored only once."""
    assert_runtime_network_isolation()
    edge = TurnEdgeControl()
    edge.configure()

    pwa.start_conversation()
    pwa.wait_for_listening()
    pwa.withhold_audio_acks()

    turn_id = pwa.drive_tap_voice_turn()
    first_messages = pwa.sent_audio_turns()
    first_grouped = _messages_by_channel(first_messages, turn_id)

    assert len(first_grouped) == 1, (
        "my first voice transmission crossed more than the one live channel"
    )
    first_transmission = next(iter(first_grouped.values()))
    assert first_transmission[0].get("phase") == "begin", (
        "my held voice transmission did not begin with its ordered boundary"
    )
    assert first_transmission[-1].get("phase") == "end", (
        "my held voice transmission did not end with its ordered boundary"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm")
        for message in first_transmission
    ), "my held voice transmission carried no captured PCM"
    assert {message.get("turn_id") for message in first_transmission} == {turn_id}, (
        "my first voice transmission changed its turn id mid-message"
    )

    stored_before_loss = wait_for_stored_user_turn(turn_id)
    assert stored_before_loss == 1, (
        "the server did not store exactly one user turn before the connection was lost"
    )
    pwa.wait_for_withheld_ack(turn_id)
    withheld = pwa.withheld_audio_acks(turn_id)
    assert len(withheld) == 1, (
        "the server did not answer my stored recording exactly once before the "
        f"deliberate loss (withheld={[message.payload for message in withheld]})"
    )
    assert withheld[0].payload.get("status") == "accepted", (
        "the server's withheld answer did not accept my stored recording"
    )
    assert pwa.outbox_holds(turn_id), (
        "the browser released my recording before durable acceptance arrived"
    )
    assert pwa.persisted_outbox_holds(turn_id), (
        "the browser's recovery store dropped my unacknowledged recording"
    )

    pwa.force_connection_loss()
    pwa.deliver_audio_acks()
    pwa.wait_for_redelivery_and_ack(turn_id)

    all_messages = pwa.sent_audio_turns()
    grouped = _messages_by_channel(all_messages, turn_id)
    assert len(grouped) == 2, (
        "my recording was not redelivered once on the replacement connection"
    )
    assert all(
        transmission[0].get("phase") == "begin"
        and transmission[-1].get("phase") == "end"
        and any(
            message.get("phase") == "chunk" and message.get("pcm")
            for message in transmission
        )
        for transmission in grouped.values()
    ), "the replacement connection did not redeliver my whole voice message"
    assert {
        message.get("turn_id")
        for transmission in grouped.values()
        for message in transmission
    } == {turn_id}, "the replacement connection changed my recording's turn id"

    accepted = [
        message
        for message in pwa.received_audio_acks()
        if message.payload.get("turn_id") == turn_id
        and message.payload.get("status") == "accepted"
    ]
    delivered = [message for message in accepted if message not in withheld]
    assert len(delivered) == 1, (
        "my redelivered recording did not reach exactly one accepted answer"
    )
    assert delivered[0].channel_id != withheld[0].channel_id, (
        "the answer that settled my recording came from the connection I lost"
    )
    assert count_stored_user_turns(turn_id) == 1, (
        "the server stored my redelivered voice message more than once"
    )
    assert not pwa.outbox_holds(turn_id), (
        "the browser kept holding my recording after durable acceptance"
    )
    assert not pwa.persisted_outbox_holds(turn_id), (
        "the browser recovery store kept my recording after durable acceptance"
    )
    assert pwa.pending_voice_bubbles() == 0, (
        "my accepted voice message still looked pending in the conversation"
    )
