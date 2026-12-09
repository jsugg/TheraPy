"""Data-channel payload shapes shared with the PWA (voice/protocol.py)."""

import pytest

from therapy.voice import live
from therapy.voice.protocol import (
    PRESENCE_STATES,
    TURN_STATES,
    control_ready_message,
    presence_message,
    session_state_message,
    turn_message,
)


def _turn(i: int, text: str | None = None) -> dict[str, str]:
    return {
        "role": "user" if i % 2 == 0 else "assistant",
        "text": f"t{i}" if text is None else text,
        "language": "es",
        "modality": "text",
    }


def test_control_ready_message_shape() -> None:
    assert control_ready_message() == {"type": "control_ready"}


def test_session_state_carries_turns_verbatim() -> None:
    message = session_state_message("abc123", True, [_turn(0), _turn(1)])
    assert message["type"] == "session"
    assert message["session_id"] == "abc123"
    assert message["resumed"] is True
    assert message["turns"] == [
        {"role": "user", "text": "t0", "language": "es", "modality": "text"},
        {"role": "assistant", "text": "t1", "language": "es", "modality": "text"},
    ]


def test_session_state_exposes_durable_audio_identity() -> None:
    """Reconnect turns retain the same playable contract as session detail."""
    turn: dict[str, object] = {
        **_turn(0),
        "id": 42,
        "session_id": "abc123",
        "audio_path": "audio/abc123/42.wav",
        "peaks": "encoded-peaks",
    }

    message = session_state_message("abc123", True, [turn])

    assert message["turns"] == [
        {
            "role": "user",
            "text": "t0",
            "language": "es",
            "modality": "text",
            "id": 42,
            "session_id": "abc123",
            "has_audio": True,
            "peaks": "encoded-peaks",
        }
    ]


def test_session_state_exposes_client_identity_for_history_reconciliation() -> None:
    """A recognized voice turn can replace its accepted placeholder in place."""
    turn: dict[str, object] = {
        **_turn(0),
        "id": 7,
        "session_id": "abc123",
        "client_turn_id": "client-turn-7",
    }

    message = session_state_message("abc123", True, [turn])

    assert message["turns"][0].get("client_turn_id") == "client-turn-7"


def test_session_state_not_resumed_without_turns() -> None:
    # A fresh session must not tell the client to clear-and-render nothing
    # as a "resume" — resumed implies there is a transcript to show.
    message = session_state_message("abc123", True, [])
    assert message["resumed"] is False
    assert message["turns"] == []


def test_session_state_caps_to_most_recent_and_drops_empty() -> None:
    turns = [_turn(i) for i in range(50)] + [_turn(50, text="")]
    message = session_state_message("abc123", True, turns, limit=40)
    # Slice first (bounds the payload), then drop empties — same semantics
    # as policy.rehydrate_messages: last 40 of 51, minus the empty one.
    assert len(message["turns"]) == 39
    assert message["turns"][0]["text"] == "t11"
    assert message["turns"][-1]["text"] == "t49"


def test_session_state_names_the_persona_that_spoke_it() -> None:
    # The resumed transcript this message renders was spoken by a character;
    # naming it lets the client render each turn as that persona instead of
    # whatever the picker now reads.
    message = session_state_message("abc123", True, [_turn(0)], persona="alder")
    assert message["persona"] == "alder"


def test_session_state_defaults_to_the_default_persona() -> None:
    # An unpicked conversation still has an identity; the message resolves it
    # the same way the pipeline does, so the client is never handed no persona.
    message = session_state_message("abc123", True, [_turn(0)])
    assert message["persona"] == "luna"


def test_presence_message_shape() -> None:
    assert presence_message("thinking") == {"type": "presence", "state": "thinking"}


def test_presence_message_only_server_witnessable_states() -> None:
    # The server emits only what it can see. offline/connecting/mic-off are
    # client-owned (connection + local mute) and must be rejected here so a
    # bug can't push a state the pipeline has no business asserting.
    assert PRESENCE_STATES == {"listening", "thinking", "speaking"}
    for ok in PRESENCE_STATES:
        assert presence_message(ok)["state"] == ok
    for bad in ("offline", "connecting", "mic-off", "", "SPEAKING"):
        with pytest.raises(ValueError, match="presence state"):
            presence_message(bad)


def test_live_ownership_tokens() -> None:
    first = live.claim("sess", persona="alder", allow_materialization=True)
    assert live.is_active("sess")
    assert live.owns("sess", first)
    assert live.session_persona("sess") == "alder"
    lease = live.snapshot("sess")
    assert lease is not None
    assert lease.persona == "alder"
    assert lease.materialization_capability is not None

    second = live.claim("sess", persona="luna")  # reconnect takes over
    assert not live.owns("sess", first)
    assert live.owns("sess", second)
    assert live.session_persona("sess") == "luna"

    live.release("sess", first)  # stale release must not evict the new owner
    assert live.is_active("sess")
    assert live.session_persona("sess") == "luna"
    live.release("sess", second)
    assert not live.is_active("sess")
    assert live.session_persona("sess") is None

    # Idempotent while the lineage is still ephemeral, and deliberately so: a
    # flapping client posts two offers for the same ephemeral id by
    # construction, and refusing the second handed the loser a dead connection
    # instead of a session. What stops a resurrection is durability, not arity —
    # a lineage that has become persisted is refused on `state.persisted`, which
    # `test_persisting_a_live_session_revokes_its_ephemeral_capability` asserts.
    assert live.consume_materialization("sess", lease.materialization_capability)
    assert live.consume_materialization("sess", lease.materialization_capability)


def test_persisting_a_live_session_revokes_its_ephemeral_capability() -> None:
    owner = live.claim("persisted", allow_materialization=True)
    lease = live.snapshot("persisted")
    assert lease is not None
    assert lease.materialization_capability is not None
    assert live.consume_materialization("persisted", lease.materialization_capability)
    replacement = live.claim(
        "persisted",
        allow_materialization=True,
        materialization_parent=lease.materialization_capability,
    )
    replacement_lease = live.snapshot("persisted")
    assert replacement_lease is not None
    assert replacement_lease.materialization_capability is not None

    live.mark_persisted("persisted", owner)

    persisted = live.snapshot("persisted")
    assert persisted is not None
    assert persisted.materialization_capability is None
    assert not live.consume_materialization(
        "persisted", lease.materialization_capability
    )
    assert not live.consume_materialization(
        "persisted", replacement_lease.materialization_capability
    )
    live.release("persisted", owner)
    live.release("persisted", replacement)


def test_a_turn_state_is_addressed_to_the_connection_that_made_it() -> None:
    """A reconnect must not let a dead conversation narrate the live one."""
    message = turn_message("pc-7", "transcribing")
    assert message == {
        "type": "turn",
        "pc_id": "pc-7",
        "state": "transcribing",
        "reason": None,
    }


def test_only_the_states_the_client_cannot_witness_are_emittable() -> None:
    """Capture and dispatch are the client's own facts; reporting them invites
    two sources of truth for one instant."""
    assert TURN_STATES == {"received", "transcribing", "answering", "failed"}
    for state in ("capturing", "sending", "complete", "nonsense"):
        with pytest.raises(ValueError, match="turn state"):
            turn_message("pc-7", state)


def test_a_failed_turn_must_say_why() -> None:
    """ "Something went wrong" is what the app said before this existed."""
    with pytest.raises(ValueError, match="why"):
        turn_message("pc-7", "failed")
    assert turn_message("pc-7", "failed", "audio_lost")["reason"] == "audio_lost"
