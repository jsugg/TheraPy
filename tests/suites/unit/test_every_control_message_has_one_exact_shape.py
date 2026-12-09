"""Every control message has one exact shape (C2 §3, S7c).

Control messages travel beside `hello` on the shared framing. A field the
contract does not name is refused, as is one it names and the message lacks, so
a process on another version of the protocol fails at the frame rather than
inside a conversation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Final, cast

import pytest

from therapy.inference.protocol import MAX_HEADER_BYTES, MAX_ID_CHARS, ProtocolError
from therapy.voice.push import Landing
from therapy.voice.workers.client import (
    _BODY_STATES,  # pyright: ignore[reportPrivateUsage]
)
from therapy.voice.workers.host import (
    WorkerHost,
    _Slot,  # pyright: ignore[reportPrivateUsage]
)
from therapy.voice.workers.protocol import (
    CATALOGUE,
    PROTOCOL_VERSION,
    ControlEnvelope,
    encode_frame,
    read_frame,
)
from therapy.voice.workers.service import CommandExecutor

_INCARNATION: Final = "a" * 32
_ENVELOPE: Final = ControlEnvelope(
    boot_id="b" * 32, worker_index=2, incarnation=_INCARNATION
)
_OFFER: Final = {"sdp": "v=0\r\n", "type": "offer"}
_TARGET: Final[dict[str, object]] = {
    "session_id": None,
    "new_session": True,
    "persona": None,
    "materialization_grant": None,
    "session_personas": {},
}
_PAGE: Final = {"client_id": "page-1", "seq": 4, "shows_ack": False}
_BY_VERSION: Final = {"slot": "s1", "expect_v": 3}
_SLOT_REPORT: Final = {"slot": "s1", "v": 4}

#: One valid body for every message of the catalogue, by direction.
_COMMANDS: Final[dict[str, dict[str, object]]] = {
    "negotiate": {
        **_BY_VERSION,
        "offer": _OFFER,
        "target": _TARGET,
        "supersedes": ["s0"],
        "page": _PAGE,
    },
    "candidate": {
        **_BY_VERSION,
        "candidate": {"candidate": "a=x", "sdp_mid": "0", "sdp_mline_index": None},
    },
    "promote_grant": {**_BY_VERSION, "g": 7},
    "commit": {**_BY_VERSION, "g": 7, "lease_g": (5 << 32) | 1},
    "cancel": {"slot": "s1", "expect_state": "non_terminal"},
    "retire": {
        "slot": "s1",
        "expect_state": "committed",
        "cause": "preempted",
        "named_turn_ids": ["t1"],
        "replaced_by_pc_id": "pc-2",
    },
    "slot_status": {"slot": "s1"},
    "owner_left": {
        "slot": "s1",
        "expect_state": "non_terminal",
        "page_seq": None,
        "named_turn_ids": ["t1"],
        "route_unseen": True,
    },
    "reset_delivery": dict(_BY_VERSION),
    "turn_settled": {**_BY_VERSION, "turn_ids": ["t1"]},
    "show": {
        **_BY_VERSION,
        "landing_id": "s1:1",
        "session_id": "session-1",
        "client_turn_ids": ["t1"],
        "assistant_turn_ids": [7],
        "cross_slot": True,
    },
    "wake_intake": dict(_BY_VERSION),
    "recover": {**_BY_VERSION, "session_id": "session-1", "claimant": "recovery-1"},
    "close_peer": dict(_BY_VERSION),
    "finalize_start": {**_BY_VERSION, "session_id": "session-1", "lease_g": 9},
    "finalize_revoke": {**_BY_VERSION, "session_id": "session-1"},
    "test_seam": {
        "name": "barrier",
        "op": "arm",
        "params": {"client_id": "page-1", "deadline": 30},
    },
    "resync": {},
    "shutdown": {},
}
_NOTICES: Final[dict[str, dict[str, object]]] = {
    "ack": {"event_ids": [[_INCARNATION, 1], [_INCARNATION, 2]]},
    "arbitration_state": {
        "owner_waiting": False,
        "foreground_holds": ["hold-1"],
        "generation": 2,
    },
    "admission_grant": {"job_id": "job-1"},
}
_REPLIES: Final[dict[str, dict[str, object]]] = {
    "answer": {**_SLOT_REPORT, "pc_id": "pc-1", "sdp": "v=0\r\n", "type": "answer"},
    "error": {"kind": "conflict"},
    "attached": {**_SLOT_REPORT, "attached": True},
    "committed": dict(_SLOT_REPORT),
    "retired": dict(_SLOT_REPORT),
    "slot_state": {**_SLOT_REPORT, "state": "LIVE"},
    "stale": {**_SLOT_REPORT, "state": "DEPARTING"},
    "accepted": dict(_SLOT_REPORT),
    "snapshot": {
        "as_of_seq": 41,
        "slots": [
            {
                "slot": "s1",
                "account": "owner",
                "v": 4,
                "state": "DEPARTING",
                "pc_id": "pc-1",
                "session_id": None,
                "g": 7,
                "departure": {"turn_ids": ["t1"], "cause": "preempted"},
                "soft_remaining_ms": None,
                "foreground": {
                    "owed": ["t1"],
                    "holds": [{"hold_id": "hold-1", "kind": "floor", "ttl_ms": 1200}],
                },
            }
        ],
    },
}
_EVENTS: Final[dict[str, dict[str, object]]] = {
    "pulse": {},
    "promote_failed": {**_SLOT_REPORT, "g": 7, "error_type": "RuntimeError"},
    "session_bound": {
        **_SLOT_REPORT,
        "session_id": "session-1",
        "persisted": False,
        "persona": None,
    },
    "pipeline_ended": dict(_SLOT_REPORT),
    "answer_shown": {**_SLOT_REPORT, "landing_id": "s1:1"},
    "activity": {**_SLOT_REPORT, "kind": "spoke", "turn_id": "t1"},
    "hold_acquire": {
        **_SLOT_REPORT,
        "hold_id": "hold-1",
        "kind": "presence",
        "ttl_ms": 30_000,
    },
}
_OBLIGATIONS: Final[dict[str, dict[str, object]]] = {
    "built": {**_SLOT_REPORT, "g": 7},
    "peer_connected": {**_SLOT_REPORT, "pc_id": "pc-1"},
    "finalize_done": {**_SLOT_REPORT, "outcome": "finished"},
    "admission_request": {**_SLOT_REPORT, "job_id": "job-1", "kind": "summarize"},
    "answer_landed": {
        **_SLOT_REPORT,
        "session_id": "session-1",
        "landing_id": "s1:1",
        "sequence": 1,
        "assistant_turn_ids": [11],
        "client_turn_ids": ["t1"],
    },
    "finalize_request": {**_SLOT_REPORT, "session_id": "session-1"},
    "intake_dispatched": {
        **_SLOT_REPORT,
        "session_id": "session-1",
        "turn_ids": ["t1"],
    },
    "intake_foreign": {
        **_SLOT_REPORT,
        "owner_session_id": "session-2",
        "turn_id": "t1",
    },
    "intake_unowned": {**_SLOT_REPORT, "session_id": "session-1"},
    "peer_terminal": {**_SLOT_REPORT, "state": "failed", "quiet": True},
    "owner_left_applied": {**_SLOT_REPORT, "outcome": "deferred", "quiet": False},
    "departure_started": {**_SLOT_REPORT, "cause": "preempted", "quiet": False},
    "departure_complete": {**_SLOT_REPORT, "outcome": "delivered"},
    "hold_release": {**_SLOT_REPORT, "hold_id": "hold-1"},
    "admission_release": {**_SLOT_REPORT, "job_id": "job-1"},
}
_BODIES: Final = {**_COMMANDS, **_NOTICES, **_REPLIES, **_EVENTS, **_OBLIGATIONS}


def _additions(message_type: str) -> dict[str, object]:
    if message_type in _COMMANDS:
        return {"request_id": "r1", "deadline_ms": 2000, "trace": None}
    if message_type in _REPLIES:
        return {"request_id": "r1"}
    if message_type in _EVENTS:
        return {"seq": 9}
    if message_type in _OBLIGATIONS:
        return {"seq": 9, "event_id": [_INCARNATION, 3]}
    return {}


def _account_of(message_type: str) -> str | None:
    return "owner" if "slot" in _BODIES[message_type] else None


def _message(message_type: str) -> dict[str, object]:
    return _ENVELOPE.stamped(
        message_type,
        account_id=_account_of(message_type),
        body=_BODIES[message_type],
        **_additions(message_type),
    )


def _decoded(encoded: bytes, worker_count: int = 2) -> dict[str, object]:
    async def decode() -> dict[str, object]:
        reader = asyncio.StreamReader()
        reader.feed_data(encoded)
        reader.feed_eof()
        return (await read_frame(reader, worker_count=worker_count)).header

    return asyncio.run(decode())


def _encoded(header: dict[str, object]) -> bytes:
    return encode_frame(header, worker_count=2)


def test_the_catalogue_is_the_contract_and_nothing_more() -> None:
    assert set(CATALOGUE) == set(_BODIES)


@pytest.mark.parametrize("message_type", sorted(_BODIES))
def test_a_message_round_trips_under_the_envelope(message_type: str) -> None:
    message = _message(message_type)

    assert _decoded(_encoded(message)) == {**message, "payload_bytes": 0}
    assert (message["v"], message["worker_index"]) == (PROTOCOL_VERSION, 2)
    assert (message["boot_id"], message["incarnation"]) == ("b" * 32, _INCARNATION)


@pytest.mark.parametrize("provisional", [None, False, True])
def test_a_landing_carries_an_optional_provisional_marker(
    provisional: bool | None,
) -> None:
    """Old reports omit the marker; readers also accept either explicit boolean."""
    body: dict[str, object] = {
        **_OBLIGATIONS["answer_landed"],
        "assistant_turn_ids": [],
    }
    if provisional is not None:
        body["provisional"] = provisional
    message = {**_message("answer_landed"), "body": body}

    assert _decoded(_encoded(message)) == {**message, "payload_bytes": 0}


@pytest.mark.parametrize("provisional", [None, 0, 1, "true", [], {}])
def test_a_landings_provisional_marker_must_be_a_boolean(provisional: object) -> None:
    body = {**_OBLIGATIONS["answer_landed"], "provisional": provisional}
    message = {**_message("answer_landed"), "body": body}

    with pytest.raises(ProtocolError, match="provisional"):
        _encoded(message)


def test_an_ordinary_host_landing_keeps_the_legacy_encoded_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older exact-shape main must still accept ordinary worker reports."""
    encoded: list[bytes] = []

    def capture(_kind: str, frame: bytes) -> None:
        encoded.append(frame)

    executor = CommandExecutor(_ENVELOPE, worker_count=3)
    monkeypatch.setattr(executor, "_write", capture)
    host = WorkerHost(executor)
    host.landed(_Slot(id="s1", account="owner", v=4), Landing("pipeline", 1, "s"))

    (frame,) = encoded
    body = _decoded(frame)["body"]
    assert isinstance(body, dict)
    assert set(cast("dict[str, object]", body)) == {
        "slot", "v", "session_id", "landing_id", "sequence",
        "assistant_turn_ids", "client_turn_ids",
    }, "ordinary frames must not carry optional provisional-only fields"


@pytest.mark.parametrize("age_ms", [0, 1, 2000, 60_000])
def test_a_provisional_landing_carries_optional_presentation_age(age_ms: int) -> None:
    body = {
        **_OBLIGATIONS["answer_landed"],
        "provisional": True,
        "presentation_age_ms": age_ms,
    }
    message = {**_message("answer_landed"), "body": body}
    assert _decoded(_encoded(message)) == {**message, "payload_bytes": 0}


@pytest.mark.parametrize("age_ms", [None, -1, True, 1.5, "2000", [], {}])
def test_presentation_age_must_be_nonnegative_integer_milliseconds(age_ms: object) -> None:
    body = {**_OBLIGATIONS["answer_landed"], "provisional": True, "presentation_age_ms": age_ms}
    with pytest.raises(ProtocolError, match="presentation_age_ms"):
        _encoded({**_message("answer_landed"), "body": body})


@pytest.mark.parametrize("provisional", [None, False])
def test_presentation_age_is_only_valid_for_provisional_landings(provisional: bool | None) -> None:
    body = {**_OBLIGATIONS["answer_landed"], "presentation_age_ms": 2000}
    if provisional is not None:
        body["provisional"] = provisional
    with pytest.raises(ProtocolError, match="presentation_age_ms.*provisional"):
        _encoded({**_message("answer_landed"), "body": body})


def test_the_envelopes_v_and_type_are_never_a_messages_own() -> None:
    """`answer{pc_id,sdp,type,v}`: the SDP's type and the slot's version, unmerged."""
    header = _decoded(
        _encoded(
            _ENVELOPE.stamped(
                "answer",
                account_id="owner",
                body={
                    "slot": "s1",
                    "v": 12,
                    "pc_id": "pc-1",
                    "sdp": "v=0\r\n",
                    "type": "answer",
                },
                request_id="r1",
            )
        )
    )

    body = header["body"]
    assert isinstance(body, dict)
    assert (header["v"], header["type"]) == (PROTOCOL_VERSION, "answer")
    assert (body["v"], body["type"]) == (12, "answer")


@pytest.mark.parametrize(
    ("message_type", "field"),
    [
        (message_type, field)
        for message_type, body in sorted(_BODIES.items())
        for field in sorted(body)
        if (message_type, field)
        not in {
            ("promote_failed", "error_type"),
            ("activity", "turn_id"),
            ("accepted", "slot"),
            ("accepted", "v"),
        }
    ],
)
def test_a_field_the_message_lacks_is_refused(message_type: str, field: str) -> None:
    body = {key: value for key, value in _BODIES[message_type].items() if key != field}
    message = {**_message(message_type), "body": body}

    with pytest.raises(ProtocolError, match="message fields"):
        _encoded(message)


@pytest.mark.parametrize("message_type", sorted(_BODIES))
def test_a_field_the_contract_does_not_name_is_refused(message_type: str) -> None:
    body = {**_BODIES[message_type], "unexpected": "field"}

    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**_message(message_type), "body": body})
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**_message(message_type), "unexpected": "field"})


@pytest.mark.parametrize("message_type", sorted(_BODIES))
def test_every_envelope_field_is_required(message_type: str) -> None:
    message = _message(message_type)
    for field in ("v", "boot_id", "account_id", "worker_index", "incarnation", "body"):
        partial = {key: value for key, value in message.items() if key != field}

        with pytest.raises(ProtocolError, match="message fields"):
            _encoded(partial)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("v", PROTOCOL_VERSION + 1),
        ("v", True),
        ("boot_id", "not-a-uuid"),
        ("incarnation", "A" * 32),
        ("worker_index", 3),
        ("worker_index", True),
        ("account_id", ""),
        ("body", []),
    ],
)
def test_an_envelope_field_with_a_bad_value_is_refused(
    field: str, value: object
) -> None:
    with pytest.raises(ProtocolError):
        _encoded({**_message("commit"), field: value})


def test_a_worker_answering_as_a_slot_outside_the_pool_is_refused_on_read() -> None:
    wider = encode_frame(_message("committed"), worker_count=2)

    with pytest.raises(ProtocolError, match="worker_index"):
        _decoded(wider, worker_count=1)


def test_a_slot_message_names_its_account_and_a_worker_wide_one_need_not() -> None:
    with pytest.raises(ProtocolError, match="account_id"):
        _encoded({**_message("commit"), "account_id": None})

    assert _decoded(_encoded(_message("ack")))["account_id"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [("deadline_ms", 0), ("deadline_ms", True), ("request_id", ""), ("trace", 7)],
)
def test_a_command_addition_with_a_bad_value_is_refused(
    field: str, value: object
) -> None:
    with pytest.raises(ProtocolError):
        _encoded({**_message("commit"), field: value})


def test_commands_replies_events_and_obligations_each_add_their_own_fields() -> None:
    event = _message("pipeline_ended")
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**event, "event_id": [_INCARNATION, 1]})
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**_message("committed"), "seq": 1})
    without_event_id = {
        key: value
        for key, value in _message("answer_landed").items()
        if key != "event_id"
    }
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded(without_event_id)


def test_only_an_event_that_can_answer_a_command_may_name_its_request() -> None:
    for message_type in ("departure_started", "owner_left_applied", "promote_failed"):
        answering = {**_message(message_type), "request_id": "r1"}

        assert _decoded(_encoded(answering))["request_id"] == "r1"
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**_message("built"), "request_id": "r1"})


def test_an_event_id_belongs_to_the_incarnation_that_sent_it() -> None:
    foreign = {**_message("answer_landed"), "event_id": ["c" * 32, 3]}

    with pytest.raises(ProtocolError, match="event_id"):
        _encoded(foreign)


@pytest.mark.parametrize(
    ("message_type", "expect_state"),
    [
        ("retire", "non_terminal"),
        ("cancel", "committed"),
        ("owner_left", "committed"),
    ],
)
def test_a_guard_by_state_names_the_class_its_command_matches(
    message_type: str, expect_state: str
) -> None:
    """`retire` matches LIVE|SOFT_LEFT; `owner_left` and `cancel` any non-terminal."""
    body = {**_BODIES[message_type], "expect_state": expect_state}

    with pytest.raises(ProtocolError, match="expect_state"):
        _encoded({**_message(message_type), "body": body})


def test_a_show_says_whether_its_page_never_streamed_the_landing() -> None:
    """R34 (c): `show` carries `cross_slot`, a boolean, always: a page acks a landing
    another conversation made only once it is perceivable. Reddening value: a `show`
    without it, or with a non-boolean, accepted."""
    without = {
        key: value for key, value in _BODIES["show"].items() if key != "cross_slot"
    }
    malformed = {**_BODIES["show"], "cross_slot": "yes"}

    decoded = _decoded(_encoded(_message("show")))
    with pytest.raises(ProtocolError, match="message fields"):
        _encoded({**_message("show"), "body": without})
    with pytest.raises(ProtocolError, match="cross_slot"):
        _encoded({**_message("show"), "body": malformed})

    assert cast(dict[str, object], decoded["body"])["cross_slot"] is True


@pytest.mark.parametrize(
    ("message_type", "field", "value"),
    [
        ("departure_started", "quiet", 1),
        ("peer_terminal", "quiet", None),
        ("owner_left_applied", "quiet", "false"),
        ("answer_landed", "sequence", "1"),
        ("answer_landed", "sequence", True),
    ],
)
def test_what_main_decides_a_push_on_has_exactly_its_type(
    message_type: str, field: str, value: object
) -> None:
    """R3, R4: main reads `quiet` and `sequence`, and never parses an id for them."""
    body = {**_BODIES[message_type], field: value}

    with pytest.raises(ProtocolError, match=field):
        _encoded({**_message(message_type), "body": body})


def test_a_landing_id_of_the_longest_form_fits() -> None:
    """R4: `boot_id:incarnation:slot:n`, with the longest slot id the contract takes."""
    landing_id = f"{'b' * 32}:{_INCARNATION}:{'s' * MAX_ID_CHARS}:{2**63}"
    body = {**_BODIES["answer_landed"], "landing_id": landing_id}

    decoded = _decoded(_encoded({**_message("answer_landed"), "body": body}))

    assert cast(dict[str, object], decoded["body"])["landing_id"] == landing_id
    over = {**body, "landing_id": "x" * 257}
    with pytest.raises(ProtocolError, match="landing_id"):
        _encoded({**_message("answer_landed"), "body": over})


def test_a_snapshot_slot_has_every_field_and_a_state_a_worker_can_report() -> None:
    entry = cast(list[dict[str, object]], _BODIES["snapshot"]["slots"])[0]
    missing = {key: value for key, value in entry.items() if key != "g"}

    for slots in ([missing], [{**entry, "state": "CANCELLING"}]):
        body = {**_BODIES["snapshot"], "slots": slots}
        with pytest.raises(ProtocolError, match="slots"):
            _encoded({**_message("snapshot"), "body": body})


def test_a_state_the_worker_cannot_report_is_refused() -> None:
    """RETIRING and CANCELLING exist only in main (C2 §2)."""
    body = {**_BODIES["stale"], "state": "RETIRING"}

    with pytest.raises(ProtocolError, match="state"):
        _encoded({**_message("stale"), "body": body})


def test_a_control_message_never_carries_a_binary_payload() -> None:
    with pytest.raises(ProtocolError, match="binary payload"):
        encode_frame(_message("negotiate"), b"sdp", worker_count=2)


def _negotiate_with(sdp: str) -> dict[str, object]:
    return {
        **_message("negotiate"),
        "body": {**_BODIES["negotiate"], "offer": {"sdp": sdp, "type": "offer"}},
    }


def test_a_realistic_offer_travels_inside_the_header() -> None:
    sdp = "\r\n".join(
        ["v=0", *(f"a=candidate:{n} 1 udp 1 1.1.1.1 1 typ host" for n in range(400))]
    )

    encoded = _encoded(_negotiate_with(sdp))

    assert len(encoded) < MAX_HEADER_BYTES
    body = _decoded(encoded)["body"]
    assert isinstance(body, dict)
    assert body["offer"] == {"sdp": sdp, "type": "offer"}


def test_an_offer_past_the_header_limit_is_refused_as_such() -> None:
    envelope_size = len(json.dumps(_negotiate_with("")).encode())
    fits = "x" * (MAX_HEADER_BYTES - envelope_size - 256)

    assert _decoded(_encoded(_negotiate_with(fits)))
    with pytest.raises(ProtocolError, match="header_too_large"):
        _encoded(_negotiate_with("x" * MAX_HEADER_BYTES))


@pytest.mark.parametrize(
    ("message_type", "deadline_s"),
    [
        ("negotiate", 5.0),
        ("commit", 10.0),
        ("promote_grant", 2.0),
        ("candidate", 2.0),
        ("retire", 2.0),
        ("slot_status", 2.0),
    ],
)
def test_a_command_has_the_deadline_the_contract_gives_it(
    message_type: str, deadline_s: float
) -> None:
    assert CATALOGUE[message_type].deadline_s == deadline_s


def test_only_commands_can_be_outstanding_and_built_is_never_one() -> None:
    gated = {name for name, contract in CATALOGUE.items() if contract.gated}

    assert gated == {
        "negotiate",
        "promote_grant",
        "commit",
        "cancel",
        "retire",
        "owner_left",
        "reset_delivery",
        "close_peer",
    }
    assert CATALOGUE["built"].kind == "obligation"
    assert CATALOGUE["promote_failed"].kind == "event"


def test_every_state_changing_command_says_how_a_report_ends_it() -> None:
    """R13: a reply lost on the way must not hold a slot's line for good, so each gated
    command says how a probe or a snapshot shows it over. RED at HEAD: `promote_grant`
    had no row, and its lost `accepted` stalled the commit behind it."""
    gated = {name for name, contract in CATALOGUE.items() if contract.gated}

    assert set(_BODY_STATES) == gated
    assert _BODY_STATES["promote_grant"] == frozenset()
