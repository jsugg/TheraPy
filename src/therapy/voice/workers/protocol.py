"""The conversation worker's control messages, over the shared bounded framing.

`hello` is the liveness question: the server asks with a bare `{"type": "hello"}`
and the worker answers with who it is — its pid, its slot (`index`, from 1 to
the configured `THERAPY_VOICE_WORKERS`), the `incarnation` its process made
for itself at start, and the `boot_id` of the main that spawned it — whether it
is warm, and the state of each warm-up check. A worker is never identified by
whom it serves. Its hello also carries `v`, checked before main accepts warmth;
an incompatible worker/main pairing never reaches conversation control.

Everything else is the control protocol (C2 §3), one `CATALOGUE` entry per
message. A control message is an envelope (`v`, `type`, `boot_id`, `account_id`,
`worker_index`, `incarnation`, plus what its kind adds) around a `body` holding
the message's own fields. The nesting is what lets both exist: the envelope's
`v` is the protocol's and its `type` the message's, while a body's `v` is the
slot's version and an `answer` body's `type` the SDP's. An SDP stays in that
JSON, inside the shared header limit: control messages carry no binary payload.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, cast

from therapy.inference.protocol import (
    MAX_HEADER_BYTES,
    MAX_ID_CHARS,
    Frame,
    MessageValidator,
    ProtocolError,
)
from therapy.inference.protocol import encode_frame as encode_shared_frame
from therapy.inference.protocol import read_frame as read_shared_frame
from therapy.inference.protocol import write_frame as write_shared_frame
from therapy.voice.push import MAX_LANDING_ID_CHARS

#: `not_applicable` is a check this worker has nothing to wait for: in test mode,
#: the inference service, which test mode never starts (C2 §6.4).
CHECK_STATES: Final = frozenset({"starting", "ready", "failed", "not_applicable"})
_ANSWER_FIELDS: Final = frozenset(
    {
        "type",
        "v",
        "warm",
        "pid",
        "index",
        "incarnation",
        "boot_id",
        "checks",
        "payload_bytes",
    }
)

PROTOCOL_VERSION: Final = 2
#: The version a recovery job's slot starts at, on both sides of `recover`: nothing
#: negotiates it, so main and the worker each take it from here (review-613a662 P3-v).
RECOVERY_SLOT_V: Final = 1
#: How many events one `ack` may name.
MAX_EVENT_IDS: Final = 256
_MAX_LISTED_IDS: Final = 256
_MAX_RECOVERY_EPOCH_CHARS: Final = 2 * MAX_ID_CHARS
# Keep half the header for the envelope, allowing every epoch character to be escaped.
MAX_RECOVERY_EPOCHS: Final = MAX_HEADER_BYTES // (4 * (_MAX_RECOVERY_EPOCH_CHARS + 2))
_MAX_CANDIDATE_CHARS: Final = 4096
#: `boot_id:incarnation:slot:n`: two instance ids, a slot id and a number (R4).
_MAX_LANDING_ID_CHARS: Final = MAX_LANDING_ID_CHARS
#: The account's still-ephemeral conversations a `negotiate` can name.
_MAX_SESSION_PERSONAS: Final = 64
_MAX_DEADLINE_MS: Final = 300_000
#: What a slot can report. RETIRING and CANCELLING exist only in main (C2 §2).
_SLOT_STATES: Final = (
    "RESERVED",
    "PENDING",
    "PROMOTING",
    "COMMITTING",
    "LIVE",
    "SOFT_LEFT",
    "DEPARTING",
    "RETIRED",
)
_ERROR_KINDS: Final = (
    "invalid",
    "conflict",
    "unavailable",
    "no_answer",
    "foreign_boot",
    "seam_disabled",
)
_OWNER_LEFT_OUTCOMES: Final = (
    "soft",
    "departing",
    "merged",
    "deferred",
    "cancelled",
    "stopped",
)

type MessageKind = Literal["command", "notice", "reply", "event", "obligation"]
type _Check = Callable[[object], bool]


def _invalid(detail: str) -> ProtocolError:
    return ProtocolError("invalid_message", detail)


class WorkerVersionError(ProtocolError):
    """An incompatible hello, with peer version bounded for diagnostics."""

    def __init__(self, received: object) -> None:
        self.expected_version: int = PROTOCOL_VERSION
        self.received_version: int | Literal["missing", "invalid"] = (
            received
            if isinstance(received, int) and not isinstance(received, bool)
            and 0 <= received <= 2**31 - 1
            else "missing" if received is None else "invalid"
        )
        super().__init__(
            "version",
            f"worker protocol version mismatch: expected {self.expected_version}, "
            f"got {self.received_version!r}",
        )


def _is_instance_id(value: object) -> bool:
    """A lowercase hexadecimal UUID, as `incarnation` and `boot_id` are minted."""
    if not isinstance(value, str) or len(value) != 32:
        return False
    try:
        return uuid.UUID(hex=value).hex == value
    except ValueError:
        return False


def landing_id(boot_id: str, incarnation: str, slot: str, sequence: int) -> str:
    """One landing's identity across every process of a boot (R4)."""
    return f"{boot_id}:{incarnation}:{slot}:{sequence}"


def materialization_grant(boot_id: str, session_id: str) -> str:
    """Main's word that this boot may persist this absent session (G3).

    Derived, so a worker can check one without main saying anything more, and
    nothing but this boot's main can have issued it.
    """
    return hashlib.sha256(f"{boot_id}:{session_id}".encode()).hexdigest()[:32]


def _validate_answer(header: Mapping[str, object], worker_count: int) -> None:
    version = header.get("v")
    if not _is_natural(version) or version != PROTOCOL_VERSION:
        raise WorkerVersionError(version)
    if (frozenset(header) | {"v"}) - {"id"} != _ANSWER_FIELDS:
        raise _invalid("message fields do not match the contract")
    if "id" in header and not _is_id(header["id"]):
        raise _invalid("id must be a non-empty bounded string")
    if not isinstance(header["warm"], bool):
        raise _invalid("warm must be a boolean")
    pid = header["pid"]
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise _invalid("pid must be a positive integer")
    index = header["index"]
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 1 <= index <= worker_count
    ):
        raise _invalid("index must identify a configured worker")
    if not _is_instance_id(header["incarnation"]):
        raise _invalid("incarnation must be a hexadecimal UUID")
    if not _is_instance_id(header["boot_id"]):
        raise _invalid("boot_id must be a hexadecimal UUID")
    checks = header["checks"]
    if not isinstance(checks, dict) or not checks:
        raise _invalid("checks must be a non-empty object")
    for name, state in cast(dict[object, object], checks).items():
        if (
            not isinstance(name, str)
            or not 0 < len(name) <= 64
            or state not in CHECK_STATES
        ):
            raise _invalid("checks contain an invalid entry")


def _is_id(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= MAX_ID_CHARS


def _is_landing_id(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= _MAX_LANDING_ID_CHARS


def _is_recovery_epoch(value: object) -> bool:
    return (
        isinstance(value, str) and value.isascii() and value.isprintable()
        and 0 < len(value) <= _MAX_RECOVERY_EPOCH_CHARS
    )


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _is_natural(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_sdp(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_candidate_line(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= _MAX_CANDIDATE_CHARS


def _nullable(check: _Check) -> _Check:
    return lambda value: value is None or check(value)


def _one_of(*allowed: str) -> _Check:
    return lambda value: isinstance(value, str) and value in allowed


def _list_of(check: _Check, limit: int = _MAX_LISTED_IDS) -> _Check:
    def valid(value: object) -> bool:
        if not isinstance(value, list):
            return False
        items = cast(list[object], value)
        return len(items) <= limit and all(check(item) for item in items)

    return valid


_ID_LIST: Final = _list_of(_is_id)
_INT_LIST: Final = _list_of(_is_natural)


def _is_session_personas(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    entries = cast(dict[object, object], value)
    return len(entries) <= _MAX_SESSION_PERSONAS and all(
        _is_id(session) and _nullable(_is_id)(persona)
        for session, persona in entries.items()
    )


@dataclass(frozen=True, slots=True)
class _Shape:
    """The exact keys of one JSON object: each required one, and these optional."""

    required: Mapping[str, _Check]
    optional: Mapping[str, _Check] = field(default_factory=dict[str, _Check])

    def keys_match(self, value: Mapping[str, object]) -> bool:
        keys = frozenset(value)
        return self.required.keys() <= keys <= self.required.keys() | self.optional

    def value_of(self, name: str) -> _Check:
        return self.required.get(name) or self.optional[name]


def _object(shape: _Shape) -> _Check:
    def valid(value: object) -> bool:
        if not isinstance(value, dict):
            return False
        fields = cast(dict[str, object], value)
        return shape.keys_match(fields) and all(
            shape.value_of(name)(item) for name, item in fields.items()
        )

    return valid


@dataclass(frozen=True, slots=True)
class MessageContract:
    """One message's kind, its body, and how main may send it.

    `gated` commands change a slot's state, so a slot has one outstanding at most
    (I9). A gated command that `joins` is one a repeat of adds nothing to: it
    coalesces into the one outstanding and sends nothing (T10). An event or
    obligation that `answers` also settles the command it is the reply to.
    """

    kind: MessageKind
    body: _Shape
    gated: bool = False
    joins: bool = False
    answers: bool = False
    deadline_s: float = 2.0


_SLOT_FIELDS: Final[Mapping[str, _Check]] = {
    "session_id": _is_id,
    "pc_id": _is_id,
    "generation": _is_natural,
}
_BY_VERSION: Final[Mapping[str, _Check]] = {"expect_v": _is_natural}
_REPORTS_VERSION: Final[Mapping[str, _Check]] = {"v": _is_natural}


def _by_state(state_class: str) -> Mapping[str, _Check]:
    return {"expect_state": _one_of(state_class)}


def _in_slot(
    guard: Mapping[str, _Check],
    required: Mapping[str, _Check] | None = None,
    optional: Mapping[str, _Check] | None = None,
) -> _Shape:
    """A slot-scoped body: the slot, a guard or its `v`, and the message's own."""
    fields = {"slot": _is_id, **guard, **(required or {})}
    extras = {**_SLOT_FIELDS, **(optional or {})}
    return _Shape(
        fields, {name: check for name, check in extras.items() if name not in fields}
    )


_CANDIDATE: Final = _object(
    _Shape(
        {
            "candidate": _is_candidate_line,
            "sdp_mid": _nullable(_is_id),
            "sdp_mline_index": _nullable(_is_natural),
        }
    )
)
_OFFER: Final = _object(_Shape({"sdp": _is_sdp, "type": _one_of("offer")}))
_TARGET: Final = _object(
    _Shape(
        {
            "session_id": _nullable(_is_id),
            "new_session": _is_bool,
            "persona": _nullable(_is_id),
            "materialization_grant": _nullable(_is_id),
            "session_personas": _is_session_personas,
        },
        {"sign_in": _is_id, "crisis_country": _is_id},
    )
)
_PAGE: Final = _object(
    _Shape(
        {
            "client_id": _nullable(_is_id),
            "seq": _nullable(_is_natural),
            "shows_ack": _is_bool,
        }
    )
)
_SEAM_PARAMS: Final = _object(
    _Shape(
        {},
        {
            "client_id": _is_id,
            "session": _is_id,
            "deadline": _is_natural,
            "type": _is_id,
        },
    )
)


def _is_event_id(value: object) -> bool:
    """`(incarnation, n)`: a two-item JSON array on the wire."""
    if not isinstance(value, list):
        return False
    items = cast(list[object], value)
    return len(items) == 2 and _is_instance_id(items[0]) and _is_natural(items[1])


_DEPARTURE: Final = _object(_Shape({"turn_ids": _ID_LIST, "cause": _is_id}))
_HOLD: Final = _object(
    _Shape({"hold_id": _is_id, "kind": _is_id, "ttl_ms": _is_natural})
)
#: A slot's part in main's arbitration as the worker reported it (§6.6): the turns
#: still owed an answer, and the floor holds still held with the time each has left.
_FOREGROUND: Final = _object(_Shape({"owed": _ID_LIST, "holds": _list_of(_HOLD)}))
#: A slot as the worker holds it. Its account too: a slot main never knew is
#: cancelled by name, and a slot's command names its owner.
_SLOT_SNAPSHOT: Final = _object(
    _Shape(
        {
            "slot": _is_id,
            "account": _is_id,
            "v": _is_natural,
            "state": _one_of(*_SLOT_STATES),
            "pc_id": _nullable(_is_id),
            "session_id": _nullable(_is_id),
            "g": _nullable(_is_natural),
            "departure": _nullable(_DEPARTURE),
            "soft_remaining_ms": _nullable(_is_natural),
            "foreground": _FOREGROUND,
        }
    )
)

#: Every control message (C2 §3).
CATALOGUE: Final[Mapping[str, MessageContract]] = MappingProxyType(
    {
        # Main to worker: a command is answered, and gets a deadline.
        "negotiate": MessageContract(
            "command",
            _in_slot(
                _BY_VERSION,
                {
                    "offer": _OFFER,
                    "target": _TARGET,
                    "supersedes": _ID_LIST,
                    "page": _PAGE,
                },
            ),
            gated=True,
            deadline_s=5.0,
        ),
        "candidate": MessageContract(
            "command", _in_slot(_BY_VERSION, {"candidate": _CANDIDATE})
        ),
        "promote_grant": MessageContract(
            "command", _in_slot(_BY_VERSION, {"g": _is_natural}), gated=True
        ),
        "commit": MessageContract(
            "command",
            _in_slot(_BY_VERSION, {"g": _is_natural, "lease_g": _is_natural}),
            gated=True,
            deadline_s=10.0,
        ),
        "cancel": MessageContract(
            "command", _in_slot(_by_state("non_terminal")), gated=True, joins=True
        ),
        "retire": MessageContract(
            "command",
            _in_slot(
                _by_state("committed"),
                {
                    "cause": _is_id,
                    "named_turn_ids": _ID_LIST,
                    "replaced_by_pc_id": _nullable(_is_id),
                },
            ),
            gated=True,
            joins=True,
        ),
        "slot_status": MessageContract("command", _in_slot({})),
        # `deferred` (absent: false): main took the slot for one being promoted, so
        # its worker never lets it go live, even past the commit it waited behind.
        # `awaits_all` (absent: false): LD2's legacy owner-left, which awaits every
        # named turn whoever has seen it (R29).
        "owner_left": MessageContract(
            "command",
            _in_slot(
                _by_state("non_terminal"),
                {
                    "page_seq": _nullable(_is_natural),
                    "named_turn_ids": _ID_LIST,
                    "route_unseen": _is_bool,
                },
                {"deferred": _is_bool, "awaits_all": _is_bool},
            ),
            gated=True,
        ),
        "reset_delivery": MessageContract("command", _in_slot(_BY_VERSION), gated=True),
        "turn_settled": MessageContract(
            "command", _in_slot(_BY_VERSION, {"turn_ids": _ID_LIST})
        ),
        # The page shown a landing may be in another worker, which never minted it,
        # so it carries what that page needs to find the answer and draw it (§5.4),
        # and `cross_slot` when another conversation made it: never streamed there.
        "show": MessageContract(
            "command",
            _in_slot(
                _BY_VERSION,
                {
                    "landing_id": _is_landing_id,
                    "session_id": _is_id,
                    "client_turn_ids": _ID_LIST,
                    "assistant_turn_ids": _INT_LIST,
                    "cross_slot": _is_bool,
                },
            ),
        ),
        "wake_intake": MessageContract("command", _in_slot(_BY_VERSION)),
        # C3: a recovery job, for a session's accepted work with nobody left to finish
        # it. Main mints its slot and the claimant it claims under, releasable by
        # prefix at its death as a peer's claims are.
        "recover": MessageContract(
            "command",
            _in_slot(
                _BY_VERSION, {"session_id": _is_id, "claimant": _is_id},
                {"fenced_epochs": _list_of(_is_recovery_epoch, MAX_RECOVERY_EPOCHS)},
            ),
        ),
        "close_peer": MessageContract("command", _in_slot(_BY_VERSION), gated=True),
        "finalize_start": MessageContract(
            "command",
            _in_slot(_BY_VERSION, {"session_id": _is_id, "lease_g": _is_natural}),
        ),
        "finalize_revoke": MessageContract(
            "command", _in_slot(_BY_VERSION, {"session_id": _is_id})
        ),
        "test_seam": MessageContract(
            "command",
            _Shape({"name": _is_id, "op": _is_id, "params": _SEAM_PARAMS}),
        ),
        "resync": MessageContract("command", _Shape({})),
        "shutdown": MessageContract("command", _Shape({})),
        # Main to worker: a notice is answered by nothing.
        "ack": MessageContract(
            "notice",
            _Shape({"event_ids": _list_of(_is_event_id, MAX_EVENT_IDS)}),
        ),
        "arbitration_state": MessageContract(
            "notice",
            _Shape(
                {
                    "owner_waiting": _is_bool,
                    "foreground_holds": _ID_LIST,
                    "generation": _is_natural,
                }
            ),
        ),
        "admission_grant": MessageContract("notice", _Shape({"job_id": _is_id})),
        # Worker to main: a reply settles its command and is not sequenced.
        "answer": MessageContract(
            "reply",
            _in_slot(
                _REPORTS_VERSION,
                {"pc_id": _is_id, "sdp": _is_sdp, "type": _one_of("answer")},
            ),
        ),
        "error": MessageContract(
            "reply", _Shape({"kind": _one_of(*_ERROR_KINDS)}, {"slot": _is_id})
        ),
        "attached": MessageContract(
            "reply", _in_slot(_REPORTS_VERSION, {"attached": _is_bool})
        ),
        "committed": MessageContract("reply", _in_slot(_REPORTS_VERSION)),
        "retired": MessageContract("reply", _in_slot(_REPORTS_VERSION)),
        "slot_state": MessageContract(
            "reply", _in_slot(_REPORTS_VERSION, {"state": _one_of(*_SLOT_STATES)})
        ),
        "stale": MessageContract(
            "reply", _in_slot(_REPORTS_VERSION, {"state": _one_of(*_SLOT_STATES)})
        ),
        "snapshot": MessageContract(
            "reply",
            _Shape({"as_of_seq": _is_natural, "slots": _list_of(_SLOT_SNAPSHOT)}),
        ),
        # The prefix ack: `promote_grant`, `finalize_*` and the commands that
        # have a deadline and no reply of their own. `held`, `loaded` and `digest`
        # are what a `test_seam` release, `modules` or `digest` report has to say.
        "accepted": MessageContract(
            "reply",
            _Shape(
                {},
                {
                    "slot": _is_id,
                    "v": _is_natural,
                    "held": _ID_LIST,
                    "loaded": _is_bool,
                    "digest": _is_id,
                },
            ),
        ),
        # Worker to main: an event is sequenced.
        # Answers `commit` when its body fails (R1): a grant's failure answers nothing.
        "promote_failed": MessageContract(
            "event",
            _in_slot(_REPORTS_VERSION, {"g": _is_natural}, {"error_type": _is_id}),
            answers=True,
        ),
        "session_bound": MessageContract(
            "event",
            _in_slot(
                _REPORTS_VERSION,
                {
                    "session_id": _is_id,
                    "persisted": _is_bool,
                    "persona": _nullable(_is_id),
                },
            ),
        ),
        "pipeline_ended": MessageContract("event", _in_slot(_REPORTS_VERSION)),
        "answer_shown": MessageContract(
            "event", _in_slot(_REPORTS_VERSION, {"landing_id": _is_landing_id})
        ),
        # Said on a stream with nothing else to say, so a frame lost last shows a gap.
        "pulse": MessageContract("event", _Shape({})),
        "activity": MessageContract(
            "event",
            _in_slot(_REPORTS_VERSION, {"kind": _is_id}, {"turn_id": _is_id}),
        ),
        "hold_acquire": MessageContract(
            "event",
            _in_slot(
                _REPORTS_VERSION,
                {"hold_id": _is_id, "kind": _is_id, "ttl_ms": _is_natural},
            ),
        ),
        # Worker to main: an obligation waits in its slot's outbox until acked (LD21).
        # These four oblige main as surely as a landing does (R28): lost, a connect
        # or a build is reaped, a closing stays pinned, and a job waits for good.
        "peer_connected": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"pc_id": _is_id})
        ),
        "built": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"g": _is_natural})
        ),
        "finalize_done": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"outcome": _is_id})
        ),
        "admission_request": MessageContract(
            "obligation",
            _in_slot(_REPORTS_VERSION, {"job_id": _is_id, "kind": _is_id}),
        ),
        "answer_landed": MessageContract(
            "obligation",
            _in_slot(
                _REPORTS_VERSION,
                {
                    "session_id": _is_id,
                    "landing_id": _is_landing_id,
                    "sequence": _is_natural,
                    "assistant_turn_ids": _INT_LIST,
                    "client_turn_ids": _ID_LIST,
                },
                {"provisional": _is_bool, "presentation_age_ms": _is_natural},
            ),
        ),
        "finalize_request": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"session_id": _is_id})
        ),
        "intake_dispatched": MessageContract(
            "obligation",
            _in_slot(_REPORTS_VERSION, {"session_id": _is_id, "turn_ids": _ID_LIST}),
        ),
        "intake_foreign": MessageContract(
            "obligation",
            _in_slot(_REPORTS_VERSION, {"owner_session_id": _is_id, "turn_id": _is_id}),
        ),
        "intake_unowned": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"session_id": _is_id})
        ),
        "peer_terminal": MessageContract(
            "obligation",
            _in_slot(_REPORTS_VERSION, {"state": _is_id, "quiet": _is_bool}),
        ),
        "owner_left_applied": MessageContract(
            "obligation",
            _in_slot(
                _REPORTS_VERSION,
                {"outcome": _one_of(*_OWNER_LEFT_OUTCOMES), "quiet": _is_bool},
            ),
            answers=True,
        ),
        "departure_started": MessageContract(
            "obligation",
            _in_slot(_REPORTS_VERSION, {"cause": _is_id, "quiet": _is_bool}),
            answers=True,
        ),
        "departure_complete": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"outcome": _is_id})
        ),
        "hold_release": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"hold_id": _is_id})
        ),
        "admission_release": MessageContract(
            "obligation", _in_slot(_REPORTS_VERSION, {"job_id": _is_id})
        ),
    }
)

_ENVELOPE_FIELDS: Final = frozenset(
    {
        "v",
        "type",
        "boot_id",
        "account_id",
        "worker_index",
        "incarnation",
        "body",
        "payload_bytes",
    }
)
#: What each kind adds to the envelope. A notice is answered by nothing, so it
#: has no request to name and no deadline to keep.
_ADDED_BY_KIND: Final[Mapping[MessageKind, frozenset[str]]] = {
    "command": frozenset({"request_id", "deadline_ms", "trace"}),
    "notice": frozenset(),
    "reply": frozenset({"request_id"}),
    "event": frozenset({"seq"}),
    "obligation": frozenset({"seq", "event_id"}),
}


@dataclass(frozen=True, slots=True)
class ControlEnvelope:
    """Who a control message is between: one incarnation of one worker, one boot."""

    boot_id: str
    worker_index: int
    incarnation: str

    def stamped(
        self,
        message_type: str,
        *,
        account_id: str | None,
        body: Mapping[str, object],
        **additions: object,
    ) -> dict[str, object]:
        """A complete message; a worker-wide one has no account to name."""
        return {
            "v": PROTOCOL_VERSION,
            "type": message_type,
            "boot_id": self.boot_id,
            "account_id": account_id,
            "worker_index": self.worker_index,
            "incarnation": self.incarnation,
            "body": dict(body),
            **additions,
        }


def _validate_kind_additions(
    header: Mapping[str, object], contract: MessageContract
) -> None:
    request_id = header.get("request_id")
    if ("request_id" in header) and not _is_id(request_id):
        raise _invalid("request_id must be a non-empty bounded string")
    if contract.kind == "command":
        deadline = header["deadline_ms"]
        if not _is_natural(deadline) or not 0 < cast(int, deadline) <= _MAX_DEADLINE_MS:
            raise _invalid("deadline_ms must be positive and bounded")
        if not _nullable(_is_id)(header["trace"]):
            raise _invalid("trace must be null or a bounded string")
    if "seq" in header and not _is_natural(header["seq"]):
        raise _invalid("seq must be a non-negative integer")
    if "event_id" in header:
        event_id = header["event_id"]
        if (
            not _is_event_id(event_id)
            or cast(list[object], event_id)[0] != header["incarnation"]
        ):
            raise _invalid("event_id must be this incarnation's")


def _validate_control(header: Mapping[str, object], worker_count: int) -> None:
    message_type = header.get("type")
    contract = CATALOGUE.get(message_type) if isinstance(message_type, str) else None
    if contract is None:
        raise _invalid("message type is not supported")
    expected = _ENVELOPE_FIELDS | _ADDED_BY_KIND[contract.kind]
    keys = frozenset(header) - ({"request_id"} if contract.answers else frozenset())
    if keys != expected:
        raise _invalid("message fields do not match the contract")
    version = header["v"]
    if not _is_natural(version) or version != PROTOCOL_VERSION:
        raise _invalid("v must be this protocol's version")
    if not _is_instance_id(header["boot_id"]):
        raise _invalid("boot_id must be a hexadecimal UUID")
    if not _is_instance_id(header["incarnation"]):
        raise _invalid("incarnation must be a hexadecimal UUID")
    index = header["worker_index"]
    if not _is_natural(index) or not 1 <= cast(int, index) <= worker_count:
        raise _invalid("worker_index must identify a configured worker")
    account = header["account_id"]
    if not _nullable(_is_id)(account):
        raise _invalid("account_id must be null or a bounded string")
    _validate_kind_additions(header, contract)
    body = header["body"]
    if not isinstance(body, dict):
        raise _invalid("body must be an object")
    fields = cast(dict[str, object], body)
    if not contract.body.keys_match(fields):
        raise _invalid("message fields do not match the contract")
    for name, value in fields.items():
        if not contract.body.value_of(name)(value):
            raise _invalid(f"{name} is outside the contract")
    if message_type == "answer_landed" and "presentation_age_ms" in fields and fields.get("provisional") is not True:
        raise _invalid("presentation_age_ms requires provisional true")
    if "slot" in fields and account is None:
        raise _invalid("account_id must name a slot's owner")


def validate_message(
    header: Mapping[str, object], payload: bytes, *, worker_count: int
) -> None:
    """Validate `hello` or a control message for a pool of `worker_count`."""
    if payload or header.get("payload_bytes") != 0:
        raise _invalid("a worker message does not carry a binary payload")
    if header.get("type") != "hello":
        _validate_control(header, worker_count)
        return
    # A question may name itself; its answer then carries the same name, so one
    # that arrives after its question was given up on is nobody else's.
    if set(header) - {"id"} == {"type", "payload_bytes"}:
        if "id" in header and not _is_id(header["id"]):
            raise _invalid("id must be a non-empty bounded string")
        return
    _validate_answer(header, worker_count)


def validator_for(worker_count: int) -> MessageValidator:
    """The shared framing's validator for a pool of `worker_count` workers."""
    if worker_count < 1:
        raise ValueError("a worker pool has at least one worker")

    def validate(header: Mapping[str, object], payload: bytes) -> None:
        validate_message(header, payload, worker_count=worker_count)

    return validate


def encode_frame(
    header: Mapping[str, object], payload: bytes = b"", *, worker_count: int
) -> bytes:
    """Encode one worker frame within the shared size bounds."""
    return encode_shared_frame(header, payload, validator=validator_for(worker_count))


async def read_frame(reader: asyncio.StreamReader, *, worker_count: int) -> Frame:
    """Read one worker frame within the shared size bounds."""
    return await read_shared_frame(reader, validator=validator_for(worker_count))


async def write_frame(
    writer: asyncio.StreamWriter,
    header: Mapping[str, object],
    payload: bytes = b"",
    *,
    worker_count: int,
) -> None:
    """Write one worker frame, applying stream backpressure."""
    await write_shared_frame(
        writer, header, payload, validator=validator_for(worker_count)
    )
