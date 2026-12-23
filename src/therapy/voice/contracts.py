"""Owned signaling values and failures at the voice-framework boundary."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from therapy.voice.fence import DEFAULT_ACCOUNT_ID

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
type OfferType = Literal["offer"]
type AnswerType = Literal["answer"]

# An ICE candidate line is one short SDP attribute — a handful of tokens and an
# address. These bounds are not tuning: they are what stops an endpoint that
# accepts unauthenticated bodies from being handed a megabyte to parse.
_MAX_CANDIDATE_CHARS = 512
_MAX_MID_CHARS = 64
_MAX_MLINE_INDEX = 255
MAX_OFFER_CLIENT_ID_CHARS = 64
OFFER_CLIENT_ID_PATTERN = r"^[A-Za-z0-9-]+$"


class VoiceGatewayError(Exception):
    """Base failure raised through the owned voice gateway contract."""


class InvalidOffer(VoiceGatewayError):
    """The client supplied an invalid WebRTC signaling envelope."""


class InvalidCandidate(VoiceGatewayError):
    """The client supplied an ICE candidate the transport cannot accept."""


class ConnectionConflict(VoiceGatewayError):
    """The offer conflicts with the active peer or conversation lifecycle."""


class VoiceUnavailable(VoiceGatewayError):
    """The voice runtime cannot safely accept or maintain the connection."""


class VoiceWarming(VoiceUnavailable):
    """No worker can take a conversation yet; the client retries (C2 §4 rule 5)."""


class VoiceFull(VoiceWarming):
    """Every conversation place is taken: messages are answered, and a place comes free."""


@dataclass(frozen=True, slots=True)
class OfferOrderingToken:
    """Page-scoped order attached to one browser connection attempt.

    `shows_ack` is what the page declared of itself with the attempt: that it acks
    each answer it proves it showed (`answer_shown`, C2 §5.4, §7 item 3).
    """

    client_id: str
    sequence: int
    shows_ack: bool = False

    def __post_init__(self) -> None:
        _check_client_id(self.client_id)
        _check_sequence(self.sequence)
        if not isinstance(_runtime_value(self.shows_ack), bool):
            raise ValueError("shows_ack must be a boolean")


@dataclass(frozen=True, slots=True)
class PageRef:
    """The page a hang-up comes from (C2 §5.1): the id its offers carry.

    An owner-left names how far the page's attempts had got (`sequence`), so it
    reaches those attempts and no later one; a plain hang-up names the page only,
    as a cross-check of the peer it names.
    """

    client_id: str
    sequence: int | None = None

    def __post_init__(self) -> None:
        _check_client_id(self.client_id)
        if self.sequence is not None:
            _check_sequence(self.sequence)


def _check_client_id(value: object) -> None:
    client_id = _runtime_value(value)
    if (
        not isinstance(client_id, str)
        or len(client_id) > MAX_OFFER_CLIENT_ID_CHARS
        or re.fullmatch(r"[A-Za-z0-9-]+", client_id) is None
    ):
        raise ValueError("client_id must contain 1..64 letters, digits, or hyphens")


def _check_sequence(value: object) -> None:
    sequence = _runtime_value(value)
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError("sequence must be a non-negative integer")


def _is_json_value(value: object) -> bool:
    """Return whether a value is representable by the owned JSON type."""
    if value is None or isinstance(value, bool | int | float | str):
        return True
    if isinstance(value, list):
        return all(_is_json_value(item) for item in cast(list[object], value))
    if isinstance(value, dict):
        raw_mapping = cast(dict[object, object], value)
        if not all(isinstance(key, str) for key in raw_mapping):
            return False
        json_object = cast(dict[str, object], value)
        return all(_is_json_value(item) for item in json_object.values())
    return False


def _runtime_value(value: object) -> object:
    """Prevent static field types from bypassing runtime boundary checks."""
    return value


@dataclass(frozen=True, slots=True)
class WebRTCOffer:
    """Framework-independent WebRTC offer accepted by TheraPy's HTTP API."""

    sdp: str
    type: OfferType
    pc_id: str | None = None
    restart_pc: bool = False
    request_data: JsonValue = None

    def __post_init__(self) -> None:
        sdp = _runtime_value(self.sdp)
        pc_id = _runtime_value(self.pc_id)
        restart_pc = _runtime_value(self.restart_pc)
        if not isinstance(sdp, str) or not sdp:
            raise InvalidOffer("sdp must be a non-empty string")
        if self.type != "offer":
            raise InvalidOffer("type must be 'offer'")
        if pc_id is not None and (
            not isinstance(pc_id, str) or not pc_id or len(pc_id) > 256
        ):
            raise InvalidOffer(
                "pc_id must be a non-empty string of at most 256 characters"
            )
        if not isinstance(restart_pc, bool):
            raise InvalidOffer("restart_pc must be a boolean")
        if not _is_json_value(self.request_data):
            raise InvalidOffer("request_data must contain only JSON values")

    @classmethod
    def from_payload(cls, payload: object) -> "WebRTCOffer":
        """Validate an untrusted JSON value and build an owned offer."""
        if not isinstance(payload, dict):
            raise InvalidOffer("request body must be a JSON object")
        raw_payload = cast(dict[object, object], payload)
        if not all(isinstance(key, str) for key in raw_payload):
            raise InvalidOffer("offer field names must be strings")
        data = cast(dict[str, object], payload)
        allowed = {"sdp", "type", "pc_id", "restart_pc", "request_data", "requestData"}
        unknown = sorted(key for key in data if key not in allowed)
        if unknown:
            raise InvalidOffer(f"unsupported offer fields: {', '.join(unknown)}")
        if "request_data" in data and "requestData" in data:
            raise InvalidOffer("provide only one of request_data or requestData")

        sdp = data.get("sdp")
        offer_type = data.get("type")
        pc_id = data.get("pc_id")
        restart_pc = data.get("restart_pc", False)
        if not isinstance(sdp, str):
            raise InvalidOffer("sdp must be a string")
        if offer_type != "offer":
            raise InvalidOffer("type must be 'offer'")
        if pc_id is not None and not isinstance(pc_id, str):
            raise InvalidOffer("pc_id must be a string or null")
        if not isinstance(restart_pc, bool):
            raise InvalidOffer("restart_pc must be a boolean")

        request_data = data.get("request_data", data.get("requestData"))
        if not _is_json_value(request_data):
            raise InvalidOffer("request_data must contain only JSON values")
        return cls(
            sdp=sdp,
            type="offer",
            pc_id=pc_id,
            restart_pc=restart_pc,
            request_data=cast(JsonValue, request_data),
        )


@dataclass(frozen=True, slots=True)
class WebRTCIceCandidate:
    """One ICE candidate trickled in after the offer, not folded into its SDP.

    The offer used to be held back until a relay candidate had been gathered,
    because the description posted then carries every candidate and needs no
    second channel. What that costs is not time — that claim was measured and
    refuted — but candidates: the posted SDP is then the only description the
    server ever sees, so the moment of posting is a permanent choice between
    how early it goes and how much of the transport it describes, and every
    candidate gathered after it is lost along with the end-of-candidates marker
    that says the set is complete. Sending them afterwards, over the endpoint
    that names the peer they belong to, removes the trade rather than picking a
    side.

    `sdp_mid` and `sdp_mline_index` are the browser's own field names for where
    in the description a candidate belongs. At least one must be present:
    aiortc refuses a candidate that identifies no media line, and refusing it
    here makes that the client's error rather than a server fault.
    """

    candidate: str
    sdp_mid: str | None = None
    sdp_mline_index: int | None = None

    def __post_init__(self) -> None:
        candidate = _runtime_value(self.candidate)
        sdp_mid = _runtime_value(self.sdp_mid)
        sdp_mline_index = _runtime_value(self.sdp_mline_index)
        if not isinstance(candidate, str) or not candidate:
            raise InvalidCandidate("candidate must be a non-empty string")
        if len(candidate) > _MAX_CANDIDATE_CHARS:
            raise InvalidCandidate(
                f"candidate must be at most {_MAX_CANDIDATE_CHARS} characters"
            )
        if sdp_mid is not None and (
            not isinstance(sdp_mid, str) or not sdp_mid or len(sdp_mid) > _MAX_MID_CHARS
        ):
            raise InvalidCandidate(
                f"sdpMid must be a non-empty string of at most {_MAX_MID_CHARS} "
                "characters, or null"
            )
        # `bool` is an `int`, and `True` would index media line 1 in silence.
        if sdp_mline_index is not None and (
            isinstance(sdp_mline_index, bool)
            or not isinstance(sdp_mline_index, int)
            or not 0 <= sdp_mline_index <= _MAX_MLINE_INDEX
        ):
            raise InvalidCandidate(
                f"sdpMLineIndex must be an integer in 0..{_MAX_MLINE_INDEX}, or null"
            )
        if sdp_mid is None and sdp_mline_index is None:
            raise InvalidCandidate("candidate must carry sdpMid or sdpMLineIndex")

    @classmethod
    def from_payload(cls, payload: object) -> "WebRTCIceCandidate":
        """Validate an untrusted JSON value and build an owned candidate."""
        if not isinstance(payload, dict):
            raise InvalidCandidate("request body must be a JSON object")
        raw_payload = cast(dict[object, object], payload)
        if not all(isinstance(key, str) for key in raw_payload):
            raise InvalidCandidate("candidate field names must be strings")
        data = cast(dict[str, object], payload)
        # The wire names are the browser's, because the body is
        # `RTCIceCandidate.toJSON()` and inventing a second spelling for it
        # would only give the two ends something to disagree about.
        # `usernameFragment` rides along in that serialization and is accepted
        # and dropped rather than refused: the ufrag that decides anything is
        # the one in the offer's SDP, the vendor's candidate parser has nowhere
        # to put this one, and 422-ing the browser's own output would be a
        # rejection of the format we asked for.
        allowed = {"candidate", "sdpMid", "sdpMLineIndex", "usernameFragment"}
        unknown = sorted(key for key in data if key not in allowed)
        if unknown:
            raise InvalidCandidate(
                f"unsupported candidate fields: {', '.join(unknown)}"
            )

        candidate = data.get("candidate")
        sdp_mid = data.get("sdpMid")
        sdp_mline_index = data.get("sdpMLineIndex")
        if not isinstance(candidate, str):
            raise InvalidCandidate("candidate must be a string")
        if sdp_mid is not None and not isinstance(sdp_mid, str):
            raise InvalidCandidate("sdpMid must be a string or null")
        if sdp_mline_index is not None and (
            isinstance(sdp_mline_index, bool) or not isinstance(sdp_mline_index, int)
        ):
            raise InvalidCandidate("sdpMLineIndex must be an integer or null")
        return cls(
            candidate=candidate,
            sdp_mid=sdp_mid,
            sdp_mline_index=sdp_mline_index,
        )


@dataclass(frozen=True, slots=True)
class WebRTCAnswer:
    """Framework-independent WebRTC answer returned by the voice gateway."""

    sdp: str
    type: AnswerType
    pc_id: str

    def __post_init__(self) -> None:
        sdp = _runtime_value(self.sdp)
        pc_id = _runtime_value(self.pc_id)
        if (
            not isinstance(sdp, str)
            or not sdp
            or self.type != "answer"
            or not isinstance(pc_id, str)
            or not pc_id
        ):
            raise VoiceUnavailable("voice runtime returned an invalid WebRTC answer")

    def as_payload(self) -> dict[str, str]:
        """Return the stable public signaling response fields."""
        return {"sdp": self.sdp, "type": self.type, "pc_id": self.pc_id}


@dataclass(frozen=True, slots=True)
class SessionTarget:
    """Resolved conversation that a negotiated voice pipeline must join."""

    session_id: str | None
    new_session: bool
    # The character this conversation is answered as, already resolved: the
    # stored persona on resume, the client's pick on a fresh session, or None
    # when a client offered none (the pipeline then falls back to the default).
    persona: str | None = None
    # Opaque single-use authority captured only from a live ephemeral lease.
    # The pipeline presents it if this id is still absent at startup.
    materialization_capability: object | None = None
    # Sessions this account holds that have no row yet, and the persona each was
    # opened with: a resent turn can make any of them real from another process.
    session_personas: Mapping[str, str | None] = field(
        default_factory=dict[str, "str | None"], hash=False
    )
    account_id: str = DEFAULT_ACCOUNT_ID
    sign_in: str | None = None
    crisis_country: str | None = None
    # The account's own data root; None is the owner's.
    data_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.account_id != DEFAULT_ACCOUNT_ID and self.data_dir is None:
            raise ValueError("an invited account's voice needs its own data root")
        session_id = _runtime_value(self.session_id)
        new_session = _runtime_value(self.new_session)
        persona = _runtime_value(self.persona)
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id
        ):
            raise ValueError("session_id must be a non-empty string or None")
        if not isinstance(new_session, bool):
            raise ValueError("new_session must be a boolean")
        if persona is not None and (not isinstance(persona, str) or not persona):
            raise ValueError("persona must be a non-empty string or None")
        if self.new_session != (self.session_id is None):
            raise ValueError(
                "new_session must be true exactly when session_id is absent"
            )
        if self.materialization_capability is not None and self.session_id is None:
            raise ValueError("a materialization capability requires a session_id")


@dataclass(frozen=True, slots=True)
class EphemeralSession:
    """A session held somewhere with no row yet, and may be resumed as it is (G3).

    Handed back in `SessionTarget.materialization_capability`: whoever hosts the
    resume decides what authority it stands for.
    """

    persona: str | None


@dataclass(frozen=True, slots=True)
class LaneCounts:
    """What one conversation host holds right now, as readiness reports it.

    `held` while a promoted conversation is live there; `attempts` counts peers
    answered but not yet promoted; `departures` counts conversations finishing
    accepted work after their owner left. A host is quiescent when it is free
    with zero of both.
    """

    held: bool
    attempts: int
    departures: int

    @property
    def quiescent(self) -> bool:
        """Free, with no attempt and no departure."""
        return not self.held and self.attempts == 0 and self.departures == 0

    def as_readiness(self) -> dict[str, object]:
        """The bounded `/ready` entry: an enum and two counts, no identifiers."""
        return {
            "lane": "held" if self.held else "free",
            "attempts": self.attempts,
            "departures": self.departures,
        }


@dataclass(frozen=True, slots=True)
class HostLanes:
    """One conversation worker's lanes, by its slot in the pool."""

    index: int
    lanes: LaneCounts

    def as_readiness(self) -> dict[str, object]:
        """The bounded `/ready` entry: a kind, a slot number, and the lanes."""
        return {"host": "worker", "index": self.index, **self.lanes.as_readiness()}
