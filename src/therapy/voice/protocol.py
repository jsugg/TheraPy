"""Data-channel message payloads shared by the pipeline and its clients.

Framework-free: the Pipecat adapter wraps these dicts in transport frames, the PWA
and test clients parse them as JSON. Keeping the shapes here (with tests)
is what keeps the client and server from drifting apart.
"""

from collections.abc import Mapping, Sequence
from typing import Final, Literal, NotRequired, TypedDict, cast

from therapy.dialogue.persona import persona_for
from therapy.dialogue.register import AvatarRegisterState, Register, register_profile
from therapy.voice import stream_ingest

type PresenceState = Literal["listening", "thinking", "speaking"]
type TurnState = Literal["received", "transcribing", "answering", "failed"]


class ControlReadyMessage(TypedDict):
    """The server can carry control messages on this data channel."""

    type: Literal["control_ready"]


class PresenceMessage(TypedDict):
    """Authoritative server-observed companion state."""

    type: Literal["presence"]
    state: PresenceState


class AvatarRegisterMessage(TypedDict):
    type: Literal["register"]
    register: Register
    avatar_state: AvatarRegisterState


def register_message(register: Register) -> AvatarRegisterMessage:
    """Visual register is separate from presence and the selected avatar skin."""
    return {
        "type": "register",
        "register": register,
        "avatar_state": register_profile(register).avatar_state,
    }


class SessionTurnMessage(TypedDict):
    """One transcript turn sent over the data channel."""

    role: str
    text: str
    language: str
    modality: str
    id: NotRequired[int]
    session_id: NotRequired[str]
    has_audio: NotRequired[bool]
    peaks: NotRequired[str | None]
    audio_duration_ms: NotRequired[int]
    client_turn_id: NotRequired[str]
    retry_user_turn_id: NotRequired[int]
    covered_by_reply: NotRequired[int]
    presentation_seq: NotRequired[int]


#: Released voice audio may come over POST /api/sessions/{id}/voice-turns/{turn_id}.
VOICE_TURN_UPLOAD: Final = "voice_turn_upload_v1"
#: Long latched recordings may stage segments and stitch via /voice-segments/.
VOICE_SEGMENT_UPLOAD: Final = "voice_segment_upload_v1"


class SessionStateMessage(TypedDict):
    """Server-truth transcript state sent after client readiness."""

    type: Literal["session"]
    session_id: str
    resumed: bool
    persona: str
    turns: list[SessionTurnMessage]
    voice_intakes: list[dict[str, object]]
    owner_generation: NotRequired[str]
    publication_watermark: NotRequired[int]
    capabilities: list[str]


# Presence states the *server* can actually witness (phase C). The pipeline
# knows these exactly — VAD opens/closes the user turn and the transport
# reports the bot's audio — so it pushes them as authoritative. offline,
# connecting and mic-off stay client-owned: they are connection- and
# local-mute facts the server never sees.
PRESENCE_STATES = frozenset({"listening", "thinking", "speaking"})


def control_ready_message() -> ControlReadyMessage:
    """Announce that the server-side control channel is open and writable."""
    return {"type": "control_ready"}


def presence_message(state: str) -> PresenceMessage:
    """Authoritative companion presence, pushed as the machine changes state.

    The client can *infer* presence (companion.js observers), but the pipeline
    knows it exactly — above all 'thinking', the user-stopped→reply gap the
    client could only guess at. A dropped message self-heals (the next
    transition re-sends) and the client falls back to inference if none ever
    arrive, so this only ever refines the existing behaviour.
    """
    if state not in PRESENCE_STATES:
        raise ValueError(f"Not a server-emittable presence state: {state!r}")
    return {"type": "presence", "state": cast(PresenceState, state)}


# Only what the client cannot witness for itself. Capture and dispatch are
# facts it already holds; these three are the gap it has no way to see into,
# plus the terminal one it must be told about rather than infer from silence.
TURN_STATES = frozenset({"received", "transcribing", "answering", "failed"})


class TurnMessage(TypedDict):
    """Where one turn has got to, addressed to the connection that made it."""

    type: Literal["turn"]
    pc_id: str
    state: TurnState
    reason: str | None


def turn_message(pc_id: str, state: str, reason: str | None = None) -> TurnMessage:
    """A turn's progress, so waiting is distinguishable from being dropped.

    Addressed to a peer because a reconnect must not let a dead conversation
    narrate the live one. A failure carries a reason: "something went wrong" is
    what the app said before this existed, and it left nothing to act on.
    """
    if state not in TURN_STATES:
        raise ValueError(f"Not a server-emittable turn state: {state!r}")
    if state == "failed" and not reason:
        raise ValueError("A failed turn must say why")
    return {
        "type": "turn",
        "pc_id": pc_id,
        "state": cast(TurnState, state),
        "reason": reason,
    }


def _required_turn_text(turn: Mapping[str, object], key: str) -> str:
    value = turn.get(key)
    if not isinstance(value, str):
        raise TypeError(f"session turn {key} must be text")
    return value


def _session_turn_message(turn: Mapping[str, object]) -> SessionTurnMessage:
    """Expose stored playback identity without leaking the archive path."""
    message = SessionTurnMessage(
        role=_required_turn_text(turn, "role"),
        text=_required_turn_text(turn, "text"),
        language=_required_turn_text(turn, "language"),
        modality=_required_turn_text(turn, "modality"),
    )
    turn_id = turn.get("id")
    session_id = turn.get("session_id")
    stored_id = isinstance(turn_id, int) and not isinstance(turn_id, bool)
    stored_session = isinstance(session_id, str) and bool(session_id)
    if stored_id:
        message["id"] = cast(int, turn_id)
    if stored_session:
        message["session_id"] = cast(str, session_id)
    if stored_id and stored_session:
        message["has_audio"] = bool(turn.get("audio_path"))
        peaks = turn.get("peaks")
        message["peaks"] = peaks if isinstance(peaks, str) and peaks else None
        duration = turn.get("audio_duration_ms")
        if message["has_audio"] and type(duration) is int:
            message["audio_duration_ms"] = duration
    client_turn_id = turn.get("client_turn_id")
    if isinstance(client_turn_id, str) and client_turn_id:
        message["client_turn_id"] = client_turn_id
    retry_user_turn_id = turn.get("retry_user_turn_id")
    if type(retry_user_turn_id) is int and retry_user_turn_id > 0:
        message["retry_user_turn_id"] = retry_user_turn_id
    covered_by_reply = turn.get("covered_by_reply")
    if type(covered_by_reply) is int and covered_by_reply > 0:
        message["covered_by_reply"] = covered_by_reply
    position = turn.get("presentation_seq")
    if type(position) is int:
        message["presentation_seq"] = position
    return message


SESSION_STATE_LIMIT = 40


def session_state_message(
    session_id: str,
    resumed: bool,
    turns: Sequence[Mapping[str, object]],
    persona: str | None = None,
    limit: int = SESSION_STATE_LIMIT,
    voice_intakes: Sequence[Mapping[str, object]] = (),
    *,
    owner_generation: str | None = None,
    publication_watermark: int | None = None,
    first_turn_stream: bool = False,
) -> SessionStateMessage:
    """The server-truth chat state, sent when a client reports ready.

    The client replaces its rendered conversation with these turns, so a
    reconnect (or a page reload mid-session) shows the resumed transcript
    instead of an empty pane. Capped to the latest turns: the full
    record stays in the transcript browser. The persona names the character
    the transcript was spoken by, resolved the same way the pipeline resolves
    it, so the client renders each turn as that identity and not the pick it
    happens to hold now.
    """
    state: SessionStateMessage = {
        "type": "session",
        "session_id": session_id,
        "resumed": resumed and bool(turns),
        "persona": persona_for(persona).id,
        "turns": [
            _session_turn_message(turn) for turn in turns[-limit:] if turn.get("text")
        ],
        "voice_intakes": [dict(intake) for intake in voice_intakes[-limit:]],
        "capabilities": [*stream_ingest.advertised(), VOICE_TURN_UPLOAD, VOICE_SEGMENT_UPLOAD],
    }
    if first_turn_stream and "voice_stream_v2" in state["capabilities"]:
        state["capabilities"].append("voice_stream_v2_first_turn")
    if owner_generation is not None:
        state["owner_generation"] = owner_generation
    if publication_watermark is not None:
        state["publication_watermark"] = publication_watermark
    return state
