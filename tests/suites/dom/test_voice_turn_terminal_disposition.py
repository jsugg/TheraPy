"""Every completed voice message must end visibly and release its recording.

The reliable outbox is allowed to hold PCM only while the server has not
answered for that turn. Acceptance means the words were stored; rejection
means no words arrived to store. Both are terminal, but rejection must leave a
plain-language note so the owner knows to speak again rather than mistaking
silence for a connection failure. Neither outcome may retain or resend audio.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import cast
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    WORKLET_ONLY,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    RATE,
    assert_whole_ramp,
    open_ramp_microphone,
    play,
)
from tests.suites.dom.render_relay import RENDER_RELAY, frame_turn_input
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RATES,
    assert_scheduled_render_pcm,
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)
from tests.suites.dom.voice_storage_observer import (
    stored_voice_turns,
    wait_for_storage_count,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

PENDING_BUBBLES = ".msg[data-voice-pending]"
VOICE_MESSAGE_UNHEARD = "Voice message — I could not make out any words."
VOICE_MESSAGE_TRANSCRIBING = "Voice message — received, transcribing."
VOICE_MESSAGE_STILL_PROCESSING = "Voice message — safely received and still processing."
VOICE_MESSAGE_NOT_ANSWERED = (
    "Voice message — this one reached me, but I couldn't answer it."
)
VOICE_REPLY_AUDIO_FAILED = (
    "Reply audio could not be created. The written reply is still available."
)
VOICE_MESSAGE_TOO_LONG = (
    "Voice message — that ran longer than I can take in at once. "
    "Could you say it again, a little shorter?"
)
VOICE_MESSAGE_UNSUPPORTED_RATE = (
    "Voice message — that was recorded in a way I cannot play back. "
    "Could you try again?"
)
VOICE_MESSAGE_INCOMPLETE = (
    "Voice message — only part of that reached me. Could you say it again?"
)


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can carry a voice turn."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _begin_turn(app: AppHarness) -> None:
    """Open a turn through the event the voice dock emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )""",
    )


def _end_turn(app: AppHarness) -> None:
    """Close a turn through the event the voice dock emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent(
                "therapy:voice-end",
                { detail: { cancelled: false } },
            ),
        )""",
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """Return the reliable voice messages on the current channel, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _wait_for_phase(app: AppHarness, phase: str) -> None:
    """Wait until the current channel carries one requested turn phase."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
        timeout=3000,
    )


def _capture_turn(app: AppHarness, *, session_id: str | None = None) -> str:
    """Capture one complete turn and return the id of the held recording."""
    if session_id is not None:
        app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": session_id}
    _live(app)
    observe_native_capture(app)
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)
    app.page.wait_for_timeout(400)
    _end_turn(app)
    _wait_for_phase(app, "end")
    messages = _audio_turns(app)
    turn_ids = {message.get("turn_id") for message in messages}
    assert len(turn_ids) == 1, (
        "my one voice message was sent under ids the server cannot settle"
    )
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str), (
        "my held voice message had no id for the server to settle"
    )
    assert turn_id, "my held voice message had no id for the server to settle"
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in messages
    ), "my captured voice message carried no recorded audio"
    return turn_id


def _reject_turn(app: AppHarness, turn_id: str) -> None:
    """Answer one held recording as a completed turn with no recognized words."""
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "rejected",
            "reason": "unheard",
        },
    )


def _replace_channel(app: AppHarness) -> None:
    """Let recovery replace the current channel with a newly opened one."""
    peer_count = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=peer_count,
        timeout=8000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def test_a_rejected_turn_stops_being_held_and_says_so(
    app: AppHarness,
) -> None:
    """The point: a terminal rejection frees my recording and tells me to retry."""
    app.show_debug_notices()
    turn_id = _capture_turn(app)

    _reject_turn(app, turn_id)

    assert app.page.locator(PENDING_BUBBLES).count() == 0, (
        "my rejected voice message still looked as though it was waiting"
    )
    note = app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD)
    assert note.count() == 1, (
        "my rejected voice message disappeared without saying its words were unheard"
    )
    assert note.is_visible(), (
        "my rejected voice message disappeared without saying its words were unheard"
    )
    assert note.get_attribute("data-voice-unheard") == "true", (
        "a note about my unheard message was dressed as a message I had sent"
    )
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "my rejected voice message remained held in the live outbox"
    )


def test_durable_acceptance_releases_audio_but_keeps_a_transcribing_placeholder(
    app: AppHarness,
) -> None:
    """Accepted server ownership drops PCM without inventing a transcript."""
    turn_id = _capture_turn(app, session_id="session-durable")
    wait_for_storage_count(app, 1)

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )

    wait_for_storage_count(app, 0)
    assert stored_voice_turns(app) == []
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0
    placeholder = app.page.locator(".msg", has_text=VOICE_MESSAGE_TRANSCRIBING)
    assert placeholder.count() == 1, (
        "durable acceptance erased the message identity before transcription"
    )
    assert placeholder.get_attribute("data-voice-pending") == "true"


@pytest.mark.fake_clock
def test_durable_acceptance_reaches_an_explicit_retryable_error_by_the_deadline(
    app: AppHarness,
) -> None:
    """AC-5 ends pending UI with a truthful error and a retry action."""
    turn_id = _capture_turn(app)

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "test-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )
    resolution_budget_ms = int(
        app.page.evaluate("() => AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS")
    )
    app.fast_forward((resolution_budget_ms + 1) / 1000)

    error = app.page.locator(".msg", has_text=VOICE_MESSAGE_NOT_ANSWERED)
    assert error.count() == 1
    assert error.get_attribute("data-voice-retryable") == "true"
    assert error.locator("button", has_text="Try again").count() == 1


@pytest.mark.fake_clock
def test_durable_acceptance_deadline_survives_a_hung_status_request(
    app: AppHarness,
) -> None:
    """A status fetch that never answers cannot extend AC-5 past 30 seconds."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.fast_forward(30.001)

    error = app.page.locator(".msg", has_text=VOICE_MESSAGE_NOT_ANSWERED)
    assert error.count() == 1
    assert error.get_attribute("data-voice-retryable") == "true"


def test_durable_acceptance_reconciles_an_undelivered_deadline_race(
    app: AppHarness,
) -> None:
    """Acceptance wins if its message races the deadline's failure repaint."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.page.evaluate(
        "(pendingId) => { noteAudioTurnReceived(pendingId); "
        "settleUndeliveredAudioTurn(pendingId); }",
        turn_id,
    )
    assert app.page.locator("[data-voice-undelivered]").count() == 1

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )

    assert app.page.locator("[data-voice-undelivered]").count() == 0
    assert app.page.locator(".msg", has_text=VOICE_MESSAGE_TRANSCRIBING).count() == 1
    assert app.turn["state"] != "failed"


def test_retryable_admission_keeps_pcm_and_exposes_the_storage_reason(
    app: AppHarness,
) -> None:
    """A storage refusal is actionable without discarding the recording."""
    turn_id = _capture_turn(app)

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "retryable",
            "reason": "storage_full",
        },
    )

    assert app.page.evaluate("(id) => audioTurnOutbox.has(id)", turn_id)
    assert app.page.locator("[data-voice-storage-full]").count() == 1
    retryable = app.page.locator("[data-voice-undelivered]")
    assert retryable.count() == 1
    assert retryable.locator("button", has_text="Try again").count() == 1


def test_a_post_acceptance_outcome_replaces_the_placeholder_without_an_outbox(
    app: AppHarness,
) -> None:
    """An unheard outcome remains renderable after durable acceptance freed PCM."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0

    app.receive(
        {
            "type": "audio_turn_outcome",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "unheard",
        },
    )

    assert app.page.locator(PENDING_BUBBLES).count() == 0
    note = app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD)
    assert note.count() == 1
    assert note.get_attribute("data-voice-unheard") == "true"
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0

    app.page.evaluate(
        """(turnId) => reconcileDurableVoiceIntakeHistory([{
            turn_id: turnId,
            session_id: "session-durable",
            status: "unheard",
            outcome: "unheard",
            revision: 2,
        }])""",
        turn_id,
    )
    assert note.count() == 1, "replaying one outcome created another failure note"


@pytest.mark.fake_clock
def test_history_restores_accepted_identity_with_its_resolution_deadline(
    app: AppHarness,
) -> None:
    """Server history recreates one accepted processing identity after rebuild."""
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")

    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [],
            "voice_intakes": [
                {
                    "turn_id": "history-turn",
                    "session_id": "session-durable",
                    "ordinal": 1,
                    "status": "processing",
                    "outcome": None,
                    "revision": 1,
                }
            ],
        }
    )

    placeholder = app.page.locator("[data-client-turn-id='history-turn']")
    assert placeholder.count() == 1
    assert placeholder.get_attribute("data-voice-pending") == "true"
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0

    app.page.evaluate(
        """() => { api = async () => ({
            turns: [],
            voice_intakes: [{
                turn_id: "history-turn",
                session_id: "session-durable",
                ordinal: 1,
                status: "processing",
                outcome: null,
                revision: 1,
                accepted_at: new Date().toISOString(),
            }],
        }); }"""
    )
    resolution_budget_ms = int(
        app.page.evaluate("() => AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS")
    )
    app.fast_forward((resolution_budget_ms + 1) / 1000)

    retryable = app.page.locator("[data-client-turn-id='history-turn']")
    assert retryable.get_attribute("data-voice-retryable") == "true"


def test_history_reconciliation_keeps_canonical_content_in_intake_order(
    app: AppHarness,
) -> None:
    """A missing earlier intake is inserted before later recognized words."""
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")

    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [
                {
                    "id": 2,
                    "session_id": "session-durable",
                    "client_turn_id": "second-turn",
                    "role": "user",
                    "modality": "voice",
                    "language": "en",
                    "text": "Second recognized message.",
                    "has_audio": True,
                    "peaks": None,
                },
                {
                    "id": 3,
                    "session_id": "session-durable",
                    "role": "assistant",
                    "modality": "voice",
                    "language": "en",
                    "text": "Second canonical answer.",
                    "has_audio": True,
                    "peaks": None,
                },
            ],
            "voice_intakes": [
                {
                    "turn_id": "first-turn",
                    "session_id": "session-durable",
                    "ordinal": 1,
                    "status": "failed",
                    "outcome": "failed",
                    "revision": 2,
                },
                {
                    "turn_id": "second-turn",
                    "session_id": "session-durable",
                    "ordinal": 2,
                    "status": "completed",
                    "outcome": None,
                    "revision": 2,
                },
            ],
        }
    )

    messages = app.page.locator(".msg")
    assert messages.count() == 3
    assert VOICE_MESSAGE_NOT_ANSWERED in messages.nth(0).inner_text()
    assert messages.nth(1).get_attribute("data-client-turn-id") == "second-turn"
    assert (
        messages.nth(1).get_attribute("data-transcript") == "Second recognized message."
    )
    assert (
        messages.nth(2).get_attribute("data-transcript") == "Second canonical answer."
    )


def test_recognized_processing_intake_does_not_recreate_a_placeholder(
    app: AppHarness,
) -> None:
    """Canonical recognition is the sole user projection while its reply continues."""
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")

    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [
                {
                    "id": 20,
                    "session_id": "session-durable",
                    "client_turn_id": "recognized-turn",
                    "role": "user",
                    "modality": "voice",
                    "language": "en",
                    "text": "These are the committed words.",
                    "has_audio": True,
                    "peaks": None,
                }
            ],
            "voice_intakes": [
                {
                    "turn_id": "recognized-turn",
                    "session_id": "session-durable",
                    "ordinal": 1,
                    "status": "processing",
                    "outcome": None,
                    "revision": 1,
                }
            ],
        }
    )

    identity = app.page.locator("[data-client-turn-id='recognized-turn']")
    assert identity.count() == 1
    assert identity.get_attribute("data-transcript") == "These are the committed words."
    assert identity.get_attribute("data-voice-pending") is None
    assert app.page.evaluate("() => pendingDurableAudioTurns.size") == 0


def test_permanent_reply_audio_failure_renders_one_honest_note(
    app: AppHarness,
) -> None:
    """A permanent synthesis failure is visible once without hiding reply text."""
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")
    payload: dict[str, object] = {
        "type": "session",
        "session_id": "session-durable",
        "resumed": True,
        "persona": "luna",
        "turns": [
            {
                "id": 30,
                "session_id": "session-durable",
                "client_turn_id": "audio-failed-turn",
                "role": "user",
                "modality": "voice",
                "language": "en",
                "text": "My committed question.",
                "has_audio": True,
                "peaks": None,
            },
            {
                "id": 31,
                "session_id": "session-durable",
                "role": "assistant",
                "modality": "voice",
                "language": "en",
                "text": "The written reply survives.",
                "has_audio": False,
                "peaks": None,
            },
        ],
        "voice_intakes": [
            {
                "turn_id": "audio-failed-turn",
                "session_id": "session-durable",
                "ordinal": 1,
                "status": "audio_failed",
                "outcome": "audio_failed",
                "revision": 2,
            }
        ],
    }

    app.receive(payload)
    app.receive(payload)

    assert app.page.locator(".msg", has_text="The written reply survives.").count() == 1
    assert app.page.locator(".msg", has_text=VOICE_REPLY_AUDIO_FAILED).count() == 1


def test_stale_status_response_cannot_merge_into_another_conversation(
    app: AppHarness,
) -> None:
    """An awaited status snapshot remains scoped to its originating view."""
    app.page.evaluate(
        """() => {
            resetTranscript();
            setOpenSession("conversation-a");
            const bubble = document.createElement("div");
            bubble.className = "msg user";
            bubble.dataset.clientTurnId = "turn-a";
            chat.appendChild(bubble);
            pendingDurableAudioTurns.set("turn-a", {
                bubble, sessionId: "conversation-a",
                statusTimer: null, deadlineTimer: null,
            });
            window.__resolveOldStatus = null;
            api = () => new Promise((resolve) => { window.__resolveOldStatus = resolve; });
            void refreshDurableVoiceStatus("turn-a");
        }"""
    )
    app.page.wait_for_function("() => window.__resolveOldStatus !== null")
    app.page.evaluate(
        """() => {
            resetTranscript();
            setOpenSession("conversation-b");
            window.__resolveOldStatus({
                turns: [{
                    id: 40, session_id: "conversation-a", client_turn_id: "turn-a",
                    role: "user", modality: "voice", language: "en",
                    text: "Content from conversation A.", has_audio: true,
                }],
                voice_intakes: [],
            });
        }"""
    )
    app.page.wait_for_timeout(0)

    assert (
        app.page.locator(".msg", has_text="Content from conversation A.").count() == 0
    )


def test_old_status_timer_firing_after_switch_cannot_touch_new_conversation(
    app: AppHarness,
) -> None:
    """A timer for A must not render A after the owner has already opened B."""
    app.page.evaluate(
        """() => {
            resetTranscript();
            setOpenSession("conversation-a");
            const bubble = document.createElement("div");
            bubble.className = "msg user";
            bubble.dataset.clientTurnId = "turn-a";
            chat.appendChild(bubble);
            pendingDurableAudioTurns.set("turn-a", {
                bubble, sessionId: "conversation-a",
                statusTimer: null, deadlineTimer: null,
            });
            resetTranscript();
            setOpenSession("conversation-b");
            api = async () => ({
                turns: [{
                    id: 41, session_id: "conversation-a", client_turn_id: "turn-a",
                    role: "user", modality: "voice", language: "en",
                    text: "Late content from conversation A.", has_audio: true,
                }],
                voice_intakes: [],
            });
            void refreshDurableVoiceStatus("turn-a");
        }"""
    )
    app.page.wait_for_timeout(0)

    assert (
        app.page.locator(".msg", has_text="Late content from conversation A.").count()
        == 0
    )


def test_foreign_reconfirmation_cannot_name_a_new_unnamed_view(
    app: AppHarness,
) -> None:
    """An ACK may name only the conversation generation that sent its turn."""
    turn_id = _capture_turn(app)
    app.page.evaluate(
        """() => {
            resetTranscript();
            freshConversationWanted = true;
        }"""
    )

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "foreign-old-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )

    assert app.page.evaluate("() => openSessionId") is None
    assert not app.page.locator("html").evaluate(
        "node => node.classList.contains('conversation-active')"
    )


def test_new_session_connect_mints_new_conversation_ownership(
    app: AppHarness,
) -> None:
    """Starting a blank conversation disowns turns from the prior channel."""
    turn_id = _capture_turn(app)
    app.page.evaluate(
        """() => {
            setOpenSession("prior-session");
            void connect({ newSession: true }, {}).catch(() => {});
        }"""
    )

    app.page.evaluate(
        "([turnId, sessionId]) => settleDurablyAcceptedAudioTurn(turnId, sessionId)",
        [turn_id, "prior-session"],
    )

    assert app.page.evaluate("() => openSessionId") is None


def test_completed_recovery_keeps_its_originating_ownership(
    app: AppHarness,
) -> None:
    """Manual replay cannot grant a historical turn authority over this view."""
    turn_id = "completed-in-an-older-view"
    # The startup connection names its own session when its history lands; let
    # it settle so the only adoption left to observe is the historical turn's.
    _live(app)
    app.page.wait_for_function("() => openSessionId !== null")
    app.page.evaluate(
        """async (turnId) => {
            await audioTurnOutboxHydration;
            const record = {
                turn_id: turnId,
                created_at: Date.now(),
                created_order: performance.timeOrigin + performance.now(),
                ownership_token: conversationOwnershipToken,
                manual_only: true,
                messages: completeAudioTurnMessages(
                    turnId,
                    new Int16Array([505, -505, 606, -606]),
                ),
            };
            rememberUnsentAudioTurnDraft(record);
            resetTranscript();
            sendCompletedAudioTurnRecovery(record);
            await Promise.all([...audioTurnStorageOperations.values()]);
            if (!audioTurnOutbox.has(turnId)) {
                await new Promise((resolve) => queueMicrotask(resolve));
            }
        }""",
        turn_id,
    )

    assert app.page.evaluate("(turnId) => audioTurnOutbox.has(turnId)", turn_id), (
        "the historical recovery never reached the live outbox"
    )
    app.page.evaluate(
        "([turnId, sessionId]) => settleDurablyAcceptedAudioTurn(turnId, sessionId)",
        [turn_id, "historical-session"],
    )

    assert app.page.evaluate("() => openSessionId") is None


def test_hydrated_turn_cannot_adopt_a_newer_unnamed_view(app: AppHarness) -> None:
    """Restoration keeps the conversation owner that originally captured it."""
    turn_id = "hydrated-from-an-older-view"
    app.page.evaluate(
        """async (turnId) => {
            await audioTurnOutboxHydration;
            const db = await audioTurnStorageDatabase;
            const messages = completeAudioTurnMessages(
                turnId,
                new Int16Array([101, -101, 202, -202]),
            );
            await runAudioTurnStorageTransaction(
                db,
                [AUDIO_TURN_OUTBOX_STORE],
                "readwrite",
                (transaction) => transaction.objectStore(
                    AUDIO_TURN_OUTBOX_STORE,
                ).put({
                    turn_id: turnId,
                    created_at: Date.now(),
                    created_order: performance.timeOrigin + performance.now(),
                    ownership_token: "older-conversation-owner",
                    messages,
                }),
            );
            resetTranscript();
            await rehydrateAudioTurnOutbox();
        }""",
        turn_id,
    )

    app.page.evaluate(
        "([turnId, sessionId]) => settleDurablyAcceptedAudioTurn(turnId, sessionId)",
        [turn_id, "historical-session"],
    )

    assert app.page.evaluate("() => openSessionId") is None


def test_turn_captured_before_connect_keeps_adoption_authority(
    app: AppHarness,
    wait_until: Callable[[Callable[[], bool], float], None],
) -> None:
    """Reconnecting an unnamed conversation keeps its turn's adoption right."""
    turn_id = "captured-before-connect"
    earlier_attempt_id = app.page.evaluate(
        """async () => {
            const nativeCreateOffer = RTCPeerConnection.prototype.createOffer;
            RTCPeerConnection.prototype.createOffer = async function (...args) {
                RTCPeerConnection.prototype.createOffer = nativeCreateOffer;
                throw new Error("the first blank conversation cannot connect");
            };
            let firstAttemptId = null;
            try {
                const firstConnect = startConversation({ newSession: true });
                firstAttemptId = connectionAttempt?.id ?? null;
                await firstConnect;
            } catch (error) {
                observeConnectionRejection(error);
            } finally {
                RTCPeerConnection.prototype.createOffer = nativeCreateOffer;
            }
            return firstAttemptId;
        }"""
    )
    assert earlier_attempt_id is not None
    app.page.wait_for_function("() => connectionAttempt === null")
    app.hang("/api/offer")
    adopted_session = app.page.evaluate(
        """({ turnId, earlierAttemptId }) => {
            const ownershipToken = conversationOwnershipToken;
            audioTurnOutbox.set(turnId, {
                turnId,
                messages: completeAudioTurnMessages(
                    turnId,
                    new Int16Array([303, -303, 404, -404]),
                ),
                ownershipToken,
                viewGeneration: conversationViewGeneration,
                pendingBubble: null,
                deliveryTimer: null,
                ackTimer: null,
                resolutionTimer: null,
                undelivered: false,
                ackChannel: null,
                ackResends: 0,
                createdAt: Date.now(),
                createdOrder: performance.timeOrigin + performance.now(),
            });
            void startConversation().catch(observeConnectionRejection);
            if (!connectionAttempt || connectionAttempt.id === earlierAttemptId) {
                throw new Error("expected a fresh reconnect attempt before settlement");
            }
            settleDurablyAcceptedAudioTurn(turnId, "captured-session");
            return openSessionId;
        }""",
        {"turnId": turn_id, "earlierAttemptId": earlier_attempt_id},
    )

    assert adopted_session == "captured-session"
    wait_until(
        lambda: (
            app.page.evaluate("() => true") and len(app.held.get("/api/offer", [])) == 1
        ),
        5.0,
    )
    assert app.page.evaluate("() => openSessionId") == "captured-session"
    app.answer_held("/api/offer", app.api["/api/offer"])


@pytest.mark.fake_clock
@pytest.mark.parametrize(
    ("entry_path", "rotates_ownership"),
    [
        ("plain-unnamed-reconnect", False),
        ("plain-named-reconnect", False),
        ("same-named-session-activation", False),
        ("pending-named-session-activation", False),
        ("start-conversation-normalization", False),
        ("resumable-session-normalization", False),
        ("delayed-automatic-retry", False),
        ("revoked-delayed-callback", True),
        ("explicit-new-conversation", True),
        ("pending-new-conversation", True),
        ("switch-named-session", True),
        ("owner-ended", True),
        ("hydrated-old-turn", False),
        ("completed-record-recovery", False),
        ("dc-close-handler", False),
        ("peer-failure-handler", False),
        ("foreground-handler", False),
    ],
)
def test_connect_entry_paths_carry_one_conversation_ownership_intent(
    app: AppHarness,
    entry_path: str,
    rotates_ownership: bool,
) -> None:
    """Each entry path preserves or rotates the pre-transition owner explicitly."""
    own_turn_id = f"own-{entry_path}"
    foreign_turn_id = f"foreign-{entry_path}"
    app.page.evaluate(
        """() => {
            window.installOwnershipEntries = (ownId, foreignId, foreignToken) => {
                const add = (turnId, ownershipToken) => {
                    audioTurnOutbox.set(turnId, {
                        turnId,
                        messages: completeAudioTurnMessages(
                            turnId,
                            new Int16Array([707, -707, 808, -808]),
                        ),
                        ownershipToken,
                        viewGeneration: conversationViewGeneration,
                        pendingBubble: null,
                        deliveryTimer: null,
                        ackTimer: null,
                        resolutionTimer: null,
                        undelivered: false,
                        ackChannel: null,
                        ackResends: 0,
                        createdAt: Date.now(),
                        createdOrder: performance.timeOrigin + performance.now(),
                    });
                };
                add(ownId, conversationOwnershipToken);
                add(foreignId, foreignToken);
            };
            window.primeOwnershipTransition = (ownId, foreignId) => {
                const previousConversationToken = conversationOwnershipToken;
                resetTranscript();
                window.__ownershipBeforeTransition = conversationOwnershipToken;
                window.__previousConversationToken = previousConversationToken;
                installOwnershipEntries(
                    ownId, foreignId, previousConversationToken,
                );
            };
        }"""
    )

    if entry_path == "pending-named-session-activation":
        app.hang("/api/offer")
        app.page.evaluate(
            """() => {
                const previousConversationToken = conversationOwnershipToken;
                setOpenSession(null);
                void startConversation({ sessionId: "named-session" })
                    .catch(observeConnectionRejection);
                window.__ownershipBeforeTransition = conversationOwnershipToken;
                window.__previousConversationToken = previousConversationToken;
            }"""
        )
        app.page.wait_for_function("() => connectionAttempt?.stage === 'offer_request'")
        app.page.evaluate(
            """([ownId, foreignId]) => {
                installOwnershipEntries(
                    ownId, foreignId, window.__previousConversationToken,
                );
                const pendingAttempt = connectionAttempt;
                void startConversation({ sessionId: "named-session" })
                    .catch(observeConnectionRejection);
                window.__sameTargetAttemptRetained = (
                    connectionAttempt === pendingAttempt
                    && !pendingAttempt.controller.signal.aborted
                );
                window.__openSessionBeforeAck = openSessionId;
            }""",
            [own_turn_id, foreign_turn_id],
        )
        assert app.page.evaluate("() => window.__sameTargetAttemptRetained"), (
            "same-target activation revoked its pending connection attempt"
        )
    elif entry_path == "pending-new-conversation":
        app.api["/api/offer"] = {
            **app.api["/api/offer"],
            "session_id": "new-session",
        }
        app.hang("/api/offer")
        app.page.evaluate(
            """() => {
                const previousConversationToken = conversationOwnershipToken;
                setOpenSession(null);
                void startConversation({ newSession: true })
                    .catch(observeConnectionRejection);
                window.__ownershipBeforeTransition = conversationOwnershipToken;
                window.__previousConversationToken = previousConversationToken;
            }"""
        )
        app.page.wait_for_function("() => connectionAttempt?.stage === 'offer_request'")
        app.page.evaluate(
            """([ownId, foreignId]) => {
                installOwnershipEntries(
                    ownId, foreignId, window.__previousConversationToken,
                );
                document.dispatchEvent(new CustomEvent("therapy:session-new"));
            }""",
            [own_turn_id, foreign_turn_id],
        )
        app.answer_held("/api/offer", app.api["/api/offer"])
        app.page.wait_for_function("() => openSessionId === 'new-session'")
        app.page.evaluate(
            """(ownId) => {
                cancelConnectionAttempt();
                disconnectConversation(false, { conversationEnded: false });
                setOpenSession(null);
                settleDurablyAcceptedAudioTurn(ownId, "new-session");
            }""",
            own_turn_id,
        )
        assert app.page.evaluate("(ownId) => !audioTurnOutbox.has(ownId)", own_turn_id)
        assert app.page.evaluate("() => openSessionId") is None, (
            "the recording from before explicit New adopted the answered session"
        )
    elif entry_path in {"delayed-automatic-retry", "revoked-delayed-callback"}:
        if entry_path == "revoked-delayed-callback":
            app.api["/api/sessions/history-b"] = {
                "session": {"title": "History B", "persona": "luna"},
                "turns": [],
                "voice_intakes": [],
            }
        app.page.evaluate(
            """async ([ownId, foreignId]) => {
                const previousConversationToken = conversationOwnershipToken;
                const schedule = Reconnect.schedule;
                Reconnect.schedule = run => {
                    const set = window.setTimeout;
                    const first = Reconnect.DELAYS_MS[0];
                    window.setTimeout = (callback, delay, ...args) => {
                        if (delay >= first * (1 - Reconnect.JITTER) && delay <= first) {
                            window.__delayedVoiceRetry = () => callback(...args);
                            return -1;
                        }
                        return set(callback, delay, ...args);
                    };
                    try { return schedule(run); }
                    finally { window.setTimeout = set; }
                };
                const nativeCreateOffer = RTCPeerConnection.prototype.createOffer;
                RTCPeerConnection.prototype.createOffer = async function (...args) {
                    RTCPeerConnection.prototype.createOffer = nativeCreateOffer;
                    throw new Error("the first blank conversation cannot connect");
                };
                try {
                    await startConversation({ newSession: true });
                } catch (error) {
                    observeConnectionRejection(error);
                } finally {
                    RTCPeerConnection.prototype.createOffer = nativeCreateOffer;
                    Reconnect.schedule = schedule;
                }
                window.__ownershipBeforeTransition = conversationOwnershipToken;
                window.__previousConversationToken = previousConversationToken;
                installOwnershipEntries(ownId, foreignId, previousConversationToken);
            }""",
            [own_turn_id, foreign_turn_id],
        )
        app.page.wait_for_function("() => connectionAttempt === null")
        assert app.page.evaluate("() => typeof window.__delayedVoiceRetry === 'function'")
        before = app.page.evaluate("() => window.__rtc.peers.length")
        if entry_path == "revoked-delayed-callback":
            app.page.evaluate(
                """() => {
                document.dispatchEvent(new CustomEvent(
                    "therapy:session-open",
                    { detail: { sessionId: "history-b" } },
                ));
            }"""
            )
            app.page.wait_for_function("() => openSessionId === 'history-b'")
        app.page.evaluate("() => window.__delayedVoiceRetry()")
        if entry_path == "delayed-automatic-retry":
            app.page.wait_for_function(
                "(count) => window.__rtc.peers.length > count",
                arg=before,
                timeout=8000,
            )
        else:
            assert app.page.evaluate("() => window.__rtc.peers.length") == before, (
                "the revoked delayed callback built a peer for conversation A"
            )
            assert app.page.evaluate("() => openSessionId") == "history-b", (
                "the revoked delayed callback replaced history conversation B"
            )
    else:
        if entry_path in {"dc-close-handler", "peer-failure-handler"}:
            _live(app)
        if entry_path in {"plain-named-reconnect", "same-named-session-activation"}:
            app.api["/api/offer"] = {
                **app.api["/api/offer"],
                "session_id": "named-session",
            }
        app.page.evaluate(
            """async ([path, ownId, foreignId]) => {
                primeOwnershipTransition(ownId, foreignId);
                resumableSessionId = null;
                if (path === "plain-unnamed-reconnect") {
                    freshConversationWanted = false;
                    setOpenSession(null);
                    void startConversation().catch(observeConnectionRejection);
                } else if (path === "plain-named-reconnect") {
                    setOpenSession("named-session");
                    void startConversation().catch(observeConnectionRejection);
                } else if (path === "same-named-session-activation") {
                    setOpenSession("named-session");
                    void startConversation({ sessionId: "named-session" })
                        .catch(observeConnectionRejection);
                } else if (path === "start-conversation-normalization") {
                    setOpenSession(null);
                    freshConversationWanted = true;
                    void startConversation().catch(observeConnectionRejection);
                } else if (path === "resumable-session-normalization") {
                    setOpenSession(null);
                    resumableSessionId = "resumable-session";
                    void startConversation().catch(observeConnectionRejection);
                } else if (path === "explicit-new-conversation") {
                    void startConversation({ newSession: true })
                        .catch(observeConnectionRejection);
                } else if (path === "switch-named-session") {
                    setOpenSession("prior-named-session");
                    void startConversation({ sessionId: "next-named-session" })
                        .catch(observeConnectionRejection);
                } else if (path === "owner-ended") {
                    void endConversation();
                } else if (path === "foreground-handler") {
                    setOpenSession("foreground-session");
                    Object.defineProperty(document, "hidden", {
                        configurable: true, value: false,
                    });
                    Object.defineProperty(document, "visibilityState", {
                        configurable: true, value: "visible",
                    });
                    document.dispatchEvent(new Event("visibilitychange"));
                }
                if (
                    path === "plain-named-reconnect"
                    || path === "same-named-session-activation"
                ) {
                    window.__openSessionBeforeAck = openSessionId;
                }
                if (path === "hydrated-old-turn") {
                    const db = await audioTurnStorageDatabase;
                    for (const turnId of [ownId, foreignId]) {
                        const entry = audioTurnOutbox.get(turnId);
                        await runAudioTurnStorageTransaction(
                            db, [AUDIO_TURN_OUTBOX_STORE], "readwrite",
                            (transaction) => transaction.objectStore(
                                AUDIO_TURN_OUTBOX_STORE,
                            ).put({
                                turn_id: turnId,
                                created_at: entry.createdAt,
                                created_order: entry.createdOrder,
                                ownership_token: entry.ownershipToken,
                                messages: entry.messages,
                            }),
                        );
                        audioTurnOutbox.delete(turnId);
                    }
                    await rehydrateAudioTurnOutbox();
                } else if (path === "completed-record-recovery") {
                    for (const turnId of [ownId, foreignId]) {
                        const entry = audioTurnOutbox.get(turnId);
                        const record = {
                            turn_id: turnId,
                            created_at: entry.createdAt,
                            created_order: entry.createdOrder,
                            ownership_token: entry.ownershipToken,
                            manual_only: true,
                            messages: entry.messages,
                        };
                        audioTurnOutbox.delete(turnId);
                        rememberUnsentAudioTurnDraft(record);
                        sendCompletedAudioTurnRecovery(record);
                    }
                    await Promise.all([...audioTurnStorageOperations.values()]);
                    await new Promise((resolve) => queueMicrotask(resolve));
                }
            }""",
            [entry_path, own_turn_id, foreign_turn_id],
        )
        if entry_path in {"dc-close-handler", "peer-failure-handler"}:
            before = app.page.evaluate("() => window.__rtc.peers.length")
            if entry_path == "dc-close-handler":
                app.close_channel()
            else:
                app.drive("failed")
            delay_ms = app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]")
            app.fast_forward(delay_ms / 1000)
            app.page.wait_for_function(
                "(count) => window.__rtc.peers.length > count",
                arg=before,
                timeout=8000,
            )

    token_transition = app.page.evaluate(
        """() => ({
            before: window.__ownershipBeforeTransition,
            after: conversationOwnershipToken,
        })"""
    )
    assert (
        token_transition["before"] != token_transition["after"]
    ) is rotates_ownership, (
        f"{entry_path} did not apply its ownership-token transition rule"
    )
    app.page.evaluate("() => cancelConnectionAttempt()")

    if entry_path in {"hydrated-old-turn", "completed-record-recovery"}:
        assert app.page.evaluate(
            "([ownId, foreignId]) => audioTurnOutbox.has(ownId)"
            " && audioTurnOutbox.has(foreignId)",
            [own_turn_id, foreign_turn_id],
        ), "restoration did not put both ownership origins in the live outbox"

    if entry_path in {
        "plain-named-reconnect",
        "same-named-session-activation",
        "pending-named-session-activation",
    }:
        expected_before_ack = (
            None
            if entry_path == "pending-named-session-activation"
            else "named-session"
        )
        assert (
            app.page.evaluate("() => window.__openSessionBeforeAck")
            == expected_before_ack
        ), "the named reconnect cleared or replaced its target before the ACK"
        app.page.evaluate(
            "(ownId) => settleDurablyAcceptedAudioTurn(ownId, 'named-session')",
            own_turn_id,
        )
        assert app.page.evaluate("() => openSessionId") == "named-session", (
            "the named reconnect cleared its already-open session before the ACK"
        )

    app.page.evaluate(
        """([ownId, foreignId]) => {
            setOpenSession(null);
            settleDurablyAcceptedAudioTurn(foreignId, "foreign-session");
            window.__foreignAdopted = openSessionId;
            if (audioTurnOutbox.has(ownId)) {
                settleDurablyAcceptedAudioTurn(ownId, "own-session");
            }
        }""",
        [own_turn_id, foreign_turn_id],
    )

    assert app.page.evaluate("() => window.__foreignAdopted") is None, (
        "the previous conversation's real token adopted this conversation"
    )
    expected_session = (
        None
        if rotates_ownership
        or entry_path
        in {
            "plain-named-reconnect",
            "same-named-session-activation",
            "pending-named-session-activation",
        }
        else "own-session"
    )
    assert app.page.evaluate("() => openSessionId") == expected_session


def test_foreground_immediately_reconciles_durable_placeholders(
    app: AppHarness,
) -> None:
    """Returning from suspension refreshes pending durable identities now."""
    app.page.evaluate(
        """() => {
            resetTranscript();
            setOpenSession("session-durable");
            const bubble = document.createElement("div");
            bubble.className = "msg user";
            bubble.dataset.clientTurnId = "foreground-turn";
            bubble.dataset.voicePending = "true";
            chat.appendChild(bubble);
            pendingDurableAudioTurns.set("foreground-turn", {
                bubble, sessionId: "session-durable",
                statusTimer: null, deadlineTimer: null,
            });
            window.__foregroundStatusCalls = 0;
            api = async () => {
                window.__foregroundStatusCalls += 1;
                return {
                    turns: [{
                        id: 50, session_id: "session-durable",
                        client_turn_id: "foreground-turn", role: "user",
                        modality: "voice", language: "en",
                        text: "Recovered on foreground.", has_audio: true,
                    }],
                    voice_intakes: [{
                        turn_id: "foreground-turn", session_id: "session-durable",
                        ordinal: 1, status: "completed", outcome: null, revision: 2,
                    }],
                };
            };
            Object.defineProperty(document, "hidden", {
                configurable: true, value: false,
            });
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )
    app.page.wait_for_timeout(0)

    assert app.page.evaluate("() => window.__foregroundStatusCalls") == 1
    assert app.page.locator(".msg", has_text="Recovered on foreground.").count() == 1


@pytest.mark.fake_clock
def test_deadline_status_reconciliation_renders_canonical_turns_before_settling(
    app: AppHarness,
) -> None:
    """A completed status response cannot delete the only visible content."""
    turn_id = _capture_turn(app)
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "test-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )
    app.page.evaluate(
        """([turnId]) => { api = async () => ({
            turns: [
                {
                    id: 10, session_id: "test-session", client_turn_id: turnId,
                    role: "user", modality: "voice", language: "en",
                    text: "Recovered canonical question.", has_audio: true, peaks: null,
                },
                {
                    id: 11, session_id: "test-session", role: "assistant",
                    modality: "voice", language: "en",
                    text: "Recovered canonical answer.", has_audio: true, peaks: null,
                },
            ],
            voice_intakes: [{
                turn_id: turnId, session_id: "test-session", ordinal: 1,
                status: "completed", outcome: null, revision: 2,
            }],
        }); }""",
        [turn_id],
    )
    resolution_budget_ms = int(
        app.page.evaluate("() => AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS")
    )

    app.fast_forward((resolution_budget_ms + 1) / 1000)

    assert (
        app.page.locator(".msg", has_text="Recovered canonical question.").count() == 1
    )
    assert app.page.locator(".msg", has_text="Recovered canonical answer.").count() == 1
    assert app.page.locator("[data-client-turn-id]").count() == 1


def test_pagehide_starts_completed_turn_fallback_before_ack_wait(
    app: AppHarness,
) -> None:
    """Termination persistence starts on pagehide without awaiting finalizers."""
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        turn_id = _capture_turn(app)
        app.page.evaluate("""() => {
            window.__pagehideJournal = [];
            waitForAudioTurnAcknowledgement = (id) => {
                window.__pagehideJournal.push(captureRecoveryStore.publications().then(rows =>
                    [id, rows.some(row => row.id === id && row.attempted && row.pcm.length > 0)]));
                return new Promise(() => {});
            };
            window.dispatchEvent(new Event('pagehide'));
        }""")
        assert app.page.evaluate("() => Promise.all(window.__pagehideJournal)") == [[turn_id, True]]
        return
    turn_id = _capture_turn(app)
    wait_for_storage_count(app, 1)
    app.page.evaluate(
        """() => {
            for (const entry of audioTurnOutbox.values()) deletePersistedAudioTurn(entry.turnId);
        }"""
    )
    wait_for_storage_count(app, 0)
    app.page.evaluate(
        """() => {
            window.__pagehidePersisted = [];
            persistAudioTurn = (turnId) => window.__pagehidePersisted.push(turnId);
            waitForAudioTurnAcknowledgement = () => new Promise(() => {});
        }"""
    )

    app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")

    assert app.page.evaluate("() => window.__pagehidePersisted") == [turn_id]


def _hold_native_publication(app: AppHarness) -> None:
    app.page.evaluate("""() => {
        const stage = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
        const gate = new Promise(resolve => { window.__releaseNativeStage = resolve; });
        captureRecoveryStore.stagePublication = async intent => {
            window.__heldNativeTurn = intent.id;
            await gate;
            return stage(intent);
        };
    }""")


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_pagehide_flushes_and_persists_a_stopping_turn(
    app: AppHarness,
    kind: str,
) -> None:
    """Page termination cannot overtake the capture producer's pending done message. The hold
    has sound (R46: a silent one is now, correctly, not recorded, so nothing would stop)."""
    open_ramp_microphone(app)
    use_capture_kind(app, kind)
    _live(app)
    assert app.page.evaluate("() => window.__therapyCaptureKind") == kind
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    play(app, 6_400, 0)
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        _hold_native_publication(app)
        _end_turn(app)
        app.page.wait_for_function("() => !!window.__heldNativeTurn", timeout=3000)
        assert not any(message.get("phase") == "end" for message in _audio_turns(app))
        app.page.evaluate("""() => {
            waitForAudioTurnAcknowledgement = () => new Promise(() => {});
            window.dispatchEvent(new Event('pagehide'));
            window.__releaseNativeStage();
        }""")
        _wait_for_phase(app, "end")
        wait_for_storage_count(app, 1)
        [completed] = [message for message in _audio_turns(app) if message.get("phase") == "end"]
        [record] = stored_voice_turns(app)
        assert record["turn_id"] == completed["turn_id"] == app.page.evaluate("() => window.__heldNativeTurn")
        assert record["attempted"] is True
        assert len(cast("dict[str, int]", record["pcm"])) > 0
        return
    app.page.evaluate(
        """() => {
            // The stop never reaches the producer, so its `done` never comes.
            const original = captureGraph.post.bind(captureGraph);
            captureGraph.post = (command) => {
                if (command.cmd !== "stop") original(command);
            };
        }"""
    )
    _end_turn(app)
    assert app.page.evaluate("() => captureStreamMode") == "turn-stopping"
    assert not any(message.get("phase") == "end" for message in _audio_turns(app))
    app.page.evaluate(
        """() => {
            window.__pagehidePersisted = [];
            persistAudioTurn = (turnId) => window.__pagehidePersisted.push(turnId);
            waitForAudioTurnAcknowledgement = () => new Promise(() => {});
        }"""
    )

    app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")

    completed = [
        message for message in _audio_turns(app) if message.get("phase") == "end"
    ]
    assert len(completed) == 1
    assert app.page.evaluate("() => window.__pagehidePersisted") == [
        completed[0]["turn_id"]
    ]


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("lifecycle_event", ["visibilitychange", "pagehide"])
def test_owner_left_names_a_completed_turn_only_after_its_end_is_on_the_wire(
    app: AppHarness,
    lifecycle_event: str,
    kind: str,
) -> None:
    """The keepalive may retire only turns already closed on the data channel."""
    use_capture_kind(app, kind)
    _live(app)
    assert app.page.evaluate("() => window.__therapyCaptureKind") == kind
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    native = app.page.evaluate("() => !!captureGraph?.ledger") is True
    if native:
        observe_native_capture(app)
        wait_for_capture_progress(app)
        _hold_native_publication(app)
    else:
        app.page.wait_for_function("() => capturedChunks.some(chunk => chunk.length)")
        app.page.evaluate(
            """() => {
            // The stop never reaches the producer, so its `done` never comes.
            const original = captureGraph.post.bind(captureGraph);
            captureGraph.post = (command) => {
                if (command.cmd !== "stop") original(command);
            };
            }"""
        )
    _end_turn(app)
    if native:
        app.page.wait_for_function("() => !!window.__heldNativeTurn", timeout=3000)
        turn_id = str(app.page.evaluate("() => window.__heldNativeTurn"))
        assert not any(message.get("phase") == "end" for message in _audio_turns(app))
    else:
        assert app.page.evaluate("() => captureStreamMode") == "turn-stopping"
        turn_id = str(app.page.evaluate("() => stoppingTurns.at(-1)?.turnId"))
    app.page.evaluate(
        """() => {
            const realFetch = window.fetch.bind(window);
            window.__ownerLeftRequests = [];
            window.fetch = (input, init) => {
                const url = String(input);
                if (url.startsWith("/api/voice/disconnect?")) {
                    const turns = (window.__rtc.channel()?.sent || [])
                        .map((raw) => JSON.parse(raw))
                        .filter((message) => message.type === "audio_turn");
                    window.__ownerLeftRequests.push({
                        url,
                        endTurnIds: turns
                            .filter((message) => message.phase === "end")
                            .map((message) => message.turn_id),
                        keepalive: init?.keepalive,
                    });
                    return Promise.resolve(new Response(
                        JSON.stringify({ disconnected: true }),
                        { status: 200, headers: { "Content-Type": "application/json" } },
                    ));
                }
                if (url === "http://localhost:9099/") {
                    return Promise.resolve(new Response(null, { status: 204 }));
                }
                return realFetch(input, init);
            };
        }"""
    )

    if lifecycle_event == "visibilitychange":
        app.page.evaluate(
            """() => {
                Object.defineProperty(document, "hidden", {
                    configurable: true, value: true,
                });
                Object.defineProperty(document, "visibilityState", {
                    configurable: true, value: "hidden",
                });
                document.dispatchEvent(new Event("visibilitychange"));
            }"""
        )
    else:
        app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")

    if native:
        assert app.page.evaluate("() => window.__ownerLeftRequests") == []
        app.page.evaluate("() => window.__releaseNativeStage()")
        app.page.wait_for_function("() => window.__ownerLeftRequests.length === 1", timeout=3000)
    [request] = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__ownerLeftRequests"),
    )
    assert request["keepalive"] is True
    assert request["endTurnIds"] == [turn_id], (
        "owner-left reached the server before the completed turn's end frame"
    )
    assert [
        value
        for key, value in app.page.evaluate(
            "(url) => [...new URL(url, location.href).searchParams]", request["url"]
        )
        if key == "pending_turn"
    ] == [turn_id]


@pytest.mark.parametrize("lifecycle_event", ["visibilitychange", "pagehide"])
def test_owner_left_without_a_completed_turn_names_no_pending_turn(
    app: AppHarness,
    lifecycle_event: str,
) -> None:
    """An idle hide preserves the pre-existing immediate owner-left behavior."""
    _live(app)
    app.page.evaluate(
        """() => {
            const realFetch = window.fetch.bind(window);
            window.__ownerLeftUrls = [];
            window.fetch = (input, init) => {
                const url = String(input);
                if (url.startsWith("/api/voice/disconnect?")) {
                    window.__ownerLeftUrls.push(url);
                    return Promise.resolve(new Response(
                        JSON.stringify({ disconnected: true }),
                        { status: 200, headers: { "Content-Type": "application/json" } },
                    ));
                }
                if (url === "http://localhost:9099/") {
                    return Promise.resolve(new Response(null, { status: 204 }));
                }
                return realFetch(input, init);
            };
        }"""
    )

    if lifecycle_event == "visibilitychange":
        app.page.evaluate(
            """() => {
                Object.defineProperty(document, "hidden", {
                    configurable: true, value: true,
                });
                Object.defineProperty(document, "visibilityState", {
                    configurable: true, value: "hidden",
                });
                document.dispatchEvent(new Event("visibilitychange"));
            }"""
        )
    else:
        app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")

    [url] = cast("list[str]", app.page.evaluate("() => window.__ownerLeftUrls"))
    assert (
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.getAll('pending_turn')",
            url,
        )
        == []
    )


def test_client_advertises_durable_outcome_capability(app: AppHarness) -> None:
    """A new client opts into early acceptance, its later outcomes and display receipts."""
    _live(app)
    [ready] = [
        message for message in app.sent() if message.get("type") == "client_ready"
    ]
    assert ready.get("capabilities") == [
        "durable_voice_acceptance_v1",
        "ordered_reply_receipts_v1",
    ]


def _hiding_waits_for_each_ordered_turn(app: AppHarness, first_turn: str) -> None:
    """The ordered dispatcher sends one train at a time: hiding waits for each in turn."""
    app.page.wait_for_function("() => nativeGesture === null", timeout=3000)
    _hide_page(app)
    assert app.page.evaluate("() => peerConnectionId") is not None
    app.receive({"type": "audio_turn_ack", "turn_id": first_turn,
                 "session_id": "session-durable", "status": "accepted",
                 "acceptance": "durable_audio"})
    app.page.wait_for_function(
        """(first) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((m) => m.type === "audio_turn" && m.phase === "end" && m.turn_id !== first)""",
        arg=first_turn,
        timeout=3000,
    )
    (second_turn,) = {
        str(m["turn_id"]) for m in _audio_turns(app)
        if m.get("phase") == "end" and m.get("turn_id") != first_turn
    }
    assert app.page.evaluate(
        "(id) => Boolean(audioTurnOutbox.get(id)?.lifecycleAckWaiter)", second_turn
    ), "backgrounding did not wait for the later completed recording"
    assert app.page.evaluate("() => peerConnectionId") is not None
    app.receive({"type": "audio_turn_ack", "turn_id": second_turn,
                 "session_id": "session-durable", "status": "accepted",
                 "acceptance": "durable_audio"})
    app.page.wait_for_function("() => peerConnectionId === null", timeout=3000)


def _hide_page(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {
                configurable: true, value: true,
            });
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
    )


def test_hiding_waits_for_every_completed_outstanding_turn(
    app: AppHarness,
) -> None:
    """Background drain covers completed turns older than the current capture."""
    # The worklet can have several unacknowledged trains on one conversation.
    # The native ordered dispatcher permits only one such train at a time.
    use_capture_kind(app, "worklet")
    first_turn = _capture_turn(app, session_id="session-durable")
    _begin_turn(app)
    app.page.wait_for_timeout(400)
    _end_turn(app)
    _hiding_waits_for_each_ordered_turn(app, first_turn)


def test_hidden_page_final_disconnect_reaches_server_with_peer_keepalive(
    app: AppHarness,
) -> None:
    """The post-ACK close survives a hidden page and names its exact peer."""
    turn_id = _capture_turn(app, session_id="session-durable")
    peer_id = app.peer_id()
    app.page.evaluate(
        """() => {
            const realFetch = window.fetch.bind(window);
            window.__disconnectRequests = [];
            window.fetch = (input, init) => {
                const url = String(input);
                if (url.startsWith("/api/voice/disconnect?")) {
                    window.__disconnectRequests.push({ url, keepalive: init?.keepalive });
                    return Promise.resolve(new Response(
                        JSON.stringify({ disconnected: true }),
                        { status: 200, headers: { "Content-Type": "application/json" } },
                    ));
                }
                if (url === "http://localhost:9099/") {
                    return Promise.resolve(new Response(null, { status: 204 }));
                }
                return realFetch(input, init);
            };
            Object.defineProperty(document, "hidden", {
                configurable: true, value: true,
            });
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )
    app.page.wait_for_function("() => peerConnectionId === null", timeout=3000)

    requests = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__disconnectRequests"),
    )
    assert len(requests) == 2, (
        "the post-ACK disconnect closed only the browser peer and never reached the server"
    )
    explicit = [
        request
        for request in requests
        if not app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.has('owner_left')",
            request["url"],
        )
    ]
    assert len(explicit) == 1
    assert explicit[0]["keepalive"] is True
    assert (
        app.page.evaluate(
            "(url) => new URL(url, location.href).searchParams.get('pc_id')",
            explicit[0]["url"],
        )
        == peer_id
    )


@pytest.mark.parametrize(
    ("reason", "expected", "wrong"),
    [
        ("too_long", VOICE_MESSAGE_TOO_LONG, VOICE_MESSAGE_UNHEARD),
        ("unsupported_rate", VOICE_MESSAGE_UNSUPPORTED_RATE, VOICE_MESSAGE_UNHEARD),
        ("incomplete", VOICE_MESSAGE_INCOMPLETE, VOICE_MESSAGE_UNHEARD),
    ],
)
def test_a_refused_turn_says_what_was_actually_wrong_with_it(
    app: AppHarness,
    reason: str,
    expected: str,
    wrong: str,
) -> None:
    """The point: a refusal names its own reason, so I know what to do differently.

    The server refuses a turn for more than one reason now, and they call for
    different things from me: one asks me to be briefer, another says the
    recording itself was unusable. Telling me my words could not be made out
    when they were heard perfectly well and simply ran too long sends me to say
    the same long thing again, louder.
    """
    turn_id = _capture_turn(app)

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "rejected",
            "reason": reason,
        },
    )

    note = app.page.locator(".msg", has_text=expected)
    assert note.count() == 1, (
        f"my message was refused as {reason!r} and the note never said so"
    )
    assert app.page.locator(".msg", has_text=wrong).count() == 0, (
        f"my message was refused as {reason!r}, but I was told something else "
        "was wrong with it"
    )
    assert note.get_attribute("data-voice-unheard") == "true", (
        "a note about my refused message was dressed as a message I had sent"
    )
    assert app.page.locator(PENDING_BUBBLES).count() == 0, (
        "my refused voice message still looked as though it was waiting"
    )
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "my refused voice message remained held in the live outbox"
    )


def _unheard_note_goes_away(app: AppHarness, turn_id: str) -> None:
    app.show_debug_notices()
    note = app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD)
    assert note.count() == 1, "I was never told my words were unheard"
    assert note.is_visible(), "I was never told my words were unheard"
    app.page.wait_for_function(
        "(text) => ![...document.querySelectorAll('#chat .msg')].some(m => m.textContent.includes(text))",
        arg=VOICE_MESSAGE_UNHEARD,
        timeout=12_000,
    )
    session_id = app.page.evaluate("() => openSessionId")
    app.receive({
        "type": "session", "session_id": session_id, "resumed": True, "turns": [],
        "voice_intakes": [{"turn_id": turn_id, "session_id": session_id, "ordinal": 1,
                           "status": "unheard", "outcome": "unheard", "revision": 3}],
    })
    assert app.page.locator("[data-voice-unheard]").count() == 0, (
        "the note about my unheard message came back"
    )


def test_a_note_that_my_words_were_unheard_does_not_stay_in_the_conversation(
    app: AppHarness,
) -> None:
    """Field, 2026-12-07: each wordless recording left a dashed note that never went away."""
    turn_id = _capture_turn(app)
    _reject_turn(app, turn_id)
    _unheard_note_goes_away(app, turn_id)


def test_an_unheard_outcome_after_acceptance_does_not_stay_in_the_conversation(
    app: AppHarness,
) -> None:
    turn_id = _capture_turn(app, session_id="session-durable")
    messages: tuple[dict[str, object], ...] = (
        {"type": "audio_turn_ack", "turn_id": turn_id, "session_id": "session-durable",
         "status": "accepted", "acceptance": "durable_audio"},
        {"type": "audio_turn_outcome", "turn_id": turn_id, "session_id": "session-durable",
         "status": "unheard"},
    )
    for message in messages:
        app.receive(message)
    _unheard_note_goes_away(app, turn_id)


@pytest.mark.parametrize("durable", [False, True], ids=["rejected", "outcome"])
def test_a_quiet_wordless_turn_goes_without_a_note(
    app: AppHarness, durable: bool
) -> None:
    """A press with nothing said in it is not news: the message just goes."""
    turn_id = _capture_turn(app, session_id="session-durable" if durable else None)
    messages: tuple[dict[str, object], ...] = (
        (
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "session_id": "session-durable",
                "status": "accepted",
                "acceptance": "durable_audio",
            },
            {
                "type": "audio_turn_outcome",
                "turn_id": turn_id,
                "session_id": "session-durable",
                "status": "unheard",
                "quiet": True,
            },
        )
        if durable
        else (
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "status": "rejected",
                "reason": "unheard",
                "quiet": True,
            },
        )
    )
    for message in messages:
        app.receive(message)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg').length === 0",
        timeout=3000,
    )
    assert app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD).count() == 0, (
        "I pressed the button and said nothing, and was told my words were not made out"
    )
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0


def test_wordless_turns_in_a_row_leave_one_unheard_note_and_no_reply(
    app: AppHarness,
) -> None:
    """Field, 2026-12-08: five quick taps on the mic, five notes and five spoken apologies."""
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "session-durable"}
    open_ramp_microphone(app)
    _live(app)
    for index in range(4):
        before = {message.get("turn_id") for message in _audio_turns(app)}
        _begin_turn(app)
        play(app, 6_400, 0)
        _end_turn(app)
        app.page.wait_for_function(
            """(known) => (window.__rtc.channel()?.sent || [])
                .map((raw) => JSON.parse(raw))
                .some((message) => message.type === "audio_turn"
                    && message.phase === "end" && !known.includes(message.turn_id))""",
            arg=[turn_id for turn_id in before if isinstance(turn_id, str)],
            timeout=3000,
        )
        (turn_id,) = {message.get("turn_id") for message in _audio_turns(app)} - before
        if index % 2:
            app.receive(
                {
                    "type": "audio_turn_ack",
                    "turn_id": turn_id,
                    "status": "rejected",
                    "reason": "unheard",
                }
            )
        else:
            for message in (
                {
                    "type": "audio_turn_ack",
                    "turn_id": turn_id,
                    "session_id": "session-durable",
                    "status": "accepted",
                    "acceptance": "durable_audio",
                },
                {
                    "type": "audio_turn_outcome",
                    "turn_id": turn_id,
                    "session_id": "session-durable",
                    "status": "unheard",
                },
            ):
                app.receive(message)
        app.page.wait_for_function(
            "() => !document.querySelector('#chat .msg[data-voice-pending]')",
            timeout=3000,
        )
        notes = app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD)
        assert notes.count() == 1, (
            f"after {index + 1} wordless recordings in a row I was shown "
            f"{notes.count()} notes saying so"
        )
    assert app.page.locator(".msg.assistant").count() == 0


def test_reopening_a_conversation_does_not_redraw_old_unheard_notes(
    app: AppHarness,
) -> None:
    """Every reopen drew one dashed note per wordless recording the conversation ever had."""
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")
    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [],
            "voice_intakes": [
                {
                    "turn_id": f"old-unheard-{ordinal}",
                    "session_id": "session-durable",
                    "ordinal": ordinal,
                    "status": "unheard",
                    "outcome": "unheard",
                    "revision": 2,
                }
                for ordinal in (1, 2)
            ],
        }
    )

    assert app.page.locator("[data-voice-unheard]").count() == 0
    assert app.page.locator(PENDING_BUBBLES).count() == 0


def test_a_rejected_turn_leaves_no_audio_on_the_device(
    app: AppHarness,
) -> None:
    """The point: a terminal rejection cannot leave my raw speech on the device."""
    turn_id = _capture_turn(app)
    wait_for_storage_count(app, 1)

    _reject_turn(app, turn_id)

    wait_for_storage_count(app, 0)
    assert stored_voice_turns(app) == [], (
        "my rejected voice message remained recorded on the device"
    )


def test_a_rejected_turn_is_not_resent_when_the_channel_is_replaced(
    app: AppHarness,
) -> None:
    """The point: recovery cannot bring back a voice message already rejected."""
    turn_id = _capture_turn(app)

    _reject_turn(app, turn_id)
    _replace_channel(app)
    app.page.wait_for_timeout(200)

    assert _audio_turns(app) == [], (
        "my rejected voice message was sent again on the replacement channel"
    )


def test_the_words_of_my_turn_settle_it_even_when_the_acknowledgement_is_lost(
    app: AppHarness,
) -> None:
    """The point: arrived words settle the waiting bubble, acknowledgement or not.

    Load has been seen to lose the ``audio_turn_ack`` after the words were
    safely stored and rendered, leaving the owner staring at their own sentence
    beside a bubble that never stops saying it is waiting for the connection.
    The words themselves prove the server heard the turn; that proof settles
    it.
    """
    turn_id = _capture_turn(app)
    wait_for_storage_count(app, 1)

    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": "I had a long day.",
            "pc_id": app.peer_id(),
            "turn_id": turn_id,
        },
    )

    assert app.page.locator(PENDING_BUBBLES).count() == 0, (
        "my voice message still looked as though it were waiting once its "
        "words came back"
    )
    words = app.page.locator(".msg", has_text="I had a long day.")
    assert words.count() == 1, (
        "my voice message appeared twice: its words came back and the "
        "placeholder survived"
    )
    wait_for_storage_count(app, 0)
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "my voice message was still held once its words proved it arrived"
    )
    assert stored_voice_turns(app) == [], (
        "my voice message remained recorded on the device once its words "
        "proved it arrived"
    )


def test_late_words_replace_the_legacy_undelivered_note(
    app: AppHarness,
) -> None:
    """A late transcript wins over the deadline that guessed the turn failed."""
    turn_id = _capture_turn(app)
    app.page.evaluate(
        "(pendingId) => { noteAudioTurnReceived(pendingId); "
        "settleUndeliveredAudioTurn(pendingId); }",
        turn_id,
    )
    assert app.page.locator("[data-voice-undelivered]").count() == 1
    assert app.turn == {"state": "failed", "reason": "reply_unavailable"}

    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": "I was heard after all.",
            "pc_id": app.peer_id(),
            "turn_id": turn_id,
        },
    )

    assert app.page.locator("[data-voice-undelivered]").count() == 0
    assert app.page.locator(".msg", has_text="I was heard after all.").count() == 1
    assert app.turn["state"] != "failed", (
        "the late transcript removed the note but left the turn marked failed"
    )


def test_a_late_outcome_replaces_the_legacy_undelivered_note(
    app: AppHarness,
) -> None:
    """A terminal server outcome replaces, rather than joins, the deadline note."""
    turn_id = _capture_turn(app)
    app.page.evaluate(
        "(pendingId) => { noteAudioTurnReceived(pendingId); "
        "settleUndeliveredAudioTurn(pendingId); }",
        turn_id,
    )

    app.receive(
        {
            "type": "audio_turn_outcome",
            "turn_id": turn_id,
            "status": "unheard",
        },
    )

    assert app.page.locator("[data-voice-undelivered]").count() == 0
    note = app.page.locator(".msg", has_text=VOICE_MESSAGE_UNHEARD)
    assert note.count() == 1
    assert note.get_attribute("data-voice-unheard") == "true"
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0
    assert app.turn["state"] != "failed"


def test_a_stale_intake_does_not_duplicate_a_message_whose_words_arrived(
    app: AppHarness,
) -> None:
    """A reconnect's history must not resurrect a placeholder beside the words.

    Real-e2e (`~/.claude/tmp/quiet-e2e-run2.log`, gate at `64c5d09`,
    `test_a_completed_voice_message_survives_a_network_flap_exactly_once`): after
    the flap the page showed both "Voice message — received, transcribing." and
    the transcribed sentence. The live transcript renders without a stored id,
    and the reconnect's session snapshot, taken before the words, still listed
    the intake as processing; reconciliation counts only a bubble with a stored
    id as the message, so it added a placeholder next to it. Observation window:
    one live transcript then one stale session render; reddens on a second
    user bubble or any pending placeholder for that turn.
    """
    _live(app)
    app.page.evaluate("() => { resetTranscript(); historyLoaded = false; }")

    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "text": "I had a long day and I would like to talk about it.",
            "language": "en",
            "turn_id": "flap-turn",
            "session_id": "session-durable",
        }
    )
    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [],
            "voice_intakes": [
                {
                    "turn_id": "flap-turn",
                    "session_id": "session-durable",
                    "ordinal": 1,
                    "status": "processing",
                    "outcome": None,
                    "revision": 1,
                }
            ],
        }
    )

    users = app.page.locator(".msg.user:not([data-voice-unheard])")
    texts = users.evaluate_all(
        "nodes => nodes.map(node => node.dataset.transcript || node.textContent || '')"
    )
    assert texts == ["I had a long day and I would like to talk about it."], (
        f"a stale intake put a placeholder beside words already shown: {texts!r}"
    )


def test_words_that_arrive_after_a_reply_keep_the_place_their_message_was_sent_in(
    app: AppHarness,
) -> None:
    """AC-3: a slow decode must not move my second message below the first reply.

    Real-e2e (`.e2e-tmp/ac3-field.log`, field session at `0bd0865`): two
    utterances sent 352 ms apart were both durably accepted; the first reply
    arrived before the second's words, and the second's waiting bubble — already
    in send order — was dropped and its words appended after the reply, so the
    page read user, assistant, user, assistant. Observation window: two
    accepted turns, then U1 words, A1, U2 words, A2; reddens on any order other
    than both messages before either reply.
    """
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": "session-durable"}
    open_ramp_microphone(app)
    _live(app)
    turn_ids: list[str] = []
    for _ in range(2):
        before = {message.get("turn_id") for message in _audio_turns(app)}
        _begin_turn(app)
        play(app, 6_400, 0)
        _end_turn(app)
        app.page.wait_for_function(
            """(known) => (window.__rtc.channel()?.sent || [])
                .map((raw) => JSON.parse(raw))
                .some((message) => message.type === "audio_turn"
                    && message.phase === "end" && !known.includes(message.turn_id))""",
            arg=[turn_id for turn_id in before if isinstance(turn_id, str)],
            timeout=3000,
        )
        new = {message.get("turn_id") for message in _audio_turns(app)} - before
        (turn_id,) = new
        assert isinstance(turn_id, str)
        turn_ids.append(turn_id)
        # The next nonempty train can open once this one is durably accepted.
        app.receive(
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "session_id": "session-durable",
                "status": "accepted",
                "acceptance": "durable_audio",
            },
        )
    first, second = turn_ids
    # As the wire carries them: each message is already stored, with its id.
    exchange = (
        ("user", "I finally called my sister.", first, 1),
        ("assistant", "How did it feel to reach out?", None, 3),
        ("user", "She did not pick up.", second, 2),
        ("assistant", "That silence can sting.", None, 4),
    )
    for role, text, turn_id, stored_id in exchange:
        message: dict[str, object] = {
            "type": "transcript",
            "role": role,
            "text": text,
            "language": "en",
            "id": stored_id,
            "session_id": "session-durable",
        }
        if turn_id is not None:
            message.update({"turn_id": turn_id, "modality": "voice", "has_audio": True})
        app.receive(message)

    shown = cast(
        "list[list[str]]",
        app.page.locator(".msg.user, .msg.assistant").evaluate_all(
            "nodes => nodes.map(node => [node.classList.contains('user')"
            " ? 'user' : 'assistant', node.dataset.transcript || node.textContent || ''])"
        ),
    )
    assert [role for role, _ in shown] == ["user", "user", "assistant", "assistant"], (
        f"my second message moved below a reply it was sent before: {shown!r}"
    )
    assert [text for role, text in shown if role == "user"] == [
        "I finally called my sister.",
        "She did not pick up.",
    ], f"my messages lost their send order: {shown!r}"


_IN_PROGRESS_SNAPSHOT = """(intakeStatus) => {
    resetTranscript();
    setOpenSession("session-live");
    const bubble = document.createElement("div");
    bubble.className = "msg user";
    bubble.dataset.clientTurnId = "turn-b";
    chat.appendChild(bubble);
    pendingDurableAudioTurns.set("turn-b", {
        bubble, sessionId: "session-live", statusTimer: null, deadlineTimer: null,
    });
    api = async () => ({
        turns: [
            {
                id: 50, session_id: "session-live", client_turn_id: "turn-a",
                role: "user", modality: "voice", language: "en",
                text: "My first message.", has_audio: true, peaks: null,
            },
            {
                id: 51, session_id: "session-live", role: "assistant",
                modality: "voice", language: "en",
                text: "A reply that is still being spoken.", has_audio: false, peaks: null,
            },
        ],
        voice_intakes: [
            { turn_id: "turn-a", session_id: "session-live", ordinal: 1,
              status: intakeStatus, outcome: null, revision: 1 },
        ],
    });
    return refreshDurableVoiceStatus("turn-b");
}"""


def test_a_status_refresh_does_not_show_a_reply_before_its_voice(
    app: AppHarness,
) -> None:
    """AC-4: a reply appears with its playback control, not as bare text first.

    Observation window: the refresh resolving, then the live reply arriving.
    The refresh fires 25 s after a queued message is accepted, which can be in
    the middle of the previous reply's synthesis; that reply is still owed by
    the live channel, together with its audio.
    """
    _live(app)
    app.page.evaluate(_IN_PROGRESS_SNAPSHOT, "processing")

    reply = app.page.locator(".msg.assistant", has_text="A reply that is still")
    assert reply.count() == 0

    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "language": "en",
            "text": "A reply that is still being spoken.",
            "id": 51,
            "session_id": "session-live",
            "has_audio": True,
        }
    )
    spoken = app.page.locator(".msg.assistant[data-audio-url]")
    assert spoken.count() == 1


def test_a_status_refresh_still_recovers_a_finished_written_reply(
    app: AppHarness,
) -> None:
    """A reply with no audio and nothing left in progress is shown, not lost."""
    _live(app)
    app.page.evaluate(_IN_PROGRESS_SNAPSHOT, "completed")

    reply = app.page.locator(".msg.assistant", has_text="A reply that is still")
    assert reply.count() == 1


# AC-5's one clock per turn (spec C2 R33.3, C3 Part 3): from its first pending render,
# never restarted by acceptance, a reconnect or a return to the app.

_DURABLE_ACK = {
    "type": "audio_turn_ack",
    "session_id": "session-durable",
    "status": "accepted",
    "acceptance": "durable_audio",
}


def _bubble_state(app: AppHarness) -> dict[str, object]:
    """My one voice message's bubble: the states it claims, and its retry control."""
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
                const bubbles = [...document.querySelectorAll('#chat .msg.user')];
                return {
                    count: bubbles.length,
                    pending: bubbles.some((b) => b.dataset.voicePending === 'true'
                        || b.dataset.voiceProcessing === 'true'),
                    retryable: bubbles.some((b) => b.dataset.voiceRetryable === 'true'
                        || b.dataset.voiceUndelivered === 'true'),
                    retry: bubbles.some((b) => b.querySelector('button') !== null),
                    text: bubbles.map((b) => b.textContent),
                };
            }"""
        ),
    )


def _come_back_to_the_app(app: AppHarness) -> None:
    """A real `visibilitychange` to visible, as returning from the background sends."""
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {
                configurable: true, value: false,
            });
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


@pytest.mark.fake_clock
def test_a_late_durable_ack_keeps_the_deadline_of_my_messages_first_render(
    app: AppHarness,
) -> None:
    """The ACK 20 s after the bubble was first drawn leaves it 10 s, not 30.
    Window: first render to 30.001 s after it. Reddening value: still pending then
    (`pending: true`), as when the ACK restarts the clock. Mutation: the accepted
    turn takes a fresh clock at its ACK -> RED."""
    turn_id = _capture_turn(app)
    app.fast_forward(20)
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.receive({**_DURABLE_ACK, "turn_id": turn_id})
    accepted = _bubble_state(app)
    app.fast_forward(10.001)

    settled = _bubble_state(app)
    print(f"[late ack] at_ack={accepted} at_30s={settled}")
    assert accepted["pending"], "the accepted message was not shown as still working"
    assert not settled["pending"], f"my message was still pending at 30 s: {settled!r}"
    assert settled["retryable"], f"it did not become retryable: {settled!r}"
    assert settled["retry"], f"its retryable state offered no retry: {settled!r}"


@pytest.mark.fake_clock
def test_a_reconnect_after_the_deadline_resends_my_message_but_keeps_it_retryable(
    app: AppHarness,
) -> None:
    """A new channel carries the turn again, and its bubble stays the retryable note it
    settled into at 25 s: a reconnect is not the owner asking again. Window: from 31 s
    to the turn's `end` on the new channel (the positive witness), every DOM change
    observed as its task leaves it. Reddening value: any placeholder drawn in it
    (`placeholders_drawn > 0`, back to "sending…"), however briefly. Mutation: the
    requeue takes an undelivered turn back to waiting whatever its age -> RED.
    """
    turn_id = _capture_turn(app)
    resolution_budget_ms = int(
        app.page.evaluate("() => AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS")
    )
    app.fast_forward((resolution_budget_ms + 1) / 1000)
    settled = _bubble_state(app)
    app.fast_forward(6)
    # Every state the bubble is drawn in from here, as each task leaves it.
    app.page.evaluate(
        """() => {
            window.__placeholdersDrawn = 0;
            new MutationObserver(() => {
                if (document.querySelector('#chat [data-voice-pending]')) {
                    window.__placeholdersDrawn += 1;
                }
            }).observe(document, { subtree: true, childList: true, attributes: true });
        }"""
    )

    _replace_channel(app)
    app.page.wait_for_function(
        """(id) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end" && message.turn_id === id)""",
        arg=turn_id,
        timeout=30000,
    )
    after = _bubble_state(app)
    drawn = int(app.page.evaluate("() => window.__placeholdersDrawn"))
    print(f"[reconnect] at_25s={settled} after={after} placeholders_drawn={drawn}")
    assert settled["retryable"], f"it was not retryable at 25 s: {settled!r}"
    assert drawn == 0, f"the reconnect drew it pending again ({drawn}): {after!r}"
    assert not after["pending"], f"the reconnect left it pending: {after!r}"
    assert after["retryable"], f"it stopped being retryable: {after!r}"
    assert app.page.evaluate("(id) => audioTurnOutbox.has(id)", turn_id), (
        "the recording left my device before the server had it"
    )


@pytest.mark.fake_clock
def test_a_durable_ack_after_the_deadline_settles_into_a_retry_not_a_placeholder(
    app: AppHarness,
) -> None:
    """The server has my message 31 s after it was first drawn: the recording goes,
    the bubble is the accepted turn's retryable state, and never "transcribing".
    Reddening value: `pending: true` after the ACK. Mutation: the accepted turn
    takes a fresh clock at its ACK -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.fast_forward(31)
    app.receive({**_DURABLE_ACK, "turn_id": turn_id})

    after = _bubble_state(app)
    print(f"[ack past deadline] {after}")
    assert not after["pending"], f"a placeholder came back at 31 s: {after!r}"
    assert after["retryable"], f"it is not retryable: {after!r}"
    assert after["retry"], f"its retryable state offered no retry: {after!r}"
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "the recording stayed on my device after the server had it"
    )


@pytest.mark.fake_clock
def test_coming_back_after_the_deadline_draws_no_placeholder(
    app: AppHarness,
) -> None:
    """A return to the app checks the accepted turn's status without taking back the
    retryable state that ended its promise. Positive witness: the status request was
    made. Reddening value: `pending: true` while it is answered ("still processing").
    Mutation: the return's refresh repaints whatever the deadline -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.receive({**_DURABLE_ACK, "turn_id": turn_id})
    app.page.evaluate(
        """() => {
            window.__statusCalls = 0;
            api = async () => { window.__statusCalls += 1; return new Promise(() => {}); };
            setOpenSession("session-durable");
        }"""
    )
    app.fast_forward(30.001)
    settled = _bubble_state(app)
    # A return shares an outstanding read; this control asks after it timed out.
    app.fast_forward(4.001)
    calls_before = int(app.page.evaluate("() => window.__statusCalls"))

    _come_back_to_the_app(app)

    after = _bubble_state(app)
    calls_after = int(app.page.evaluate("() => window.__statusCalls"))
    print(
        f"[return] at_30s={settled} after_return={after} calls={calls_before}->{calls_after}"
    )
    assert settled["retryable"], f"it was not retryable at 30 s: {settled!r}"
    assert calls_after > calls_before, "coming back asked the server nothing"
    assert not after["pending"], f"coming back drew a placeholder: {after!r}"
    assert after["retryable"], f"coming back took the retry away: {after!r}"


@pytest.mark.fake_clock
def test_a_reconnects_history_keeps_the_deadline_of_my_messages_first_render(
    app: AppHarness,
) -> None:
    """A reconnect's history says the server has had my message for no time at all:
    its promise still ends 30 s after the page first drew it, not 30 s after that
    history. Window: first render to 30.001 s after it. Reddening value: still
    pending then. Mutation: the history's turn takes the server's age alone -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.fast_forward(29)
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.receive(
        {
            "type": "session",
            "session_id": "session-durable",
            "resumed": True,
            "persona": "luna",
            "turns": [],
            "voice_intakes": [
                {
                    "turn_id": turn_id,
                    "session_id": "session-durable",
                    "ordinal": 1,
                    "status": "processing",
                    "outcome": None,
                    "revision": 1,
                    "age_ms": 0,
                }
            ],
        }
    )
    app.fast_forward(1.001)

    settled = _bubble_state(app)
    print(f"[history] at_30s={settled}")
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "the history's word that the server has it did not release the recording"
    )
    assert not settled["pending"], f"my message was still pending at 30 s: {settled!r}"
    assert settled["retryable"], f"it did not become retryable: {settled!r}"


def test_another_sessions_history_never_settles_my_message(app: AppHarness) -> None:
    """An intake can belong to only one session, so a history for another session
    naming my recording's id says nothing about it: the outbox keeps the recording and
    my message stays pending. Reddening value: the outbox emptied (the session guard
    in `observeVoiceIntakeRevision` gone)."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.receive(
        {
            "type": "session",
            "session_id": "another-session",
            "resumed": True,
            "persona": "luna",
            "turns": [],
            "voice_intakes": [
                {
                    "turn_id": turn_id,
                    "session_id": "another-session",
                    "ordinal": 1,
                    "status": "processing",
                    "outcome": None,
                    "revision": 1,
                    "age_ms": 0,
                }
            ],
        }
    )
    settled = _bubble_state(app)
    print(f"[foreign history] outbox={app.page.evaluate('() => audioTurnOutbox.size')} bubble={settled}")
    assert app.page.evaluate("() => audioTurnOutbox.size") == 1, (
        "another session's history released my recording"
    )
    assert settled["pending"], f"another session's history settled my message: {settled!r}"


# C3 Part 3b: the page's clock does not survive a reload, so the first render's
# instant is kept on the wall clock with the turn's outbox record.


def _the_page_reloads_holding_my_message(app: AppHarness) -> None:
    """A real reload: the page's memory goes, its stored outbox comes back."""
    wait_for_storage_count(app, 1)
    app.reopen()
    app.page.evaluate("""async () => {
        await audioTurnOutboxHydration;
        await captureRuntime.ready;
    }""")


class _ServerCannotTakeIt:
    """The outbox's posts, each answered 503: the server cannot take my message yet."""

    def __init__(self, app: AppHarness) -> None:
        self.posted: list[tuple[str, bytes]] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posted.append((urlparse(request.url).path, request.post_data_buffer or b""))
        route.fulfill(status=503, content_type="application/json", body="{}")


def _the_pcm_on_the_wire(app: AppHarness, turn_id: str) -> bytes:
    return b"".join(
        base64.b64decode(cast("str", m["pcm"]))
        for m in _audio_turns(app)
        if m.get("turn_id") == turn_id and m.get("pcm")
    )


def _the_outbox_sends_my_message_from_home(
    app: AppHarness, turn_id: str, pcm: bytes, deliveries: _ServerCannotTakeIt,
) -> None:
    """After a reload the page is on the home screen: no card, the outbox posts my message,
    exactly as recorded, to its own conversation (`test-session`, the offer's)."""
    assert app.page.evaluate("() => openSessionId") is None
    for _ in range(50):
        if deliveries.posted:
            break
        app.page.wait_for_timeout(100)
    assert deliveries.posted, "my message was not sent from home"
    assert deliveries.posted[0] == (f"/api/sessions/test-session/voice-turns/{turn_id}", pcm), (
        deliveries.posted[0][0], len(deliveries.posted[0][1]), len(pcm),
    )
    cards = "[data-voice-unsent], [data-voice-kept-for], [data-voice-kept-publication]"
    assert app.page.locator(cards).count() == 0, "my message was offered by a card"


def _open_my_messages_conversation(app: AppHarness, turn_id: str) -> dict[str, object]:
    """Open, the same navigation as tapping the conversation in the list: my message's
    bubble as its own conversation first draws it."""
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-open',"
        " {detail: {sessionId: 'test-session'}}))"
    )
    app.page.wait_for_function(
        "() => openSessionId === 'test-session'", timeout=5000
    )
    app.page.locator(f'#chat .msg.user[data-client-turn-id="{turn_id}"]').wait_for(
        state="attached", timeout=5000
    )
    return _bubble_state(app)


@pytest.mark.fake_clock
def test_a_reload_after_the_deadline_shows_my_message_retryable_at_once(
    app: AppHarness,
) -> None:
    """My message, first drawn 31 s before the reload, comes back retryable at once:
    a reload is not the owner asking again. The reload lands on the home screen, where
    the outbox sends my message to its conversation; the server cannot take it yet, and
    opening that conversation draws it.
    Window: the home screen after the reload, then the restored outbox's first render
    in its own conversation, observed as it is drawn. Reddening value: `pending:
    true` ("sending…", a fresh promise). Mutation: hydration takes a fresh clock ->
    RED."""
    turn_id = _capture_turn(app)
    pcm = _the_pcm_on_the_wire(app, turn_id)
    deliveries = _ServerCannotTakeIt(app)
    app.fast_forward(31)
    _the_page_reloads_holding_my_message(app)

    home = _bubble_state(app)
    _the_outbox_sends_my_message_from_home(app, turn_id, pcm, deliveries)
    restored = _open_my_messages_conversation(app, turn_id)
    print(f"[reload past deadline] home={home} restored={restored}")
    assert app.page.evaluate("(id) => audioTurnOutbox.has(id)", turn_id), (
        "the reload lost my recording"
    )
    assert home["count"] == 0, f"my message was drawn at home: {home!r}"
    assert restored["count"] == 1, f"my message was not drawn back once: {restored!r}"
    assert not restored["pending"], f"the reload drew it pending again: {restored!r}"
    assert restored["retryable"], f"it is not retryable after the reload: {restored!r}"
    assert restored["retry"], f"its retryable state offered no retry: {restored!r}"


@pytest.mark.fake_clock
def test_a_reloads_history_keeps_the_earlier_of_my_first_render_and_the_servers_age(
    app: AppHarness,
) -> None:
    """After a reload, history says the server has just accepted my message, which the
    page first drew 31 s before: it stays retryable. Window: the history's
    reconciliation. Reddening value: `pending: true` ("transcribing", from the
    history's clock or a fresh one). Mutation: hydration takes a fresh clock -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.fast_forward(31)
    _the_page_reloads_holding_my_message(app)
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.page.evaluate(
        """(intakes) => {
            setOpenSession('session-durable');
            reconcileDurableVoiceIntakeHistory(intakes);
        }""",
        [
            {
                "turn_id": turn_id,
                "session_id": "session-durable",
                "ordinal": 1,
                "status": "processing",
                "outcome": None,
                "revision": 1,
                "age_ms": 0,
            }
        ],
    )

    reconciled = _bubble_state(app)
    print(f"[reload history] {reconciled}")
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0, (
        "the history's word that the server has it did not release the recording"
    )
    assert not reconciled["pending"], f"history drew it pending again: {reconciled!r}"
    assert reconciled["retryable"], f"it is not retryable: {reconciled!r}"


@pytest.mark.fake_clock
def test_a_retry_before_a_reload_is_the_promise_the_reload_keeps(
    app: AppHarness,
) -> None:
    """I retry my message 26 s after it was first drawn and the page reloads 5 s later:
    the retry's promise, 25 s from the retry, still holds. The reload lands on the
    home screen, where the outbox sends my message to its conversation; the server
    cannot take it yet, and opening that conversation draws it. Window: the restored
    outbox's first render in its own conversation.
    Reddening value: `retryable: true`, as when the reload keeps the first promise.
    Mutation: the retry's clock is not persisted -> RED."""
    turn_id = _capture_turn(app)
    pcm = _the_pcm_on_the_wire(app, turn_id)
    deliveries = _ServerCannotTakeIt(app)
    app.fast_forward(26)
    settled = _bubble_state(app)
    app.page.evaluate("(id) => retryUndeliveredAudioTurn(id)", turn_id)
    app.fast_forward(5)
    _the_page_reloads_holding_my_message(app)

    _the_outbox_sends_my_message_from_home(app, turn_id, pcm, deliveries)
    restored = _open_my_messages_conversation(app, turn_id)
    print(f"[retry then reload] at_26s={settled} restored={restored}")
    assert settled["retryable"], f"it was not retryable at 26 s: {settled!r}"
    assert restored["count"] == 1, f"my message was not drawn back once: {restored!r}"
    assert restored["pending"], f"the retried message was not waiting: {restored!r}"
    assert not restored["retryable"], f"the retry's promise was lost: {restored!r}"


@pytest.mark.fake_clock
def test_a_reload_after_a_late_ack_keeps_my_messages_first_render_deadline(
    app: AppHarness,
) -> None:
    """Sol #5 (review-613a662, AC-5). My message is first drawn at t=0; the server
    accepts it only at t=15, and its durable ACK releases the recording; the page
    reloads at t=20, while it is still being recognized, and history says the server
    has held it for 5 s. The promise made at t=0 still ends at t=30, not at the
    server's t=45. Window: the reload's history at t=20, then t=30.001. Reddening
    value: still pending at t=30, as at `613a662` (the first render went with the
    outbox record, and the server's age alone is left). Mutation: the first render is
    deleted at the ACK -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.fast_forward(15)
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "session_id": "session-durable",
            "status": "accepted",
            "acceptance": "durable_audio",
        },
    )
    wait_for_storage_count(app, 0)
    app.fast_forward(5)
    app.reopen()
    app.page.evaluate("async () => { await audioTurnOutboxHydration; }")
    app.page.evaluate("() => { api = async () => new Promise(() => {}); }")
    app.page.evaluate(
        "(intakes) => reconcileDurableVoiceIntakeHistory(intakes)",
        [
            {
                "turn_id": turn_id,
                "session_id": "session-durable",
                "ordinal": 1,
                "status": "processing",
                "outcome": None,
                "revision": 1,
                "age_ms": 5000,
            }
        ],
    )
    at_20s = _bubble_state(app)
    app.fast_forward(10.001)
    at_30s = _bubble_state(app)

    print(f"[late ack then reload] at_20s={at_20s} at_30s={at_30s}")
    assert at_20s["pending"], f"it was not waiting inside its promise: {at_20s!r}"
    assert not at_30s["pending"], f"my message was still pending at 30 s: {at_30s!r}"
    assert at_30s["retryable"], f"it did not become retryable at 30 s: {at_30s!r}"


_SPY_RETAINED = """() => {
    const store = captureRecoveryStore;
    const retain = store.retain.bind(store);
    window.__retained = [];
    store.retain = (effect) => {
        window.__retained.push({type: effect.type, id: effect.id, ids: effect.ids ?? [effect.id],
            disposition: effect.disposition ?? null, reason: effect.reason ?? null,
            continuity: effect.continuity ?? null, createdAt: effect.createdAt ?? null,
            owner: effect.owner ?? null, session: effect.session ?? null, rate: effect.rate ?? null,
            missingPcm: effect.missingPcm ?? null, pcm: effect.pcm ? Array.from(effect.pcm) : []});
        return retain(effect);
    };
}"""


class _Accepted:
    """The outbox's posts, each accepted."""

    def __init__(self, app: AppHarness) -> None:
        self.posted: list[tuple[str, bytes]] = []
        app.page.route("**/api/sessions/*/voice-turns/*", self._answer)

    def _answer(self, route: Route, request: Request) -> None:
        self.posted.append((urlparse(request.url).path, request.post_data_buffer or b""))
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')


def _assert_sent_by_the_outbox(
    app: AppHarness, deliveries: _Accepted, draft: dict[str, object], pcm: list[int],
) -> None:
    """Once, to its own conversation under its own id, as 16 kHz PCM of what was kept."""
    for _ in range(80):
        if deliveries.posted and not app.page.evaluate("() => captureRecoveryStore.items().length"):
            break
        app.page.wait_for_timeout(100)
    app.page.wait_for_timeout(300)
    assert len(deliveries.posted) == 1, [path for path, _ in deliveries.posted]
    path, body = deliveries.posted[0]
    assert path == f"/api/sessions/{draft['session']}/voice-turns/{draft['id']}", path
    sent = [int.from_bytes(body[i:i + 2], "little", signed=True) for i in range(0, len(body), 2)]
    missing = cast("list[dict[str, int]] | None", draft["missingPcm"])
    if draft["rate"] == RATE and not missing:
        assert sent == pcm, "what was sent is not what was kept"
    else:
        kept = len(pcm) - sum(gap["end"] - gap["first"] for gap in missing or [])
        assert len(sent) == round(kept * RATE / cast("int", draft["rate"])), (len(sent), kept)
        assert any(sent), "what was sent is silent"
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0


def _uncertain_render_capture(
    app: AppHarness, outcome: str, cancelled: bool, *, device_rate: int | None = None,
) -> None:
    """The rebuilt path: a tail that never arrives, or a pool drop inside the turn, drafts it."""
    if device_rate in (None, RATE):
        if device_rate == RATE:
            simulate_default_audio_rate(app, device_rate)
        app.page.add_init_script(RENDER_RELAY)
        open_ramp_microphone(app)
    else:
        app.page.add_init_script(RAMP_MICROPHONE)
        observe_scheduled_render(app, device_rate, direct_mic=True)
        app.reopen()
    _live(app)
    if device_rate is not None:
        assert app.page.evaluate("() => captureContext.sampleRate") == device_rate
    observe_native_capture(app)
    app.page.evaluate(_SPY_RETAINED)
    deliveries = _Accepted(app)
    app.page.evaluate("""() => {
      window.__armedIdentity = new Map();
      captureGraph.worker.addEventListener('message', ({data}) => {
        if (data?.type !== 'effect' || data.effect.type !== 'armed') return;
        const {id, createdAt, owner, session} = data.effect;
        window.__armedIdentity.set(id, {createdAt, owner, session});
      });
    }""")
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    if outcome == "unconfirmed":
        app.page.evaluate("() => { window.__renderRelay.giveBack = false; }")
    play(app, 8_000, 0)
    schedule = None
    if device_rate not in (None, RATE):
        schedule = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
        assert schedule is not None
        assert schedule["rate"] == device_rate, schedule
    turn_id, _ = wait_for_capture_progress(app, nonzero=True)
    entry = app.page.evaluate(
        """(id) => {
          const armed = window.__armedIdentity.get(id);
          return armed && armed.owner === conversationOwnershipToken
            && armed.session === openSessionId ? armed : null;
        }""",
        turn_id,
    )
    if outcome == "unconfirmed":
        # Every pool buffer is withheld, then the render clock runs three more quanta: the
        # worklet had no buffer for them, so it dropped them.
        app.page.wait_for_function(
            """rate => {
              if (window.__renderRelay.withheld.length < 18) return false;
              window.__renderRelay.exhaustedAt ??= captureContext.currentTime;
              return captureContext.currentTime >= window.__renderRelay.exhaustedAt + 3 * 128 / rate;
            }""",
            arg=device_rate or RATE,
            timeout=8_000,
        )
    else:
        app.page.evaluate("() => { window.__renderRelay.forward = false; }")
    app.page.evaluate(
        """(cancelled) => {
          document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled}}));
          window.__renderRelay.release();
        }""",
        cancelled,
    )
    app.page.wait_for_function(
        "(id) => !nativeRows.has(id)", arg=turn_id, timeout=8_000
    )
    if not cancelled:
        app.page.wait_for_function(
            "(id) => window.__retained.some((effect) => effect.ids.includes(id))", arg=turn_id, timeout=8_000,
        )
    kept = [
        effect for effect in cast("list[dict[str, object]]", app.page.evaluate("() => window.__retained"))
        if turn_id in cast("list[str]", effect["ids"])
    ]
    draft: dict[str, object] = kept[0] if kept else {}
    result = {"items": len(kept)} | {
        key: draft.get(key) for key in
        ("type", "disposition", "reason", "continuity", "createdAt", "owner", "session", "pcm")
    }
    messages = [m for m in _audio_turns(app) if m.get("turn_id") == turn_id]
    phases = [m.get("phase") for m in messages]
    evidence = {k: v for k, v in result.items() if k != "pcm"} | {"phases": phases}
    assert phases.count("begin") == 1, evidence
    assert phases.count("end") == 1, evidence
    assert not any(m.get("phase") == "chunk" or "pcm" in m for m in messages), evidence
    if cancelled:
        assert result["items"] == 0, evidence
        return
    assert result["items"] == 1, evidence
    assert result["type"] == "draft", evidence
    assert result["disposition"] == "unsent-incomplete", evidence
    assert entry is not None, evidence
    assert (result["createdAt"], result["owner"], result["session"]) == (
        entry["createdAt"], entry["owner"], entry["session"]
    ), (entry, evidence)
    pcm = cast("list[int]", result["pcm"])
    if outcome == "watchdog":
        assert result["reason"] == "idle-timeout", evidence
    else:
        assert result["reason"] == "producer_drop", evidence
        assert result["continuity"] == "unconfirmed", evidence
    if schedule is not None:
        cut = frame_turn_input(app, turn_id, allow_pool_drops=True)
        assert cut is not None, "the input witness cannot prove the press and release around the pool drop"
        dropped = cast("list[int]", cut["poolDroppedFrames"])
        assert dropped, "the turn must cross a witnessed pool drop"
        first, end = cast("int", cut["frameFirst"]), cast("int", cut["frameEnd"])
        assert first <= schedule["first"] < schedule["end"] <= end, (first, end, schedule)
        assert_scheduled_render_pcm(
            app, pcm, cast("dict[str, int]", cut), schedule, pool_dropped_frames=dropped,
        )
        _assert_sent_by_the_outbox(app, deliveries, draft, pcm)
        return
    # The worklet's draft is read by the matcher ruled for its capture sink (P5).
    located = locate_with_whole_buffer_inserts(pcm, [-(index + 1) for index in range(8_000)])
    assert located["mismatch"] is None, (evidence, located)
    _assert_sent_by_the_outbox(app, deliveries, draft, pcm)


@pytest.mark.parametrize("outcome", ["unconfirmed", "watchdog"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_an_uncertain_capture_is_kept_unsent_instead_of_committed(
    app: AppHarness, outcome: str, cancelled: bool
) -> None:
    use_capture_kind(app, "worklet")
    device_rate = RATE if not cancelled and outcome == "unconfirmed" else None
    _uncertain_render_capture(app, outcome, cancelled, device_rate=device_rate)


@pytest.mark.parametrize("device_rate", DEVICE_RATES[1:])
def test_a_pool_drop_keeps_the_scheduled_draft_at_device_rate(app: AppHarness, device_rate: int) -> None:
    use_capture_kind(app, "worklet")
    _uncertain_render_capture(app, "unconfirmed", False, device_rate=device_rate)


@pytest.mark.parametrize("late_confirmed", [False, True])
def test_a_known_uncertain_successor_cannot_be_committed_by_another_flush(
    app: AppHarness, late_confirmed: bool
) -> None:
    _live(app)
    result = cast(
        "dict[str,object]",
        app.page.evaluate(
            """(lateConfirmed)=>{
      const make=(id,run)=>{
        const entry={turnId:id,messages:[],ownershipToken:conversationOwnershipToken,sessionId:openSessionId,createdAt:Date.now(),createdOrder:performance.timeOrigin+performance.now(),pendingBubble:null,deliveryTimer:null,ackTimer:null,resolutionTimer:null};
        audioTurnOutbox.set(id,entry);
        return {kind:'turn',turnId:id,run,seq:1,chunks:[new Int16Array([7,8,9])],cancelled:false,heldMessages:null,done:false,watchdog:null,reopenLive:false};
      };
      const a=make('earlier-capture',101),b=make('uncertain-capture',102);
      sendAudioTurn(a,{type:'audio_turn',phase:'begin',seq:0,rate:AUDIO_TURN_RATE});
      stoppingTurns.push(a,b);
      completeStoppingRun(b,{tail:'unconfirmed'});
      const held=stoppingTurns.length===2 && b.done && !a.done;
      if(lateConfirmed)completeStoppingRun(b,{tail:'confirmed'});
      flushStoppingTurns();
      const messages=(window.__rtc.channel()?.sent||[]).map(raw=>JSON.parse(raw));
      return {held,aEnds:messages.filter(m=>m.turn_id===a.turnId&&m.phase==='end').length,
        bEnds:messages.filter(m=>m.turn_id===b.turnId&&m.phase==='end').length,
        aPhases:messages.filter(m=>m.turn_id===a.turnId).map(m=>m.phase),
        bPcm:messages.some(m=>m.turn_id===b.turnId && m.phase==='chunk'),
        draft:unsentAudioTurnDrafts.has(b.turnId),outbox:audioTurnOutbox.has(b.turnId)};
    }""",
            late_confirmed,
        ),
    )
    assert result["held"] is True, result
    assert result["aEnds"] == 1, result
    assert result["bEnds"] == 0, result
    assert result["aPhases"] == ["begin", "chunk", "end"], result
    assert result["bPcm"] is False, result
    assert result["draft"] is True, result
    assert result["outbox"] is False, result


def test_lifecycle_flush_of_an_uncertain_turn_does_not_reopen_live_input(
    app: AppHarness,
) -> None:
    """Window: ordered flush through draft retention, with no new capture.

    A positively retained draft proves settlement ran; calling the native live
    input setter during this teardown flush reddens the routing assertion.
    """
    _live(app)
    result = cast(
        "dict[str,object]",
        app.page.evaluate("""()=>{
      const id='uncertain-lifecycle-capture';
      audioTurnOutbox.set(id,{turnId:id,messages:[],ownershipToken:conversationOwnershipToken,sessionId:openSessionId,createdAt:Date.now()});
      stoppingTurns.push({kind:'turn',turnId:id,run:123,seq:1,chunks:[new Int16Array([1,2,3])],cancelled:false,reopenLive:true,done:true,completionOutcome:'unconfirmed',heldMessages:null});
      let calls=0;
      const original=setLiveInputEnabled;
      setLiveInputEnabled=(...args)=>{calls++;return original(...args);};
      try{
        flushStoppingTurns({reconnect:false});
        return {calls,draft:unsentAudioTurnDrafts.has(id),outbox:audioTurnOutbox.has(id)};
      }finally{setLiveInputEnabled=original;}
    }"""),
    )
    assert result["draft"] is True, result
    assert result["outbox"] is False, result
    assert result["calls"] == 0, result


# Needs the track processor: the refusal comes from `NativeCaptureClock`, which only its graph leases.
@pytest.mark.mstp
def test_a_released_turn_with_clock_failure_is_unsent_and_no_longer_sending(
    app: AppHarness,
) -> None:
    open_ramp_microphone(app)
    _live(app)
    observe_native_capture(app)
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    play(app, 4_000, 0)
    turn, _ = wait_for_capture_progress(app, nonzero=True)
    prior = app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}));
      const before=Turn.state;
      handleCaptureGraphFailure(captureGraph,'clock_domain');
      return before;
    }""")
    assert prior == "sending"
    app.page.wait_for_function("""id => captureRecoveryStore.items().some(
      ({record})=>record.id===id && record.effect.disposition==='unsent-incomplete')""",
      arg=turn, timeout=5000)
    pcm = app.page.evaluate("""id => Array.from(captureRecoveryStore.items().find(
      ({record})=>record.id===id).record.effect.pcm)""", turn)
    assert_whole_ramp(pcm, 0, 4_000)
    assert app.page.evaluate("id => !audioTurnOutbox.has(id) && Turn.state==='idle'", turn)
    assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())
    result = cast(
        "dict[str, object]",
        app.page.evaluate(
            """({id, before}) => ({
                before, after: Turn.state, outbox: audioTurnOutbox.has(id),
                draft: captureRecoveryStore.items().some(({record}) =>
                    record.id === id && record.effect.disposition === 'unsent-incomplete'),
            })""",
            {"id": turn, "before": prior},
        ),
    )
    assert result["before"] == "sending", result
    assert result["draft"] is True, result
    assert result["outbox"] is False, result
    assert result["after"] == "idle", result


@WORKLET_ONLY
def test_worklet_released_turn_with_render_failure_is_unsent_and_no_longer_sending(
    app: AppHarness,
) -> None:
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    _live(app)
    observe_native_capture(app)
    _begin_turn(app)
    _wait_for_phase(app, "begin")
    play(app, 4_000, 0)
    turn, _ = wait_for_capture_progress(app, nonzero=True)
    prior = app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}));
      const before=Turn.state;
      captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'));
      return before;
    }""")
    assert prior == "sending"
    app.page.wait_for_function("""id => captureRecoveryStore.items().some(
      ({record})=>record.id===id && record.effect.disposition==='unsent-incomplete')""",
      arg=turn, timeout=5000)
    pcm = app.page.evaluate("""id => Array.from(captureRecoveryStore.items().find(
      ({record})=>record.id===id).record.effect.pcm)""", turn)
    assert_whole_ramp(pcm, 0, 4_000)
    assert app.page.evaluate("id => !audioTurnOutbox.has(id) && Turn.state==='idle'", turn)
    assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())


# Each node's own text: the companion's name label on a reply is not its words.
_CHAT_ORDER = """() => [...document.querySelectorAll('#chat > *')].map((node) =>
    node.classList.contains('lang-divider') ? 'divider' : [...node.childNodes]
        .filter((child) => child.nodeType === Node.TEXT_NODE)
        .map((child) => child.textContent).join('').trim())"""


def _a_waiting_bubble_between_replies(app: AppHarness, *, detached: bool) -> None:
    """English history, my waiting bubble for `turn-es`, then a later reply."""
    _live(app)
    app.page.evaluate(
        """(detached) => {
            resetTranscript();
            addMessage("assistant", "An earlier reply.", "en", null);
            const waiting = addMessage("user", I18n.t("voiceMessageTranscribing"), null);
            waiting.dataset.voicePending = "true";
            pendingDurableAudioTurns.set("turn-es", {
                bubble: waiting, sessionId: "session-durable", statusTimer: null,
                deadlineTimer: null, pendingSince: performance.now(),
            });
            addMessage("assistant", "A later reply.", "en", null);
            if (detached) waiting.remove();
        }""",
        detached,
    )


def _my_words_arrive_in_spanish(app: AppHarness) -> list[str]:
    app.page.evaluate(
        """() => reconcileCanonicalVoiceTurns([{
            id: 7, session_id: "session-durable", role: "user", modality: "voice",
            text: "Tuve un día largo.", language: "es", client_turn_id: "turn-es",
        }])"""
    )
    return cast("list[str]", app.page.evaluate(_CHAT_ORDER))


def test_words_replacing_my_waiting_bubble_bring_their_language_divider(
    app: AppHarness,
) -> None:
    """My stored words take my waiting bubble's place in another language: the
    divider that introduces them comes with them. Reddening value: the divider
    left at the tail, after the later reply."""
    _a_waiting_bubble_between_replies(app, detached=False)

    order = _my_words_arrive_in_spanish(app)

    assert order == ["An earlier reply.", "divider", "Tuve un día largo.", "A later reply."], order


def test_words_for_a_detached_waiting_bubble_are_drawn_once(app: AppHarness) -> None:
    """A waiting bubble no longer on screen is not a place to put my words: they are
    drawn once, with their divider."""
    _a_waiting_bubble_between_replies(app, detached=True)

    order = _my_words_arrive_in_spanish(app)

    assert order == ["An earlier reply.", "A later reply.", "divider", "Tuve un día largo."], order


@pytest.mark.fake_clock
def test_a_status_read_finding_my_message_processing_keeps_it_pending_until_the_budget(
    app: AppHarness,
) -> None:
    """D2: a status read whose intake for my message says `processing` keeps it
    pending inside the resolution budget, and at the budget it is retryable.
    Window: the read at 5 s, then the budget. Reddening value: retryable at 5 s."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.receive({**_DURABLE_ACK, "turn_id": turn_id})
    app.page.evaluate(
        """(turnId) => {
            window.__statusReads = 0;
            api = async () => {
                window.__statusReads += 1;
                return {
                    turns: [],
                    voice_intakes: [{
                        turn_id: turnId, session_id: "session-durable", ordinal: 1,
                        status: "processing", outcome: null, revision: 1,
                    }],
                };
            };
        }""",
        turn_id,
    )
    app.fast_forward(5)
    app.page.evaluate("(turnId) => refreshDurableVoiceStatus(turnId)", turn_id)
    app.page.wait_for_function("() => window.__statusReads >= 1", timeout=3000)
    inside = _bubble_state(app)
    budget_ms = int(app.page.evaluate("() => AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS"))
    app.fast_forward((budget_ms - 5000 + 1) / 1000)
    at_budget = _bubble_state(app)
    print(f"[processing read] at_5s={inside} at_budget={at_budget}")

    assert inside["pending"], f"my message stopped being pending at 5 s: {inside!r}"
    assert not inside["retryable"], f"my message was called unanswered at 5 s: {inside!r}"
    assert at_budget["retryable"], f"my message was not retryable at the budget: {at_budget!r}"
    assert at_budget["retry"], f"its retryable state offered no retry: {at_budget!r}"
