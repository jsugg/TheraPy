"""AC-1: negotiate transport while the OS finishes opening the microphone."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import (
    AC1_PROBE,
    ac1_fixture,
)
from tests.utils.ac1_release import release_drain_checks

WaitUntil = Callable[[Callable[[], bool], float], None]


def _observe_native_hold(app: AppHarness) -> None:
    app.page.evaluate("""() => {
      if (!captureGraph.ledger) return;
      const batches = new Map();
      const withSamples = new Set();
      captureGraph.worker.addEventListener('message', ({data}) => {
        if (data.type === 'effect-start' && data.effect.type === 'checkpoint'
            && data.effect.granted) {
          batches.set(data.id, data.effect.id);
        } else if (data.type === 'pcm' && batches.has(data.id)) {
          if (data.pcm.some(sample => sample !== 0)) withSamples.add(batches.get(data.id));
        } else if (data.type === 'effect-end') {
          batches.delete(data.id);
        }
      });
      window.__nativeHoldWithSamples = withSamples;
    }""")


def _wait_for_recording_hold(app: AppHarness) -> None:
    app.page.wait_for_function(
        """() => captureGraph.ledger
            ? window.__nativeHoldWithSamples.has(nativeGesture)
            : captureActive === true
              && capturedChunks.some(chunk => chunk.some(sample => sample !== 0))""",
        timeout=5_000,
    )


def _hold_microphones(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            const media = navigator.mediaDevices;
            const getUserMedia = media.getUserMedia.bind(media);
            window.__heldMicStreams = [];
            window.__heldMicReleases = [];
            media.getUserMedia = async (...args) => {
                const stream = await getUserMedia(...args);
                const index = window.__heldMicStreams.length;
                window.__heldMicStreams.push(stream);
                return await new Promise((resolve) => {
                    window.__heldMicReleases[index] = () => resolve(stream);
                });
            };
        }"""
    )


def _start(app: AppHarness, options: dict[str, object]) -> None:
    app.page.evaluate(
        """(options) => {
            window.__connectionOutcomes ||= [];
            const outcome = { state: "pending", error: null };
            window.__connectionOutcomes.push(outcome);
            const transport = startConversation(options);
            const microphone = startVoiceInput();
            void Promise.all([transport, microphone]).then(
                ([, ready]) => { outcome.state = ready ? "resolved" : "rejected"; },
                (error) => {
                    outcome.state = "rejected";
                    outcome.error = `${error?.name}: ${error?.message}`;
                },
            );
        }""",
        options,
    )


def _release(app: AppHarness, index: int) -> None:
    app.page.evaluate(
        """(index) => {
            const release = window.__heldMicReleases[index];
            if (!release) throw new Error(`microphone ${index} is not waiting`);
            release();
        }""",
        index,
    )


def _peer_shape(app: AppHarness) -> dict[str, Any]:
    return app.page.evaluate(
        """() => {
            const peer = window.__rtc.latest();
            return {
                peerCount: window.__rtc.peers.length,
                builtBy: peer?.builtBy || null,
                operations: peer?.operations || [],
                transceivers: (peer?.getTransceivers?.() || []).map((item) => ({
                    kind: item.kind,
                    direction: item.direction,
                })),
                senderTrack: peer?.getSenders?.()[0]?.track?.kind || null,
                replacements: (peer?.getSenders?.()[0]?.replacements || [])
                    .map((track) => track?.kind || null),
                senderCount: peer?.getSenders?.().length || 0,
                status: document.getElementById("status")?.dataset?.state || null,
                controlsHidden: document.getElementById("controls")?.hidden,
            };
        }"""
    )


def _capture_disconnect_requests(app: AppHarness, *, hold_first: bool) -> None:
    app.page.evaluate(
        """(holdFirst) => {
            const nativeFetch = window.fetch.bind(window);
            window.__disconnectRequests = [];
            window.__releaseFirstDisconnect = null;
            const response = () => new Response(
                JSON.stringify({ disconnected: true }),
                { status: 200, headers: { "Content-Type": "application/json" } },
            );
            window.fetch = (url, options) => {
                if (!String(url).includes("/api/voice/disconnect")) {
                    return nativeFetch(url, options);
                }
                window.__disconnectRequests.push(String(url));
                if (!holdFirst || window.__disconnectRequests.length > 1) {
                    return Promise.resolve(response());
                }
                return new Promise((resolve) => {
                    window.__releaseFirstDisconnect = () => resolve(response());
                });
            };
        }""",
        hold_first,
    )


def test_the_offer_does_not_wait_for_the_microphone(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """The channel carries chat while the explicitly requested microphone starts."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)

    wait_until(lambda: len(app.offers) == 1, 1.5)
    shape = _peer_shape(app)
    print(
        "AC1_EAGER_OFFER "
        f"microphone_requests={app.microphone_requests} "
        f"offer_count={len(app.offers)} shape={shape}",
        flush=True,
    )
    assert shape["operations"][:2] == [
        "data-channel:chat",
        "transceiver:audio:sendrecv",
    ], f"the peer was built in the wrong BUNDLE/media order: {shape}"
    assert shape["transceivers"] == [{"kind": "audio", "direction": "sendrecv"}], (
        f"the offer did not carry exactly one bidirectional audio m-line: {shape}"
    )
    assert shape["senderCount"] == 1, (
        f"the offer did not reserve exactly one sender: {shape}"
    )
    assert shape["senderTrack"] is None, (
        f"the pre-negotiated sender was not empty while the microphone waited: {shape}"
    )

    app.open_channel()
    waiting_shape = _peer_shape(app)
    assert waiting_shape["status"] == "listening", waiting_shape
    assert app.page.locator("#turn-status").is_visible()
    assert app.page.locator("#turn-status").inner_text() == "Starting microphone…"

    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    _release(app, 0)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state !== 'pending'",
        timeout=12_000,
    )
    ready_shape = _peer_shape(app)
    print(f"AC1_EAGER_READY shape={ready_shape}", flush=True)
    assert ready_shape["senderTrack"] is None, (
        f"push readiness attached the microphone to the sender: {ready_shape}"
    )
    assert ready_shape["status"] == "listening", (
        f"microphone and transport were ready but the app was not: {ready_shape}"
    )


@pytest.mark.parametrize(
    "readiness_message",
    [
        {"type": "control_ready"},
        {
            "type": "session",
            "session_id": "session-1",
            "resumed": False,
            "persona": "therapist",
            "turns": [],
        },
    ],
    ids=("explicit", "legacy-session"),
)
def test_listening_waits_for_server_control_readiness(
    app: AppHarness,
    wait_until: WaitUntil,
    readiness_message: dict[str, object],
) -> None:
    """A local SCTP open is not server control-plane readiness."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(lambda: len(app.offers) == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    _release(app, 0)
    app.page.wait_for_function(
        """() => micTrack !== null
            && micSenderRoute?.sender.track === null
            && micSenderRoute?.desiredTrack === null
            && micSenderRoute?.appliedRevision === micSenderRoute?.revision""",
        timeout=12_000,
    )
    app.page.evaluate(
        """() => {
            const channel = window.__rtc.channel();
            channel.readyState = "open";
            channel.onopen?.();
        }"""
    )
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state !== 'pending'",
        timeout=3_000,
    )

    locally_open = _peer_shape(app)
    assert locally_open["status"] != "listening", (
        "the app advertised server readiness from only its local channel: "
        f"{locally_open}"
    )
    assert app.sent()[0]["type"] == "client_ready"

    app.page.evaluate("() => window.__rtc.drive('connected')")
    connected_without_server = _peer_shape(app)
    assert connected_without_server["status"] != "listening", (
        "a late peer-connected event bypassed server control readiness: "
        f"{connected_without_server}"
    )

    app.page.evaluate(
        "(message) => window.__rtc.deliver(message)",
        readiness_message,
    )
    app.page.wait_for_function(
        "() => document.getElementById('status')?.dataset?.state === 'listening'",
        timeout=3_000,
    )


def test_readiness_waits_for_late_track_attachment(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """Hands-free readiness waits for its required RTP attachment to settle. With a capture
    ledger hands-free requires none: the connection is ready with the sender trackless."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.page.evaluate(
        """() => {
          document.getElementById("hands-free").click();
          const sender = window.__rtc.latest().getSenders()[0];
          const replaceTrack = sender.replaceTrack.bind(sender);
          window.__lateAttachmentSender = sender;
          window.__finishLateAttachment = null;
          sender.replaceTrack = (track) => new Promise((resolve, reject) => {
            window.__finishLateAttachment = () => {
              replaceTrack(track).then(resolve, reject);
            };
          });
        }"""
    )
    app.open_channel()
    _release(app, 0)
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        app.page.wait_for_function(
            """() => window.__connectionOutcomes[0].state === 'resolved'
                && document.getElementById('status')?.dataset?.state === 'listening'
                && captureSource?.track === micTrack && micInputPolicyReady()""",
            timeout=12_000,
        )
        assert app.page.evaluate("() => window.__finishLateAttachment") is None, (
            "hands-free asked to put the microphone on the live sender"
        )
        assert _peer_shape(app)["senderTrack"] is None
        return
    app.page.wait_for_function(
        "() => typeof window.__finishLateAttachment === 'function'",
        timeout=12_000,
    )

    waiting = _peer_shape(app)
    assert (
        app.page.evaluate("() => window.__connectionOutcomes[0].state") == "pending"
    ), f"connect resolved before hands-free attachment: {waiting}"
    assert waiting["status"] == "listening", waiting
    assert app.page.locator("#turn-status").is_visible()
    assert app.page.locator("#turn-status").inner_text() == "Starting microphone…"
    assert waiting["senderTrack"] is None

    app.page.evaluate("() => window.__finishLateAttachment()")
    app.page.wait_for_function(
        """() => window.__connectionOutcomes[0].state === 'resolved'
            && document.getElementById('status')?.dataset?.state === 'listening'""",
        timeout=3_000,
    )
    ready = _peer_shape(app)
    print(
        f"AC1_AWAITED_HANDS_FREE_ATTACHMENT waiting={waiting} ready={ready}", flush=True
    )
    assert ready["senderTrack"] == "audio"
    assert (
        app.page.evaluate(
            "() => window.__rtc.latest().getSenders()[0] === window.__lateAttachmentSender"
        )
        is True
    )


def test_buffered_turn_waits_for_the_latest_sender_route_and_client_ready(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """A trackless push sender is ready for a reliable buffered turn."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.open_channel()
    _release(app, 0)
    app.page.wait_for_function(
        """() => window.__connectionOutcomes[0].state === 'resolved'
            && captureGraph?.kind === 'mstp'
            && micSenderRoute.sender.track === null
            && micSenderRoute.desiredTrack === null""",
        timeout=12_000,
    )

    _observe_native_hold(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-start", { detail: { mode: "hold" } },
        ))"""
    )
    _wait_for_recording_hold(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-end", { detail: {} },
        ))"""
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
          .map((raw) => JSON.parse(raw))
          .some((message) => message.type === "audio_turn"
            && message.phase === "end")""",
        timeout=3_000,
    )

    sent = app.sent()
    message_types = [message.get("type") for message in sent]
    audio_turns = [message for message in sent if message.get("type") == "audio_turn"]
    phases = [message.get("phase") for message in audio_turns]
    assert message_types.index("client_ready") < message_types.index("audio_turn")
    assert phases.count("begin") == 1
    assert phases.count("end") == 1
    assert any(
        message.get("phase") == "chunk" and message.get("pcm")
        for message in audio_turns
    )
    assert _peer_shape(app)["senderTrack"] is None


@pytest.mark.usefixtures("v61_shell")
def test_sender_churn_serializes_while_capture_demand_stays_armed(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """Readiness follows serialized hands-free-to-push sender churn."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.page.evaluate(
        """() => {
          document.getElementById("hands-free").click();
          const sender = window.__rtc.latest().getSenders()[0];
          const replaceTrack = sender.replaceTrack.bind(sender);
          window.__serialSender = sender;
          window.__serialOriginalReplaceTrack = replaceTrack;
          window.__serialReplacements = [];
          sender.replaceTrack = (track) => new Promise((resolve, reject) => {
            const record = {
              kind: track?.kind || null,
              finished: false,
              finish: null,
            };
            record.finish = () => {
              if (record.finished) return Promise.resolve();
              record.finished = true;
              return replaceTrack(track).then(resolve, reject);
            };
            window.__serialReplacements.push(record);
          });
        }"""
    )
    app.open_channel()
    _release(app, 0)
    app.page.wait_for_function(
        """() => window.__serialReplacements.length === 1
            && window.__serialReplacements[0].kind === 'audio'
            && captureGraph?.kind === 'mstp'""",
        timeout=12_000,
    )

    app.page.evaluate(
        """() => {
          document.getElementById("hands-free").click();
          document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
        }"""
    )
    try:
        assert app.page.evaluate(
            "() => captureGraph.ledger ? !!nativeGesture : captureArmRequested"
        ) is True
        assert app.page.evaluate(
            "() => captureGraph.ledger ? nativeRows.get(nativeGesture).promoted : captureActive"
        ) is False
        assert [message["type"] for message in app.sent()] == [
            "client_ready", "reply_language", "voice_replies",
        ], "the open channel carried more than readiness and reply preferences before the sender route was safe"
        assert app.page.evaluate("() => window.__serialReplacements.length") == 1, (
            "a second sender operation overlapped the in-flight attachment"
        )
        assert app.page.evaluate("() => micTrack.enabled") is False, (
            "push capture enabled while a hands-free attachment was in flight"
        )

        app.page.evaluate("() => window.__serialReplacements[0].finish()")
        app.page.wait_for_function(
            """() => window.__serialReplacements.length === 2
                && window.__serialReplacements[1].kind === null""",
            timeout=3_000,
        )
        assert (
            app.page.evaluate("() => window.__connectionOutcomes[0].state") == "pending"
        ), "readiness ignored the latest queued sender route"
        assert (
            app.page.evaluate(
                """() => micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === false
                && window.__serialSender.track === micTrack"""
            )
            is True
        ), "an intermediate attachment exposed an enabled live sender"

        app.page.evaluate("() => window.__serialReplacements[1].finish()")
        app.page.wait_for_function(
            """() => window.__connectionOutcomes[0].state === 'resolved'
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision
                && (captureGraph.ledger ? !!nativeGesture : captureArmRequested === true)
                && micTrack.enabled === true""",
            timeout=3_000,
        )
        app.page.evaluate(
            """() => document.dispatchEvent(
              new CustomEvent("therapy:voice-disarm"),
            )"""
        )
        app.page.wait_for_function(
            """() => captureGraph.ledger ? nativeGesture === null
                : captureArmRequested === false && captureStreamMode === 'idle'""",
            timeout=3_000,
        )
        # Three renderer turns drain gesture continuations without wall-clock sleep.
        app.page.evaluate(
            """() => {
              window.__disarmedGestureDrainFrames = 0;
              const advance = () => {
                window.__disarmedGestureDrainFrames += 1;
                if (window.__disarmedGestureDrainFrames < 3) {
                  requestAnimationFrame(advance);
                }
              };
              requestAnimationFrame(advance);
            }"""
        )
        app.page.wait_for_function(
            "() => window.__disarmedGestureDrainFrames === 3",
            timeout=3_000,
        )
        assert not any(message.get("type") == "audio_turn" for message in app.sent()), (
            "the disarmed pre-activation gesture later emitted buffered audio"
        )
        assert (
            app.page.evaluate(
                "() => window.__rtc.latest().getSenders()[0] === window.__serialSender"
            )
            is True
        ), "sender churn replaced the reserved negotiated sender"

        _observe_native_hold(app)
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
              "therapy:voice-start", { detail: { mode: "hold" } },
            ))"""
        )
        _wait_for_recording_hold(app)
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
              "therapy:voice-end", { detail: {} },
            ))"""
        )
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || [])
              .map((raw) => JSON.parse(raw))
              .some((message) => message.type === 'audio_turn'
                && message.phase === 'end')""",
            timeout=3_000,
        )
        audio_turns = [
            message for message in app.sent() if message.get("type") == "audio_turn"
        ]
        phases = [message.get("phase") for message in audio_turns]
        assert phases.count("begin") == 1, audio_turns
        assert phases.count("end") == 1, audio_turns
        assert any(
            message.get("phase") == "chunk" and message.get("pcm")
            for message in audio_turns
        )
        turn_ids = {message.get("turn_id") for message in audio_turns}
        assert len(turn_ids) == 1, audio_turns
        turn_id = next(iter(turn_ids))
        assert isinstance(turn_id, str), audio_turns
        assert turn_id, audio_turns
        sent = app.sent()
        message_types = [message.get("type") for message in sent]
        assert message_types.index("client_ready") < message_types.index(
            "audio_turn"
        ), sent
    finally:
        app.page.evaluate(
            """() => {
              for (const record of window.__serialReplacements || []) {
                if (!record.finished) record.finish();
              }
              if (window.__serialSender && window.__serialOriginalReplaceTrack) {
                window.__serialSender.replaceTrack =
                  window.__serialOriginalReplaceTrack;
              }
            }"""
        )


def test_named_hold_released_before_blocked_activation_is_not_replayed(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """A named hold released behind sender readiness stays not-recorded. With a capture ledger,
    hands-free puts nothing on the sender, so there is no such readiness to block on."""
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.page.evaluate(
        """() => {
          document.getElementById("hands-free").click();
          const sender = window.__rtc.latest().getSenders()[0];
          const replaceTrack = sender.replaceTrack.bind(sender);
          window.__blockedActivationSender = sender;
          window.__blockedActivationOriginalReplaceTrack = replaceTrack;
          window.__blockedActivationReplacements = [];
          sender.replaceTrack = (track) => new Promise((resolve, reject) => {
            const record = {
              kind: track?.kind || null,
              finished: false,
              finish: null,
            };
            record.finish = () => {
              if (record.finished) return Promise.resolve();
              record.finished = true;
              return replaceTrack(track).then(resolve, reject);
            };
            window.__blockedActivationReplacements.push(record);
          });
        }"""
    )
    app.open_channel()
    _release(app, 0)
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        app.page.wait_for_function(
            "() => window.__connectionOutcomes[0].state === 'resolved' && micInputPolicyReady()",
            timeout=12_000,
        )
        assert app.page.evaluate("() => window.__blockedActivationReplacements") == [], (
            "hands-free asked to put the microphone on the live sender"
        )
        return
    app.page.wait_for_function(
        """() => window.__blockedActivationReplacements.length === 1
            && window.__blockedActivationReplacements[0].kind === 'audio'
            && captureGraph?.kind === 'mstp'""",
        timeout=12_000,
    )

    try:
        app.page.evaluate(
            """() => {
              document.getElementById("hands-free").click();
              document.dispatchEvent(new CustomEvent(
                "therapy:voice-start", { detail: { mode: "hold" } },
              ));
              document.dispatchEvent(new CustomEvent(
                "therapy:voice-end", { detail: {} },
              ));
            }"""
        )
        assert (
            app.page.evaluate("() => window.__connectionOutcomes[0].state") == "pending"
        ), "the named hold did not end behind blocked activation"
        assert app.turn == {"state": "failed", "reason": "not_recorded"}
        assert not any(message.get("type") == "audio_turn" for message in app.sent()), (
            "the released pre-activation hold emitted audio before readiness"
        )

        app.page.evaluate("() => window.__blockedActivationReplacements[0].finish()")
        app.page.wait_for_function(
            """() => window.__blockedActivationReplacements.length === 2
                && window.__blockedActivationReplacements[1].kind === null""",
            timeout=3_000,
        )
        app.page.evaluate("() => window.__blockedActivationReplacements[1].finish()")
        app.page.wait_for_function(
            """() => window.__connectionOutcomes[0].state === 'resolved'
                && (window.__rtc.channel()?.sent || [])
                  .map((raw) => JSON.parse(raw))
                  .some((message) => message.type === 'client_ready')
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        assert app.turn == {"state": "failed", "reason": "not_recorded"}, (
            "readiness rewrote the released hold's terminal disposition"
        )
        assert not any(message.get("type") == "audio_turn" for message in app.sent()), (
            "the released pre-activation hold replayed after readiness"
        )

        _observe_native_hold(app)
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
              "therapy:voice-start", { detail: { mode: "hold" } },
            ))"""
        )
        _wait_for_recording_hold(app)
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
              "therapy:voice-end", { detail: {} },
            ))"""
        )
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || [])
              .map((raw) => JSON.parse(raw))
              .some((message) => message.type === 'audio_turn'
                && message.phase === 'end')""",
            timeout=3_000,
        )
        audio_turns = [
            message for message in app.sent() if message.get("type") == "audio_turn"
        ]
        phases = [message.get("phase") for message in audio_turns]
        assert phases.count("begin") == 1, audio_turns
        assert phases.count("end") == 1, audio_turns
        assert any(
            message.get("phase") == "chunk" and message.get("pcm")
            for message in audio_turns
        ), audio_turns
        turn_ids = {message.get("turn_id") for message in audio_turns}
        assert len(turn_ids) == 1, audio_turns
        turn_id = next(iter(turn_ids))
        assert isinstance(turn_id, str), audio_turns
        assert turn_id, audio_turns
        sent = app.sent()
        message_types = [message.get("type") for message in sent]
        assert message_types.index("client_ready") < message_types.index(
            "audio_turn"
        ), sent
    finally:
        app.page.evaluate(
            """() => {
              for (const record of window.__blockedActivationReplacements || []) {
                if (!record.finished) record.finish();
              }
              if (
                window.__blockedActivationSender
                && window.__blockedActivationOriginalReplaceTrack
              ) {
                window.__blockedActivationSender.replaceTrack =
                  window.__blockedActivationOriginalReplaceTrack;
              }
            }"""
        )


@pytest.mark.parametrize(
    ("policy_override", "expected_policy"),
    [(None, "all"), ("relay", "relay")],
    ids=("default-all", "relay"),
)
def test_reliable_capture_does_not_wait_for_the_offer_answer(
    app: AppHarness,
    wait_until: WaitUntil,
    policy_override: str | None,
    expected_policy: str,
) -> None:
    app.page.add_init_script(
        """(() => {
          const NativeAudioContext = window.AudioContext;
          const NativeAudioWorkletNode = window.AudioWorkletNode;
          const attach = NativeAudioContext.prototype.createMediaStreamSource;
          const captureContexts = new WeakSet();
          const sourceContext = new NativeAudioContext({ sampleRate: 16000 });
          const destination = sourceContext.createMediaStreamDestination();
          const oscillator = sourceContext.createOscillator();
          const gain = sourceContext.createGain();
          oscillator.frequency.value = 440;
          gain.gain.value = 0.25;
          oscillator.connect(gain).connect(destination);
          oscillator.start();
          window.__captureInputStream = destination.stream;
          window.__captureLiveness = {
            gumRequests: 0,
            gumResolved: 0,
            sourceAttachments: 0,
            nodes: 0,
            starts: 0,
            pcmMessages: 0,
            samples: 0,
            peak: 0,
          };
          navigator.mediaDevices.getUserMedia = async () => {
            window.__captureLiveness.gumRequests += 1;
            await sourceContext.resume();
            window.__captureLiveness.gumResolved += 1;
            return destination.stream;
          };
          NativeAudioContext.prototype.createMediaStreamSource = function (...args) {
            if (captureContexts.has(this)) {
              window.__captureLiveness.sourceAttachments += 1;
            }
            return attach.apply(this, args);
          };
          const notePcm = (pcm) => {
            window.__captureLiveness.pcmMessages += 1;
            window.__captureLiveness.samples += pcm.length;
            for (const sample of pcm) {
              window.__captureLiveness.peak = Math.max(
                window.__captureLiveness.peak,
                Math.abs(sample),
              );
            }
          };
          window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
            construct(target, args) {
              const node = Reflect.construct(target, args, target);
              if (args[1] !== "mic-capture") return node;
              captureContexts.add(args[0]);
              window.__captureLiveness.nodes += 1;
              const postMessage = node.port.postMessage.bind(node.port);
              node.port.postMessage = (message, ...rest) => {
                if (message === "start") window.__captureLiveness.starts += 1;
                return postMessage(message, ...rest);
              };
              node.port.addEventListener("message", (event) => {
                if (event.data instanceof Int16Array) notePcm(event.data);
              });
              return node;
            },
          });
          // The track-processor producer: the same counters, from its worker.
          const inputTracks = new Set(destination.stream.getAudioTracks());
          const cloneOrigins = new WeakMap();
          const readableTracks = new WeakMap();
          const nativeClone = MediaStreamTrack.prototype.clone;
          MediaStreamTrack.prototype.clone = function (...args) {
            const clone = Reflect.apply(nativeClone, this, args);
            cloneOrigins.set(clone, cloneOrigins.get(this) || this);
            return clone;
          };
          const NativeTrackProcessor = window.MediaStreamTrackProcessor;
          window.MediaStreamTrackProcessor = new Proxy(NativeTrackProcessor, {
            construct(target, args) {
              const processor = Reflect.construct(target, args, target);
              if (args[0]?.track) readableTracks.set(processor.readable, args[0].track);
              return processor;
            },
          });
          window.Worker = new Proxy(window.Worker, {
            construct(target, args) {
              const worker = Reflect.construct(target, args, target);
              if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
              window.__captureLiveness.nodes += 1;
              const grantedCheckpoints = new Set();
              const postMessage = worker.postMessage.bind(worker);
              worker.postMessage = (message, ...rest) => {
                if (message?.cmd === "start") window.__captureLiveness.starts += 1;
                if (message?.cmd === "attach" || message?.type === "attach") {
                  const clone = readableTracks.get(message.relayReadable ?? message.readable);
                  if (inputTracks.has(cloneOrigins.get(clone))) {
                    window.__captureLiveness.sourceAttachments += 1;
                  }
                }
                return postMessage(message, ...rest);
              };
              worker.addEventListener("message", ({data}) => {
                if (data.type === "effect" && data.effect.type === "admitted") {
                  window.__captureLiveness.starts += 1;
                } else if (data.type === "effect-start" && data.effect.type === "checkpoint"
                    && data.effect.granted) {
                  grantedCheckpoints.add(data.id);
                } else if (data.type === "effect-end") {
                  grantedCheckpoints.delete(data.id);
                } else if (data.pcm instanceof Int16Array
                    && (data.type !== "pcm" || grantedCheckpoints.has(data.id))) {
                  notePcm(data.pcm);
                }
              });
              return worker;
            },
          });
        })();"""
    )
    app.reopen()
    app.hang("/api/offer")
    app.page.evaluate(
        """(policy) => {
          if (policy !== null) {
            const NativePeerConnection = window.RTCPeerConnection;
            window.RTCPeerConnection = new Proxy(NativePeerConnection, {
              construct(target, args) {
                const configuration = {
                  ...(args[0] || {}),
                  iceTransportPolicy: policy,
                };
                return Reflect.construct(
                  target,
                  [configuration, ...args.slice(1)],
                  target,
                );
              },
            });
          }
        }""",
        policy_override,
    )
    _start(app, {"newSession": True})
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-start",
          { detail: { mode: "hold" } },
        ))"""
    )
    wait_until(lambda: len(app.held.get("/api/offer", [])) == 1, 3.0)
    app.page.wait_for_function(
        """() => (
          window.__captureLiveness.sourceAttachments > 0
          && window.__captureLiveness.nodes > 0
          && window.__captureLiveness.starts > 0
          && window.__captureLiveness.pcmMessages > 0
          && window.__captureLiveness.peak > 0
        )""",
        timeout=12_000,
    )
    held = app.page.evaluate(
        """() => ({
          outcome: window.__connectionOutcomes[0].state,
          policy: window.__rtc.latest().getConfiguration().iceTransportPolicy,
          streamAttached: captureSource?.mediaStream === window.__captureInputStream,
          streamActive: captureSource?.mediaStream?.active === true,
          liveAudioTracks: (captureSource?.mediaStream?.getAudioTracks?.() || [])
            .filter((track) => track.readyState === "live").length,
          capture: window.__captureLiveness,
        })"""
    )
    assert app.page.evaluate("() => window.__therapyCaptureKind") == "mstp"
    assert len(app.offers) == 1
    assert len(app.held["/api/offer"]) == 1
    assert held["outcome"] == "pending", held
    assert held["policy"] == expected_policy, held
    assert held["streamAttached"] is True, held
    assert held["streamActive"] is True, held
    assert held["liveAudioTracks"] == 1, held
    assert held["capture"]["gumRequests"] == 1, held
    assert held["capture"]["gumResolved"] == 1, held
    assert held["capture"]["sourceAttachments"] == 1, held
    assert held["capture"]["nodes"] >= 1, held
    assert held["capture"]["starts"] >= 1, held
    assert held["capture"]["pcmMessages"] >= 1, held
    assert held["capture"]["samples"] > 0, held
    assert held["capture"]["peak"] > 0, held

    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-end",
          { detail: { cancelled: true } },
        ))"""
    )
    app.answer_held("/api/offer", app.api["/api/offer"])
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state !== 'pending'",
        timeout=12_000,
    )
    print(f"AC1_EARLY_CAPTURE held={held} ready={_peer_shape(app)}", flush=True)


def test_source_monitor_releases_without_app_pcm_landmarks(
    app: AppHarness,
) -> None:
    """The literal AC-1 probe ends the gesture from its independent source."""
    app.page.add_init_script(AC1_PROBE)
    app.reopen()
    app.page.evaluate(
        "clips => window.__ac1BeginPrepare(clips)",
        [ac1_fixture("como-estas.wav"), ac1_fixture("dia-largo.wav")],
    )
    app.page.wait_for_function(
        "() => window.__ac1Probe.preparation.done",
        timeout=12_000,
    )
    preparation = app.page.evaluate("() => window.__ac1Probe.preparation")
    assert preparation["error"] is None, preparation

    monitor_samples_at_start = app.page.evaluate(
        "() => window.__ac1Probe.monitor.samples"
    )
    app.page.evaluate(
        """() => {
          window.__ac1SourceStartClock = null;
          const start = AudioBufferSourceNode.prototype.start;
          AudioBufferSourceNode.prototype.start = function (when = 0, ...args) {
            window.__ac1SourceStartClock ??= {
              scheduledContextTime: when,
              invokedContextTime: this.context.currentTime,
              sampleRate: this.context.sampleRate,
            };
            return Reflect.apply(start, this, [when, ...args]);
          };
        }"""
    )
    app.page.evaluate("() => window.__ac1StartSourceReleaseContract()")
    try:
        app.page.wait_for_function(
            """() => window.__ac1Probe.scenario.pointerReleased === true
              || window.__ac1Probe.scenario.error !== null""",
            timeout=12_000,
        )
    except PlaywrightTimeoutError:
        snapshot = app.page.evaluate(
            """(monitorSamplesAtStart) => {
              const monitor = window.__ac1Probe.monitor;
              let diagnosis = "release_stalled_after_full_match";
              if (monitor.fullMatchAt === null) {
                diagnosis = monitor.samples > monitorSamplesAtStart
                  ? "monitor_never_fully_matched"
                  : "stalled_delivery";
              }
              return {
                diagnosis,
                monitorSamplesAtStart,
                monitorSamples: monitor.samples,
                fullMatchAt: monitor.fullMatchAt,
                expectedSamples: monitor.expectedSamples,
                longestPartialMatch: monitor.longestPartialMatch,
                longestPartialBrokeAt: monitor.longestPartialBrokeAt,
                sourceStartContextTime: window.__ac1SourceStartClock,
              };
            }""",
            monitor_samples_at_start,
        )
        raise AssertionError(
            f"source monitor release timed out: {json.dumps(snapshot, sort_keys=True)}"
        ) from None
    evidence = app.page.evaluate(
        """() => ({
          scenario: window.__ac1Probe.scenario,
          monitor: window.__ac1Probe.monitor,
          pointerUps: window.__ac1Probe.sourceReleasePointerUps,
        })"""
    )
    print(f"AC1_SOURCE_RELEASE {evidence!r}", flush=True)

    assert evidence["scenario"]["pointerReleased"] is True, evidence
    assert evidence["scenario"]["appAMatchAt"] is None, evidence
    assert evidence["scenario"]["appBMatchAt"] is None, evidence
    assert evidence["scenario"]["sourceBEnded"] is True, evidence
    assert evidence["scenario"]["error"] is None, evidence
    release_checks = release_drain_checks(
        evidence["scenario"],
        evidence["monitor"],
        evidence["monitor"]["expectedSamples"],
    )
    assert all(release_checks.values()), {"checks": release_checks, **evidence}
    assert evidence["pointerUps"] == 1, evidence


def test_a_superseded_capture_setup_cannot_install_a_stale_graph(
    app: AppHarness,
) -> None:
    # About the worklet graph's async preparation: it holds `addModule` open.
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(
        """(() => {
          const NativeAudioContext = window.AudioContext;
          const NativeAudioWorkletNode = window.AudioWorkletNode;
          const contextRecords = new WeakMap();
          const contexts = [];
          window.__captureSourceAttachments = 0;
          window.__staleCaptureWindowClosed = false;
          window.__staleCaptureContexts = () => contexts.map(({ context, record }) => ({
            ...record,
            state: context.state,
          }));

          const ContextProxy = new Proxy(NativeAudioContext, {
            construct(target, args) {
              const context = Reflect.construct(target, args, target);
              const record = {
                closeCalls: 0,
                closeSettled: false,
                closeRejected: false,
                workletNodes: 0,
              };
              contextRecords.set(context, record);
              contexts.push({ context, record });
              const close = context.close.bind(context);
              context.close = (...closeArgs) => {
                record.closeCalls += 1;
                const result = close(...closeArgs);
                void Promise.resolve(result).then(
                  () => { record.closeSettled = true; },
                  () => { record.closeRejected = true; },
                );
                return result;
              };
              return context;
            },
          });
          window.AudioContext = ContextProxy;
          if (window.webkitAudioContext) window.webkitAudioContext = ContextProxy;

          const attach = NativeAudioContext.prototype.createMediaStreamSource;
          NativeAudioContext.prototype.createMediaStreamSource = function (...args) {
            window.__captureSourceAttachments += 1;
            return attach.apply(this, args);
          };
          window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
            construct(target, args) {
              const node = Reflect.construct(target, args, target);
              const record = contextRecords.get(args[0]);
              if (record) record.workletNodes += 1;
              return node;
            },
          });

          const addModule = window.AudioWorklet.prototype.addModule;
          let holdFirstModule = true;
          window.__releaseStaleCaptureSetup = null;
          window.AudioWorklet.prototype.addModule = function (...args) {
            if (!holdFirstModule) return addModule.apply(this, args);
            holdFirstModule = false;
            const held = contexts.find(({ context }) => context.audioWorklet === this);
            if (held) held.record.heldModule = true;
            const loaded = addModule.apply(this, args);
            return new Promise((resolve, reject) => {
              window.__releaseStaleCaptureSetup = (afterRelease) => {
                void loaded.then(
                  () => {
                    resolve();
                    queueMicrotask(afterRelease);
                  },
                  reject,
                );
              };
            });
          };
        })();"""
    )
    app.reopen()
    app.page.wait_for_function(
        "() => typeof window.__releaseStaleCaptureSetup === 'function'",
        timeout=12_000,
    )
    app.page.evaluate(
        """() => {
            window.__releaseStaleCaptureSetup(() => {
                teardownAudioCapture({ closeGraph: true, closeStandby: true });
                queueMicrotask(() => queueMicrotask(() => {
                    window.__staleCaptureWindowClosed = true;
                }));
            });
        }"""
    )
    app.page.wait_for_function(
        "() => window.__staleCaptureWindowClosed === true",
        timeout=12_000,
    )
    stale = app.page.evaluate("""() => {
        const graph = window.__staleCaptureContexts()
          .find((context) => context.heldModule) || null;
        const checks = {
          graphConstructed: graph?.workletNodes === 0,
          sourceNeverAttached: window.__captureSourceAttachments === 0,
          observationWindowClosed: window.__staleCaptureWindowClosed === true,
          closedExactlyOnce: graph?.closeCalls === 1,
          closeSucceeded: graph?.closeSettled === true && graph?.closeRejected === false,
          contextTerminal: graph?.state === "closed",
        };
        return {
          checks,
          contexts: window.__staleCaptureContexts(),
          sourceAttachments: window.__captureSourceAttachments,
          passed: Object.values(checks).every(Boolean),
        };
    }""")
    print(f"AC1_STALE_CAPTURE_SETUP {stale}", flush=True)
    assert stale["passed"], f"a superseded capture graph remained owned: {stale}"


def test_a_late_microphone_from_a_superseded_attempt_is_stopped(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    _start(app, {"sessionId": "replacement-session"})
    wait_until(lambda: app.microphone_requests == 2, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 2"),
        12.0,
    )

    _release(app, 0)
    app.page.wait_for_function(
        """() => window.__heldMicStreams[0]
            .getTracks().every((track) => track.readyState === "ended")""",
        timeout=3_000,
    )
    stale = app.page.evaluate(
        """() => ({
            trackStates: window.__heldMicStreams[0]
                .getTracks().map((track) => track.readyState),
            oldReplacements: window.__rtc.peers[0]?.getSenders?.()[0]
                ?.replacements?.length || 0,
            currentPeer: window.__rtc.latest() === window.__rtc.peers.at(-1),
        })"""
    )
    print(f"AC1_LATE_MIC {stale}", flush=True)
    assert stale == {
        "trackStates": ["ended"],
        "oldReplacements": 0,
        "currentPeer": True,
    }

    _release(app, 1)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[1].state !== 'pending'",
        timeout=12_000,
    )


def test_capture_setup_failure_keeps_push_sender_private(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    # The injected failure is the worklet module refusing to load; the
    # track-processor analogue is `test_mstp_capture_backend.py`.
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(
        """(() => {
            window.__rejectCaptureSetup = null;
            const rejects = [];
            window.AudioWorklet.prototype.addModule = () => new Promise(
                (_, reject) => {
                    rejects.push(reject);
                    window.__rejectCaptureSetup = (error) => {
                        for (const rejectOne of rejects.splice(0)) rejectOne(error);
                    };
                },
            );
        })();"""
    )
    app.reopen()
    app.page.wait_for_function(
        "() => typeof window.__rejectCaptureSetup === 'function'", timeout=3000
    )
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1,
            clientY: 200, bubbles: true,
          }),
        )"""
    )
    app.page.wait_for_function("() => document.getElementById('mic').getAttribute('aria-pressed') === 'true'")
    assert app.page.locator("#turn-status").is_visible()
    assert app.page.locator("#turn-status").inner_text() == "Starting microphone…"
    assert app.turn["state"] != "capturing"
    _release(app, 0)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state !== 'pending'",
        timeout=12_000,
    )
    before = _peer_shape(app)
    assert before["senderTrack"] is None, (
        f"hold did not own the sender before capture setup failed: {before}"
    )

    app.page.evaluate(
        """() => {
            window.__failingGraph = captureGraph;
            window.__rejectCaptureSetup(new Error("intentional capture setup failure"));
        }"""
    )
    app.page.wait_for_function(
        """() => captureGraph !== window.__failingGraph
            && window.__rtc.latest().getSenders()[0].track === null
            && micTrack?.enabled === false""",
        timeout=3_000,
    )
    after = _peer_shape(app)
    print(f"AC1_CAPTURE_FALLBACK before={before} after={after}", flush=True)
    assert app.turn == {"state": "failed", "reason": "not_recorded"}, (
        "capture failure did not surface the private push turn as unrecorded"
    )
    assert not any(message.get("type") == "turn_hold" for message in app.sent()), (
        "a hold frame appeared before the channel opened"
    )

    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true,
          }),
        )"""
    )
    assert app.turn == {"state": "failed", "reason": "not_recorded"}, (
        "releasing the failed hold erased its visible failure"
    )

    app.open_channel()
    assert not any(message.get("type") == "audio_turn" for message in app.sent()), (
        "the failed hold emitted buffered audio after release"
    )
    hold_frames = [
        message
        for message in app.sent()
        if message.get("type") == "turn_hold" and message.get("active") is True
    ]
    assert hold_frames == [], (
        f"private push fallback streamed a hold after capture failed: {hold_frames}"
    )


def test_explicit_disconnect_owns_pending_answer_cleanup(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """An explicit hang-up is the sole normal disconnect owner for its peer."""
    _capture_disconnect_requests(app, hold_first=True)
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => peerConnectionId !== null"),
        3.0,
    )
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )

    app.page.evaluate(
        """() => {
            window.__disconnectOutcome = "pending";
            void disconnectVoice().then(
                () => { window.__disconnectOutcome = "resolved"; },
                () => { window.__disconnectOutcome = "rejected"; },
            );
        }"""
    )
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1",
        timeout=3_000,
    )
    _release(app, 0)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state === 'rejected'",
        timeout=3_000,
    )
    duplicate_arrived = app.page.evaluate(
        """async () => {
            await new Promise((resolve) => setTimeout(resolve, 100));
            return window.__disconnectRequests.length > 1;
        }"""
    )
    urls = app.page.evaluate("() => [...window.__disconnectRequests]")
    print(
        f"AC1_DISCONNECT_OWNERS duplicate={duplicate_arrived} urls={urls}",
        flush=True,
    )
    app.page.evaluate("() => window.__releaseFirstDisconnect()")
    app.page.wait_for_function(
        "() => window.__disconnectOutcome !== 'pending'",
        timeout=3_000,
    )

    assert not duplicate_arrived, (
        f"pending-attempt cleanup duplicated the explicit disconnect: {urls}"
    )
    assert len(urls) == 1


def test_owner_left_owns_pending_answer_cleanup(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """Lifecycle delivery cannot be raced by cleanup's ordinary disconnect."""
    _capture_disconnect_requests(app, hold_first=False)
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => peerConnectionId !== null"),
        3.0,
    )
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )

    app.page.evaluate(
        """() => {
            void disconnectConversationForHiddenPage();
        }"""
    )
    app.page.wait_for_function(
        "() => window.__disconnectRequests.length === 1",
        timeout=3_000,
    )
    _release(app, 0)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state === 'rejected'",
        timeout=3_000,
    )
    urls = app.page.evaluate(
        """async () => {
            await new Promise((resolve) => setTimeout(resolve, 100));
            return [...window.__disconnectRequests];
        }"""
    )
    print(f"AC1_OWNER_LEFT_CLEANUP urls={urls}", flush=True)

    assert len(urls) == 1, f"cleanup raced owner-left delivery: {urls}"
    assert "owner_left=true" in urls[0]


@pytest.mark.parametrize("mode", ["hold", "tap", "hands-free"])
def test_a_delayed_microphone_never_restores_the_buffered_turns_live_twin(
    app: AppHarness,
    wait_until: WaitUntil,
    mode: str,
) -> None:
    _hold_microphones(app)
    _start(app, {"newSession": True})
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    wait_until(
        lambda: app.page.evaluate("() => window.__rtc.latest() !== null"),
        3.0,
    )
    wait_until(
        lambda: app.page.evaluate("() => window.__heldMicStreams.length === 1"),
        12.0,
    )
    app.page.evaluate(
        """(mode) => document.dispatchEvent(new CustomEvent(
            "therapy:voice-start", { detail: { mode } },
        ))""",
        mode,
    )
    app.open_channel()
    _release(app, 0)
    app.page.wait_for_function(
        "() => window.__connectionOutcomes[0].state !== 'pending'",
        timeout=12_000,
    )
    assert app.microphone_requests == 1, (
        f"{mode} replaced the in-flight attempt on voice-start: "
        f"microphone_requests={app.microphone_requests}"
    )
    assert app.page.evaluate("() => window.__rtc.peers.length") == 1, (
        f"{mode} built a replacement peer while its first microphone was pending"
    )

    during = _peer_shape(app)
    print(f"AC1_BUFFERED_ROUTE mode={mode} during={during}", flush=True)
    assert during["senderTrack"] is None, (
        f"{mode} gained a live RTP twin when the delayed microphone settled: {during}"
    )

    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
            "therapy:voice-end", { detail: {} },
        ))"""
    )
    print(f"AC1_BUFFERED_END mode={mode} after={_peer_shape(app)}", flush=True)
    app.page.wait_for_function(
        """() => captureStreamMode === 'idle'
            && window.__rtc.latest().getSenders()[0].track === null""",
        timeout=3_000,
    )
