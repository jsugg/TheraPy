"""DOM tests for background voice continuity, multi-segment click-to-talk, and automatic playback."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.reply_playback_audio import reply_wav
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = pytest.mark.dom


def _set_hidden(app: AppHarness, hidden: bool) -> None:
    app.page.evaluate(
        """(hidden) => {
            Object.defineProperty(document, "hidden", { configurable: true, get: () => hidden });
            Object.defineProperty(document, "visibilityState", {
              configurable: true, get: () => (hidden ? "hidden" : "visible"),
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
        hidden,
    )


def _live_conversation(app: AppHarness) -> str:
    session_id = "test-session"
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    observe_native_capture(app)
    app.receive({
        "type": "session",
        "session_id": session_id,
        "resumed": False,
        "persona": "luna",
        "turns": [],
        "voice_intakes": [],
        "owner_generation": "gen-1",
        "capabilities": ["voice_turn_upload_v1", "voice_segment_upload_v1"],
    })
    app.page.wait_for_function("() => openSessionId === 'test-session'", timeout=6000)
    return session_id


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_latched_click_to_talk_keeps_recording_across_tab_hide_and_stitches_multiple_segments(
    app: AppHarness, kind: str
) -> None:
    """Click-to-talk survives visibilitychange(hidden), rolls bounded segments, and finalizes on second click."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.25;")
    if kind == "mstp":
        app.reopen()
    use_capture_kind(app, kind)

    staged: dict[int, bytes] = {}
    finalized: list[dict[str, object]] = []

    def handle_segment(route: Route) -> None:
        url = route.request.url
        if url.endswith("/finalize"):
            body = cast(dict[str, object], json.loads(route.request.post_data or "{}"))
            finalized.append(body)
            total = cast(int, body["total_segments"])
            stitched = b"".join(staged[i] for i in range(total))
            route.fulfill(
                status=202,
                content_type="application/json",
                body=json.dumps({
                    "status": "accepted",
                    "session_id": "test-session",
                    "turn_id": body["turn_id"],
                    "sample_count": len(stitched) // 2,
                    "sha256": hashlib.sha256(stitched).hexdigest(),
                }),
            )
            return
        match = re.search(r"/voice-segments/[^/]+/(\d+)$", url)
        assert match is not None, f"unexpected segment URL {url}"
        idx = int(match.group(1))
        raw = route.request.post_data_buffer or b""
        staged[idx] = raw
        route.fulfill(
            status=202,
            content_type="application/json",
            body=json.dumps({
                "status": "staged",
                "segment_index": idx,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }),
        )

    app.page.route("**/api/sessions/*/voice-segments/**", handle_segment)
    _live_conversation(app)

    mic = app.page.locator("#mic")
    mic.click()
    assert mic.get_attribute("aria-pressed") == "true"
    assert app.page.evaluate("() => window.VoiceDock.isLatched()") is True
    wait_for_capture_progress(app, nonzero=True)

    # Switch to another tab/app while latched recording is running.
    _set_hidden(app, True)
    # Wait until at least 2 segments (0 and 1) roll over while hidden!
    app.page.wait_for_function(
        "() => window.VoiceDock.isLatched() && peerConnectionId !== null",
        timeout=5000,
    )
    deadline_ms = 6000
    waited = 0
    while len(staged) < 2 and waited < deadline_ms:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(staged) >= 2, f"expected >=2 rolled segments while hidden, got {sorted(staged)}"
    assert app.page.evaluate("() => window.VoiceDock.isLatched()") is True
    assert app.page.evaluate("() => peerConnectionId !== null") is True
    assert finalized == [], "recording must not finalize before user clicks Stop"

    # Return to tab and click button again to stop.
    _set_hidden(app, False)
    mic.click()
    assert mic.get_attribute("aria-pressed") == "false"

    waited = 0
    while not finalized and waited < 8000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(finalized) == 1, "second click must finalize the stitched multi-segment recording"
    req = finalized[0]
    total = cast(int, req["total_segments"])
    assert total >= 3
    assert set(staged.keys()) == set(range(total))
    shas = cast(list[str], req["segment_sha256s"])
    for idx in range(total):
        assert shas[idx] == hashlib.sha256(staged[idx]).hexdigest()
    # Every segment is non-empty even-byte 16 kHz PCM.
    # For MSTP (16 kHz native), segments 0..total-2 are exact 4000 samples (8000 bytes).
    # For worklet (48 kHz -> 16 kHz continuous PcmResampler without mid-recording flush),
    # segment 0 trails by the FIR filter lookahead (17 samples -> 3983 samples = 7966 bytes)
    # and segments 1..total-2 emit exact 4000 samples (8000 bytes) with zero seam resets!
    for idx in range(total - 1):
        assert len(staged[idx]) > 0
        assert len(staged[idx]) % 2 == 0
        if kind == "mstp" or idx > 0:
            assert len(staged[idx]) == 4000 * 2
        else:
            assert 3950 * 2 <= len(staged[idx]) <= 4000 * 2


def test_visual_only_cover_keeps_hands_free_and_playback_alive_until_actual_lock(
    app: AppHarness,
) -> None:
    """Benign hide visual cover keeps hands-free mic alive, while real lock tears it down immediately."""
    _live_conversation(app)
    app.page.locator("#hands-free").click()
    app.page.wait_for_function("() => micTrack?.readyState === 'live' && !pushToTalk", timeout=8000)

    # Simulate account-gate visual-only cover on hide.
    app.page.evaluate(
        """() => {
            document.documentElement.classList.add("therapy-covered", "therapy-visual-only");
            document.dispatchEvent(new CustomEvent("therapy:covered", { detail: { visualOnly: true } }));
        }"""
    )
    _set_hidden(app, True)
    app.page.wait_for_timeout(300)
    assert app.page.evaluate("() => micTrack?.readyState === 'live'") is True
    assert app.page.evaluate("() => !pushToTalk") is True
    assert app.page.evaluate("() => peerConnectionId !== null") is True
    # Hidden visual cover still prevents false visible-transcript view acknowledgement.
    assert app.page.evaluate("() => transcriptInView()") is False

    # Actual lock while already visually covered must remove visual-only, tear down mic + hands-free,
    # immediately silence/pause live playback, and depart the hidden peer.
    app.page.evaluate(
        """() => {
            speakerOverride = true;
            applySpeaker();
            document.documentElement.classList.remove("therapy-visual-only");
            document.dispatchEvent(new CustomEvent("therapy:covered", { detail: { visualOnly: false } }));
        }"""
    )
    app.page.wait_for_function(
        "() => micTrack === null && pushToTalk === true && botAudio.muted === true && botAudio.paused === true && peerConnectionId === null",
        timeout=6000,
    )


def test_idle_disconnect_from_server_does_not_reconnect_loop(app: AppHarness) -> None:
    """Server idle_disconnect message cleanly disconnects without triggering background auto-reconnect."""
    _live_conversation(app)
    _set_hidden(app, True)
    offers_before = len(app.offers)

    app.receive({"type": "idle_disconnect", "reason": "idle_timeout"})
    app.page.wait_for_function("() => peerConnectionId === null", timeout=4000)
    app.page.wait_for_timeout(800)
    assert len(app.offers) == offers_before, "idle_disconnect must not auto-reconnect while hidden"


def test_pure_text_primes_playback_and_hidden_audible_start_controls_answer_shown(
    app: AppHarness,
) -> None:
    """Submitting text primes both players; hidden audible start acks answer_shown while muted withholds ack."""
    session_id = _live_conversation(app)
    # Submit text via composer gesture.
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("Hello from background test")
    app.page.locator("#send").click()

    sent_texts = [m for m in app.sent() if m.get("type") == "user_text"]
    assert len(sent_texts) == 1
    cid = sent_texts[0]["client_turn_id"]
    assert isinstance(cid, str)
    assert cid.startswith("webrtc-text:")
    assert app.page.evaluate("(id) => thisPageOwedClientTurnIds.has(id)", cid) is True

    # Hide tab and verify muted botAudio does NOT send answer_shown (so PushLedger pushes!).
    _set_hidden(app, True)
    app.page.evaluate("() => { speakerOverride = false; applySpeaker(); }")
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 91,
        "session_id": session_id,
        "text": "Muted reply",
        "language": "en",
        "owner_generation": "gen-1",
    })
    app.receive({
        "type": "answer_landed",
        "landing_id": "land-muted",
        "session_id": session_id,
        "assistant_turn_ids": [91],
        "client_turn_ids": [cid],
    })
    app.page.wait_for_timeout(400)
    shown_ids = [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]
    assert "land-muted" not in shown_ids

    # Now unmute and test REAL production event order:
    # 1) Turn 90 is currently sounding, while Turn 92 has only started (not sounding yet):
    #    Turn 90's audio MUST NOT spoof Turn 92's hidden answer_shown!
    # 2) Once Turn 92 becomes sounding with flat energy (silent RTP), STILL no ack.
    # 3) Once Turn 92's inbound-rtp audio energy rises, answer_shown MUST fire while hidden!
    app.page.evaluate(
        """() => {
            speakerOverride = true;
            applySpeaker();
            let paused = false;
            Object.defineProperty(botAudio, 'paused', {configurable: true, get: () => paused});
            window.__rtpSamples = 24000;
            window.__rtpEnergy = 0.5;
            __rtc.latest().getStats = async () => new Map([
                ['media', {id: 'media', type: 'inbound-rtp', kind: 'audio', codecId: 'codec',
                    totalSamplesReceived: window.__rtpSamples, concealedSamples: 0,
                    totalAudioEnergy: window.__rtpEnergy}],
                ['codec', {type: 'codec', clockRate: 48000}],
            ]);
        }"""
    )
    app.receive({
        "type": "answer_playout", "phase": "start", "session_id": session_id,
        "answer_turn_id": 90, "owner_generation": "gen-1",
    })
    app.receive({
        "type": "reply_speaking", "phase": "sounding", "session_id": session_id,
        "id": 90, "execution_id": "exec-90", "owner_generation": "gen-1",
    })
    app.receive({
        "type": "answer_playout", "phase": "start", "session_id": session_id,
        "answer_turn_id": 92, "owner_generation": "gen-1",
    })
    app.receive({
        "type": "transcript", "role": "assistant", "id": 92,
        "session_id": session_id, "text": "Audible hidden reply",
        "language": "en", "owner_generation": "gen-1",
    })
    # Preceding reply 90 has rising energy, but 92 is NOT sounding yet -> land-preceding MUST NOT ack!
    app.page.evaluate("() => { window.__rtpSamples = 30000; window.__rtpEnergy = 0.9; }")
    app.receive({
        "type": "answer_landed", "landing_id": "land-preceding", "session_id": session_id,
        "assistant_turn_ids": [92], "client_turn_ids": [cid],
    })
    app.page.wait_for_timeout(450)
    assert "land-preceding" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]

    # Now turn 92 becomes the sounding reply, first with flat energy (no ack), then rising energy (acks!).
    app.receive({
        "type": "reply_speaking", "phase": "sounding", "session_id": session_id,
        "id": 92, "execution_id": "exec-92", "owner_generation": "gen-1",
    })
    app.page.evaluate("() => { window.__rtpSamples = 36000; }")  # flat energy: still silent!
    app.receive({
        "type": "answer_landed", "landing_id": "land-audible", "session_id": session_id,
        "assistant_turn_ids": [92], "client_turn_ids": [cid],
    })
    app.page.wait_for_timeout(350)
    assert "land-audible" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]

    app.page.evaluate("() => { window.__rtpSamples = 42000; window.__rtpEnergy = 1.4; }")
    waited = 0
    while "land-audible" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"] and waited < 3000:
        app.page.wait_for_timeout(100)
        waited += 100
    assert "land-audible" in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]


def test_latched_multi_segment_cancel_discards_staged_segments(app: AppHarness) -> None:
    """Cancelling a latched multi-segment recording sends DELETE for the staged group and never finalizes."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.25;")
    app.reopen()

    staged: list[int] = []
    deleted_urls: list[str] = []
    finalized: list[str] = []

    def handle_segment(route: Route) -> None:
        url = route.request.url
        method = route.request.method.upper()
        if method == "DELETE":
            deleted_urls.append(url)
            route.fulfill(status=204, body="")
            return
        if url.endswith("/finalize"):
            finalized.append(url)
            route.fulfill(status=202, content_type="application/json", body="{}")
            return
        match = re.search(r"/voice-segments/[^/]+/(\d+)$", url)
        assert match is not None
        idx = int(match.group(1))
        staged.append(idx)
        raw = route.request.post_data_buffer or b""
        route.fulfill(
            status=202,
            content_type="application/json",
            body=json.dumps({
                "status": "staged",
                "segment_index": idx,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }),
        )

    app.page.route("**/api/sessions/*/voice-segments/**", handle_segment)
    _live_conversation(app)

    app.page.locator("#mic").click()
    wait_for_capture_progress(app, nonzero=True)
    waited = 0
    while len(staged) < 2 and waited < 6000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(staged) >= 2

    # Switching to hands-free cancels the latched recording immediately.
    app.page.locator("#hands-free").click()
    waited = 0
    while not deleted_urls and waited < 4000:
        app.page.wait_for_timeout(100)
        waited += 100
    assert len(deleted_urls) == 1, "cancelled multi-segment turn must DELETE its staged group"
    assert finalized == [], "cancelled multi-segment turn must never finalize"


def test_physical_hold_on_hide_drafts_cleanly_and_unmutes_bot_audio(app: AppHarness) -> None:
    """An unlatched physical press-and-hold drafts on hide, clears talk mute, and keeps peer alive."""
    _live_conversation(app)
    app.page.evaluate("() => { speakerOverride = true; applySpeaker(); }")
    assert app.page.evaluate("() => botAudio.muted") is False

    # Press and hold past HOLD_MS (200ms) without releasing.
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                pointerType: "touch", clientY: 200, bubbles: true,
            }),
        )"""
    )
    app.page.wait_for_function("() => document.getElementById('mic').getAttribute('aria-pressed') === 'true'", timeout=4000)
    assert app.page.evaluate("() => botAudio.muted") is True, "active hold mutes bot audio"
    wait_for_capture_progress(app, nonzero=True)

    # Tab hides mid-hold: physical hold must draft cleanly and restore botAudio.muted = false while keeping peer open.
    _set_hidden(app, True)
    app.page.wait_for_function("() => document.getElementById('mic').getAttribute('aria-pressed') === 'false'", timeout=4000)
    assert app.page.evaluate("() => botAudio.muted") is False, "talkContact mute must clear when physical hold drafts on hide"
    assert app.page.evaluate("() => peerConnectionId !== null") is True, "benign hide keeps WebRTC peer alive"


def test_owed_archived_reply_autoplays_when_live_missed_and_skips_unowed_turns(app: AppHarness) -> None:
    """Archived WAV fallback auto-plays an owed reply when live missed it, acks while hidden, and ignores un-owed turns."""
    import io
    import math
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        samples = b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / 16000)))
            for i in range(4000)
        )
        wav.writeframes(samples)
    tone_wav = buf.getvalue()

    played_audio_urls: list[str] = []

    def serve_audio(route: Route) -> None:
        played_audio_urls.append(route.request.url)
        route.fulfill(status=200, content_type="audio/wav", body=tone_wav)

    app.page.route("**/api/sessions/test-session/turns/*/audio", serve_audio)
    session_id = _live_conversation(app)

    # Submit a typed turn so this page owns its client_turn_id.
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("Answer me while hidden")
    app.page.locator("#send").click()
    sent_texts = [m for m in app.sent() if m.get("type") == "user_text"]
    assert len(sent_texts) == 1
    cid = sent_texts[0]["client_turn_id"]

    # Hide the page and deliver an un-owed assistant turn (different client_turn_id): MUST NOT auto-play!
    _set_hidden(app, True)
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 201,
        "session_id": session_id,
        "text": "Reply to another device",
        "language": "en",
        "has_audio": True,
        "reply_to_voice_turn_ids": ["other-device-turn"],
        "owner_generation": "gen-1",
    })
    app.page.wait_for_timeout(300)
    assert played_audio_urls == [], f"un-owed reply must not auto-play, got {played_audio_urls}"

    # Deliver an OWED assistant turn with stored audio (and NO live playout): MUST auto-play and ack answer_shown!
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 202,
        "session_id": session_id,
        "text": "Here is your owed archived reply",
        "language": "en",
        "has_audio": True,
        "reply_to_voice_turn_ids": [cid],
        "owner_generation": "gen-1",
    })
    app.receive({
        "type": "answer_landed",
        "landing_id": "land-owed-archived",
        "session_id": session_id,
        "assistant_turn_ids": [202],
        "client_turn_ids": [cid],
    })
    waited = 0
    while (
        not any("/turns/202/audio" in u for u in played_audio_urls)
        or "land-owed-archived" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]
    ) and waited < 5000:
        app.page.wait_for_timeout(100)
        waited += 100
    assert any("/turns/202/audio" in u for u in played_audio_urls), "owed reply must fetch & play archived WAV"
    assert "land-owed-archived" in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]
    # Wait briefly and verify turn 202 was fetched & played ONCE (never double-played).
    app.page.wait_for_timeout(400)
    assert sum(1 for u in played_audio_urls if "/turns/202/audio" in u) == 1, (
        f"owed archived reply played more than once: {played_audio_urls}"
    )


def test_v113_server_without_segment_capability_does_not_roll_over_or_post_segments(
    app: AppHarness,
) -> None:
    """Rollback safety: a server that omits voice_segment_upload_v1 disables rollover cleanly."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.2;")
    app.reopen()
    segment_requests: list[str] = []
    app.page.route(
        "**/api/sessions/*/voice-segments/**",
        lambda route: (segment_requests.append(route.request.url), route.fulfill(status=404, body="{}")),
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    observe_native_capture(app)
    app.receive({
        "type": "session",
        "session_id": "test-session",
        "resumed": False,
        "persona": "luna",
        "turns": [],
        "voice_intakes": [],
        "owner_generation": "gen-1",
        "capabilities": ["voice_turn_upload_v1"],  # NO voice_segment_upload_v1!
    })
    app.page.wait_for_function("() => openSessionId === 'test-session'", timeout=6000)

    app.page.locator("#mic").click()
    wait_for_capture_progress(app, nonzero=True)
    app.page.wait_for_timeout(600)
    app.page.locator("#mic").click()
    app.page.wait_for_timeout(400)
    assert segment_requests == [], f"must not call /voice-segments without capability: {segment_requests}"


def test_409_missing_segment_recovers_from_idb_and_finalizes_on_retry(app: AppHarness) -> None:
    """If finalize answers 409 missing_segments, the client restores PCM from IDB, re-uploads, and succeeds."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.25;")
    app.reopen()

    staged: dict[int, bytes] = {}
    upload_counts: dict[int, int] = {}
    finalize_attempts = 0
    accepted: list[dict[str, object]] = []

    def handle_segment(route: Route) -> None:
        nonlocal finalize_attempts
        url = route.request.url
        if url.endswith("/finalize"):
            finalize_attempts += 1
            body = cast(dict[str, object], json.loads(route.request.post_data or "{}"))
            if finalize_attempts == 1:
                # Simulate server restart/loss of segment 0 after initial 202 stage!
                staged.pop(0, None)
                route.fulfill(
                    status=409,
                    content_type="application/json",
                    body=json.dumps({"detail": "missing_segments", "missing_segments": [0]}),
                )
                return
            accepted.append(body)
            total = cast(int, body["total_segments"])
            stitched = b"".join(staged[i] for i in range(total))
            route.fulfill(
                status=202,
                content_type="application/json",
                body=json.dumps({
                    "status": "accepted",
                    "session_id": "test-session",
                    "turn_id": body["turn_id"],
                    "sample_count": len(stitched) // 2,
                    "sha256": hashlib.sha256(stitched).hexdigest(),
                }),
            )
            return
        match = re.search(r"/voice-segments/[^/]+/(\d+)$", url)
        assert match is not None
        idx = int(match.group(1))
        raw = route.request.post_data_buffer or b""
        staged[idx] = raw
        upload_counts[idx] = upload_counts.get(idx, 0) + 1
        route.fulfill(
            status=202,
            content_type="application/json",
            body=json.dumps({
                "status": "staged",
                "segment_index": idx,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }),
        )

    app.page.route("**/api/sessions/*/voice-segments/**", handle_segment)
    _live_conversation(app)

    mic = app.page.locator("#mic")
    mic.click()
    wait_for_capture_progress(app, nonzero=True)
    waited = 0
    while len(staged) < 2 and waited < 6000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(staged) >= 2
    mic.click()

    waited = 0
    while not accepted and waited < 8000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert finalize_attempts >= 2
    assert len(accepted) == 1
    assert upload_counts.get(0, 0) >= 2, "segment 0 must be re-uploaded from IDB after 409 missing_segments"


def test_media_session_play_clears_pause_silence(app: AppHarness) -> None:
    """MediaSession pause mutes live reply, and MediaSession play restores sound cleanly."""
    app.page.add_init_script(
        """(() => {
            const handlers = {};
            window.__mediaHandlers = handlers;
            Object.defineProperty(navigator, "mediaSession", {
                configurable: true,
                value: {
                    metadata: null,
                    playbackState: "none",
                    setActionHandler(action, fn) { handlers[action] = fn; },
                },
            });
        })()"""
    )
    app.reopen()
    _live_conversation(app)
    app.page.evaluate("() => { speakerOverride = true; applySpeaker(); syncMediaSessionState(); }")
    assert app.page.evaluate("() => botAudio.muted") is False

    app.page.evaluate("() => window.__mediaHandlers.pause?.()")
    assert app.page.evaluate("() => botAudio.muted") is True

    app.page.evaluate("() => window.__mediaHandlers.play?.()")
    assert app.page.evaluate("() => botAudio.muted") is False


def test_segmented_publication_fences_v113_and_survives_page_reload(app: AppHarness) -> None:
    """Segmented publications stay invisible to v113 (`segpub:`) and survive a full page reload."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.25;")
    app.reopen()

    staged: dict[int, bytes] = {}
    allow_finalize = False
    finalize_seen = 0
    accepted: list[dict[str, object]] = []

    def handle_segment(route: Route) -> None:
        nonlocal finalize_seen
        url = route.request.url
        if url.endswith("/finalize"):
            finalize_seen += 1
            body = cast(dict[str, object], json.loads(route.request.post_data or "{}"))
            if not allow_finalize:
                route.fulfill(status=503, content_type="application/json", body='{"detail":"offline"}')
                return
            accepted.append(body)
            total = cast(int, body["total_segments"])
            stitched = b"".join(staged[i] for i in range(total))
            route.fulfill(
                status=202,
                content_type="application/json",
                body=json.dumps({
                    "status": "accepted",
                    "session_id": "test-session",
                    "turn_id": body["turn_id"],
                    "sample_count": len(stitched) // 2,
                    "sha256": hashlib.sha256(stitched).hexdigest(),
                }),
            )
            return
        match = re.search(r"/voice-segments/[^/]+/(\d+)$", url)
        assert match is not None
        idx = int(match.group(1))
        raw = route.request.post_data_buffer or b""
        staged[idx] = raw
        route.fulfill(
            status=202,
            content_type="application/json",
            body=json.dumps({
                "status": "staged",
                "segment_index": idx,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }),
        )

    app.page.context.route("**/api/sessions/*/voice-segments/**", handle_segment)
    _live_conversation(app)

    mic = app.page.locator("#mic")
    mic.click()
    wait_for_capture_progress(app, nonzero=True)
    waited = 0
    while len(staged) < 2 and waited < 6000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(staged) >= 2

    # Click Stop while /finalize returns 503 so the publication remains durable in IndexedDB.
    mic.click()
    waited = 0
    while finalize_seen < 1 and waited < 6000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert finalize_seen >= 1

    # Inspect IndexedDB directly: v113 `publications` store must have 0 rows (rollback fence!),
    # while `checkpoint-pcm` holds both `segpub:` and `seg:` entries.
    idb_before = cast(
        dict[str, object],
        app.page.evaluate(
            """async () => {
                const db = await new Promise((resolve, reject) => {
                    const req = indexedDB.open("therapy-voice-capture-v62", 3);
                    req.onsuccess = () => resolve(req.result);
                    req.onerror = () => reject(req.error);
                });
                const tx = db.transaction(["publications", "checkpoint-pcm"], "readonly");
                const readAll = (store) => new Promise((res, rej) => {
                    const r = store.getAll();
                    r.onsuccess = () => res(r.result);
                    r.onerror = () => rej(r.error);
                });
                const [pubs, chunks] = await Promise.all([
                    readAll(tx.objectStore("publications")),
                    readAll(tx.objectStore("checkpoint-pcm")),
                ]);
                db.close();
                return {
                    v113Publications: pubs.length,
                    segPubKeys: chunks.filter(c => String(c.id).startsWith("segpub:")).map(c => c.id),
                    segKeys: chunks.filter(c => String(c.id).startsWith("seg:")).map(c => [c.id, c.first]),
                };
            }"""
        ),
    )
    assert idb_before["v113Publications"] == 0, f"segmented publication leaked into v113 store: {idb_before}"
    assert len(cast(list[object], idb_before["segPubKeys"])) == 1
    assert len(cast(list[object], idb_before["segKeys"])) >= 2

    # Allow /finalize and perform an ACTUAL full page reload (`app.reopen()`)!
    allow_finalize = True
    app.reopen()
    _live_conversation(app)

    waited = 0
    while not accepted and waited < 10000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(accepted) == 1, "reloaded page must hydrate segpub:+seg: from IDB and finalize"
    req = accepted[0]
    total = cast(int, req["total_segments"])
    assert total >= 3
    assert set(staged.keys()) >= set(range(total))


def test_interrupted_latched_recording_stays_as_recoverable_draft_and_sends_on_click(
    app: AppHarness,
) -> None:
    """A background mic mute cuts a latched multi-segment recording into a manual draft, never auto-discarded."""
    app.page.add_init_script("window.__therapyManualSegmentSeconds = 0.25;")
    app.reopen()

    staged: dict[int, bytes] = {}
    finalized: list[dict[str, object]] = []
    deleted_urls: list[str] = []

    def handle_segment(route: Route) -> None:
        url = route.request.url
        if route.request.method.upper() == "DELETE":
            deleted_urls.append(url)
            route.fulfill(status=204, body="")
            return
        if url.endswith("/finalize"):
            body = cast(dict[str, object], json.loads(route.request.post_data or "{}"))
            finalized.append(body)
            total = cast(int, body["total_segments"])
            stitched = b"".join(staged[i] for i in range(total))
            route.fulfill(
                status=202,
                content_type="application/json",
                body=json.dumps({
                    "status": "accepted",
                    "session_id": "test-session",
                    "turn_id": body["turn_id"],
                    "sample_count": len(stitched) // 2,
                    "sha256": hashlib.sha256(stitched).hexdigest(),
                }),
            )
            return
        match = re.search(r"/voice-segments/[^/]+/(\d+)$", url)
        assert match is not None
        idx = int(match.group(1))
        raw = route.request.post_data_buffer or b""
        staged[idx] = raw
        route.fulfill(
            status=202,
            content_type="application/json",
            body=json.dumps({
                "status": "staged",
                "segment_index": idx,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }),
        )

    app.page.context.route("**/api/sessions/*/voice-segments/**", handle_segment)
    _live_conversation(app)

    app.page.locator("#mic").click()
    wait_for_capture_progress(app, nonzero=True)
    _set_hidden(app, True)
    waited = 0
    while len(staged) < 2 and waited < 6000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(staged) >= 2

    # Simulate OS background audio-focus mute interrupting the microphone track.
    app.page.evaluate("() => micTrack.dispatchEvent(new Event('mute'))")
    app.page.wait_for_selector("[data-voice-unsent-send]", timeout=6000)

    # Return to visible: saved-draft toast appears, and VoiceOutbox does NOT auto-discard or auto-send!
    _set_hidden(app, False)
    app.page.wait_for_selector('.toast.show[data-notice="recording-interrupted-draft"]', timeout=4000)
    app.page.wait_for_timeout(600)
    assert deleted_urls == [], "VoiceOutbox must not auto-discard interrupted latched draft segments"
    assert finalized == [], "interrupted latched draft must wait for explicit owner Send click"
    assert app.page.locator("[data-voice-unsent-send]").count() == 1

    # Reload the page: manual draft card must rebuild from IndexedDB, still never auto-discarded!
    app.reopen()
    _live_conversation(app)
    app.page.wait_for_selector("[data-voice-unsent-send]", timeout=6000)
    assert deleted_urls == [], "reloaded VoiceOutbox must not auto-discard interrupted latched draft"
    assert finalized == [], "reloaded interrupted latched draft must wait for explicit owner Send click"

    # Owner explicitly clicks Send on the reloaded draft -> finalizes the full stitched recording!
    app.page.locator("[data-voice-unsent-send]").click()
    waited = 0
    while not finalized and waited < 8000:
        app.page.wait_for_timeout(150)
        waited += 150
    assert len(finalized) == 1
    assert cast(int, finalized[0]["total_segments"]) >= 2


def test_stale_outbox_never_defeats_app_lock_and_streamed_pre_bind_end_controls_push(
    app: AppHarness,
) -> None:
    """Stale outbox/archive entries do not spoof active background progress; Care streamed pre-bind end gates Push."""
    session_id = _live_conversation(app)

    # 1) Stale undelivered outbox + queued archive entries must NOT count as active background progress.
    app.page.evaluate(
        """() => {
            audioTurnOutbox.set("stale-turn", { turnId: "stale-turn", undelivered: true, messages: [] });
            owedArchivedReplyQueue.push({ key: "stale:1", sessionId: "test-session", turnId: "1" });
            Turn.reset();
        }"""
    )
    assert app.page.evaluate("() => hasActiveBackgroundProgress()") is False
    # Genuine live reply playback DOES count as active background progress.
    app.page.evaluate("() => { replyPlaying = true; }")
    assert app.page.evaluate("() => hasActiveBackgroundProgress()") is True
    app.page.evaluate(
        """() => {
            replyPlaying = false;
            audioTurnOutbox.delete("stale-turn");
            owedArchivedReplyQueue.length = 0;
        }"""
    )

    # 2) Care streamed-reply pre-bind completion while hidden:
    #    - Un-sounded pre-bind completion MUST NOT send answer_shown.
    #    - Sounded + rising-energy pre-bind completion MUST bind via stream_id and send answer_shown.
    _set_hidden(app, True)
    app.page.evaluate(
        """() => {
            speakerOverride = true;
            applySpeaker();
            let paused = false;
            Object.defineProperty(botAudio, 'paused', {configurable: true, get: () => paused});
            window.__rtpSamples = 10000;
            window.__rtpEnergy = 0.2;
            __rtc.latest().getStats = async () => new Map([
                ['media', {id: 'media', type: 'inbound-rtp', kind: 'audio', codecId: 'codec',
                    totalSamplesReceived: window.__rtpSamples, concealedSamples: 0,
                    totalAudioEnergy: window.__rtpEnergy}],
                ['codec', {type: 'codec', clockRate: 48000}],
            ]);
        }"""
    )

    # Case 2a: Pre-bind start -> end WITHOUT reply_speaking:sounding -> bind -> landing: NO ack!
    app.receive({
        "type": "answer_playout", "phase": "start", "session_id": session_id,
        "stream_id": "s-nosound", "execution_id": "e-nosound", "owner_generation": "gen-1",
    })
    app.page.wait_for_timeout(120)
    app.page.evaluate("() => { window.__rtpSamples = 20000; window.__rtpEnergy = 0.8; }")
    app.receive({
        "type": "answer_playout", "phase": "end", "session_id": session_id,
        "stream_id": "s-nosound", "execution_id": "e-nosound", "owner_generation": "gen-1",
        "completed": True, "audio_ms": 100,
    })
    app.page.wait_for_timeout(80)
    app.receive({
        "type": "transcript", "role": "assistant", "id": 94, "stream_id": "s-nosound",
        "session_id": session_id, "text": "Unsounded pre-bind reply", "language": "en",
        "owner_generation": "gen-1",
    })
    app.receive({
        "type": "answer_landed", "landing_id": "land-stream-nosound", "session_id": session_id,
        "assistant_turn_ids": [94], "client_turn_ids": [],
    })
    app.page.wait_for_timeout(400)
    assert "land-stream-nosound" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]

    # Case 2b: Pre-bind start -> reply_speaking:sounding -> rising energy -> end -> bind -> landing: ACKS!
    app.receive({
        "type": "answer_playout", "phase": "start", "session_id": session_id,
        "stream_id": "s-ok", "execution_id": "e-ok", "owner_generation": "gen-1",
    })
    app.receive({
        "type": "reply_speaking", "phase": "sounding", "session_id": session_id,
        "stream_id": "s-ok", "execution_id": "e-ok", "owner_generation": "gen-1",
    })
    app.page.wait_for_timeout(120)
    app.page.evaluate("() => { window.__rtpSamples = 32000; window.__rtpEnergy = 1.6; }")
    app.receive({
        "type": "answer_playout", "phase": "end", "session_id": session_id,
        "stream_id": "s-ok", "execution_id": "e-ok", "owner_generation": "gen-1",
        "completed": True, "audio_ms": 100,
    })
    app.page.wait_for_timeout(80)
    app.receive({
        "type": "transcript", "role": "assistant", "id": 95, "stream_id": "s-ok",
        "session_id": session_id, "text": "Sounded pre-bind reply", "language": "en",
        "owner_generation": "gen-1",
    })
    app.receive({
        "type": "answer_landed", "landing_id": "land-stream-ok", "session_id": session_id,
        "assistant_turn_ids": [95], "client_turn_ids": [],
    })
    waited = 0
    while "land-stream-ok" not in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"] and waited < 3000:
        app.page.wait_for_timeout(100)
        waited += 100
    assert "land-stream-ok" in [m.get("landing_id") for m in app.sent() if m.get("type") == "answer_shown"]


@pytest.mark.parametrize("width", [320, 390])
@pytest.mark.parametrize("key", ["voiceRecordingInterruptedDraft", "handsFreeBackgroundStopped"])
def test_background_notices_fit_within_phone_viewport_widths(
    app: AppHarness, width: int, key: str
) -> None:
    """New background continuity notices stay completely inside their toast container and phone viewport."""
    app.page.set_viewport_size({"width": width, "height": 667})
    _live_conversation(app)
    app.page.evaluate(
        """(key) => {
            window.Toast.show({
                message: window.I18n.t(key),
                duration: 6000,
                noticeKey: "test-" + key,
            });
        }""",
        key,
    )
    app.page.wait_for_selector(".toast.show", timeout=4000)
    metrics = app.page.evaluate(
        """() => {
            const toast = document.querySelector(".toast.show");
            const msg = toast.querySelector(".toast-message") || toast;
            const tr = toast.getBoundingClientRect();
            const mr = msg.getBoundingClientRect();
            return {
                viewportWidth: window.innerWidth,
                docOverflow: document.documentElement.scrollWidth > window.innerWidth,
                toastLeft: tr.left,
                toastRight: tr.right,
                toastWidth: tr.width,
                msgLeft: mr.left,
                msgRight: mr.right,
                msgOverflowX: msg.scrollWidth > msg.clientWidth + 1,
                text: msg.textContent.trim(),
            };
        }"""
    )
    assert metrics["text"], f"missing i18n copy for {key}"
    assert metrics["docOverflow"] is False, f"horizontal page overflow at {width}px: {metrics}"
    assert metrics["toastLeft"] >= 0, f"toast clipped left at {width}px: {metrics}"
    assert metrics["toastRight"] <= metrics["viewportWidth"] + 0.5, f"toast overflows right at {width}px: {metrics}"
    assert metrics["msgLeft"] >= metrics["toastLeft"] - 0.5, f"message outside toast left: {metrics}"
    assert metrics["msgRight"] <= metrics["toastRight"] + 0.5, f"message outside toast right: {metrics}"
    assert metrics["msgOverflowX"] is False, f"message overflows toast width at {width}px: {metrics}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_android_release_and_immediate_hide_keep_one_audio_session(app: AppHarness, kind: str) -> None:
    """A switch during release must not end the audio device and reopen it over the reply."""
    use_capture_kind(app, kind)
    _live_conversation(app)
    app.page.evaluate("""() => {
        Object.defineProperty(navigator, "userAgent", {value: "Android Chrome/159.0"});
        document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}));
    }""")
    wait_for_capture_progress(app, nonzero=True)
    app.page.evaluate("""() => {
        window.heldTrack = micTrack;
        window.heldGraph = captureGraph;
        document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
        Object.defineProperty(document, "hidden", {configurable: true, value: true});
        Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
        document.dispatchEvent(new Event("visibilitychange"));
    }""")
    app.page.wait_for_function("() => !hasNativeReleasedTurn()", timeout=8000)
    assert app.page.evaluate("() => heldTrack.readyState") == "live"
    assert app.page.evaluate("() => !heldTrack.enabled && captureGraph === heldGraph")
    assert app.page.evaluate("() => micSender?.track == null")
    _set_hidden(app, False)
    assert app.page.evaluate("() => micTrack === heldTrack && !micTrack.enabled")
    app.page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered");
        document.dispatchEvent(new CustomEvent("therapy:covered", {detail: {visualOnly: false}}));
    }""")
    assert app.page.evaluate("() => heldTrack.readyState") == "ended"


@pytest.mark.parametrize("android", [False, True])
def test_hidden_delayed_reply_is_heard_without_a_data_channel_landing(app: AppHarness, android: bool) -> None:
    """An echoed text gets its saved voice exactly once if the peer stops delivering events."""
    app.page.add_init_script(path=str(Path(__file__).with_name("reply_playback_fixture.js")))
    app.reopen()
    session = _live_conversation(app)
    app.page.evaluate("() => __replyProbe.ready")
    if android:
        app.page.evaluate("""() => {
            Object.defineProperty(navigator, "userAgent", {value: "Android Chrome/124.0"});
            __replyProbe.observeBufferedReply();
            const play = HTMLMediaElement.prototype.play;
            HTMLMediaElement.prototype.play = function () {
                if (document.hidden && this.src.includes("/turns/")) return new Promise(() => {});
                return play.call(this);
            };
        }""")
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("Answer while I am away")
    app.page.locator("#send").click()
    cid = next(m["client_turn_id"] for m in app.sent() if m.get("type") == "user_text")
    question: dict[str, object] = dict(id=76, session_id=session, role="user", text="Answer while I am away",
                                       client_turn_id=cid, modality="text")
    app.receive({"type": "transcript", "owner_generation": "gen-1", **question})
    reads: list[str] = []
    plays: list[str] = []

    def answer(route: Route) -> None:
        reads.append(route.request.url)
        ready = "turn=77" in route.request.url
        rows: list[dict[str, object]] = []
        if len(reads) == 1 or ready:
            rows.append(dict(id=77, session_id=session, role="assistant", text="Here I am",
                             has_audio=ready, answers_turn_id=76))
        if len(reads) == 1:
            rows.insert(0, question)
            rows.append(dict(id=78, session_id=session, role="assistant", text="Another device",
                             has_audio=True, answers_turn_id=75))
        route.fulfill(json={"turns": rows, "cursor": "next", "delta": len(reads) > 1,
                            "owner_generation": "gen-1", "voice_intakes": []})

    def audio(route: Route) -> None:
        plays.append(route.request.url)
        route.fulfill(status=200, content_type="audio/wav", body=reply_wav())

    app.page.route(re.compile(r"/api/sessions/test-session(?:\?.*)?$"), answer)
    app.page.route("**/api/sessions/test-session/turns/*/audio", audio)
    app.page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered", "therapy-visual-only");
        window.heard = [];
        document.addEventListener("therapy:archived-playback-ended", e => heard.push(e.detail));
    }""")
    _set_hidden(app, True)
    app.page.wait_for_function("() => __replyProbe.decodeTrace.at(-1)?.[10] >= 900", timeout=12000)
    assert app.page.evaluate("() => document.hidden")
    _set_hidden(app, False)
    app.receive({"type": "transcript", "session_id": session, "owner_generation": "gen-1",
                 "role": "assistant", "id": 77, "has_audio": True, "answers_turn_id": 76, "text": "Here I am"})
    _set_hidden(app, True)
    app.page.wait_for_function("() => heard.some(e => e.audible && Number(e.turnId) === 77)", timeout=14000)
    assert app.page.evaluate("() => document.hidden")
    assert len(plays) == 1
    assert plays[0].endswith("/77/audio")
    assert len(reads) == 2
    app.page.wait_for_function("() => __replyProbe.decodeTrace.at(-1)?.[10] >= 3980")
    assert app.page.evaluate("() => __replyProbe.starts") == [{"id": 77, "at": 0}]
    assert app.page.evaluate("() => __replyProbe.decoderReport(77).misdecodes") == 0
    assert app.page.evaluate("() => [...new Set(__replyProbe.decodeTrace.map(row => row[1]))]") == list(range(40))


@pytest.mark.parametrize("departure", ["lock", "switch", "restore"])
def test_delayed_hidden_reply_cannot_follow_the_owner_to_another_view(app: AppHarness, departure: str) -> None:
    session = _live_conversation(app)
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("My question")
    app.page.locator("#send").click()
    cid = next(m["client_turn_id"] for m in app.sent() if m.get("type") == "user_text")
    app.receive({"type": "transcript", "session_id": session, "owner_generation": "gen-1",
                 "role": "user", "id": 76, "text": "My question", "client_turn_id": cid, "modality": "text"})
    plays: list[str] = []

    def audio(route: Route) -> None:
        plays.append(route.request.url)
        route.fulfill(status=200, content_type="audio/wav", body=reply_wav())

    app.page.route("**/api/sessions/test-session/turns/*/audio", audio)
    app.page.route(re.compile(r"/api/sessions/test-session(?:\?.*)?$"), lambda route: route.fulfill(json={
        "owner_generation": "gen-2" if departure == "restore" else "gen-1",
        "turns": [{"role": "assistant", "session_id": session, "id": 77,
                   "answers_turn_id": 76, "text": "Other reply", "has_audio": True}],
    }))
    app.page.evaluate("""departure => {
        if (departure === "restore") {
            replaceAuthoritativeTranscript(openSessionId, [], "gen-2", "luna", []);
        } else if (departure === "switch") {
            setOpenSession("other-session");
            setOpenSession("test-session");
        } else {
            document.dispatchEvent(new CustomEvent("therapy:covered", {detail: {visualOnly: false}}));
            document.dispatchEvent(new CustomEvent("therapy:uncovered"));
        }
    }""", departure)
    _set_hidden(app, True)
    app.page.wait_for_timeout(3000)
    assert plays == []


def _start_hidden_android_reply(app: AppHarness, *, hold_fetch: bool = False) -> None:
    app.page.add_init_script(path=str(Path(__file__).with_name("reply_playback_fixture.js")))
    app.reopen()
    session = _live_conversation(app)
    app.page.evaluate("""() => {
        Object.defineProperty(navigator, "userAgent", {value: "Android Chrome/124.0"});
        __replyProbe.observeBufferedReply();
        window.ends = [];
        document.addEventListener("therapy:archived-playback-ended", e => ends.push(e.detail));
    }""")
    app.page.locator("#text-toggle").click()
    app.page.locator("#text").fill("Please reply")
    app.page.locator("#send").click()
    cid = next(m["client_turn_id"] for m in app.sent() if m.get("type") == "user_text")
    app.page.route("**/turns/77/audio", lambda route: route.fulfill(content_type="audio/wav", body=reply_wav()))
    if hold_fetch:
        app.page.evaluate("""() => {
            const send = window.fetch;
            window.fetch = async (...args) => {
                const response = await send(...args);
                if (String(args[0]).endsWith("/77/audio")) await new Promise(r => window.finishFetch = r);
                return response;
            };
        }""")
    _set_hidden(app, True)
    app.receive({"type": "transcript", "session_id": session, "owner_generation": "gen-1", "role": "assistant",
                 "id": 77, "has_audio": True, "reply_to_voice_turn_ids": [cid], "text": "Answer"})
    if hold_fetch:
        app.page.wait_for_function("() => !!window.finishFetch", timeout=5000)
        assert not app.page.evaluate("() => Companion.isPlayingArchivedAudibly()")
    else:
        app.page.wait_for_function("() => __replyProbe.decodeTrace.at(-1)?.[10] >= 400", timeout=5000)


@pytest.mark.parametrize("action", ["mute", "lock", "pause-and-resume", "lock-during-fetch"])
def test_android_buffered_reply_obeys_playback_controls(app: AppHarness, action: str) -> None:
    _start_hidden_android_reply(app, hold_fetch=action == "lock-during-fetch")
    if action == "mute":
        app.page.evaluate("() => document.getElementById('speaker').click()")
    elif action == "pause-and-resume":
        app.page.evaluate("() => Companion.stopPlayback()")
    else:
        app.page.evaluate("""() => {
            document.documentElement.classList.add("therapy-covered");
            document.dispatchEvent(new CustomEvent("therapy:covered", {detail: {visualOnly: false}}));
            window.finishFetch?.();
        }""")
    app.page.wait_for_timeout(200)
    assert not app.page.evaluate("() => Companion.isPlayingArchived()")
    stopped = app.page.evaluate("() => __replyProbe.decodeTrace.length")
    app.page.wait_for_timeout(300)
    assert app.page.evaluate("() => __replyProbe.decodeTrace.length") == stopped
    assert app.page.evaluate("() => ends") == []
    if action == "lock-during-fetch":
        assert app.page.evaluate("() => __replyProbe.starts") == []
    if action == "pause-and-resume":
        assert app.page.evaluate("() => Companion.resumePlayback()")
        app.page.wait_for_function("() => ends.length === 1", timeout=6000)
        assert app.page.evaluate("() => ends[0].audible")
        starts = app.page.evaluate("() => __replyProbe.starts")
        assert len(starts) == 2
        assert 0.39 <= starts[1]["at"] < 1


def test_resuming_buffered_reply_silences_the_new_live_answer(app: AppHarness) -> None:
    _start_hidden_android_reply(app)
    _set_hidden(app, False)
    app.page.evaluate("""async () => {
        const ctx = new AudioContext();
        const tone = ctx.createOscillator();
        const downlink = ctx.createMediaStreamDestination();
        tone.connect(downlink);
        tone.start();
        await ctx.resume();
        botAudio.srcObject = downlink.stream;
        await botAudio.play();
    }""")
    app.receive({"type": "transcript", "session_id": "test-session", "owner_generation": "gen-1",
                 "role": "assistant", "id": 78, "has_audio": True, "text": "Next reply"})
    app.receive({"type": "reply_speaking", "phase": "sounding", "session_id": "test-session",
                 "owner_generation": "gen-1", "execution_id": "reply-78", "id": 78})
    app.receive({"type": "presence", "state": "speaking"})
    app.page.wait_for_function("() => !Companion.isPlayingArchived() && !botAudio.paused && !botAudio.muted",
                               timeout=4000)
    live = app.page.locator('.msg[data-turn-id="78"] .play-button')
    assert app.page.evaluate("() => Companion.hasActiveLiveSpeaking()")
    app.page.locator('.msg[data-turn-id="77"] .play-button').click()
    app.page.wait_for_function("() => __replyProbe.starts.length === 2", timeout=3000)
    assert app.page.evaluate("() => botAudio.muted && Companion.isPlayingArchivedAudibly()")
    assert live.get_attribute("data-resume-at") is not None
    assert app.page.evaluate("() => __replyProbe.starts[1].at > 0")


@pytest.mark.parametrize("paused", [False, True])
def test_seeking_buffered_reply_to_end_waits_for_explicit_replay(app: AppHarness, paused: bool) -> None:
    _start_hidden_android_reply(app)
    _set_hidden(app, False)
    reply = app.page.locator('.msg[data-turn-id="77"]')
    button = reply.locator(".play-button")
    if paused:
        button.click()
    reply.locator(".wave-bars").press("End")
    cid = next(m["client_turn_id"] for m in app.sent() if m.get("type") == "user_text")
    app.receive({"type": "transcript", "session_id": "test-session", "owner_generation": "gen-1",
                 "role": "assistant", "id": 77, "has_audio": True, "reply_to_voice_turn_ids": [cid], "text": "Answer"})
    app.page.wait_for_timeout(200)
    assert not app.page.evaluate("() => Companion.isPlayingArchived()")
    assert app.page.evaluate("() => __replyProbe.starts") == [{"id": 77, "at": 0}]
    assert not app.page.evaluate("() => ends.some(e => e.audible)")
    assert not app.page.evaluate("() => Companion.resumePlayback()")
    button.click()
    app.page.wait_for_function("() => __replyProbe.starts.length === 2", timeout=3000)
    assert app.page.evaluate("() => __replyProbe.starts[1]") == {"id": 77, "at": 0}


@pytest.mark.ac1_native_rtc
@pytest.mark.realtime_audio
@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("android", [False, True])
def test_hidden_one_word_answer_is_heard_once_across_rtp_and_archive(
    app: AppHarness, live: bool, android: bool,
) -> None:
    """Feed the real transport's PCM and completion decision into the hidden client."""
    import io
    import wave
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from tests.suites.integration.test_pipecat_voice_archiver import run_live_playout

    pcm = (10000 * np.sin(2 * np.pi * 440 * np.arange(15_872) / 24_000)).astype("<i2").tobytes()
    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(run_live_playout, pcm, "one_word" if live else "dropped").result()
    [(saved, rate)] = result.archived
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(saved)
    page = app.page
    page.add_script_tag(path=str(Path(__file__).with_name("reply_playback_fixture.js")))
    session = _live_conversation(app)
    page.evaluate("""async pcm => {
        await __replyProbe.ready;
        await __replyProbe.prepareRtp(pcm);
        const receiver = __replyProbe.rtpPeers[1];
        __rtc.latest().getStats = receiver.getStats.bind(receiver);
    }""", (np.frombuffer(result.received or bytes(len(pcm)), dtype="<i2") / 32768).tolist())
    page.locator("#text-toggle").click()
    if android:
        page.evaluate("""() => {
            Object.defineProperty(navigator, "userAgent", {value: "Android Chrome/124.0"});
            __replyProbe.observeBufferedReply(7, 15872 / 24000);
        }""")
    page.locator("#text").fill("Name a colour")
    page.locator("#send").click()
    cid = next(m["client_turn_id"] for m in app.sent() if m.get("type") == "user_text")
    question = dict(id=6, session_id=session, role="user", text="Name a colour", client_turn_id=cid, modality="text")
    reply = dict(id=7, session_id=session, role="assistant", text="Azul.", answers_turn_id=6, has_audio=True)
    app.receive({"type": "transcript", "owner_generation": "gen-1", **question})
    page.route("**/api/sessions/test-session/turns/7/audio",
               lambda route: route.fulfill(content_type="audio/wav", body=buf.getvalue()))
    page.route(re.compile(r"/api/sessions/test-session(?:\?.*)?$"), lambda route: route.fulfill(json={
        "turns": [question, reply], "cursor": "next", "owner_generation": "gen-1", "voice_intakes": [],
    }))
    _set_hidden(app, True)
    start, end = [m for m in result.messages if m["type"] == "answer_playout"]
    app.receive({**start, "session_id": session, "owner_generation": "gen-1"})
    page.evaluate("() => __replyProbe.playClip()")
    page.wait_for_timeout(680)  # Seventeen 40 ms writes.
    app.receive({**end, "session_id": session, "owner_generation": "gen-1"})
    page.wait_for_function("() => messageForTurn('test-session', 7)?.dataset.audioUrl", timeout=8000)
    page.wait_for_timeout(1000)
    assert page.evaluate("() => document.hidden")
    seconds = page.evaluate("() => __replyProbe.voicedSeconds")
    source = "0" if live else "7"
    assert set(seconds) == {source}, seconds
    assert abs(seconds[source] - len(saved) / (2 * rate)) < 0.08, seconds
    _set_hidden(app, False)
    app.receive({"type": "transcript", "owner_generation": "gen-1", **reply})
    page.wait_for_timeout(800)
    assert page.evaluate("() => __replyProbe.voicedSeconds") == seconds
    assert page.evaluate("() => __replyProbe.starts.map(e => e.id)") == ([] if live else [7])
