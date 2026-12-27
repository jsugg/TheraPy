"""Independent startup and typing checks."""
from __future__ import annotations

import re
from os import getenv
from typing import cast

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_background_resume import DETAIL, TURNS
from tests.suites.dom.test_typed_chat_without_microphone import (
    _observe_ledger_input,  # pyright: ignore[reportPrivateUsage]
    _open_chat,  # pyright: ignore[reportPrivateUsage]
    _type_and_see_reply,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = pytest.mark.dom


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 ledger")
def test_second_press_after_stream_delivery_before_graph_attachment(app: AppHarness) -> None:
    _open_chat(app)
    _observe_ledger_input(app)
    app.page.evaluate("""() => {
        const setup = setupAudioCapture;
        setupAudioCapture = async (...args) => {
            await new Promise(resolve => { window.__rtypeAttach = resolve; });
            return setup(...args);
        };
        const node = captureGraph.ledger.renderNode;
        const post = node.port.postMessage.bind(node.port);
        window.__rtypeNullMarks = [];
        node.port.postMessage = (message, ...args) => {
            if (message.frameMark?.sourceEpoch === null) {
                window.__rtypeNullMarks.push(message.frameMark.markId);
            }
            return post(message, ...args);
        };
        window.__rtypePointer = (type, pointerId) => document.getElementById("mic")
            .dispatchEvent(new PointerEvent(type, {
                pointerId, isPrimary: true, button: 0, bubbles: true, cancelable: true,
            }));
        window.__rtypePointer("pointerdown", 1);
    }""")
    app.page.wait_for_function("() => !!window.__rtypeAttach && micTrack?.readyState === 'live'")
    result = app.page.evaluate("""() => {
        window.__rtypePointer("pointercancel", 1);
        window.__rtypePointer("pointerdown", 2);
        const waiting = captureGraph.ledger.waitingForMicrophone;
        const rows = nativeRows.size;
        const cue = document.getElementById("turn-status").textContent;
        window.__rtypePointer("pointercancel", 2);
        return {waiting, rows, cue, marks: window.__rtypeNullMarks, inputs: window.__coldLedgerInput};
    }""")
    app.page.evaluate("() => window.__rtypeAttach()")
    assert result == {"waiting": True, "rows": 0, "cue": "Starting microphone…", "marks": [], "inputs": []}


def test_typing_survives_reload_with_a_stored_conversation(app: AppHarness) -> None:
    app.refuse_microphone("NotAllowedError")
    _open_chat(app)
    _type_and_see_reply(app, "before reload")
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => window.__rtc.latest().getSenders()[0].track") is None

    app.api["/api/resumable"] = {"session_id": "test-session"}
    session = {**cast("dict[str, object]", DETAIL["session"]), "id": "test-session"}
    first_turn = {**TURNS[0], "session_id": "test-session", "text": "stored message", "modality": "text"}
    app.api["/api/sessions/test-session"] = {"session": session, "turns": [first_turn]}
    app.api["/api/offer"] = {**app.api["/api/offer"], "resumed": True, "turns": [first_turn]}
    app.page.reload()
    expect(app.page.locator("#chat .msg.user").last).to_contain_text("stored message")
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => window.__rtc.latest()") is None
    app.refuse_microphone("NotAllowedError")
    app.type_message("after reload")
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    sent = app.sent()[-1]
    assert re.fullmatch(r"webrtc-text:[0-9a-f]+", cast("str", sent.pop("client_turn_id")))
    assert sent == {"type": "user_text", "text": "after reload"}
    app.receive({"type": "transcript", "role": "assistant", "text": "Reply after reload"})
    expect(app.page.locator("#chat .msg.assistant").last).to_contain_text("Reply after reload")
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => window.__rtc.latest().getSenders()[0].track") is None


@pytest.mark.fake_clock
def test_typing_survives_offline_recovery_without_voice(app: AppHarness) -> None:
    app.refuse_microphone("NotAllowedError")
    _open_chat(app)
    app.go_offline()
    app.close_channel()
    app.drive("failed")
    assert app.transport == "offline"
    app.break_endpoint("/api/offer", 503)
    app.type_message("queued offline")
    app.page.wait_for_function("() => connectionAttempt === null")
    expect(app.page.locator("#chat .msg.user[data-queued]").last).to_contain_text("queued offline")
    assert app.microphone_requests == 0
    app.repair_endpoint("/api/offer")
    app.go_offline(False)
    app.type_message("reconnect now")
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    assert [m["text"] for m in app.sent() if m["type"] == "user_text"] == ["queued offline", "reconnect now"]
    _type_and_see_reply(app, "after reconnect")
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => window.__rtc.latest().getSenders()[0].track") is None


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_hands_free_attachment_failure_reports_microphone_error(app: AppHarness, warm: bool) -> None:
    _open_chat(app)
    if warm:
        assert app.page.evaluate("() => startVoiceInput()") is True
    peer = app.peer_id()
    app.page.evaluate("""() => {
        const sender = window.__rtc.latest().getSenders()[0];
        const replace = sender.replaceTrack.bind(sender);
        let rejectFirst = true;
        sender.replaceTrack = async track => {
            if (track && rejectFirst) {
                window.__rejectedVoiceRoute = true;
                throw new DOMException("Injected sender failure", "InvalidStateError");
            }
            await replace(track);
        };
        window.__repairVoiceRoute = () => { rejectFirst = false; };
    }""")
    app.page.locator("#hands-free").click()
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        # A capture ledger records hands-free itself: the live sender is never asked for the mic.
        app.page.wait_for_function(
            "() => voiceMicrophoneRequest === null && captureSource?.track === micTrack && micInputPolicyReady()"
        )
        observed = app.page.evaluate("""() => ({
            handsFree: document.getElementById("hands-free").getAttribute("aria-pressed"),
            rejected: window.__rejectedVoiceRoute ?? false,
            cause: document.getElementById("network-banner").dataset.cause ?? null,
            senderTrack: window.__rtc.latest().getSenders()[0].track?.readyState ?? null,
        })""")
        assert observed == {"handsFree": "true", "rejected": False, "cause": None, "senderTrack": None}
        app.page.locator("#focus-exit").click()
        _type_and_see_reply(app, "chat stays up after hands-free")
        assert app.peer_id() == peer
        return
    app.page.wait_for_function("() => voiceMicrophoneRequest === null && window.__rejectedVoiceRoute")
    _type_and_see_reply(app, "chat stays up after voice failure")
    observed = app.page.evaluate("""() => ({
        handsFree: document.getElementById("hands-free").getAttribute("aria-pressed"),
        cue: document.getElementById("turn-status").textContent,
        problem: document.getElementById("microphone-notice-text").firstChild?.dataset.i18n ?? null,
        senderTrack: window.__rtc.latest().getSenders()[0].track?.readyState ?? null,
    })""")
    assert observed == {
        "handsFree": "false", "cue": "", "problem": "outageMicrophoneUnavailable", "senderTrack": None,
    }
    expect(app.page.locator("#microphone-retry")).to_be_visible()
    assert app.transport == "connected"
    assert app.peer_id() == peer
    app.page.evaluate("() => window.__repairVoiceRoute()")
    app.page.locator("#microphone-retry").click()
    app.page.wait_for_function(
        "() => window.__rtc.latest().getSenders()[0].track?.readyState === 'live'"
    )
    expect(app.page.locator("#microphone-retry")).to_be_hidden()
    assert app.microphone_requests == 1
    assert app.peer_id() == peer
    assert len(app.offers) == 1


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 ledger")
def test_named_hold_released_before_grant_never_enters_ledger(app: AppHarness) -> None:
    _open_chat(app)
    _observe_ledger_input(app)
    app.page.evaluate("""() => {
        const open = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            await new Promise(resolve => { window.__rtypeGrant = resolve; });
            return open(...args);
        };
    }""")
    mic = app.page.locator("#mic")
    mic.hover()
    app.page.mouse.down()
    expect(mic).to_have_attribute("aria-pressed", "true")
    expect(app.page.locator("#turn-status")).to_have_text("Starting microphone…")
    app.page.mouse.up()
    expect(app.page.locator("#microphone-notice-text")).to_contain_text("The microphone didn't start.")
    app.page.evaluate("() => window.__rtypeGrant()")
    app.page.wait_for_function("() => !!captureSource")
    assert app.page.evaluate("() => window.__coldLedgerInput") == []
    assert not any(message["type"] == "audio_turn" for message in app.sent())
    expect(app.page.locator("[data-voice-unsent]")).to_have_count(0)


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 ledger")
def test_held_opening_stamp_follows_the_first_live_pcm_proof(app: AppHarness) -> None:
    _open_chat(app)
    _observe_ledger_input(app)
    app.page.evaluate("""() => {
        const setup = setupAudioCapture;
        setupAudioCapture = async (...args) => {
            window.__rtypeDeliveryAt = performance.now();
            await new Promise(resolve => { window.__rtypeAttach = resolve; });
            return setup(...args);
        };
        captureGraph.worker.addEventListener("message", ({data}) => {
            if (["render-first-pcm", "native-first-pcm"].includes(data.effect?.type)) {
                window.__rtypeFirstPcmAt ??= performance.now();
            }
        });
    }""")
    mic = app.page.locator("#mic")
    mic.hover()
    app.page.mouse.down()
    expect(mic).to_have_attribute("aria-pressed", "true")
    app.page.wait_for_function("() => !!window.__rtypeAttach")
    assert app.page.evaluate("() => window.__coldLedgerInput") == []
    app.page.evaluate("() => window.__rtypeAttach()")
    app.page.wait_for_function("() => window.__coldLedgerInput.some(row => row.type === 'arm')")
    proof = app.page.evaluate("""() => ({
        delivery: window.__rtypeDeliveryAt,
        live: window.__rtypeFirstPcmAt,
        arms: window.__coldLedgerInput.filter(row => row.type === "arm"),
    })""")
    app.page.mouse.up()
    assert len(proof["arms"]) == 1
    assert proof["delivery"] < proof["live"] <= proof["arms"][0]["pressMs"]


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 ledger")
def test_recovery_journals_a_source_free_press_without_mapping_it(app: AppHarness) -> None:
    _open_chat(app)
    app.page.locator("#hands-free").click()
    app.page.wait_for_function(
        """() => performance.getEntriesByName("capture.backend").some(
            entry => entry.detail.outcome === "success")"""
    )
    app.page.locator("#focus-exit").click()
    _observe_ledger_input(app)
    observed = app.page.evaluate("""() => {
        const graph = captureGraph.ledger;
        graph.detach();
        const post = graph.renderNode.port.postMessage.bind(graph.renderNode.port);
        const marks = [];
        graph.renderNode.port.postMessage = (message, ...args) => {
            if (message.frameMark?.sourceEpoch === null) marks.push(message.frameMark.markId);
            return post(message, ...args);
        };
        const pressUs = captureClockUs();
        const id = crypto.randomUUID();
        graph.input({type: "arm", id, mode: "manual", pressUs, deliveredUs: pressUs});
        graph.input({type: "cancel", id, atUs: captureClockUs()});
        return {marks, input: window.__coldLedgerInput.map(row => row.type)};
    }""")
    assert observed == {"marks": [], "input": ["arm", "cancel"]}
