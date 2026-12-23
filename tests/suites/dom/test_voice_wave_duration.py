"""Observe the label on each voice message before and after media selection."""

from __future__ import annotations

import wave
from io import BytesIO

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom
UNKNOWN = "–:––"


def test_late_attachment_and_duration_update_the_existing_bubble(
    app: AppHarness,
) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    reply: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "id": 17,
        "session_id": "test-session",
        "text": "Here is my reply.",
        "language": "en",
    }
    app.receive(reply)
    bubble = app.page.locator(".msg.assistant").last
    expect(bubble).to_contain_text("Here is my reply.")

    app.receive({**reply, "type": "transcript_audio", "has_audio": True})
    button = bubble.locator(".play-button")
    expect(button).to_have_count(1)
    button.evaluate("node => { window.__voiceButton = node; }")
    app.receive(
        {
            **reply,
            "type": "transcript_audio",
            "has_audio": True,
            "audio_duration_ms": 34000,
        }
    )
    expect(bubble.locator(".voice-duration")).to_have_text("0:34")
    assert button.evaluate("node => node === window.__voiceButton") is True

    bubble.evaluate("""node => window.Companion.addPlayButton(node, "/another.wav")""")
    expect(bubble.locator(".voice-duration")).to_have_text(UNKNOWN)


def test_live_audio_can_enrich_a_bubble_already_in_the_durable_snapshot(
    app: AppHarness,
) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    reply: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "id": 17,
        "session_id": "test-session",
        "owner_generation": "generation",
        "text": "Here is my reply.",
        "language": "en",
        "has_audio": True,
    }
    app.page.evaluate(
        """reply => replaceAuthoritativeTranscript(
            reply.session_id, [reply], reply.owner_generation, null, [], reply.id
        )""",
        reply,
    )
    bubble = app.page.locator(".msg.assistant").last
    button = bubble.locator(".play-button")
    expect(button).to_have_count(1)
    button.evaluate("node => { window.__voiceButton = node; }")
    app.receive({**reply, "audio_duration_ms": 5000})
    expect(bubble.locator(".voice-duration")).to_have_text("0:05")
    assert button.evaluate("node => node === window.__voiceButton") is True


def test_unknown_duration_is_replaced_when_a_real_wav_loads(app: AppHarness) -> None:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * (8000 * 34))
    app.page.route(
        "**/real.wav",
        lambda route: route.fulfill(
            status=200,
            content_type="audio/wav",
            body=buffer.getvalue(),
        ),
    )
    app.page.evaluate("""() => {
      const bubble = document.createElement("div");
      bubble.className = "msg user";
      document.getElementById("chat").append(bubble);
      window.Companion.addPlayButton(bubble, "/real.wav");
    }""")
    bubble = app.page.locator(".msg.user").last
    label = bubble.locator(".voice-duration")
    expect(label).to_have_text(UNKNOWN)
    bubble.locator(".play-button").click()
    expect(label).to_have_text("0:34")
    assert (
        app.page.locator("audio[hidden][src$='/real.wav']").evaluate(
            "audio => audio.duration"
        )
        == 34
    )


def test_media_metadata_belongs_to_its_url_even_if_play_is_paused_or_fails(
    app: AppHarness,
) -> None:
    page = app.page
    page.evaluate("""() => {
      const media = window.__waveMedia = { currentSrc: "", duration: NaN, paused: true };
      Object.defineProperties(HTMLMediaElement.prototype, {
        currentSrc: {get: () => media.currentSrc},
        duration: {get: () => media.duration},
        paused: {get: () => media.paused},
      });
      HTMLMediaElement.prototype.load = () => {};
      HTMLMediaElement.prototype.play = () => {
        media.paused = false;
        return Promise.resolve();
      };
      HTMLMediaElement.prototype.pause = function () {
        media.paused = true;
        this.dispatchEvent(new Event("pause"));
      };
      for (const id of ["a", "b", "c"]) {
        const bubble = document.createElement("div");
        bubble.id = id;
        bubble.className = "msg user";
        document.getElementById("chat").append(bubble);
        window.Companion.addPlayButton(bubble, "/" + id + ".wav",
          id === "c" ? {durationMs: 623000} : {});
      }
    }""")

    def click(card: str) -> None:
        page.locator(f"#{card} .play-button").evaluate("button => button.click()")

    def event(card: str, seconds: int | None, event_type: str) -> None:
        page.evaluate(
            """([card, seconds, type]) => {
          const player = document.querySelector("audio[hidden][src]");
          window.__waveMedia.currentSrc = new URL("/" + card + ".wav", location.href).href;
          window.__waveMedia.duration = seconds ?? NaN;
          player.dispatchEvent(new Event(type));
        }""",
            [card, seconds, event_type],
        )

    a, b, c = (page.locator(f"#{card} .voice-duration") for card in ("a", "b", "c"))
    click("a")
    click("a")
    expect(page.locator("#a .play-button")).to_have_attribute(
        "data-i18n-aria", "playAudio"
    )
    event("a", 5, "loadedmetadata")
    expect(a).to_have_text("0:05")
    event("a", None, "error")
    expect(a).to_have_text("0:05")

    click("b")
    event("a", 5, "loadedmetadata")
    expect(b).to_have_text(UNKNOWN)
    event("b", None, "error")
    expect(b).to_have_text(UNKNOWN)
    event("b", 34, "durationchange")
    expect(b).to_have_text("0:34")
    expect(a).to_have_text("0:05")

    click("c")
    event("c", 5, "loadedmetadata")
    expect(c).to_have_text("10:23")
    expect(b).to_have_text("0:34")
    expect(page.locator("audio[hidden][src$='.wav']")).to_have_count(1)


def test_durable_history_enriches_an_existing_user_clip(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    row: dict[str, object] = {
        "id": 17,
        "type": "transcript",
        "role": "user",
        "language": "en",
        "text": "First clip",
        "session_id": "test-session",
        "modality": "voice",
        "has_audio": True,
        "client_turn_id": "recording-17",
    }
    app.receive(row)
    user = app.page.locator(".msg.user")
    label = user.locator(".voice-duration")
    expect(label).to_have_text(UNKNOWN)
    user.locator(".play-button").evaluate("node => { window.__originalUserPlayer = node; }")

    endpoint = "/api/sessions/test-session"
    answer = {
        "id": 18,
        "role": "assistant",
        "session_id": "test-session",
        "language": "en",
        "text": "Answer",
        "has_audio": False,
    }
    app.answer_once(endpoint, {
        "session": {"id": "test-session"},
        "turns": [{**row, "audio_duration_ms": 5000}, answer],
    })
    with app.page.expect_response(lambda response: response.url.endswith(endpoint)):
        app.receive({
            "type": "answer_landed",
            "landing_id": "duration-landing",
            "session_id": "test-session",
            "client_turn_ids": ["recording-17"],
            "assistant_turn_ids": [18],
        })
    expect(app.page.locator(".msg.assistant")).to_have_count(1)
    expect(user).to_have_count(1)
    expect(label).to_have_text("0:05")
    assert user.locator(".play-button").evaluate("node => node === window.__originalUserPlayer")


def test_opening_another_conversation_releases_the_clip_and_it_replays_on_return(app: AppHarness) -> None:
    page = app.page
    clip: dict[str, object] = {
        "id": 17,
        "role": "user",
        "language": "en",
        "text": "First clip",
        "session_id": "a",
        "modality": "voice",
        "has_audio": True,
        "audio_duration_ms": 5000,
    }
    app.api["/api/sessions/a"] = {"session": {"id": "a", "title": "A"}, "turns": [clip]}
    app.api["/api/sessions/b"] = {"session": {"id": "b", "title": "B"}, "turns": [
        {**clip, "id": 21, "session_id": "b", "text": "Second clip", "audio_duration_ms": 623000},
    ]}
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01\x02" * 80000)
    page.route("**/turns/17/audio", lambda route: route.fulfill(
        status=200, content_type="audio/wav", body=buffer.getvalue(),
    ))

    def switch(session_id: str) -> None:
        page.evaluate("""sessionId => document.dispatchEvent(new CustomEvent("therapy:session-open",
            {detail: {sessionId}}))""", session_id)
        expect(page.locator(f".msg.user[data-session-id='{session_id}'] .play-button")).to_have_count(1)

    switch("a")
    button = page.locator(".msg.user .play-button")
    button.click()
    page.wait_for_function("""() => {
        const selected = document.querySelector("audio[hidden][src$='/turns/17/audio']");
        return selected && selected.currentTime > 0.15;
    }""")
    switch("b")
    assert page.locator("audio[hidden]").evaluate(
        "audio => audio.paused && audio.getAttribute('src') === null"
    )
    switch("a")
    button.click()
    player = page.locator("audio[hidden][src$='/turns/17/audio']")
    page.wait_for_function("""() => {
        const selected = document.querySelector("audio[hidden][src$='/turns/17/audio']");
        return selected && selected.currentTime > 0.15;
    }""")
    assert player.evaluate("audio => !audio.paused")
    button.click()
    assert player.evaluate("audio => audio.paused")
    assert player.evaluate("audio => audio.currentTime") > 0.15
