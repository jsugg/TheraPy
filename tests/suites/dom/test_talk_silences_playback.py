"""Press talk while a reply is being heard: the reply stops before the owner speaks.

On Android the speaker bleeding into a recording is cancelled together with the
owner's voice, so a message recorded over a reply reaches the server wordless.
"""

from __future__ import annotations

import wave
from io import BytesIO
from typing import cast

import pytest
from playwright.sync_api import Locator, Route, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION = "test-session"


def reply(id_: int) -> dict[str, object]:
    return {
        "type": "transcript",
        "role": "assistant",
        "id": id_,
        "session_id": SESSION,
        "text": f"Reply {id_}.",
        "language": "en",
    }


def attach(id_: int) -> dict[str, object]:
    return {
        **reply(id_),
        "type": "transcript_audio",
        "has_audio": True,
        "audio_duration_ms": 4000,
    }


def tone_wav(seconds: int = 30) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x20\x00\xe0" * (4000 * seconds))
    return buffer.getvalue()


def serve_ranged(route: Route, body: bytes) -> None:
    """Answer as the server's FileResponse does: a browser only seeks into audio served with ranges."""
    requested = route.request.headers.get("range")
    if requested is None:
        route.fulfill(
            content_type="audio/wav", body=body, headers={"Accept-Ranges": "bytes"}
        )
        return
    first, _, last = requested.removeprefix("bytes=").partition("-")
    start, end = int(first), int(last) if last else len(body) - 1
    route.fulfill(
        status=206,
        content_type="audio/wav",
        body=body[start : end + 1],
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{len(body)}",
        },
    )


def live_conversation(app: AppHarness, presence: str | None = "listening") -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""async () => {
      const context = new AudioContext();
      const tone = context.createOscillator();
      const downlink = context.createMediaStreamDestination();
      tone.connect(downlink);
      tone.start();
      await context.resume();
      const audio = document.getElementById("bot-audio");
      audio.srcObject = downlink.stream;
      await audio.play();
    }""")
    app.page.wait_for_function(
        "() => { const a = document.getElementById('bot-audio'); return !a.paused && !a.muted; }"
    )
    if presence is not None:
        app.receive({"type": "presence", "state": presence})


def bubble(app: AppHarness, id_: int) -> Locator:
    return app.page.locator(f'.msg.assistant[data-turn-id="{id_}"]')


def expect_idle(item: Locator) -> None:
    expect(item.locator(".wave-bar.played")).to_have_count(0)
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(item.locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")
    expect(item.locator(".voice-wave")).not_to_have_attribute("data-live", "true")


def expect_cut_off(item: Locator) -> float:
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(item.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    assert item.locator(".wave-bar.played").count() > 0, (
        "talk rewound Luna's reply to 0:00"
    )
    expect(item.locator(".wave-bars")).not_to_have_attribute("aria-valuenow", "0")
    resume_at = item.locator(".play-button").get_attribute("data-resume-at")
    assert resume_at is not None
    assert float(resume_at) > 0
    return float(resume_at)


def speak(app: AppHarness, id_: int) -> Locator:
    app.receive(reply(id_))
    app.hear_reply(id_)
    app.receive(attach(id_))
    item = bubble(app, id_)
    app.page.wait_for_function(
        """id => {
          const root = document.querySelector(`.msg.assistant[data-turn-id='${id}']`);
          return root?.querySelectorAll('.wave-bar.played').length > 0
            && root.querySelector('.wave-bars').getAttribute('aria-valuenow') !== '0';
        }""",
        arg=id_,
    )
    return item


def press(app: AppHarness, input_: str) -> None:
    if input_ == "pointer":
        app.page.locator("#mic").hover()
        app.page.mouse.down()
    else:
        app.page.locator("#mic").focus()
        app.page.keyboard.down(input_)


def release(app: AppHarness, input_: str) -> None:
    if input_ == "pointer":
        app.page.mouse.up()
    else:
        app.page.keyboard.up(input_)


def finish_talk(app: AppHarness) -> None:
    mic = app.page.locator("#mic")
    if mic.get_attribute("aria-pressed") == "true":
        mic.click()
    expect(mic).to_have_attribute("aria-pressed", "false")


def bot_audio(app: AppHarness) -> dict[str, bool]:
    return app.page.evaluate("""() => {
      const audio = document.getElementById("bot-audio");
      return {muted: audio.muted, paused: audio.paused};
    }""")


def archive_position(app: AppHarness) -> list[dict[str, object]]:
    return app.page.evaluate("""() => [...document.querySelectorAll('audio[hidden]')]
      .map(a => ({paused: a.paused, time: a.currentTime}))""")


def play_archived_reply(app: AppHarness, id_: int) -> Locator:
    app.page.route(
        f"**/api/sessions/{SESSION}/turns/{id_}/audio",
        lambda route: route.fulfill(content_type="audio/wav", body=tone_wav()),
    )
    app.receive(reply(id_))
    app.receive(attach(id_))
    item = bubble(app, id_)
    item.locator(".play-button").click()
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && a.currentTime > 1.2)"
    )
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )
    return item


def expect_resumes_from(app: AppHarness, item: Locator, paused_at: float) -> None:
    item.locator(".play-button").click()
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused)"
    )
    [resumed] = archive_position(app)
    assert cast(float, resumed["time"]) >= paused_at, (
        f"playing again restarted the message at {resumed['time']}s, not at {paused_at}s"
    )
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )


@pytest.mark.parametrize("input_", ["pointer", " ", "Enter"])
def test_pressing_talk_pauses_the_archived_reply_where_it_was(
    app: AppHarness, input_: str
) -> None:
    live_conversation(app)
    item = play_archived_reply(app, 21)

    press(app, input_)

    [archive] = archive_position(app)
    assert archive["paused"] is True
    paused_at = cast(float, archive["time"])
    assert paused_at > 1.2, f"talk rewound the message to {paused_at}s"
    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    assert item.locator(".wave-bar.played").count() > 0, (
        "talk erased how far I had listened"
    )
    expect(item.locator(".wave-bars")).not_to_have_attribute("aria-valuenow", "0")
    expect(item.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    release(app, input_)
    finish_talk(app)

    assert archive_position(app) == [{"paused": True, "time": paused_at}]
    assert item.locator(".wave-bar.played").count() > 0
    expect_resumes_from(app, item, paused_at)


def test_pausing_a_message_and_playing_it_again_resumes_where_it_paused(
    app: AppHarness,
) -> None:
    live_conversation(app)
    item = play_archived_reply(app, 22)

    item.locator(".play-button").click()

    expect(item.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    [archive] = archive_position(app)
    assert archive["paused"] is True
    expect_resumes_from(app, item, cast(float, archive["time"]))


@pytest.mark.parametrize("input_", ["pointer", " "])
def test_pressing_talk_silences_live_speech_until_the_next_reply(
    app: AppHarness, input_: str
) -> None:
    live_conversation(app)
    item = speak(app, 31)

    press(app, input_)

    assert bot_audio(app) == {"muted": True, "paused": False}
    expect_cut_off(item)
    played = item.locator(".wave-bar.played").count()
    app.page.wait_for_timeout(250)
    expect_cut_off(item)
    assert item.locator(".wave-bar.played").count() == played
    assert bot_audio(app) == {"muted": True, "paused": False}

    release(app, input_)
    finish_talk(app)
    app.page.wait_for_function("() => !talkSilencesReplies")
    app.page.evaluate("() => Companion.onMicMode('push')")
    assert bot_audio(app) == {"muted": True, "paused": False}
    app.receive({"type": "presence", "state": "listening"})
    speak(app, 32)
    assert bot_audio(app) == {"muted": False, "paused": False}


def test_playing_a_reply_talk_cut_off_resumes_where_luna_stopped(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.route(
        f"**/api/sessions/{SESSION}/turns/81/audio",
        lambda route: serve_ranged(route, tone_wav(4)),
    )
    item = speak(app, 81)
    app.page.wait_for_timeout(1200)

    press(app, "pointer")
    resume_at = expect_cut_off(item)
    release(app, "pointer")
    finish_talk(app)
    app.receive({"type": "presence", "state": "listening"})

    item.locator(".play-button").click()
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && a.currentTime > 0)"
    )
    [resumed] = archive_position(app)
    assert cast(float, resumed["time"]) >= resume_at - 0.05, (
        f"the reply restarted at {resumed['time']}s, not where Luna stopped at {resume_at}s"
    )
    assert item.locator(".play-button").get_attribute("data-resume-at") is None
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => a.ended)",
        timeout=10_000,
    )

    item.locator(".play-button").click()
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && !a.ended)"
    )
    [again] = archive_position(app)
    assert cast(float, again["time"]) < resume_at - 0.5, (
        f"a finished reply played again from {again['time']}s instead of 0:00"
    )


def test_a_held_press_keeps_interrupted_speech_silent_until_the_next_reply(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.wait_for_function("() => !!captureGraph")
    speak(app, 41)
    mic = app.page.locator("#mic")

    press(app, "pointer")
    try:
        expect(mic).to_have_attribute("aria-pressed", "true", timeout=4_000)
        app.page.wait_for_timeout(250)
        assert bot_audio(app) == {"muted": True, "paused": False}
    finally:
        release(app, "pointer")

    expect(mic).to_have_attribute("aria-pressed", "false")
    app.page.wait_for_function("() => !talkSilencesReplies")
    assert bot_audio(app) == {"muted": True, "paused": False}
    app.receive({"type": "presence", "state": "listening"})
    speak(app, 42)
    app.page.wait_for_function("() => !document.getElementById('bot-audio').muted")


def test_a_press_with_nothing_playing_leaves_the_next_reply_live(
    app: AppHarness,
) -> None:
    live_conversation(app)
    press(app, "pointer")
    release(app, "pointer")
    finish_talk(app)

    speak(app, 51)
    assert bot_audio(app) == {"muted": False, "paused": False}


def test_the_speaker_switch_still_owns_reply_audio_after_talk(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.locator("#speaker").click()
    expect(app.page.locator("#speaker")).to_have_attribute("aria-pressed", "false")
    speak(app, 61)

    press(app, "pointer")
    release(app, "pointer")
    finish_talk(app)

    app.page.wait_for_function("() => !talkSilencesReplies")
    speaker = app.page.locator("#speaker")
    expect(speaker).to_have_attribute("aria-pressed", "false")
    assert bot_audio(app)["muted"] is True
    app.receive({"type": "presence", "state": "listening"})
    speak(app, 62)
    assert bot_audio(app) == {"muted": True, "paused": False}
    speaker.click()
    expect(speaker).to_have_attribute("aria-pressed", "true")
    app.page.wait_for_function("() => !document.getElementById('bot-audio').muted")


def test_switching_the_speaker_on_during_talk_does_not_unmute_the_reply(
    app: AppHarness,
) -> None:
    live_conversation(app)
    speak(app, 71)
    press(app, " ")
    speaker = app.page.locator("#speaker")
    speaker.evaluate("button => button.click()")
    speaker.evaluate("button => button.click()")
    expect(speaker).to_have_attribute("aria-pressed", "true")
    assert bot_audio(app) == {"muted": True, "paused": False}

    release(app, " ")
    finish_talk(app)
    app.page.wait_for_function("() => !talkSilencesReplies")
    app.receive({"type": "presence", "state": "listening"})
    speak(app, 72)
    app.page.wait_for_function("() => !document.getElementById('bot-audio').muted")


def test_message_audio_buffers_the_whole_reply(app: AppHarness) -> None:
    """Android Chrome buffers and seeks a `metadata`-preloaded element poorly."""
    live_conversation(app)
    play_archived_reply(app, 23)

    assert (
        app.page.evaluate("() => document.querySelector('audio[hidden]').preload")
        == "auto"
    )


def test_a_cut_off_shorter_than_a_percent_still_reads_as_progress(
    app: AppHarness,
) -> None:
    """A played bar and an `aria-valuenow` of 0 disagree: the first bar lights
    up as soon as Luna starts, so the value must not round down to 0 either."""
    live_conversation(app)
    app.receive(reply(33))
    app.hear_reply(33)
    app.receive({**attach(33), "audio_duration_ms": 3_600_000})
    item = bubble(app, 33)
    app.page.wait_for_function(
        "() => document.querySelectorAll(`.msg.assistant[data-turn-id='33'] .wave-bar.played`).length > 0"
    )

    press(app, " ")

    expect_cut_off(item)
    release(app, " ")
    finish_talk(app)


def test_playing_an_earlier_reply_keeps_where_luna_was_cut_off(
    app: AppHarness,
) -> None:
    live_conversation(app)
    app.page.route(
        f"**/api/sessions/{SESSION}/turns/91/audio",
        lambda route: serve_ranged(route, tone_wav()),
    )
    app.receive(reply(91))
    app.receive(attach(91))
    app.receive({"type": "presence", "state": "listening"})
    live = speak(app, 92)
    app.page.wait_for_timeout(600)

    bubble(app, 91).locator(".play-button").click()

    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused)"
    )
    expect_cut_off(live)


def test_a_play_tap_on_a_stalled_load_loads_again_from_where_luna_stopped(
    app: AppHarness,
) -> None:
    """Pause → Play on a load that never got data (Android Chrome) must not just
    call play() again on the stalled element: it loads again and keeps the
    point Luna was cut off at."""
    live_conversation(app)
    stalled: list[Route] = []

    def answer(route: Route) -> None:
        if not stalled:
            stalled.append(route)
            return
        serve_ranged(route, tone_wav(4))

    app.page.route(f"**/api/sessions/{SESSION}/turns/82/audio", answer)
    item = speak(app, 82)
    app.page.wait_for_timeout(1200)
    press(app, "pointer")
    resume_at = expect_cut_off(item)
    release(app, "pointer")
    finish_talk(app)
    app.receive({"type": "presence", "state": "listening"})
    button = item.locator(".play-button")

    button.click()
    expect(button).to_have_attribute("aria-label", "Pause message audio")
    app.page.wait_for_function(
        "() => document.querySelector('audio[hidden]')?.currentSrc"
    )
    button.click()
    expect(button).to_have_attribute("aria-label", "Play message audio")
    assert button.get_attribute("data-resume-at") is not None, (
        "a play that never started forgot where Luna stopped"
    )
    button.click()

    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && a.currentTime > 0)",
        timeout=5_000,
    )
    [resumed] = archive_position(app)
    assert cast(float, resumed["time"]) >= resume_at - 0.05, (
        f"the reply restarted at {resumed['time']}s, not where Luna stopped at {resume_at}s"
    )


def test_silent_manual_release_restores_playback_only_for_its_own_press(app: AppHarness) -> None:
    live_conversation(app)
    speak(app, 41)
    app.page.evaluate("""() => {
        userSpeakingBegan("first", "manual");
        userSpeakingEnded("first", "endpoint");
        userSpeakingBegan("second", "manual");
        userSpeakingEnded("second", "endpoint");
        applyGraphEffect(captureGraph, {type: "not-recorded", id: "first"});
    }""")
    assert bot_audio(app) == {"muted": True, "paused": False}
    app.page.evaluate('() => applyGraphEffect(captureGraph, {type: "not-recorded", id: "second"})')
    assert bot_audio(app) == {"muted": False, "paused": False}
