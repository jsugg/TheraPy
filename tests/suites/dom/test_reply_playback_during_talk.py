"""E16b 11–16. Served v61/v62 shells, with deterministic peer delivery and real audio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import (
    ORIGIN,
    PIN_WORKLET_CAPTURE,
    AppHarness,
    wait_for_client,
)
from tests.suites.dom.ramp_microphone import route_stallable_worker, wait_for_phase
from tests.suites.dom.reply_playback_audio import reply_wav
from tests.utils.type_contracts import MarkerRequest

STATIC = Path(__file__).parents[3] / "src/therapy/server/static"
SESSION = "test-session"
MEDIA = f"/api/sessions/{SESSION}/turns"
WAIT = 5_000
AUDIBLE = 0.015

pytestmark = [pytest.mark.ac1_native_rtc, pytest.mark.realtime_audio]


@pytest.fixture(params=["v61-mstp", "v61-worklet", "v62-mstp", "v62-worklet"])
def shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name = cast("str", request.param)
    if name.startswith("v61"):
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    return name


@pytest.fixture
def live(shell: str, request: pytest.FixtureRequest) -> AppHarness:
    app: AppHarness = request.getfixturevalue("app")
    page = app.page
    page.add_init_script(
        path=str(Path(__file__).with_name("reply_playback_fixture.js"))
    )
    if shell.endswith("worklet"):
        page.add_init_script(PIN_WORKLET_CAPTURE)

    def watch_dock(route: Route) -> None:
        asset = route.request.url.split("localhost/", 1)[1]
        source = (STATIC / asset).read_text()
        if asset.startswith("ui/"):
            line = 'elements.halo?.style.setProperty("--mic-level", normalized.toFixed(3));'
            observation = """__replyProbe.level(normalized >= VOICE_THRESHOLD,
                performance.now() - state.lastVoiceAt >= ENDPOINT_TIMINGS[state.endpoint],
                state.handsFree);"""
        else:
            line = "// A render source's edges are sample indices of its own stream."
            observation = "if (handsFree) __replyProbe.detector(edge, source, sample ?? nativeUs);"
        assert source.count(line) == 1
        route.fulfill(
            content_type="text/javascript",
            body=source.replace(line, f"{line}\n{observation}"),
        )

    page.route("**/voice-dock.js", watch_dock)
    route_stallable_worker(app)
    page.goto(f"{ORIGIN}index.html")
    wait_for_client(page)
    _connect(app)
    assert page.evaluate("() => window.__therapyCaptureKind") == shell.split("-")[1]
    if os.getenv("THERAPY_PLAYBACK_MUTATIONS") or os.getenv(
        "THERAPY_PLAYBACK_PREPLAY_MUTATION"
    ):
        case = cast("MarkerRequest", request).node.name
        _mutate_player(
            app,
            case.split("[", 1)[0],
            hands_free="hands-free" in case,
        )
    _install(app)
    app.type_message("A question sent through this shell")
    assert any(
        message.get("text") == "A question sent through this shell"
        for message in app.sent()
    )
    page.locator("#text").blur()

    if os.getenv("THERAPY_PLAYBACK_EXPECT_PIN"):
        assert not (STATIC / "ui/reply-playback.js").exists()
    else:
        assert (STATIC / "ui/reply-playback.js").is_file()
    return app


def _connect(app: AppHarness) -> None:
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => !!captureGraph", timeout=WAIT)
    assert app.offers
    assert any(message.get("type") == "client_ready" for message in app.sent())


def _mutate_player(app: AppHarness, test: str, *, hands_free: bool = False) -> None:
    release = "      if (closed || contact !== token) return;\n      contact = null;"
    mutations = {
        "test_pointer_and_key_contact_block_auto_before_hold_promotion": (
            "      contact = token;",
            "      contact = null;",
        ),
        "test_releasing_talk_opens_output_while_the_recorder_drains": (
            release,
            release.replace("contact = null", "contact = token"),
        ),
        "test_latched_tap_follows_the_approved_speech_mute_rule": (
            release,
            release.replace("contact = null", "contact = token"),
        ),
        "test_refused_hands_free_stays_quiet_until_the_current_sources_endpoint": (
            "      episode = token;",
            "      episode = null;",
        ),
        "test_recording_stops_an_inflight_start_and_play_restarts_from_zero": (
            "      episode = token;\n      stop();"
            if hands_free
            else "      contact = token;\n      stop();",
            "      episode = token;"
            if hands_free
            else "      contact = token;\n      setTimeout(() => stop(), 250);",
        ),
        "test_returning_reply_gets_late_play_attachment_without_starting_by_itself": (
            "identity.registration !== registration",
            "false",
        ),
    }
    if os.getenv("THERAPY_PLAYBACK_PREPLAY_MUTATION"):
        assert (
            test == "test_recording_stops_an_inflight_start_and_play_restarts_from_zero"
        )
        before = """        if (!allowed(attempt)) {
          stop(attempt);
          return false;
        }
        await attempt.player.play();"""
        after = "        await attempt.player.play();"
    else:
        assert test in mutations, f"no mutation for {test}"
        before, after = mutations[test]
    source = (STATIC / "ui/reply-playback.js").read_text()
    assert source.count(before) == 1
    app.page.route(
        "**/ui/reply-playback.js",
        lambda route: route.fulfill(
            content_type="text/javascript", body=source.replace(before, after)
        ),
    )


def _install(app: AppHarness) -> None:
    app.page.evaluate("() => __replyProbe.ready")
    if (STATIC / "ui/reply-playback.js").is_file():
        app.page.add_script_tag(url="/ui/reply-playback.js")
    app.page.evaluate("() => __replyProbe.install(peerConnectionId)")
    app.page.evaluate("() => __replyProbe.prepareRtp()")
    if not (STATIC / "ui/reply-playback.js").exists():
        _audible(app, 0)
        app.page.evaluate("""() => {
          __replyProbe.clearRtp();
          return new Promise(resolve => setTimeout(() => {
            __replyProbe.peaks = {};
            resolve();
          }, 160));
        }""")


def _media(app: AppHarness, id_: int, held: list[Route] | None = None) -> None:
    def deliver(route: Route) -> None:
        if held is None:
            route.fulfill(content_type="audio/wav", body=reply_wav())
        else:
            held.append(route)

    app.page.route(
        f"**{MEDIA}/{id_}/audio", deliver, times=1 if held is not None else None
    )


def _message(id_: int) -> dict[str, object]:
    return {
        "type": "transcript",
        "role": "assistant",
        "language": "en",
        "text": f"Reply {id_} from the peer.",
        "session_id": SESSION,
        "id": id_,
    }


def _attach(id_: int) -> dict[str, object]:
    return {
        **_message(id_),
        "type": "transcript_audio",
        "has_audio": True,
        "peaks": [0.2, 0.8],
    }


def _reply(app: AppHarness, id_: int) -> None:
    _media(app, id_)
    app.receive(_message(id_))
    app.receive(_attach(id_))
    expect(
        app.page.locator(f'.msg.assistant[data-turn-id="{id_}"] .play-button')
    ).to_have_count(1)


def _auto(app: AppHarness, id_: int, **options: object) -> None:
    app.page.evaluate(
        "([id, options]) => { void __replyProbe.auto(id, options); }", [id_, options]
    )


def _talk(app: AppHarness, edge: str, input_: str = "pointer", id_: int = 1) -> None:
    app.page.evaluate("args => __replyProbe.talk(...args)", [edge, input_, id_])


def _peaks(app: AppHarness, ms: int = 240) -> dict[str, float]:
    return cast(
        "dict[str, float]",
        app.page.evaluate(
            "ms => new Promise(resolve => setTimeout(() => resolve(__replyProbe.peaks), ms))",
            ms,
        ),
    )


def _pre_hold_offer(
    app: AppHarness,
    id_: int,
    input_: str = "pointer",
    release: str = "up",
    pointer_id: int = 1,
) -> dict[str, float]:
    result = app.page.evaluate(
        """async ([id, input, release, pointerId]) => {
          const downAt = performance.now();
          __replyProbe.talk("down", input, pointerId);
          void __replyProbe.auto(id, {rtpOnly: true});
          await new Promise(resolve => setTimeout(resolve, 140));
          const peaks = {...__replyProbe.peaks};
          const pressed = document.getElementById("mic").getAttribute("aria-pressed");
          __replyProbe.talk(release, input, pointerId);
          return {peaks, pressed, elapsedMs: performance.now() - downAt};
        }""",
        [id_, input_, release, pointer_id],
    )
    print({"preHold": result, "holdMs": 200})
    assert result["elapsedMs"] < 200, (
        f"harness timing: down-to-release {result['elapsedMs']:.1f} ms exceeded "
        "HOLD_MS=200 ms; no product verdict"
    )
    assert result["pressed"] == "false"
    return cast("dict[str, float]", result["peaks"])


def _after_stop(app: AppHarness, id_: int, ms: int = 240) -> dict[str, float]:
    observation = app.page.evaluate(
        """([id, ms]) => new Promise(resolve => setTimeout(
          () => resolve(__replyProbe.stopObservation(id)), ms))""",
        [id_, ms],
    )
    print({"reply": id_, "stopObservation": observation})
    assert observation["decodeErrors"] == 0, observation
    return {str(id_): observation["violationPeak"]}


def _silent(peaks: dict[str, float], *ids: int) -> None:
    for id_ in ids:
        assert peaks.get(str(id_), 0) < AUDIBLE, (
            f"reply {id_} reached the output: {peaks}"
        )


def _audible(app: AppHarness, id_: int) -> None:
    try:
        app.page.wait_for_function(
            "([id, floor]) => __replyProbe.peaks[id] >= floor",
            arg=[id_, AUDIBLE],
            timeout=WAIT,
        )
    finally:
        print(app.page.evaluate("() => __replyProbe.diagnostics()"))


def _finish(app: AppHarness, id_: int) -> None:
    # On the pin this control is still RTP.
    if app.page.evaluate("id => Boolean(__replyProbe.audio(id))", id_):
        app.page.evaluate("id => __replyProbe.finish(id)", id_)
        app.page.wait_for_function(
            "id => __replyProbe.audio(id).ended", arg=id_, timeout=WAIT
        )


def _play(app: AppHarness, id_: int) -> None:
    button = app.page.locator(f'.msg.assistant[data-turn-id="{id_}"] .play-button')
    if app.page.locator("#focus-mode").is_visible():
        button.evaluate("el => el.click()")
    else:
        button.click()
    _audible(app, id_)


def _focus(app: AppHarness, id_: int, landing: str) -> None:
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {"id": SESSION},
        "turns": [_attach(id_)],
        "voice_intakes": [],
    }
    if not app.page.locator("#focus-mode").is_visible():
        app.page.locator("#hands-free").click()
    expect(app.page.locator("#focus-mode")).to_be_visible()
    app.receive(
        {
            "type": "answer_landed",
            "landing_id": landing,
            "session_id": SESSION,
            "client_turn_ids": ["turn-elsewhere"],
            "assistant_turn_ids": [id_],
            "cross_slot": True,
        }
    )


@pytest.mark.parametrize(
    ("input_", "release", "pointer_id"),
    [
        ("pointer", "cancel", 1),
        ("pointer", "cancel", 0),
        ("Enter", "up", 1),
        (" ", "up", 1),
    ],
    ids=["pointer-cancel", "pointer-zero", "enter", "space"],
)
def test_pointer_and_key_contact_block_auto_before_hold_promotion(
    live: AppHarness,
    input_: str,
    release: str,
    pointer_id: int,
) -> None:
    _reply(live, 11)
    _reply(live, 12)
    peaks = _pre_hold_offer(live, 11, input_, release, pointer_id)
    _finish(live, 11)
    _auto(live, 12, rtpOnly=True)
    _audible(live, 12)
    _silent(peaks, 11)


def test_releasing_talk_opens_output_while_the_recorder_drains(
    live: AppHarness,
) -> None:
    _reply(live, 21)
    _media(live, 22)
    live.receive(_message(22))
    live.page.evaluate("() => __replyProbe.speech(true)")
    _talk(live, "down")
    wait_for_phase(live, "begin")
    live.page.evaluate("""() => {
      const graph = captureGraph;
      if (graph.worker) {
        graph.worker.postMessage({cmd: '__stall', ms: 1200});
      } else {
        const post = graph.post.bind(graph);
        graph.post = event => {
          if (event.cmd === 'stop') __replyProbe.releaseTail = () => post(event);
          else post(event);
        };
      }
    }""")
    _auto(live, 21, rtpOnly=True)
    held = _peaks(live)
    _talk(live, "up")
    live.receive(_attach(22))
    _auto(live, 22, rtpOnly=True)
    _audible(live, 22)
    assert not any(message.get("phase") == "end" for message in live.sent())
    live.page.evaluate("() => __replyProbe.releaseTail?.()")
    _silent(held, 21)
    _finish(live, 22)
    _auto(live, 21)
    _silent(_peaks(live), 21)
    live.page.evaluate("() => __replyProbe.speech(false)")
    _play(live, 21)
    assert (
        live.page.evaluate(
            "() => __replyProbe.starts.find(start => start.id === 21).at"
        )
        == 0
    )


def test_latched_tap_follows_the_approved_speech_mute_rule(
    live: AppHarness, shell: str
) -> None:
    for id_ in (31, 32, 33, 34):
        _reply(live, id_)
    first = _pre_hold_offer(live, 31)
    if shell.startswith("v61"):
        expect(live.page.locator("#mic")).to_have_attribute("aria-pressed", "true")
        _auto(live, 32, rtpOnly=True)
        _audible(live, 32)
        _finish(live, 32)
        live.page.evaluate("() => __replyProbe.speech(true)")
        live.page.wait_for_function(
            "() => parseFloat(document.getElementById('mic').style.getPropertyValue('--mic-level')) > 0.045",
            timeout=WAIT,
        )
        _auto(live, 33, rtpOnly=True)
        _audible(live, 33)
        _finish(live, 33)
        _talk(live, "down", id_=2)
        _auto(live, 34, rtpOnly=True)
        second = _peaks(live)
        _talk(live, "up", id_=2)
    else:
        # On v62, a quick < 200 ms tap cancels cleanly instead of latching; once contact
        # ends, auto-replies are audible again, and a real hold mutes while held down.
        expect(live.page.locator("#mic")).to_have_attribute("aria-pressed", "false")
        _auto(live, 32, rtpOnly=True)
        _audible(live, 32)
        _finish(live, 32)
        _talk(live, "down", id_=2)
        expect(live.page.locator("#mic")).to_have_attribute("aria-pressed", "true", timeout=WAIT)
        _auto(live, 34, rtpOnly=True)
        second = _peaks(live)
        _talk(live, "up", id_=2)
        expect(live.page.locator("#mic")).to_have_attribute("aria-pressed", "false", timeout=WAIT)
    _silent(first, 31)
    _silent(second, 34)


def test_refused_hands_free_stays_quiet_until_the_current_sources_endpoint(
    live: AppHarness,
) -> None:
    for id_ in (41, 42, 43, 44):
        _reply(live, id_)
    live.page.locator("#hands-free").click()
    _auto(live, 41, rtpOnly=True)
    _audible(live, 41)
    _finish(live, 41)
    live.page.evaluate("""() => {
      __replyProbe.clearRtp();
      for (let i = 0; i < AUDIO_TURN_UNRESOLVED_MAX_TURNS; i++) unsentAudioTurnDrafts.set('full-' + i, {});
      __replyProbe.speech(true);
    }""")
    live.page.wait_for_function(
        "() => audioTurnStorageFullBubble?.isConnected", timeout=WAIT
    )
    assert live.page.evaluate("() => __replyProbe.edges.includes('onset')")
    assert not any(message.get("phase") == "begin" for message in live.sent())
    _auto(live, 42, rtpOnly=True)
    first = _peaks(live)
    _silent(first, 42)
    live.page.evaluate(
        "() => { __replyProbe.speech(false); __replyProbe.oldEndpoint(); __replyProbe.oldEpisode(); }"
    )
    _auto(live, 43, rtpOnly=True)
    short_pause = _peaks(live)
    assert live.page.evaluate("() => !__replyProbe.edges.includes('endpoint')")
    _finish(live, 43)
    live.page.wait_for_function(
        "() => __replyProbe.edges.includes('endpoint')", timeout=WAIT
    )
    _auto(live, 44, rtpOnly=True)
    _audible(live, 44)
    live.page.evaluate("() => unsentAudioTurnDrafts.clear()")
    _silent(short_pause, 43)


@pytest.mark.parametrize("trigger", ["pointer", "hands-free"])
@pytest.mark.parametrize("defer", [True, False], ids=["preparing", "play-pending"])
def test_recording_stops_an_inflight_start_and_play_restarts_from_zero(
    live: AppHarness,
    defer: bool,
    trigger: str,
) -> None:
    def begin(pointer_id: int) -> None:
        if trigger == "pointer":
            _talk(live, "down", id_=pointer_id)
            return
        onsets = live.page.evaluate(
            "() => __replyProbe.edges.filter(edge => edge === 'onset').length"
        )
        live.page.evaluate("() => __replyProbe.speech(true)")
        live.page.wait_for_function(
            "count => __replyProbe.edges.filter(edge => edge === 'onset').length > count",
            arg=onsets,
            timeout=WAIT,
        )

    def end(pointer_id: int) -> None:
        if trigger == "pointer":
            _talk(live, "cancel", id_=pointer_id)
            return
        endpoints = live.page.evaluate(
            "() => __replyProbe.edges.filter(edge => edge === 'endpoint').length"
        )
        live.page.evaluate("() => __replyProbe.speech(false)")
        live.page.wait_for_function(
            "count => __replyProbe.edges.filter(edge => edge === 'endpoint').length > count",
            arg=endpoints,
            timeout=WAIT,
        )

    id_ = 51
    held: list[Route] = []
    _reply(live, id_)
    _media(live, id_, held)
    live.page.evaluate("defer => { __replyProbe.deferPreparation = defer; }", defer)
    with live.page.expect_request(f"**{MEDIA}/{id_}/audio", timeout=WAIT):
        _focus(live, id_, "reply-load-race")
    if trigger == "pointer":
        live.page.locator("#focus-exit").click()
    begin(1)
    live.page.evaluate("id => __replyProbe.reset(id)", id_)
    assert len(held) == 1
    held[0].fulfill(content_type="audio/wav", body=reply_wav())
    _silent(_peaks(live, 350), id_)
    if defer:
        assert (
            live.page.evaluate(
                "id => __replyProbe.starts.filter(start => start.id === id).length",
                id_,
            )
            == 0
        )
    end(1)
    _play(live, id_)
    live.page.wait_for_function(
        "id => __replyProbe.audio(id)?.currentTime > 0.35", arg=id_, timeout=WAIT
    )
    begin(2)
    stopped = live.page.evaluate(
        """([id, trigger]) => {
      const audio = __replyProbe.audio(id);
      const state = trigger === "hands-free"
        ? __replyProbe.onsetStops.findLast(state => state.id === id)
        : {paused: audio.paused, time: audio.currentTime};
      if (trigger === "pointer") __replyProbe.reset(id);
      return {paused: state.paused, time: state.time};
    }""",
        [id_, trigger],
    )
    live.page.locator(f'.msg.assistant[data-turn-id="{id_}"] .play-button').evaluate(
        "button => button.click()"
    )
    _silent(_after_stop(live, id_), id_)
    assert stopped == {"paused": True, "time": 0}
    end(2)
    if trigger == "hands-free":
        live.page.locator("#focus-exit").click()
    live.page.locator("#speaker").click()
    expect(live.page.locator("#speaker")).to_have_attribute("aria-pressed", "false")
    _play(live, id_)
    assert (
        live.page.evaluate(
            "id => __replyProbe.starts.filter(start => start.id === id).at(-1).at", id_
        )
        == 0
    )


@pytest.mark.parametrize("order", ["text-first", "attachment-first"])
def test_returning_reply_gets_late_play_attachment_without_starting_by_itself(
    live: AppHarness,
    order: str,
) -> None:
    id_ = 61
    _media(live, id_)
    previous = live.peer_id()
    live.close_channel()
    _connect(live)
    assert live.peer_id() != previous
    live.page.evaluate("() => __replyProbe.reconnect(peerConnectionId)")
    events = [
        {**_message(id_), "owner_generation": "reply-generation"},
        {**_attach(id_), "owner_generation": "reply-generation"},
    ]
    if order == "attachment-first":
        events.reverse()
    live.page.evaluate("""() => {
      window.__quotaWrites = 0;
      const setItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function (key, value) {
        if (!key.startsWith('transcript:')) return setItem.call(this, key, value);
        window.__quotaWrites++;
        throw new DOMException('full', 'QuotaExceededError');
      };
    }""")
    for event in events:
        live.receive(event)
    play = live.page.locator(f'.msg.assistant[data-turn-id="{id_}"] .play-button')
    expect(play).to_have_count(1)
    for event in events:
        live.receive(event)
    assert live.page.evaluate("() => window.__quotaWrites") == 0
    with live.page.expect_console_message(
        lambda event: event.text == "[landing] old-reply-after-return playing",
        timeout=WAIT,
    ):
        _focus(live, id_, "old-reply-after-return")
    quiet = _peaks(live, 350)
    live.page.locator("#focus-exit").click()
    expect(live.page.locator(f'.msg.assistant[data-turn-id="{id_}"]')).to_have_count(1)
    expect(
        live.page.locator(f'.msg.assistant[data-turn-id="{id_}"] .play-button')
    ).to_have_count(1)
    _silent(quiet, id_)
    _play(live, id_)
