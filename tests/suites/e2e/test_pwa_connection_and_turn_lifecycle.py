import re
from typing import cast

import pytest
from playwright.sync_api import Error, Page, Response, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.pwa_helpers import agent_turn as _agent_turn
from tests.suites.e2e.pwa_helpers import dispatch_event as _dispatch_event
from tests.suites.e2e.pwa_helpers import (
    install_data_channel_probe as _install_data_channel_probe,
)
from tests.suites.e2e.pwa_helpers import open_claim_editors as _open_claim_editors
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
    warm_mic_for_gesture,
)
from therapy.observability.interactions import require_json_object


def _connect_from_the_home_screen(page: Page, server: str) -> None:
    """Open the app and start a conversation, through the controls the owner uses.

    Not the microphone: tapping the halo to get started is itself a tap, which
    latches listening on and leaves a turn open behind whatever the test meant
    to measure. Not ``#connect`` either — that one is ``sr-only``, a name for
    the action rather than a button anybody presses.
    """
    page.goto(f"{server}/")
    _start_conversation_from_home(page)


def _start_conversation_from_home(page: Page) -> None:
    # Narrow screens keep the conversations behind the hamburger; wide ones dock
    # the same list and drop the hamburger on purpose.
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=60_000)


def _press_the_halo(page: Page, milliseconds: int) -> None:
    """Press the microphone for a while and let go, with a real mouse.

    Synthesised pointer events were their own quiet lie: they skip pointer
    capture and carry ``isTrusted: false``, so the gesture under test was never
    the gesture the owner makes.
    """
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    if milliseconds:
        page.wait_for_timeout(milliseconds)
    page.mouse.up()


def _turn_phases(page: Page) -> list[str]:
    """The shape of the voice message on the wire: begin, chunk…, end."""
    return cast(
        "list[str]",
        page.evaluate(
            "() => window.__dcSent.filter(m => m && m.type === 'audio_turn')"
            ".map(m => m.phase)"
        ),
    )


def _turn_ids(page: Page) -> list[str]:
    """The same messages as `_turn_phases`, as `phase:turn_id` pairs."""
    return cast(
        "list[str]",
        page.evaluate(
            "() => window.__dcSent.filter(m => m && m.type === 'audio_turn')"
            ".map(m => `${m.phase}:${m.turn_id}`)"
        ),
    )


def _voice_events(page: Page) -> list[str]:
    """The dock gestures the app saw, as `event:detail` pairs.

    A second `begin` says a second message opened; only the gesture that opened
    it says which path did — a fresh `tap` and a VAD-driven `hands-free` turn are
    the same word on the wire.
    """
    assert_v62_capture_probe_clean(page)
    return cast("list[str]", page.evaluate("() => window.__voiceEvents"))


def test_a_held_press_through_a_pause_is_still_one_message(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: I stop to think mid-sentence and it waits for the rest.

    A pause used to read as end-of-turn, so the companion answered halfway
    through and talked over the remainder. Holding the button says the message
    is not finished, and nothing but letting go may end it — one message, one
    id, however long the silence in the middle runs.

    The suppression itself no longer travels as its own message: a held turn is
    recorded whole on this side and the server brackets it on arrival, so what
    is checkable from here — and what the owner would feel go wrong — is the
    count.
    """
    page = webrtc_page
    _install_data_channel_probe(page)
    _connect_from_the_home_screen(page, e2e_server)

    page.evaluate("() => { window.__dcSent.length = 0; }")
    # Past HOLD_MS so this is a hold, then a pause longer than the 1.2s the
    # endpointer would once have called the end of the sentence.
    _press_the_halo(page, 260 + 1_400)
    # The message is on the wire once its `end` is and no stop is still owed.
    page.wait_for_function(
        """() => window.__dcSent.some(
            (m) => m && m.type === 'audio_turn' && m.phase === 'end'
          ) && stoppingTurns.length === 0
            && (!window.__v62CaptureProbe?.workers
              || window.__v62CaptureProbe.ledgerPending().length === 0)""",
        timeout=10_000,
    )

    phases = _turn_phases(page)
    assert phases.count("begin") == 1, (
        f"one held press opened {phases.count('begin')} messages: {phases}"
    )
    assert phases.count("end") == 1, (
        f"my pause closed the message {phases.count('end')} times: {phases}"
    )
    ids = page.evaluate(
        "() => new Set(window.__dcSent.filter(m => m && m.type === 'audio_turn')"
        ".map(m => m.turn_id)).size"
    )
    assert ids == 1, f"one held press was split across {ids} messages"


def test_a_tap_keeps_listening_until_i_tap_again(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: a quick tap latches, so I can talk without holding anything.

    Hold and tap are the same button and differ only in how long it is pressed,
    which makes it easy to break one while fixing the other. A tap that closed
    the message on release would cut off everyone who taps and then speaks.
    """
    page = webrtc_page
    _install_data_channel_probe(page)
    _connect_from_the_home_screen(page, e2e_server)

    warm_mic_for_gesture(page)
    page.evaluate("() => { window.__dcSent.length = 0; }")
    _press_the_halo(page, 0)
    page.wait_for_timeout(400)
    phases = _turn_phases(page)
    held = page.evaluate("() => window.__v62CaptureProbe?.workers > 0 ? window.__v62CaptureProbe.held().length : null")
    open_count = phases.count("begin") if held is None else held
    assert open_count == 1, f"a tap did not open exactly one captured turn: {phases}, held={held}"
    assert phases.count("end") == 0, (
        f"the tap closed my message before I had said anything: {phases}"
    )

    # Still open a full endpointing interval later — nothing but my second tap
    # decides this message is over.
    page.wait_for_timeout(1_400)
    assert _turn_phases(page).count("end") == 0, "my message closed while I was talking"

    _press_the_halo(page, 0)
    # The message is on the wire once its `end` is and no stop is still owed.
    page.wait_for_function(
        """() => window.__dcSent.some(
            (m) => m && m.type === 'audio_turn' && m.phase === 'end'
          ) && stoppingTurns.length === 0
            && (!window.__v62CaptureProbe?.workers
              || window.__v62CaptureProbe.ledgerPending().length === 0)""",
        timeout=10_000,
    )
    phases = _turn_phases(page)
    assert phases.count("end") == 1, (
        f"my second tap did not close the message: {phases}"
    )
    # Ids alongside the phases: a `begin` replayed by the outbox onto a new
    # channel and a `begin` that opened a second message are the same word on
    # the wire, and only the turn id tells them apart.
    ids = _turn_ids(page)
    events = _voice_events(page)
    assert phases.count("begin") == 1, (
        f"tapping to stop opened another message: {phases} ids={ids} "
        f"events={events}"
    )


def test_live_connection_renders_transcript_presence_and_resume_flow(
    webrtc_page: Page, fresh_e2e_server: str
) -> None:
    page = webrtc_page
    console_errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            console_errors.append(message.text) if message.type == "error" else None
        ),
    )
    page.on("pageerror", lambda error: console_errors.append(str(error)))
    # Prove presence is *server-pushed*, not merely inferred (phase C): tap the
    # chat data channel and record every message the client receives on it.
    _install_data_channel_probe(page)
    # Fresh isolated store → nothing to resume yet.
    page.goto(f"{fresh_e2e_server}/")
    expect(page.locator("#connect")).to_have_text("Start conversation", timeout=15_000)

    _start_conversation_from_home(page)
    expect(page.locator("#controls")).to_be_visible()

    page.locator("#text-toggle").click()
    page.locator("#text").fill("Hello from the browser test.")
    page.locator("#send").click()

    sent = page.evaluate("() => window.__dcSent")
    text_index = next(
        i for i, message in enumerate(sent) if message["type"] == "user_text"
    )
    assert sent[text_index - 1] == {"type": "voice_replies", "enabled": True}

    # The user's typed turn renders immediately, client-side.
    expect(page.locator("#chat .msg.user").last).to_contain_text(
        "Hello from the browser test."
    )
    # The assistant reply renders from the data-channel transcript — the whole
    # point of the render path. Generous timeout: the isolated server pays a
    # cold model load and gemma runs on CPU.
    expect(page.locator("#chat .msg.assistant").last).to_be_visible(timeout=120_000)

    # Companion presence layer is live and driven off the machine status: the
    # pill left "offline" once connected, and the assistant bubble is decorated
    # with the avatar's name (companion.js observing #status and #chat).
    expect(page.locator("#presence")).to_have_attribute(
        "data-presence", re.compile(r"listening|speaking|thinking")
    )
    expect(page.locator("#chat .msg.assistant .assistant-name").last).to_have_text(
        "Luna"
    )

    # The pipeline actually pushed authoritative presence over the data channel:
    # the typed turn drives thinking→listening server-side, so at least one
    # presence message with a server-witnessable state must have arrived. This
    # is what distinguishes the pushed path from the client-side inference.
    pushed_states = page.evaluate(
        "() => (window.__dcMessages || [])"
        ".filter((m) => m && m.type === 'presence').map((m) => m.state)"
    )
    # Census of every captured data-channel message type: on a red this
    # distinguishes "presence frames lost in delivery" (other types arrived)
    # from "the pipeline never emitted one" (channel silent overall).
    dc_type_census = page.evaluate(
        "() => ((window.__dcMessages || []).map((m) => m && m.type))"
    )
    assert pushed_states, (
        f"no server-pushed presence message arrived; dc message types: {dc_type_census}"
    )
    assert set(pushed_states) <= {"listening", "thinking", "speaking"}, pushed_states

    page.locator("#speaker").click()
    expect(page.locator("#speaker")).to_have_attribute("aria-pressed", "false")
    assert page.evaluate("() => document.getElementById('bot-audio').muted") is True
    assert page.evaluate("() => window.__dcSent.at(-1)") == {
        "type": "voice_replies",
        "enabled": False,
    }
    page.locator("#speaker").click()
    expect(page.locator("#speaker")).to_have_attribute("aria-pressed", "true")
    assert page.evaluate("() => window.__dcSent.at(-1)") == {
        "type": "voice_replies",
        "enabled": True,
    }

    page.locator("#hands-free").click()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
    page.locator("#hands-free").click()

    page.locator("#more").click()
    page.locator('.sheet .opt[data-id="voice"]').click()
    page.locator('.sheet .opt[data-id="patient"]').click()
    assert page.evaluate("localStorage.getItem('voiceEndpoint')") == "patient"
    assert page.evaluate("window.VoiceDock.endpoint()") == "patient"
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")

    # A session with real turns now exists, so reconnecting would resume it:
    # the landing button must say so (the empty-probe guard, Hardening 9).
    assert not console_errors, console_errors
    console_errors.clear()

    # Coming back to the app shows the conversation without joining it. Reading
    # and connecting used to be the same act, so a reopen spent a microphone
    # prompt and a peer on someone who might only want to re-read something.
    offers: list[str] = []
    page.on(
        "request",
        lambda request: (
            offers.append(request.url) if "/api/offer" in request.url else None
        ),
    )
    page.goto(f"{fresh_e2e_server}/")
    expect(page.locator("#connect")).to_have_text("Resume conversation", timeout=15_000)
    expect(page.locator("#chat .msg.user").first).to_contain_text(
        "Hello from the browser test.", timeout=60_000
    )
    assert offers == [], f"reopening the app connected on its own: {offers}"

    # Activation is the first message sent, and it joins the conversation being
    # read rather than opening one of its own.
    with page.expect_request(re.compile(r"/api/offer\?session=")) as resume_offer:
        page.locator("#text-toggle").click()
        page.locator("#text").fill("Back again.")
        page.locator("#send").click()
    assert resume_offer.value.method == "POST"
    # End the real peer deterministically; browser-context teardown does not
    # guarantee a pagehide event before the next test starts.
    page.evaluate("() => disconnectVoice()")
    assert console_errors in ([], ["Failed to load resource: net::ERR_FAILED"])


def _remember_console(sink: list[tuple[str, str]], level: str, text: str) -> None:
    """Collect a console line, and say the bad ones out loud as they arrive.

    The journey asserts on its console at the very end. Anything that fails
    earlier -- and a failed connection fails much earlier, at the first thing
    that waits on a reply -- discards the list unread, which is precisely when
    its contents are worth having. Printing at arrival costs nothing on the
    happy path (pytest withholds a passing test's output) and survives every
    failure path (it releases a failing one's).
    """
    sink.append((level, text))
    if level == "error":
        print(f"[journey-console-error] {text}", flush=True)


def _remember_page_error(sink: list[str], text: str) -> None:
    """Collect an uncaught page exception, and say it as it arrives."""
    sink.append(text)
    print(f"[journey-page-error] {text}", flush=True)


def _remember_refusal(sink: list[str], response: Response) -> None:
    """Record which request a browser console error is actually about.

    The console says only `Failed to load resource: ... 503`, with no URL and no
    method, so five identical lines can be five different endpoints. This server
    has five distinct 503 sites and the console text tells them apart not at all,
    which leaves the journey's console assertion unable to name its own defect --
    and guessing at the endpoint afterwards is how a diagnosis becomes a story.
    The body is bounded because a refusal's reason is short and a page is not.
    """
    if response.status < 400:
        return
    try:
        detail = response.text()[:200]
    except Error:  # A response the browser discarded has no body to read.
        detail = "<unavailable>"
    line = f"{response.request.method} {response.url} -> {response.status} {detail}"
    sink.append(line)
    print(f"[journey-refusal] {line}", flush=True)


@pytest.mark.block_service_worker
@pytest.mark.browser_process_isolated
def test_companion_full_user_journey_completes_without_browser_errors(
    full_user_journey_page: Page, full_user_journey_server: str
) -> None:
    """Run the full companion journey against a real backend, in a browser."""
    page = full_user_journey_page
    console_messages: list[tuple[str, str]] = []
    page_errors: list[str] = []
    refusals: list[str] = []
    page.on(
        "console",
        lambda message: _remember_console(console_messages, message.type, message.text),
    )
    page.on("pageerror", lambda error: _remember_page_error(page_errors, str(error)))
    page.on("response", lambda response: _remember_refusal(refusals, response))
    seed = _agent_turn(
        page,
        full_user_journey_server,
        "A late meeting drains my energy.",
        finalize=True,
    )
    seed_session_id = seed.get("session_id")
    assert isinstance(seed_session_id, str)
    _install_data_channel_probe(page)

    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{full_user_journey_server}/")
    expect(page.locator("#connect")).to_have_text("Start conversation", timeout=15_000)

    page.locator("#mic").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=60_000)
    page.locator("#text-toggle").click()
    page.locator("#text").fill("I want to reflect on a demanding day.")
    page.locator("#send").click()
    expect(page.locator("#chat .msg.user").last).to_contain_text(
        "I want to reflect on a demanding day."
    )
    expect(page.locator("#chat .msg.assistant").last).to_be_visible(timeout=120_000)
    sent = page.evaluate("() => window.__dcSent")
    text_index = next(
        index for index, message in enumerate(sent) if message["type"] == "user_text"
    )
    assert sent[text_index - 1] == {"type": "voice_replies", "enabled": True}

    sessions_response = page.request.get(f"{full_user_journey_server}/api/sessions")
    assert sessions_response.ok, sessions_response.text()
    sessions_payload = require_json_object(sessions_response.json(), "sessions payload")
    raw_sessions = sessions_payload.get("sessions")
    assert isinstance(raw_sessions, list)
    sessions = [require_json_object(item, "session") for item in raw_sessions]
    active_session = next(item for item in sessions if item.get("ended_at") is None)
    active_session_id = active_session.get("id")
    assert isinstance(active_session_id, str)

    page.locator("#history").click()
    expect(page.locator("#sessions-panel")).to_have_attribute("aria-hidden", "false")
    seed_card = page.locator(f'[data-session-id="{seed_session_id}"] .session-card')
    expect(seed_card).to_be_visible(timeout=15_000)
    box = seed_card.bounding_box()
    assert box is not None
    pointer = {
        "pointerId": 1,
        "isPrimary": True,
        "button": 0,
        "clientX": box["x"] + 30,
        "clientY": box["y"] + 30,
    }
    _dispatch_event(seed_card, "pointerdown", pointer)
    rename = page.locator(".session-rename-input")
    # Hold until the long-press editor appears (LONG_PRESS_MS=550 plus slack):
    # releasing early clears the rename timer, so this visibility expect IS
    # the hold duration — no blind sleep between down and up.
    try:
        expect(rename).to_be_visible(timeout=3_000)
    finally:
        _dispatch_event(seed_card, "pointerup", pointer)
    rename.fill("Late meeting reflection")
    with page.expect_response(f"**/api/sessions/{seed_session_id}") as rename_response:
        rename.press("Enter")
    assert rename_response.value.ok
    expect(
        page.locator(f'[data-session-id="{seed_session_id}"] .session-title')
    ).to_have_text("Late meeting reflection")

    seed_card = page.locator(f'[data-session-id="{seed_session_id}"] .session-card')
    box = seed_card.bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] - 20, box["y"] + 30)
    page.mouse.down()
    page.mouse.move(box["x"] + 10, box["y"] + 30, steps=8)
    page.mouse.up()
    page.locator(f'[data-session-id="{seed_session_id}"] .delete').click()
    page.locator('.sheet .opt[data-id="keep_knowledge"]').click()
    expect(page.locator(".toast .undo")).to_be_visible()
    page.locator(".toast .undo").click()
    expect(page.locator(f'[data-session-id="{seed_session_id}"]')).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#sessions-panel")).to_have_attribute("aria-hidden", "true")

    page.locator("#more").click()
    page.locator('.sheet .opt[data-id="memory"]').click()
    expect(page.locator("#model-workspace")).to_be_visible()
    expect(page.locator("#model-nodes .model-item")).to_have_count(2, timeout=15_000)
    # Type filtering lives on the constellation: tapping a star filters the
    # list below it, which is what earned the graph its space.
    page.locator('#model-graph [data-type="pattern"]').first.click()
    expect(page.locator("#graph-type-active .active-type")).to_be_visible()
    expect(page.locator("#model-nodes .model-item")).to_have_count(2)
    page.locator("#graph-type-active .active-type").click()

    energy_claim = page.locator("#model-nodes .model-item").filter(
        has_text="Energy drops after late meetings."
    )
    # The list is replaced wholesale on every reload, taking any open editor
    # with it, so "the claim is on screen" is not the same as "the claim will
    # still be there when I reach into it". Waiting for the rebuild to finish
    # is waiting for the thing the app actually promises.
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    energy_claim.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="edit"]').click()
    try:
        energy_claim.locator(".claim-inline-editor textarea").fill(
            "Energy drops after late meetings end."
        )
    except PlaywrightTimeoutError:
        # `fill` says only that a selector never resolved, and three unrelated
        # faults produce exactly that: the list was rebuilt and took the editor
        # with it, the page-global sheet opened an editor on a *different*
        # claim, or the editor was built without its textarea. Which of them it
        # is comes down to where the open editors are, so say where they are --
        # then re-raise the original error unchanged. No assertion is added and
        # none is weakened; a passing run never reaches this.
        print(f"[pwa] openEditors={_open_claim_editors(page)}")
        raise
    with page.expect_response(re.compile(r"/api/graph/nodes/\d+$")) as edit_response:
        energy_claim.locator(".claim-inline-editor").get_by_role(
            "button", name="Save"
        ).click()
    assert edit_response.value.ok
    expect(page.locator("#model-nodes")).to_contain_text(
        "Energy drops after late meetings end."
    )

    page.locator("#model-close").click()
    expect(page.locator(".app-header")).to_be_visible()
    # The conversation on screen holds turns, so it has settled its persona: the
    # picker is put away rather than offered against a choice that cannot be taken
    # back (the DOM lane pins this in test_persona_history). Switching companions is the next
    # conversation's to make — the switch flow itself is exercised on the home
    # screen in test_avatar_picker_swaps_and_persists_selected_skin.
    expect(page.locator("#avatar-pick")).to_be_disabled()

    page.locator("#more").click()
    with page.expect_response("**/api/voice/disconnect?pc_id=*") as disconnect_response:
        page.locator('.sheet .opt[data-id="end"]').click()
    assert disconnect_response.value.ok
    # Observation window (G-17): the memory-edit toast four steps up holds the
    # single slot for its own 5s undo window, and since `bea3562` a courtesy
    # newcomer no longer displaces a courtesy holder -- it queues. So this must
    # cover that window plus the ended toast's own appearance, not Playwright's
    # 5s default, which is the same length as the thing it has to outlast.
    expect(page.locator(".toast")).to_contain_text(
        "Conversation ended", timeout=10_000
    )
    assert page.evaluate("() => peerConnectionId === null && pc === null") is True
    # The other polarity: with the conversation ended and off screen, the picker
    # is offered again — the choice of companion belongs to the next conversation.
    expect(page.locator("#avatar-pick")).to_be_enabled()

    final_response = page.request.get(f"{full_user_journey_server}/api/sessions")
    assert final_response.ok, final_response.text()
    final_payload = require_json_object(final_response.json(), "final sessions payload")
    final_raw_sessions = final_payload.get("sessions")
    assert isinstance(final_raw_sessions, list)
    final_ids: set[str] = set()
    for value in final_raw_sessions:
        final_id = require_json_object(value, "final session").get("id")
        assert isinstance(final_id, str)
        final_ids.add(final_id)
    assert {seed_session_id, active_session_id} <= final_ids
    console_errors = [text for level, text in console_messages if level == "error"]
    connection_loss_warnings = [
        text for _, text in console_messages if "[connection lost at" in text
    ]
    # The refusals are reported with the console errors rather than asserted on:
    # the claim is still "the browser logged no error", and what each error was
    # about is evidence for reading the failure, not a second thing to fail.
    assert not console_errors, (console_errors, refusals)
    assert not page_errors, page_errors
    assert not connection_loss_warnings, connection_loss_warnings


def test_hold_to_talk_handles_longpress_and_pointer_lifecycle(
    page: Page, e2e_server: str
) -> None:
    page.set_viewport_size({"width": 390, "height": 844})
    page.add_init_script(V62_CAPTURE_PROBE)
    page.goto(f"{e2e_server}/")
    page.evaluate(
        """() => {
            window.startConversation = () => Promise.resolve();
            window.__voiceEvents = [];
            for (const name of ["therapy:voice-start", "therapy:voice-end"]) {
                document.addEventListener(name, (event) => {
                    window.__voiceEvents.push({name, detail: event.detail});
                });
            }
            // capture-v62 dispatches neither: its gestures as its capture worker receives them.
            window.__v62CaptureListeners.push((record) => {
                if (record.kind === "start") {
                    window.__voiceEvents.push(
                        {name: "therapy:voice-start", detail: {mode: record.mode}});
                } else if (record.kind === "end") {
                    window.__voiceEvents.push({name: "therapy:voice-end", detail: {
                        cancelled: record.cancelled, lifecycle: record.lifecycle}});
                }
            });
        }"""
    )
    halo = page.locator("#mic")

    assert halo.evaluate("el => getComputedStyle(el).touchAction") == "none"
    assert halo.evaluate("el => getComputedStyle(el).userSelect") in (
        "none",
        "-webkit-none",
    )
    assert halo.evaluate(
        "el => !el.dispatchEvent("
        "new MouseEvent('contextmenu', {bubbles: true, cancelable: true}))"
    )
    assert halo.evaluate(
        "el => !el.dispatchEvent("
        "new Event('selectstart', {bubbles: true, cancelable: true}))"
    )

    primary = {
        "pointerId": 1,
        "isPrimary": True,
        "button": 0,
        "clientY": 100,
    }

    # A cold tap can end before the microphone delivers a frame.
    warm = {**primary, "pointerId": 72, "pointerType": "mouse", "buttons": 1}
    _dispatch_event(halo, "pointerdown", warm)
    page.wait_for_function("() => voiceCaptureWasLive && nativeRows.size === 1", timeout=8_000)
    _dispatch_event(halo, "pointercancel", {**warm, "buttons": 0})
    page.wait_for_function("() => nativeRows.size === 0 && micTrack?.readyState === 'live'", timeout=8_000)
    expect(halo).to_have_attribute("aria-pressed", "false")
    page.evaluate("() => { window.__voiceEvents.length = 0; }")

    # Quick press is a latched tap; the next tap sends/stops.
    _dispatch_event(halo, "pointerdown", primary)
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 100})
    expect(halo).to_have_attribute("aria-pressed", "true")
    _dispatch_event(halo, "pointerdown", primary)
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 100})
    expect(halo).to_have_attribute("aria-pressed", "false")

    # A held press starts after the tap-forgiveness window and ends on release.
    _dispatch_event(halo, "pointerdown", primary)
    page.wait_for_timeout(240)
    expect(halo).to_have_attribute("aria-pressed", "true")
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 100})
    expect(halo).to_have_attribute("aria-pressed", "false")

    # Secondary contacts cannot end the primary hold.
    _dispatch_event(halo, "pointerdown", primary)
    page.wait_for_timeout(240)
    _dispatch_event(
        halo,
        "pointerdown",
        {"pointerId": 2, "isPrimary": False, "button": 0, "clientY": 100},
    )
    _dispatch_event(halo, "pointerup", {"pointerId": 2, "clientY": 100})
    expect(halo).to_have_attribute("aria-pressed", "true")
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 100})

    # Sliding upward more than 48px cancels instead of sending.
    _dispatch_event(halo, "pointerdown", primary)
    page.wait_for_timeout(240)
    _dispatch_event(
        halo,
        "pointermove",
        {"pointerId": 1, "isPrimary": True, "clientY": 40},
    )
    expect(halo).to_have_attribute("aria-pressed", "false")
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 40})
    assert_v62_capture_probe_clean(page)
    events = page.evaluate("window.__voiceEvents")
    assert events[-1]["detail"]["cancelled"] is True

    # A hold that starts quietly keeps recording. Gathering your thoughts before
    # speaking is the norm in this app; the old quiet-long-press language popup
    # cancelled the take at 500ms, discarding the start of the message.
    page.evaluate("() => { window.__voiceEvents.length = 0; }")
    _dispatch_event(halo, "pointerdown", primary)
    page.wait_for_timeout(800)
    expect(halo).to_have_attribute("aria-pressed", "true")
    assert page.locator("#language-ring").count() == 0, (
        "the language popup must be gone — reply language lives in the More sheet"
    )
    assert_v62_capture_probe_clean(page)
    held = page.evaluate("window.__voiceEvents")
    assert not [event for event in held if event["name"] == "therapy:voice-end"], (
        f"a quiet hold was interrupted before release: {held}"
    )
    _dispatch_event(halo, "pointerup", {"pointerId": 1, "clientY": 100})
    expect(halo).to_have_attribute("aria-pressed", "false")
    assert_v62_capture_probe_clean(page)
    released = page.evaluate("window.__voiceEvents")
    sends = [
        event
        for event in released
        if event["name"] == "therapy:voice-end" and not event["detail"]["cancelled"]
    ]
    assert len(sends) == 1, f"release must send exactly one turn, got {released}"

    page.locator("#hands-free").click()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    assert "hands-free" in (halo.get_attribute("class") or "")
    page.locator("#hands-free").click()

    # Text expands inline and dispatches through the existing user_text path.
    page.evaluate(
        """() => {
            window.__submittedText = null;
            document.addEventListener("therapy:text-submit", (event) => {
                window.__submittedText = event.detail.text;
            }, {once: true});
        }"""
    )
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Texto de teste em português")
    page.locator("#send").click()
    assert page.evaluate("window.__submittedText") == "Texto de teste em português"
    assert "typing" not in (page.locator("#composer").get_attribute("class") or "")

    # Missing peaks render a stable neutral 40-bar fallback.
    page.evaluate(
        """() => {
            window.I18n.setLocale("pt");
            const host = document.createElement("div");
            host.id = "wave-test";
            host.appendChild(window.VoiceWave.create({transcript: "Transcrição"}));
            document.body.appendChild(host);
        }"""
    )
    expect(page.locator("#wave-test .wave-bar")).to_have_count(40)
    expect(page.locator("#wave-test summary")).to_have_text("Mostrar transcrição")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
