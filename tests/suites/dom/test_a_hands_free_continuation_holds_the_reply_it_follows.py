"""In hands-free, the owner speaking again says so to the server at once, on the data
channel, beside a recording whose upload is stuck; silences the reply playing then
until they stop, with the mic still showing hands-free; and keeps the earlier
message's "still working" notice and reply clock from firing while they speak.

A page-audio microphone plays real tones into the shipped capture (as in
`test_a_hands_free_turn_ends_when_the_microphone_stops_delivering`); the server's
side is the fake peer's, and the recording's HTTP upload is held unanswered.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import WAIT_MS, go_live
from tests.suites.dom.test_a_hands_free_turn_ends_when_the_microphone_stops_delivering import (
    _PAGE_AUDIO_MICROPHONE,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SESSION: Final = "test-session"
#: The second message: long enough to outlast the first's six-second notice.
SECOND_S: Final = 20.0
NOTICE_S: Final = 6.0

#: Each promoted hands-free turn and each data-channel send, stamped on the page.
_STAMP: Final = """() => {
  window.__promoted = [];
  window.__sentAt = [];
  const worker = captureGraph.worker;
  const post = worker.postMessage.bind(worker);
  worker.postMessage = (event, ...rest) => {
    if (event.type === "promote" && event.mode === "hands-free") {
      window.__promoted.push({id: event.id, at: performance.now()});
    }
    return post(event, ...rest);
  };
  const channel = window.__rtc.channel();
  const send = channel.send.bind(channel);
  channel.send = (raw) => {
    window.__sentAt.push({at: performance.now(), raw});
    return send(raw);
  };
  window.__noticeShown = [];
  window.__ttfa = [];
  const settle = settleTtfa;
  settleTtfa = (outcome, waited) => {
    window.__ttfa.push({outcome, at: performance.now()});
    return settle(outcome, waited);
  };
  window.__pump = setInterval(() => {
    void telemetry.flush();
    const notice = durableVoiceNotices.get(window.__first);
    if (notice?.shown && !window.__noticeShown.length) window.__noticeShown.push(performance.now());
  }, 50);
}"""


def _speaking(app: AppHarness) -> list[dict[str, object]]:
    return cast(
        "list[dict[str, object]]",
        app.page.evaluate(
            """() => window.__sentAt.map(({at, raw}) => ({at, ...JSON.parse(raw)}))
              .filter((m) => m.type === "user_speaking")"""
        ),
    )


def speaking_end_at(app: AppHarness, turn_id: str) -> float:
    (end,) = [m["at"] for m in _speaking(app) if m["turn_id"] == turn_id and m["active"] is False]
    return cast(float, end)


def _promoted(app: AppHarness) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", app.page.evaluate("() => window.__promoted"))


def _reply_audio(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({muted: botAudio.muted, volume: botAudio.volume,
              micPressed: document.getElementById("mic").getAttribute("aria-pressed")})"""
        ),
    )


def _overflow(app: AppHarness) -> list[str]:
    """Each element of the conversation that leaves its own container, named."""
    return cast(
        "list[str]",
        app.page.evaluate(
            """() => {
              const out = [];
              const page = document.documentElement;
              if (page.scrollWidth > page.clientWidth) out.push(`page ${page.scrollWidth}>${page.clientWidth}`);
              const chat = document.getElementById("chat").getBoundingClientRect();
              for (const message of document.querySelectorAll("#chat .msg")) {
                const box = message.getBoundingClientRect();
                if (box.left < chat.left - 0.5 || box.right > chat.right + 0.5) out.push(`msg ${message.className}`);
                for (const child of message.querySelectorAll("*")) {
                  const inner = child.getBoundingClientRect();
                  if (inner.width && (inner.left < box.left - 0.5 || inner.right > box.right + 0.5)) {
                    out.push(`${child.className || child.tagName} in ${message.className}`);
                  }
                }
              }
              return out;
            }"""
        ),
    )


@pytest.mark.parametrize("width", [320, 414])
def test_speaking_again_holds_the_reply_and_its_notices_while_the_upload_is_stuck(
    app: AppHarness, width: int
) -> None:
    """Reddening values: the second message's `user_speaking` later than 100 ms after
    its onset, or never renewed, or not ended at its endpoint; the reply playing
    then left audible while they speak, or left muted after (the talk button's
    silencing, which hands-free never releases); the first message's "still working"
    notice shown while they speak, or never once they stop; a `client_ttfa`
    `failed` while they speak; any message or notice outside its container at
    `width`."""
    stuck: list[Route] = []

    def hold(route: Route) -> None:
        stuck.append(route)

    app.page.route("**/api/sessions/*/voice-turns/*", hold)
    app.page.add_init_script(_PAGE_AUDIO_MICROPHONE)
    app.reopen()
    app.page.set_viewport_size({"width": width, "height": 800})
    go_live(app)
    app.page.wait_for_function("id => openSessionId === id", arg=SESSION, timeout=WAIT_MS)
    app.page.evaluate("() => VoiceDock.setEndpoint('quick')")
    app.page.click("#hands-free")
    app.page.wait_for_function(
        "() => !pushToTalk && captureSource !== null", timeout=WAIT_MS
    )
    app.page.evaluate(_STAMP)

    app.page.evaluate("() => window.__playPageTone(0.8)")
    app.page.wait_for_function(
        """() => window.__sentAt.some(({raw}) => {
          const m = JSON.parse(raw);
          return m.type === "user_speaking" && m.active === false;
        })""",
        timeout=WAIT_MS,
    )
    (first,) = [str(p["id"]) for p in _promoted(app)]
    # The server holds the first message: its words are back, its reply is not, and
    # the reply to what came before is playing.
    app.page.evaluate(
        """(id) => {
          window.__first = id;
          watchDurableVoiceReply(id, openSessionId, performance.now());
        }""",
        first,
    )
    app.receive({"type": "presence", "state": "speaking"})
    app.page.wait_for_timeout(1500)

    app.page.evaluate("(s) => { void window.__playPageTone(s); }", SECOND_S)
    app.page.wait_for_function("() => window.__promoted.length === 2", timeout=WAIT_MS)
    second = str(_promoted(app)[1]["id"])
    app.page.wait_for_timeout(3000)
    during = _reply_audio(app)
    app.page.wait_for_timeout((SECOND_S - 3 + 0.5) * 1000)
    app.page.wait_for_function(
        """(id) => window.__sentAt.some(({raw}) => {
          const m = JSON.parse(raw);
          return m.type === "user_speaking" && m.turn_id === id && m.active === false;
        })""",
        arg=second,
        timeout=WAIT_MS,
    )
    released_at = cast(float, app.page.evaluate("() => performance.now()"))
    after = _reply_audio(app)
    shown_while_speaking = cast("list[float]", app.page.evaluate("() => window.__noticeShown"))
    app.page.wait_for_function(
        "() => window.__noticeShown.length > 0", timeout=(NOTICE_S + 2) * 1000
    )
    shown_at = cast(float, app.page.evaluate("() => window.__noticeShown[0]"))
    overflow = _overflow(app)
    app.screenshot(f"hands-free-continuation-{width}")
    app.receive(
        {
            "type": "transcript", "role": "assistant", "id": 9, "session_id": SESSION,
            "text": "One answer to both.", "language": "en",
            "reply_to_voice_turn_ids": [first, second],
        }
    )
    app.page.wait_for_timeout(300)
    chat_text = cast(str, app.page.evaluate("() => document.getElementById('chat').innerText"))
    ttfa = cast("list[dict[str, object]]", app.page.evaluate("() => window.__ttfa"))
    second_released = speaking_end_at(app, second)
    speaking = [m for m in _speaking(app) if m["turn_id"] == second]
    onset_at = cast(float, _promoted(app)[1]["at"])
    for route in stuck:
        route.abort()
    evidence = json.dumps(
        {"speaking": speaking, "during": during, "after": after, "ttfa": ttfa,
         "shown_while_speaking": shown_while_speaking, "overflow": overflow},
        default=str,
    )
    print(f"HANDS_FREE_CONTINUATION {width} {evidence}", flush=True)

    assert stuck, "the first message's upload was never held"
    assert speaking[0]["active"] is True, evidence
    assert speaking[0]["reason"] == "onset", evidence
    assert cast(float, speaking[0]["at"]) - onset_at <= 100, evidence
    heartbeats = [m for m in speaking if m["reason"] == "heartbeat"]
    assert len(heartbeats) >= int(SECOND_S / 2) - 2, evidence
    assert speaking[-1]["active"] is False, evidence
    assert speaking[-1]["reason"] == "endpoint", evidence
    seqs = [cast(int, m["seq"]) for m in speaking]
    assert seqs == sorted(set(seqs)), evidence
    assert during == {"muted": True, "volume": 1, "micPressed": "true"}, evidence
    assert after["muted"] is False, evidence
    assert shown_while_speaking == [], evidence
    assert NOTICE_S * 1000 - 300 <= shown_at - released_at <= (NOTICE_S + 1.5) * 1000, evidence
    assert "couldn't answer it" not in chat_text, chat_text
    # The first message's reply wait is not settled as failed by the owner going on.
    assert not [
        e for e in ttfa
        if e["outcome"] == "failed" and onset_at <= cast(float, e["at"]) <= second_released
    ], evidence
    assert overflow == [], evidence
