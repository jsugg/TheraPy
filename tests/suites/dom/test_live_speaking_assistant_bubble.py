"""Immediate live-speaking assistant voice bubble in both client shells.

Verifies the owner-visible behavior in Chromium and WebKit across phone widths
(320, 360, 390, 414 px) and desktop (1280 px):
1. At t = 0 (`reply_speaking` phase='start'), pending `...` processing notices on
   answered user voice bubble(s) clear immediately, coalesced user bubbles merge
   when the committed reply id is known, and ONE live-speaking assistant bubble
   renders immediately (`||` pause button, indeterminate live progress, `--:--`
   placeholder rather than `0:00`, zero text spoiler).
2. When the canonical `transcript` (or 20 s `audio_pending` preview followed by
   `transcript_audio`) arrives later with real peaks and duration, the SAME bubble
   upgrades in place with zero duplicates, real varying waveform bars, exact
   duration, collapsed transcript toggle, and preserved live playhead.
3. Streamed replies (`stream_id` without `id` at t = 0) clear notices immediately,
   upgrade cleanly on commit or barge-in words-only truncation, and remove the
   transient bubble cleanly on `discarded: true`, disconnect, session switch, or
   authoritative reload without leaking into durable localStorage transcript.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from os import getenv
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
from pipecat.frames.frames import Frame, OutputTransportMessageUrgentFrame
from pipecat.processors.frame_processor import FrameDirection
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_a_turn_costs_the_page_only_what_changed import (
    SESSION,
    Backend,
    new_backend,
    open_conversation,
)
from tests.suites.dom.test_mobile_settings_and_crisis import (
    dom_browser as dom_browser,
)
from therapy.integrations.pipecat.pipeline import (
    _OrderedAnswerDisplay,  # pyright: ignore[reportPrivateUsage]
)
from therapy.memory.store import (
    MemoryStore,
    _peaks_from_pcm,  # pyright: ignore[reportPrivateUsage]
    track_display_delivery,
)

pytestmark = pytest.mark.dom

WIDTHS: Final = (320, 360, 390, 414, 1280)
UNKNOWN_DURATION: Final = "\u2013:\u2013\u2013"
PIECES: Final = (
    (440, 5.0, "Part one."),
    (660, 6.2, "Part two."),
    (880, 5.8, "Part three."),
)
LOUDNESS: Final = {440: 6_000, 660: 14_000, 880: 26_000}


class _WireDisplay(_OrderedAnswerDisplay):
    def __init__(self, store: MemoryStore, pc_id: str = "test-pc") -> None:
        super().__init__(store, lambda: True, pc_id)
        self.sent: list[dict[str, object]] = []

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        assert direction == FrameDirection.DOWNSTREAM
        assert isinstance(frame, OutputTransportMessageUrgentFrame)
        self.sent.append(cast("dict[str, object]", frame.message))

    async def emit(self, message: dict[str, object]) -> dict[str, object]:
        before = len(self.sent)
        await self.process_frame(
            OutputTransportMessageUrgentFrame(message=message),
            FrameDirection.DOWNSTREAM,
        )
        assert len(self.sent) == before + 1
        return self.sent[-1]


def _tone_pcm(sample_rate: int, envelope: tuple[tuple[float, float, int], ...]) -> bytes:
    chunks: list[bytes] = []
    for seconds, amp, freq in envelope:
        count = round(seconds * sample_rate)
        if amp <= 0:
            chunks.append(np.zeros(count, dtype="<i2").tobytes())
        else:
            times = np.arange(count) / sample_rate
            chunks.append((np.sin(2 * np.pi * freq * times) * amp).astype("<i2").tobytes())
    return b"".join(chunks)


ASSISTANT_PCM: Final = _tone_pcm(
    24_000,
    (
        (1.0, 15_000, 320),
        (0.6, 500, 180),
        (1.8, 22_000, 480),
        (0.8, 200, 180),
        (2.0, 19_000, 390),
        (1.8, 12_000, 290),
    ),
)


def _piece_pcm(freq: int, seconds: float) -> bytes:
    times = np.arange(round(seconds * 16_000)) / 16_000
    return (np.sin(2 * np.pi * freq * times) * LOUDNESS[freq]).astype("<i2").tobytes()


def _expected_pcts(pcm: bytes) -> list[float]:
    raw = base64.b64decode(_peaks_from_pcm(pcm))
    return [max(0.18, value / 255) * 100 for value in raw]


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served


def _seed_three_user_turns_and_reply(
    store: MemoryStore, *, prefix: str = "live-speak"
) -> tuple[list[str], list[int], int]:
    client_ids = [f"{prefix}-{idx}" for idx in range(len(PIECES))]
    claims: dict[str, str] = {}
    user_ids: list[int] = []
    for cid, (freq, seconds, words) in zip(client_ids, PIECES, strict=True):
        pcm = _piece_pcm(freq, seconds)
        store.accept_voice_intake(SESSION, cid, pcm, 16_000)
        [claim] = store.claim_pending_voice_intakes(
            SESSION, claimant="floor-hold", limit=1, allow_behind_claims=dict(claims)
        )
        assert claim.claim_token is not None
        claims[cid] = claim.claim_token
        written = store.add_turn_once(
            SESSION,
            "user",
            "voice",
            "en",
            words,
            client_turn_id=cid,
            audio=pcm,
            voice_intake_claim=claim.claim_token,
        )
        user_ids.append(written.turn_id)
    with track_display_delivery():
        reply = store.commit_voice_reply(
            SESSION,
            client_ids,
            claims,
            "voice",
            "en",
            "I heard all three parts and I am answering right away.",
        )
    assert reply.verdict == "won"
    assert store.set_turn_audio(SESSION, reply.turn_id, ASSISTANT_PCM, 24_000)
    return client_ids, user_ids, reply.turn_id


def _show_processing_notices(page: Page, client_ids: list[str]) -> None:
    page.evaluate(
        """([sessionId, ids]) => {
          for (const turnId of ids) {
            const bubble = document.querySelector(`.msg.user[data-client-turn-id="${CSS.escape(turnId)}"]`);
            if (!bubble) throw new Error(`missing user bubble for ${turnId}`);
            durableVoiceNotices.set(turnId, {
              sessionId, pendingSince: performance.now() - 8000, timer: null, shown: true, node: null,
            });
            drawDurableVoiceNotice(turnId, bubble);
          }
        }""",
        [SESSION, client_ids],
    )


def _assert_all_bubbles_contained(page: Page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 844})
    escaped = cast(
        "list[str]",
        page.evaluate(
            """() => {
              const out = [];
              const root = document.documentElement;
              if (root.scrollWidth > root.clientWidth) {
                out.push(`page horizontal overflow ${root.scrollWidth}>${root.clientWidth}`);
              }
              const chat = document.getElementById('chat').getBoundingClientRect();
              for (const bubble of document.querySelectorAll('#chat .msg')) {
                const role = bubble.classList.contains('user') ? 'user' : 'assistant';
                const box = bubble.getBoundingClientRect();
                if (box.left < chat.left - 0.5 || box.right > chat.right + 0.5) {
                  out.push(`${role} bubble escapes #chat`);
                }
                if (box.left < -0.5 || box.right > innerWidth + 0.5) {
                  out.push(`${role} bubble escapes viewport`);
                }
                for (const sel of ['.play-button', '.wave-bars', '.voice-duration', '.voice-transcript summary']) {
                  const el = bubble.querySelector(sel);
                  if (!el) continue;
                  const r = el.getBoundingClientRect();
                  if (!r.width || !r.height) {
                    out.push(`${role} ${sel} not drawn`);
                    continue;
                  }
                  if (r.left < box.left - 0.5 || r.right > box.right + 0.5
                      || r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5) {
                    out.push(`${role} ${sel} escapes its bubble`);
                  }
                }
                const track = bubble.querySelector('.wave-bars')?.getBoundingClientRect();
                if (track) {
                  for (const bar of bubble.querySelectorAll('.wave-bar')) {
                    const br = bar.getBoundingClientRect();
                    if (br.left < track.left - 0.5 || br.right > track.right + 0.5
                        || br.top < track.top - 0.5 || br.bottom > track.bottom + 0.5) {
                      out.push(`${role} wave-bar escapes .wave-bars`);
                      break;
                    }
                  }
                }
              }
              return out;
            }"""
        ),
    )
    assert escaped == [], f"at {width} px: {escaped}"


@pytest.mark.parametrize("delivery_mode", ["inline", "preview_then_audio"])
def test_buffered_live_speaking_clears_notices_coalesces_and_upgrades_in_place(
    app: AppHarness, backend: Backend, delivery_mode: str
) -> None:
    """Field scenario: 3 consecutive user voice bubbles waiting with `...` notices.
    At t = 0 (`reply_speaking` start with committed id), notices clear immediately,
    user bubbles coalesce immediately (v62), ONE live-speaking assistant bubble renders
    with pause icon, `--:--` label (never `0:00`), smooth progress, and strict mobile
    containment; later canonical `transcript` (or 20s preview + `transcript_audio`)
    upgrades the EXACT same bubble in place with real peaks and duration."""
    is_legacy = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
    open_conversation(app, backend)
    app.drive("connected")
    pc_id = cast(str, app.page.evaluate("() => peerConnectionId"))
    client_ids, user_ids, reply_id = _seed_three_user_turns_and_reply(backend.store)
    detail = backend.client.get(f"/api/sessions/{SESSION}").json()
    rows = {turn["id"]: turn for turn in detail["turns"]}

    async def build_wire() -> tuple[str, list[dict[str, object]], list[dict[str, object]]]:
        display = _WireDisplay(backend.store)
        user_events: list[dict[str, object]] = []
        for uid in user_ids:
            row = rows[uid]
            user_events.append(
                await display.emit(
                    {
                        "type": "transcript",
                        "role": "user",
                        "modality": "voice",
                        "language": row["language"],
                        "text": row["text"],
                        "turn_id": row["client_turn_id"],
                        "id": uid,
                        "session_id": SESSION,
                        "has_audio": True,
                    }
                )
            )
        reply_row = rows[reply_id]
        reply_events: list[dict[str, object]] = []
        if delivery_mode == "inline":
            reply_events.append(
                await display.emit(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "modality": "voice",
                        "language": reply_row["language"],
                        "text": reply_row["text"],
                        "id": reply_id,
                        "session_id": SESSION,
                        "has_audio": True,
                        "reply_to_voice_turn_ids": client_ids,
                    }
                )
            )
        else:
            reply_events.append(
                await display.emit(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "modality": "voice",
                        "language": reply_row["language"],
                        "text": reply_row["text"],
                        "id": reply_id,
                        "session_id": SESSION,
                        "audio_pending": True,
                        "reply_to_voice_turn_ids": client_ids,
                    }
                )
            )
            reply_events.append(
                await display.emit(
                    {
                        "type": "transcript_audio",
                        "role": "assistant",
                        "modality": "voice",
                        "language": reply_row["language"],
                        "text": reply_row["text"],
                        "id": reply_id,
                        "session_id": SESSION,
                        "has_audio": True,
                        "reply_to_voice_turn_ids": client_ids,
                    }
                )
            )
        return display.generation, user_events, reply_events

    with ThreadPoolExecutor(max_workers=1) as pool:
        generation, user_events, reply_events = pool.submit(asyncio.run, build_wire()).result()

    for event in user_events:
        app.receive(event)
    expect(app.page.locator("#chat .msg.user")).to_have_count(3)
    _show_processing_notices(app.page, client_ids)
    expect(app.page.locator("#chat .voice-processing-notice")).to_have_count(3)

    # A stale pc_id from another peer must be ignored completely.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": "stale-peer-999",
            "execution_id": f"paced-{reply_id}",
            "id": reply_id,
            "language": "en",
            "reply_to_voice_turn_ids": client_ids,
        }
    )
    expect(app.page.locator("#chat .voice-processing-notice")).to_have_count(3)
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(0)

    # t = 0: companion starts speaking; canonical transcript is still held.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": f"paced-{reply_id}",
            "id": reply_id,
            "language": "en",
            "reply_to_voice_turn_ids": client_ids,
            "presentation_seq": rows[reply_id]["presentation_seq"],
        }
    )
    app.receive({"type": "presence", "state": "speaking"})

    # 1. All processing notices disappear immediately at t = 0.
    expect(app.page.locator("#chat .voice-processing-notice")).to_have_count(0)
    # 2. In capture-v62, consecutive answered user bubbles coalesce immediately at t = 0.
    if not is_legacy:
        expect(app.page.locator("#chat .msg.user")).to_have_count(1)
        expect(app.page.locator("#chat .msg.user .voice-duration")).to_have_text("0:17")
    # 3. ONE assistant live-speaking bubble renders immediately, with zero text spoiler.
    assistant = app.page.locator("#chat .msg.assistant")
    expect(assistant).to_have_count(1)
    expect(assistant.locator(".assistant-chip")).to_have_count(1)
    expect(assistant.locator(".assistant-name")).to_have_count(1)
    expect(assistant.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect(assistant.locator(".play-button")).to_have_attribute(
        "aria-label", "Pause message audio"
    )
    expect(assistant.locator(".voice-duration")).to_have_text(UNKNOWN_DURATION)
    expect(assistant.locator(".voice-transcript")).to_have_count(0)
    assert assistant.evaluate(
        "el => [...el.childNodes].filter(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim()).length"
    ) == 0
    assert assistant.get_attribute("data-turn-id") is None

    # Live indeterminate progress advances cleanly from t = 0.
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg.assistant .wave-bar.played').length > 0"
    )
    played_before_upgrade = assistant.locator(".wave-bar.played").count()
    assert 0 < played_before_upgrade < 40

    # Strict phone + desktop layout containment while live-speaking.
    for width in WIDTHS:
        _assert_all_bubbles_contained(app.page, width)

    # Not yet written to durable localStorage transcript and no reply_displayed sent.
    stored_before = cast(
        "dict[str, object] | None",
        app.page.evaluate(
            "(id) => JSON.parse(localStorage.getItem(`transcript:${id}`) || 'null')", SESSION
        ),
    )
    stored_rows_before = cast(
        "list[dict[str, object]]",
        stored_before["rows"] if stored_before and isinstance(stored_before.get("rows"), list) else [],
    )
    assert not any(r.get("id") == reply_id for r in stored_rows_before)
    assert not any(m.get("type") == "reply_displayed" for m in app.sent())

    # Pin exact DOM node identities to prove in-place upgrade.
    app.page.evaluate(
        """() => {
          const msg = document.querySelector('#chat .msg.assistant');
          window.__liveBubble = msg;
          window.__liveChip = msg.querySelector('.assistant-chip');
          window.__livePlayButton = msg.querySelector('.play-button');
        }"""
    )

    if delivery_mode == "preview_then_audio":
        # 20 s preview arrives with audio_pending: true before archived audio.
        app.receive(reply_events[0])
        expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
        assert app.page.evaluate(
            "() => document.querySelector('#chat .msg.assistant') === window.__liveBubble"
        )
        assert app.page.evaluate(
            "() => document.querySelector('#chat .msg.assistant .play-button') === window.__livePlayButton"
        )
        expect(assistant.locator(".voice-wave")).to_have_attribute("data-live", "true")
        expect(assistant.locator(".voice-transcript")).to_have_count(1)
        assert assistant.evaluate(
            "el => [...el.childNodes].filter(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim()).length"
        ) == 0
        assert assistant.locator(".wave-bar.played").count() >= played_before_upgrade
        # Now archived transcript_audio arrives.
        app.receive(reply_events[1])
    else:
        app.receive(reply_events[0])

    # Still ONE assistant bubble: the exact same DOM node, chip, and play button!
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    assert app.page.evaluate(
        """() => {
          const msg = document.querySelector('#chat .msg.assistant');
          return msg === window.__liveBubble
            && msg.querySelector('.assistant-chip') === window.__liveChip
            && msg.querySelector('.play-button') === window.__livePlayButton;
        }"""
    )
    expect(assistant).to_have_attribute("data-turn-id", str(reply_id))
    expect(assistant).not_to_have_attribute("data-live-speaking", "true")
    expect(assistant.locator(".voice-duration")).to_have_text("0:08")
    expect(assistant.locator(".voice-wave")).to_have_attribute("data-live", "true")
    assert assistant.locator(".wave-bar.played").count() >= played_before_upgrade
    expect(assistant.locator(".voice-transcript")).to_have_count(1)
    expect(assistant.locator(".voice-transcript p")).to_have_text(rows[reply_id]["text"])
    assert not assistant.locator(".voice-transcript").evaluate("el => el.open")

    # Waveform bars now match the real varying archived peaks.
    pcts = cast(
        "list[float]",
        assistant.evaluate(
            "el => [...el.querySelectorAll('.wave-bar')].map(b => parseFloat(b.style.height))"
        ),
    )
    expected = _expected_pcts(ASSISTANT_PCM)
    assert len(pcts) == 40
    assert len({round(v, 2) for v in pcts}) >= 4
    for idx, (got, want) in enumerate(zip(pcts, expected, strict=True)):
        assert abs(got - want) < 0.05, f"bar {idx}: {got:.2f}% != {want:.2f}%"

    # Durable display receipt was sent once canonical transcript landed.
    assert any(
        m.get("type") == "reply_displayed" and m.get("answer_id") == reply_id
        for m in app.sent()
    )

    for width in WIDTHS:
        _assert_all_bubbles_contained(app.page, width)

    # Companion finishes speaking -> resets cleanly to idle Play state.
    app.receive({"type": "presence", "state": "listening"})
    expect(assistant.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    expect(assistant.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    expect(assistant.locator(".wave-bar.played")).to_have_count(0)


def test_streamed_live_speaking_upgrade_barge_in_and_discarded_cleanup(
    app: AppHarness, backend: Backend
) -> None:
    """Streamed replies (no `id` at t = 0, keyed by `stream_id`):
    - Clears `...` notices immediately at t = 0 without prematurely coalescing
      uncommitted turns, then upgrades in place and coalesces on commit.
    - Barge-in words-only commit upgrades the SAME bubble in place to text-only.
    - Discarded/aborted live reply removes the transient bubble with zero orphans."""
    is_legacy = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
    open_conversation(app, backend)
    app.drive("connected")
    pc_id = cast(str, app.page.evaluate("() => peerConnectionId"))
    client_ids, user_ids, reply_id = _seed_three_user_turns_and_reply(
        backend.store, prefix="stream-speak"
    )
    detail = backend.client.get(f"/api/sessions/{SESSION}").json()
    rows = {turn["id"]: turn for turn in detail["turns"]}

    async def build_wire() -> tuple[str, list[dict[str, object]], dict[str, object]]:
        display = _WireDisplay(backend.store)
        user_events = [
            await display.emit(
                {
                    "type": "transcript",
                    "role": "user",
                    "modality": "voice",
                    "language": rows[uid]["language"],
                    "text": rows[uid]["text"],
                    "turn_id": rows[uid]["client_turn_id"],
                    "id": uid,
                    "session_id": SESSION,
                    "has_audio": True,
                }
            )
            for uid in user_ids
        ]
        reply_event = await display.emit(
            {
                "type": "transcript",
                "role": "assistant",
                "modality": "voice",
                "language": rows[reply_id]["language"],
                "text": rows[reply_id]["text"],
                "id": reply_id,
                "session_id": SESSION,
                "stream_id": "stream-commit-1",
                "has_audio": True,
                "reply_to_voice_turn_ids": client_ids,
            }
        )
        return display.generation, user_events, reply_event

    with ThreadPoolExecutor(max_workers=1) as pool:
        generation, user_events, reply_event = pool.submit(asyncio.run, build_wire()).result()

    for event in user_events:
        app.receive(event)
    _show_processing_notices(app.page, client_ids)
    expect(app.page.locator("#chat .voice-processing-notice")).to_have_count(3)

    # 1. Streamed t = 0: no `id` yet, only `stream_id`.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "stream:pc:1",
            "stream_id": "stream-commit-1",
            "language": "en",
            "reply_to_voice_turn_ids": client_ids,
            "presentation_seq": rows[reply_id]["presentation_seq"],
        }
    )
    app.receive({"type": "presence", "state": "speaking"})
    expect(app.page.locator("#chat .voice-processing-notice")).to_have_count(0)
    # User bubbles stay unmerged until the stream commits a canonical id.
    expect(app.page.locator("#chat .msg.user")).to_have_count(3)
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    app.page.evaluate(
        "() => { window.__streamBubble = document.querySelector('#chat .msg.assistant'); }"
    )

    # Canonical commit arrives with stream_id + id -> upgrades in place & coalesces!
    app.receive(reply_event)
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    assert app.page.evaluate(
        "() => document.querySelector('#chat .msg.assistant') === window.__streamBubble"
    )
    expect(app.page.locator("#chat .msg.assistant .voice-duration")).to_have_text("0:08")
    if not is_legacy:
        expect(app.page.locator("#chat .msg.user")).to_have_count(1)
    app.receive({"type": "presence", "state": "listening"})

    # 2. Streamed barge-in words-only commit upgrades the SAME bubble in place to text-only.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "stream:pc:2",
            "stream_id": "stream-barge-2",
            "language": "en",
        }
    )
    app.receive({"type": "presence", "state": "speaking"})
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    app.page.evaluate(
        "() => { window.__bargeBubble = document.querySelectorAll('#chat .msg.assistant')[1]; }"
    )
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": reply_id + 10,
            "session_id": SESSION,
            "owner_generation": generation,
            "stream_id": "stream-barge-2",
            "language": "en",
            "text": "Truncated opening sentence.",
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    assert app.page.evaluate(
        "() => document.querySelectorAll('#chat .msg.assistant')[1] === window.__bargeBubble"
    )
    barge_bubble = app.page.locator("#chat .msg.assistant").nth(1)
    expect(barge_bubble.locator(".voice-wave")).to_have_count(0)
    expect(barge_bubble).to_contain_text("Truncated opening sentence.")
    app.receive({"type": "presence", "state": "listening"})

    # 3. Discarded uncommitted stream removes transient bubble cleanly with zero orphans.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "stream:pc:3",
            "stream_id": "stream-discard-3",
            "language": "en",
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(3)
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "end",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "stream:pc:3",
            "stream_id": "stream-discard-3",
            "discarded": True,
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(0)


def test_live_speaking_pause_disconnect_reload_and_scrolled_up_invariants(
    app: AppHarness, backend: Backend
) -> None:
    """Covers live pause before archive, disconnect/reload cleanup without leaks,
    and scrolled-up reading position preservation."""
    open_conversation(app, backend)
    app.drive("connected")
    pc_id = cast(str, app.page.evaluate("() => peerConnectionId"))
    generation = backend.store.transcript_generation()

    # 1. Tapping pause on live-speaking bubble BEFORE canonical transcript silences audio
    # and preserves paused playhead when canonical transcript arrives later.
    app.page.evaluate(
        """() => {
          window.__silencedEvents = [];
          const prev = window.Companion.onReplySilenced;
          window.Companion.onReplySilenced = (silenced) => {
            window.__silencedEvents.push(silenced);
            prev?.(silenced);
          };
        }"""
    )
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "exec-pause-1",
            "id": 901,
            "language": "en",
        }
    )
    app.receive({"type": "presence", "state": "speaking"})
    assistant = app.page.locator("#chat .msg.assistant").last
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg.assistant .wave-bar.played').length > 0"
    )
    assistant.locator(".play-button").click()
    expect(assistant.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    expect(assistant.locator(".play-button")).to_have_attribute(
        "aria-label", "Play message audio"
    )
    assert app.page.evaluate("() => window.__silencedEvents.includes(true)") is True
    paused_bars = assistant.locator(".wave-bar.played").count()
    assert paused_bars > 0
    resume_at = assistant.locator(".play-button").get_attribute("data-resume-at")
    assert resume_at is not None
    assert float(resume_at) > 0

    # Canonical transcript lands while paused: playhead stays paused (not reset to 0!).
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 901,
            "session_id": SESSION,
            "owner_generation": generation,
            "language": "en",
            "text": "Paused mid-speech reply.",
            "has_audio": True,
            "audio_duration_ms": 12000,
            "peaks": _peaks_from_pcm(ASSISTANT_PCM),
        }
    )
    expect(assistant.locator(".voice-duration")).to_have_text("0:12")
    assert assistant.locator(".wave-bar.played").count() == paused_bars
    app.receive({"type": "presence", "state": "listening"})

    # 2. Disconnect cleans up an uncommitted transient live-speaking bubble.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "exec-drop-2",
            "stream_id": "stream-drop-2",
            "language": "en",
        }
    )
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(1)
    app.page.evaluate("() => disconnectConversation()")
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(0)

    # Reconnect for scrolled-up and session-switch checks.
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    pc_id = cast(str, app.page.evaluate("() => peerConnectionId"))

    # 3. Scrolled-up reader is NOT pulled to the bottom when reply_speaking arrives.
    app.page.evaluate(
        """async () => {
          // The conversation just drawn scrolls to its end on its next frame.
          await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
          for (let i = 0; i < 24; i += 1) {
            addMessage(i % 2 === 0 ? 'user' : 'assistant', `Earlier message ${i} ` + 'word '.repeat(12), 'en');
          }
          chat.scrollTop = 0;
          chat.dispatchEvent(new Event('scroll'));
          chatFollowsEnd = false;
        }"""
    )
    scroll_before = app.page.evaluate("() => chat.scrollTop")
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "exec-scroll-3",
            "stream_id": "stream-scroll-3",
            "language": "en",
        }
    )
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(1)
    assert app.page.evaluate("() => chat.scrollTop") == scroll_before

    # 4. Session switch removes transient shell so it never leaks into another session.
    app.page.evaluate("() => setOpenSession('other-session')")
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(0)
    app.page.evaluate("(id) => setOpenSession(id)", SESSION)

    # 5. Reload / authoritative snapshot never duplicates or retains transient shells.
    app.page.evaluate(
        """([sessionId, gen]) => replaceAuthoritativeTranscript(
          sessionId,
          [{ id: 901, role: 'assistant', session_id: sessionId, language: 'en',
             text: 'Paused mid-speech reply.', has_audio: true, audio_duration_ms: 12000 }],
          gen, null, [], 901
        )""",
        [SESSION, generation],
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    expect(app.page.locator("#chat .msg.assistant[data-live-speaking='true']")).to_have_count(0)


def test_queued_reply_speaking_does_not_draw_dead_placeholder_while_earlier_reply_plays(
    app: AppHarness, backend: Backend
) -> None:
    """Field 2026-12-23: while reply 1 is actively live-speaking, reply 2's
    `reply_speaking` (phase='start') arrives ahead of its `sounding` and canonical
    `transcript`. The page must NOT render a dead unplayable `play / flat bars / --:--`
    placeholder beneath reply 1, nor wipe an unarchived live-speaking reply 1.

    Mutations: draw transient bubble on queued `start` -> RED (2nd bubble appears with
    Play button and `--:--`); call `clearTransientLiveSpeaking()` on queued `start` ->
    RED (unarchived reply 1 vanishes while still being heard).
    """
    open_conversation(app, backend)
    app.drive("connected")
    pc_id = cast(str, app.page.evaluate("() => peerConnectionId"))
    generation = backend.store.transcript_generation()
    peaks = _peaks_from_pcm(ASSISTANT_PCM)

    # Path A: Reply 1 is canonical and actively live-speaking; Reply 2 starts queued.
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 76,
            "session_id": SESSION,
            "owner_generation": generation,
            "language": "pt",
            "text": "Claro, agora em portugues.",
            "has_audio": True,
            "audio_duration_ms": 11000,
            "peaks": peaks,
        }
    )
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "sounding",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "reply-76",
            "id": 76,
        }
    )
    app.receive({"type": "presence", "state": "speaking"})
    first = app.page.locator("#chat .msg.assistant").first
    expect(first.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect(first.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")

    # Queued Reply 2 announces `start` while Reply 1 is still being heard.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "reply-78",
            "id": 78,
            "language": "pt",
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(1)
    expect(first.locator(".voice-wave")).to_have_attribute("data-live", "true")

    # When Reply 2 actually reaches the speaker (`sounding`), it appears live-speaking
    # with pause icon and Reply 1 cleanly returns to idle.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "sounding",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "reply-78",
            "id": 78,
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    second = app.page.locator("#chat .msg.assistant").nth(1)
    expect(first.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    expect(second.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect(second.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")
    app.page.evaluate(
        "() => { window.__queuedSecond = document.querySelectorAll('#chat .msg.assistant')[1]; }"
    )

    # Path C: While Reply 2 is STILL unarchived (`data-live-speaking='true'`), Reply 3
    # announces `start`: Reply 2 must NOT be removed, and Reply 3 must NOT draw a ghost.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "start",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "reply-80",
            "id": 80,
            "language": "pt",
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    expect(second.locator(".voice-wave")).to_have_attribute("data-live", "true")

    # Canonical transcript for Reply 2 upgrades its live-speaking bubble in place.
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 78,
            "session_id": SESSION,
            "owner_generation": generation,
            "language": "pt",
            "text": "Ontem foi dia de teste.",
            "has_audio": True,
            "audio_duration_ms": 37000,
            "peaks": peaks,
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(2)
    assert app.page.evaluate(
        "() => document.querySelectorAll('#chat .msg.assistant')[1] === window.__queuedSecond"
    )
    expect(second.locator(".voice-duration")).to_have_text("0:37")
    expect(second.locator(".voice-transcript summary")).to_be_visible()

    # Path B: Canonical transcript for queued Reply 3 arrives BEFORE `sounding`:
    # renders once with real duration (never `--:--`), not marked live until `sounding`.
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 80,
            "session_id": SESSION,
            "owner_generation": generation,
            "language": "pt",
            "text": "Puxa, que dia.",
            "has_audio": True,
            "audio_duration_ms": 18000,
            "peaks": peaks,
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(3)
    third = app.page.locator("#chat .msg.assistant").nth(2)
    expect(third.locator(".voice-duration")).to_have_text("0:18")
    expect(third.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    expect(second.locator(".voice-wave")).to_have_attribute("data-live", "true")

    # `sounding` for Reply 3 marks the existing canonical bubble live with zero duplicates.
    app.receive(
        {
            "type": "reply_speaking",
            "phase": "sounding",
            "session_id": SESSION,
            "owner_generation": generation,
            "pc_id": pc_id,
            "execution_id": "reply-80",
            "id": 80,
        }
    )
    expect(app.page.locator("#chat .msg.assistant")).to_have_count(3)
    expect(third.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect(second.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    for width in WIDTHS:
        _assert_all_bubbles_contained(app.page, width)
