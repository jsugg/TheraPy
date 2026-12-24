"""Voice messages one reply answered together read as one voice message.

Hands-free floor-hold coalescing answers several recordings with one reply. The
transcript shows them as one message above that reply: one player for the
recordings end to end, one transcript, their summed duration. Live, as the words
and then the reply arrive, and from a reload of the stored conversation.

The conversation is stored by the store's own voice path (three accepted, claimed and
recognized recordings answered by one `commit_voice_reply`) and served by the real
endpoints, the merged recording included; the page plays what the server returns.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
from therapy.integrations.pipecat.pipeline import (
    _OrderedAnswerDisplay,  # pyright: ignore[reportPrivateUsage]
)
from therapy.memory import MemoryStore

pytestmark = pytest.mark.dom

#: Tone, seconds and words of each recording: 17 s together, 0:17 on the label. Each
#: is as loud as its number, so the merged waveform shows three steps.
PIECES: Final = ((440, 5.0, "Part one."), (660, 6.2, "Part two."), (880, 5.8, "Part three."))
LOUDNESS: Final = {440: 6_000, 660: 14_000, 880: 26_000}
TOTAL_LABEL: Final = "0:17"
TRANSCRIPT: Final = "Part one. Part two. Part three."
WIDTHS: Final = (320, 375, 414, 1280)


def _pcm(frequency: int, seconds: float) -> bytes:
    times = np.arange(round(seconds * 16_000)) / 16_000
    return (np.sin(2 * np.pi * frequency * times) * LOUDNESS[frequency]).astype("<i2").tobytes()


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served


def _coalesce(store: MemoryStore, prefix: str = "coalesced") -> tuple[list[str], list[int], int]:
    """Three recordings recognized in turn under one claimant, then one reply to all."""
    client_ids = [f"{prefix}-{index}" for index in range(len(PIECES))]
    for client_id, (frequency, seconds, _) in zip(client_ids, PIECES, strict=True):
        store.accept_voice_intake(SESSION, client_id, _pcm(frequency, seconds), 16_000)
    claims: dict[str, str] = {}
    turn_ids: list[int] = []
    for client_id, (frequency, seconds, words) in zip(client_ids, PIECES, strict=True):
        [claim] = store.claim_pending_voice_intakes(
            SESSION, claimant="floor-hold", limit=1, allow_behind_claims=dict(claims),
        )
        assert claim.client_turn_id == client_id
        assert claim.claim_token is not None
        claims[client_id] = claim.claim_token
        written = store.add_turn_once(
            SESSION, "user", "voice", "en", words, client_turn_id=client_id,
            audio=_pcm(frequency, seconds), voice_intake_claim=claim.claim_token,
        )
        turn_ids.append(written.turn_id)
    reply = store.commit_voice_reply(
        SESSION, client_ids, claims, "text", "en", "One answer to all three.",
    )
    assert reply.verdict == "won"
    return client_ids, turn_ids, reply.turn_id


def _merged_url(turn_ids: list[int]) -> str:
    return f"/api/sessions/{SESSION}/turns/merged-audio?ids={','.join(map(str, turn_ids))}"


def _live_messages(backend: Backend, client_ids: list[str]) -> list[dict[str, object]]:
    """What the pipeline sends: each recognized recording's words through
    `_OrderedAnswerDisplay`, then the one reply."""
    detail = backend.client.get(f"/api/sessions/{SESSION}").json()
    rows = {turn["id"]: turn for turn in detail["turns"]}

    class _Wire(_OrderedAnswerDisplay):
        def __init__(self, store: MemoryStore) -> None:
            super().__init__(store, lambda: True, "test-pc")
            self.sent: list[dict[str, object]] = []

        async def push_frame(
            self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
        ) -> None:
            assert direction == FrameDirection.DOWNSTREAM
            assert isinstance(frame, OutputTransportMessageUrgentFrame)
            self.sent.append(cast("dict[str, object]", frame.message))

    async def build() -> list[dict[str, object]]:
        display = _Wire(backend.store)
        for turn in sorted(rows.values(), key=lambda row: row["presentation_seq"]):
            message: dict[str, object] = {
                "type": "transcript",
                "role": turn["role"],
                "text": turn["text"],
                "language": turn["language"],
                "modality": turn["modality"],
                "id": turn["id"],
                "session_id": SESSION,
            }
            if turn["role"] == "user":
                message.update(turn_id=turn["client_turn_id"], has_audio=True)
            else:
                message["reply_to_voice_turn_ids"] = client_ids
            await display.process_frame(
                OutputTransportMessageUrgentFrame(message=message),
                FrameDirection.DOWNSTREAM,
            )
        return display.sent

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, build()).result()


def _open_stored(page: Page, backend: Backend) -> None:
    """Opening the conversation from history: one full read, drawn once."""
    backend.serve(page)
    page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent('therapy:session-open', { detail: { sessionId: id } }))""",
        SESSION,
    )
    page.wait_for_function(
        "() => document.querySelector('#chat .msg.assistant')"
        " && !document.querySelector('#chat .transcript-loading')",
        timeout=15_000,
    )


def _shown(page: Page) -> dict[str, object]:
    """The conversation as the owner reads it: each bubble, its words, label and source."""
    return cast(
        "dict[str, object]",
        page.evaluate(
            """() => [...document.querySelectorAll('#chat .msg')].map((m) => ({
              role: m.classList.contains('user') ? 'user' : 'assistant',
              transcript: m.querySelector('.voice-transcript p')?.textContent ?? null,
              text: [...m.childNodes].filter((n) => n.nodeType === Node.TEXT_NODE)
                .map((n) => n.textContent).join(''),
              duration: m.querySelector('.voice-duration')?.textContent ?? null,
              source: m.querySelector('.play-button')?.dataset.audioUrl
                ?.replace(location.origin, '') ?? null,
              bars: [...m.querySelectorAll('.wave-bar')].map((bar) => bar.style.height),
            }))"""
        ),
    )


def _one_merged_bubble(page: Page, turn_ids: list[int]) -> dict[str, object]:
    shown = cast("list[dict[str, object]]", _shown(page))
    assert [bubble["role"] for bubble in shown] == ["user", "assistant"], shown
    voice = shown[0]
    assert voice["transcript"] == TRANSCRIPT, voice
    assert voice["duration"] == TOTAL_LABEL, voice
    assert voice["source"] == _merged_url(turn_ids), voice
    return voice


def _plays_the_whole_recording(page: Page, turn_ids: list[int]) -> None:
    page.locator("#chat .msg.user .play-button").click()
    page.wait_for_function(
        """(url) => {
          const audio = [...document.querySelectorAll('audio')].find((a) => a.currentSrc.endsWith(url));
          return audio && !audio.paused && audio.currentTime > 0.2 && Number.isFinite(audio.duration);
        }""",
        arg=_merged_url(turn_ids),
        timeout=10_000,
    )
    duration = page.evaluate(
        "(url) => [...document.querySelectorAll('audio')].find((a) => a.currentSrc.endsWith(url)).duration",
        _merged_url(turn_ids),
    )
    assert abs(duration - 17.0) < 0.01, f"the player loaded {duration} s, not the 17 s of all three"
    page.locator("#chat .msg.user .play-button").click()


def _fits_at(page: Page, width: int) -> None:
    """Every part of the voice message inside its own box, at `width`, transcript open."""
    page.set_viewport_size({"width": width, "height": 800})
    details = page.locator("#chat .msg.user details.voice-transcript")
    if not details.evaluate("node => node.open"):
        details.locator("summary").click()
    expect(details.locator("p")).to_be_visible()
    escaped = page.evaluate(
        """() => {
          const out = [];
          const page = document.documentElement;
          if (page.scrollWidth > page.clientWidth) out.push(`page ${page.scrollWidth}>${page.clientWidth}`);
          const chat = document.getElementById('chat').getBoundingClientRect();
          const bubble = document.querySelector('#chat .msg.user');
          const box = bubble.getBoundingClientRect();
          if (box.left < chat.left - 0.5 || box.right > chat.right + 0.5) out.push('bubble in chat');
          if (box.left < -0.5 || box.right > innerWidth + 0.5) out.push('bubble in viewport');
          for (const selector of ['.play-button', '.wave-bars', '.voice-duration',
                                  'summary', '.voice-transcript p']) {
            const part = bubble.querySelector(selector)?.getBoundingClientRect();
            if (!part || !part.width || !part.height) { out.push(`${selector} not drawn`); continue; }
            if (part.left < box.left - 0.5 || part.right > box.right + 0.5
                || part.top < box.top - 0.5 || part.bottom > box.bottom + 0.5) {
              out.push(`${selector} outside the bubble`);
            }
          }
          for (const inner of bubble.querySelectorAll('*')) {
            const r = inner.getBoundingClientRect();
            if (!r.width || !r.height) continue;
            const parent = inner.parentElement.getBoundingClientRect();
            if (r.left < parent.left - 0.5 || r.right > parent.right + 0.5) {
              out.push(`${inner.className || inner.tagName} outside its container`);
            }
          }
          return out;
        }"""
    )
    assert escaped == [], f"at {width} px: {escaped}"


def test_live_words_then_one_reply_leave_one_voice_message(
    app: AppHarness, backend: Backend
) -> None:
    """Reddening values: three user bubbles above the reply (no live merge), the label
    of the first recording only (0:05), a player for one recording, a duplicate words
    event or a later read drawing a recording again, any part of the message outside
    its bubble at 320 to 414 px."""
    open_conversation(app, backend)
    client_ids, turn_ids, _ = _coalesce(backend.store)
    *words, reply = _live_messages(backend, client_ids)
    for message in words:
        app.receive(message)
    expect(app.page.locator("#chat .msg.user")).to_have_count(3)
    app.receive(reply)

    expect(app.page.locator("#chat .msg.user")).to_have_count(1)
    voice = _one_merged_bubble(app.page, turn_ids)
    bars = [float(height.rstrip("%")) for height in cast("list[str]", voice["bars"])]
    assert len(bars) == 40
    assert len(set(bars[:11])) == 1, bars
    assert len(set(bars[12:26])) == 1, bars
    assert len(set(bars[27:])) == 1, bars
    assert bars[0] < bars[12] < bars[27], bars
    _plays_the_whole_recording(app.page, turn_ids)

    for message in (words[1], words[2], words[0]):
        app.receive(message)
    app.page.evaluate(
        """async (session) => {
          const detail = await readConversationChanges(session, { cache: 'no-store' });
          reconcileCanonicalVoiceTurns(detail.turns || []);
          reconcileDurableVoiceIntakeHistory(detail.voice_intakes || []);
        }""",
        SESSION,
    )
    app.page.wait_for_timeout(200)
    _one_merged_bubble(app.page, turn_ids)
    for width in WIDTHS:
        _fits_at(app.page, width)


def test_a_reload_draws_the_same_one_voice_message(
    app: AppHarness, backend: Backend
) -> None:
    """Reddening values: three bubbles from the stored rows, a waveform that lost the
    stored peaks, any part outside its bubble."""
    _, turn_ids, _ = _coalesce(backend.store)

    _open_stored(app.page, backend)

    voice = _one_merged_bubble(app.page, turn_ids)
    bars = [float(height.rstrip("%")) for height in cast("list[str]", voice["bars"])]
    assert len(bars) == 40
    # 5.0 s of 17 s is the first 11.8 bars, 6.2 s the next 14.6: each step where its piece is.
    assert len(set(bars[:11])) == 1, bars
    assert len(set(bars[12:26])) == 1, bars
    assert len(set(bars[27:])) == 1, bars
    assert bars[0] < bars[12] < bars[27], bars
    _plays_the_whole_recording(app.page, turn_ids)
    for width in WIDTHS:
        _fits_at(app.page, width)


def test_stored_coverage_alone_merges_the_recordings(
    app: AppHarness, backend: Backend
) -> None:
    """Rows answered together by the store's `commit_answer` carry no voice intakes, so
    only `covered_by_reply` groups them. Reddening value: three bubbles."""
    store = backend.store
    turn_ids = [
        store.add_turn(SESSION, "user", "voice", "en", words, audio=_pcm(frequency, seconds))
        for frequency, seconds, words in PIECES
    ]
    store.commit_answer(
        SESSION, turn_ids[-1], "text", "en", "One answer to all three.",
        covered_turn_ids=turn_ids[:-1],
    )

    _open_stored(app.page, backend)

    _one_merged_bubble(app.page, turn_ids)


def test_separate_replies_typed_turns_and_a_recording_without_audio_stay_as_they_were(
    app: AppHarness, backend: Backend
) -> None:
    """A recording answered on its own, a typed message, and a coalesced group whose
    last piece has no archive: the two with audio merge, the one without reads as
    words, and nothing shows 0:00. Reddening values: a merge across replies or into a
    typed message, a player for a turn with no audio, a 0:00 label."""
    store = backend.store
    alone = store.add_turn(SESSION, "user", "voice", "en", "Just this.", audio=_pcm(440, 2.0))
    store.commit_answer(SESSION, alone, "text", "en", "Answered alone.")
    typed = store.add_turn(SESSION, "user", "text", "en", "Typed words.")
    store.commit_answer(SESSION, typed, "text", "en", "Answered typed.")
    first = store.add_turn(SESSION, "user", "voice", "en", "Part one.", audio=_pcm(440, 5.0))
    second = store.add_turn(SESSION, "user", "voice", "en", "Part two.", audio=_pcm(660, 6.2))
    unarchived = store.add_turn(SESSION, "user", "voice", "en", "Part three.")
    store.commit_answer(
        SESSION, unarchived, "text", "en", "One answer.", covered_turn_ids=[first, second],
    )

    _open_stored(app.page, backend)

    shown = cast("list[dict[str, object]]", _shown(app.page))
    assert [(b["role"], b["transcript"] or b["text"], b["duration"], b["source"]) for b in shown] == [
        ("user", "Just this.", "0:02", f"/api/sessions/{SESSION}/turns/{alone}/audio"),
        ("assistant", "Answered alone.", None, None),
        ("user", "Typed words.", None, None),
        ("assistant", "Answered typed.", None, None),
        ("user", "Part one. Part two.", "0:11", _merged_url([first, second])),
        ("user", "Part three.", None, None),
        ("assistant", "One answer.", None, None),
    ], shown
