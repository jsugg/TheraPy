"""Live and reloaded voice bubbles render the recording's real waveform peaks.

Runs real varying-amplitude recordings through `MemoryStore` and
`_OrderedAnswerDisplay` (the exact live data-channel emitter) and through
`GET /api/sessions/{session_id}` (the reload path), then inspects the actual
rendered `.wave-bar` heights and container geometry in the browser.
"""

from __future__ import annotations

import asyncio
import base64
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
from therapy.memory.store import (
    MemoryStore,
    _peaks_from_pcm,  # pyright: ignore[reportPrivateUsage]
    track_display_delivery,
)

pytestmark = pytest.mark.dom

WIDTHS: Final = (320, 360, 390, 414, 1280)


class _WireDisplay(_OrderedAnswerDisplay):
    """Run the real data-channel display processor and capture every wire frame."""

    def __init__(self, store: MemoryStore) -> None:
        super().__init__(store, lambda: True, "test-pc")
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


def _speech_like_pcm(
    sample_rate: int, envelope: tuple[tuple[float, float, int], ...]
) -> bytes:
    """Mono int16 PCM from (duration_s, amplitude_0_to_32767, freq_hz) segments."""
    chunks: list[bytes] = []
    for seconds, amp, freq in envelope:
        count = round(seconds * sample_rate)
        if amp <= 0:
            chunks.append(np.zeros(count, dtype="<i2").tobytes())
        else:
            times = np.arange(count) / sample_rate
            wave = (np.sin(2 * np.pi * freq * times) * amp).astype("<i2")
            chunks.append(wave.tobytes())
    return b"".join(chunks)


USER_PCM: Final = _speech_like_pcm(
    16_000,
    (
        (0.75, 250, 180),
        (0.55, 24_000, 440),
        (0.15, 11_500, 220),
        (0.35, 31_000, 620),
        (0.60, 150, 180),
    ),
)

ASSISTANT_PCM: Final = _speech_like_pcm(
    24_000,
    (
        (1.0, 15_000, 320),
        (0.6, 500, 180),
        (1.8, 22_000, 480),
        (0.8, 200, 180),
        (2.0, 19_000, 390),
        (1.6, 12_000, 290),
    ),
)


def _expected_bar_pcts(pcm: bytes) -> list[float]:
    raw = base64.b64decode(_peaks_from_pcm(pcm))
    return [max(0.18, value / 255) * 100 for value in raw]


@pytest.fixture
def backend(data_dir: Path, clean_app_singletons: None) -> Iterator[Backend]:
    with new_backend(data_dir) as served:
        yield served


def _read_waveform(page: Page, selector: str) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        page.locator(selector).last.evaluate(
            """(bubble) => {
              const bars = [...bubble.querySelectorAll('.wave-bar')];
              return {
                duration: bubble.querySelector('.voice-duration')?.textContent ?? null,
                peaksAttr: bubble.dataset.peaks ?? null,
                pcts: bars.map((bar) => parseFloat(bar.style.height)),
                pxHeights: bars.map((bar) => bar.getBoundingClientRect().height),
              };
            }"""
        ),
    )


def _assert_matches_pcm(
    rendered: dict[str, object], pcm: bytes, label: str, context: str
) -> None:
    expected = _expected_bar_pcts(pcm)
    pcts = cast("list[float]", rendered["pcts"])
    px_heights = cast("list[float]", rendered["pxHeights"])
    assert rendered["duration"] == label, f"{context}: duration={rendered['duration']}"
    assert len(pcts) == 40, f"{context}: expected 40 bars, got {len(pcts)}"
    assert len({round(v, 2) for v in pcts}) >= 4, (
        f"{context}: waveform bars are flat/uniform ({set(round(v, 2) for v in pcts)})"
    )
    for idx, (got, want) in enumerate(zip(pcts, expected, strict=True)):
        assert abs(got - want) < 0.05, (
            f"{context}: bar {idx} height {got:.2f}% != expected {want:.2f}%"
        )
    assert max(px_heights) - min(px_heights) >= 8.0, (
        f"{context}: rendered bar pixel heights look flat: "
        f"min={min(px_heights):.1f}px max={max(px_heights):.1f}px"
    )


def _assert_contained(page: Page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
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


@pytest.mark.parametrize("assistant_mode", ["inline", "two_step"])
def test_live_user_and_assistant_voice_bubbles_render_varying_peaks_and_match_reload(
    app: AppHarness, backend: Backend, assistant_mode: str
) -> None:
    """Live user and assistant voice bubbles must show real amplitude bars on arrival
    and match history reload bar-for-bar, contained inside their bubbles at 320-414 px
    and desktop widths."""
    store = backend.store
    open_conversation(app, backend)

    user_id = store.add_turn(
        SESSION,
        "user",
        "voice",
        "pt",
        "Oi, tudo bem?",
        client_turn_id="live-user-voice-1",
        audio=USER_PCM,
    )
    with track_display_delivery():
        reply = store.commit_answer(
            SESSION, user_id, "voice", "pt", "Oi! Tudo bem por aqui, bom te ouvir."
        )
    assert reply.turn_id is not None
    assert store.set_turn_audio(SESSION, reply.turn_id, ASSISTANT_PCM, 24_000)

    async def build_wire() -> list[dict[str, object]]:
        display = _WireDisplay(store)
        events: list[dict[str, object]] = []
        events.append(
            await display.emit(
                {
                    "type": "transcript",
                    "role": "user",
                    "modality": "voice",
                    "language": "pt",
                    "text": "Oi, tudo bem?",
                    "turn_id": "live-user-voice-1",
                    "id": user_id,
                    "session_id": SESSION,
                    "has_audio": True,
                }
            )
        )
        if assistant_mode == "inline":
            events.append(
                await display.emit(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "modality": "voice",
                        "language": "pt",
                        "text": "Oi! Tudo bem por aqui, bom te ouvir.",
                        "id": reply.turn_id,
                        "session_id": SESSION,
                        "has_audio": True,
                    }
                )
            )
        else:
            events.append(
                await display.emit(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "modality": "voice",
                        "language": "pt",
                        "text": "Oi! Tudo bem por aqui, bom te ouvir.",
                        "id": reply.turn_id,
                        "session_id": SESSION,
                        "audio_pending": True,
                    }
                )
            )
            events.append(
                await display.emit(
                    {
                        "type": "transcript_audio",
                        "role": "assistant",
                        "modality": "voice",
                        "language": "pt",
                        "text": "Oi! Tudo bem por aqui, bom te ouvir.",
                        "id": reply.turn_id,
                        "session_id": SESSION,
                        "has_audio": True,
                    }
                )
            )
        return events

    with ThreadPoolExecutor(max_workers=1) as pool:
        wire_frames = pool.submit(asyncio.run, build_wire()).result()

    for frame in wire_frames:
        app.receive(frame)

    expect(app.page.locator("#chat .msg.user .wave-bar")).to_have_count(40)
    expect(app.page.locator("#chat .msg.assistant .wave-bar")).to_have_count(40)

    live_user = _read_waveform(app.page, "#chat .msg.user")
    live_assistant = _read_waveform(app.page, "#chat .msg.assistant")
    _assert_matches_pcm(live_user, USER_PCM, "0:02", f"live user ({assistant_mode})")
    _assert_matches_pcm(
        live_assistant, ASSISTANT_PCM, "0:08", f"live assistant ({assistant_mode})"
    )

    for width in WIDTHS:
        _assert_contained(app.page, width)

    # Reopen the page from scratch and load the stored conversation via real GET /api/sessions/{id}.
    app.reopen()
    backend.serve(app.page)
    app.page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent('therapy:session-open', { detail: { sessionId: id } })
        )""",
        SESSION,
    )
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg .wave-bar').length === 80"
        " && !document.querySelector('#chat .transcript-loading')",
        timeout=15_000,
    )

    reloaded_user = _read_waveform(app.page, "#chat .msg.user")
    reloaded_assistant = _read_waveform(app.page, "#chat .msg.assistant")
    _assert_matches_pcm(reloaded_user, USER_PCM, "0:02", "reloaded user")
    _assert_matches_pcm(reloaded_assistant, ASSISTANT_PCM, "0:08", "reloaded assistant")
    assert reloaded_user["pcts"] == live_user["pcts"]
    assert reloaded_assistant["pcts"] == live_assistant["pcts"]
    for width in WIDTHS:
        _assert_contained(app.page, width)


def test_snapshot_and_late_peaks_enrich_existing_bubbles_without_replacing_player(
    app: AppHarness,
) -> None:
    """A durable snapshot or live bubble that arrived without peaks must upgrade its
    rendered waveform bars in place once peaks arrive."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    expected_user = _peaks_from_pcm(USER_PCM)
    expected_assistant = _peaks_from_pcm(ASSISTANT_PCM)

    user_row: dict[str, object] = {
        "type": "transcript",
        "role": "user",
        "modality": "voice",
        "language": "pt",
        "text": "Oi, tudo bem?",
        "id": 10,
        "session_id": "test-session",
        "client_turn_id": "legacy-user-10",
        "has_audio": True,
        "audio_duration_ms": 2400,
    }
    assistant_row: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "modality": "voice",
        "language": "pt",
        "text": "Oi! Tudo bem por aqui.",
        "id": 11,
        "session_id": "test-session",
        "owner_generation": "gen-1",
        "has_audio": True,
        "audio_duration_ms": 7800,
    }

    # Authoritative snapshot already contains both rows without peaks.
    app.page.evaluate(
        """([userRow, assistantRow]) => replaceAuthoritativeTranscript(
            assistantRow.session_id,
            [userRow, assistantRow],
            assistantRow.owner_generation,
            null,
            [],
            assistantRow.id
        )""",
        [user_row, assistant_row],
    )
    expect(app.page.locator("#chat .msg.user .wave-bar")).to_have_count(40)
    expect(app.page.locator("#chat .msg.assistant .wave-bar")).to_have_count(40)
    app.page.locator("#chat .msg.user .play-button").evaluate(
        "node => { window.__userPlayBtn = node; }"
    )
    app.page.locator("#chat .msg.assistant .play-button").evaluate(
        "node => { window.__assistantPlayBtn = node; }"
    )

    # Live transcript carrying peaks enriches the snapshot's assistant bubble in place.
    app.receive({**assistant_row, "peaks": expected_assistant})
    enriched_assistant = _read_waveform(app.page, "#chat .msg.assistant")
    _assert_matches_pcm(
        enriched_assistant, ASSISTANT_PCM, "0:08", "snapshot-enriched assistant"
    )
    assert app.page.locator("#chat .msg.assistant .play-button").evaluate(
        "node => node === window.__assistantPlayBtn"
    )

    # Durable answer_landed read enriches the user bubble's waveform in place.
    endpoint = "/api/sessions/test-session"
    app.answer_once(
        endpoint,
        {
            "session": {"id": "test-session"},
            "turns": [
                {**user_row, "peaks": expected_user},
                {**assistant_row, "peaks": expected_assistant},
            ],
        },
    )
    with app.page.expect_response(lambda response: response.url.endswith(endpoint)):
        app.receive(
            {
                "type": "answer_landed",
                "landing_id": "peaks-landing",
                "session_id": "test-session",
                "client_turn_ids": ["legacy-user-10"],
                "assistant_turn_ids": [11],
            }
        )
    enriched_user = _read_waveform(app.page, "#chat .msg.user")
    _assert_matches_pcm(enriched_user, USER_PCM, "0:02", "landing-enriched user")
    assert app.page.locator("#chat .msg.user .play-button").evaluate(
        "node => node === window.__userPlayBtn"
    )
