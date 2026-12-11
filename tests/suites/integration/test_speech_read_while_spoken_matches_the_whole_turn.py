"""Real Whisper on real speech: reading a turn while it is spoken costs no words,
and leaves only the tail to wait for after the turn ends.

The path is the product's: main's segmenter sends each piece to a real
inference service process (Whisper `small`, int8), and the worker's ordinary
transcribe names the turn. The baseline is today's decode, the same service
given the same audio without the turn. The recordings are human read speech
(LibriSpeech test-clean, Multilingual LibriSpeech es/pt; sources and licences in
tests/data/audio/streaming/refs.json). Opt-in (`make test-stt-parity`): the service
loads Whisper and the latency check reads wall clock, so run it under the exclusive
test lock, never in a default lane.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import time
import unicodedata
import uuid
import wave
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
import pytest

from tests.utils.inference_warm import started, warm_hello
from therapy.inference.client import InferenceClient
from therapy.inference.types import DecodedUtterance
from therapy.voice import streaming_stt
from therapy.voice.stream_wire import PcmFrame, SpanMark, StreamEvent, TurnEnded

pytestmark = [pytest.mark.integration, pytest.mark.stt_parity]

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio" / "streaming"
REFS: dict[str, dict[str, str]] = json.loads((AUDIO / "refs.json").read_text(encoding="utf-8"))
RATE = 16_000
FRAME = 1_600
NO_SPEECH = streaming_stt.NO_SPEECH
#: Spoken at real time for the latency check: 20 s with four pauses.
TIMED = "en-2094-142345-0038.wav"
#: What a held-turn replay puts ahead of the stored audio.
PREROLL = np.zeros(int(0.4 * RATE), dtype=np.int16).tobytes()
#: Per-clip numbers for the lane report, outside the tracked tree.
REPORT = Path(__file__).resolve().parents[3] / ".local" / "streaming-stt"
_SYNTH = "tests.suites.integration.inference_decoder_fixture:create_synthesizer"
_RECALL = "tests.suites.integration.inference_recall_fixture:create_embedder"


def _pcm(clip: str) -> bytes:
    with wave.open(str(AUDIO / clip)) as recording:
        assert recording.getframerate() == RATE
        assert recording.getnchannels() == 1
        return recording.readframes(recording.getnframes())


def _report(report: str, value: object) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{report}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", unicodedata.normalize("NFC", text.lower())).split()


def _alignment(ref: list[str], hyp: list[str]) -> list[tuple[str, int, int]]:
    """Levenshtein alignment as (op, ref index, hyp index), op one of = S D I."""
    cost = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    cost[:, 0] = np.arange(len(ref) + 1)
    cost[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost[i, j] = min(
                cost[i - 1, j] + 1, cost[i, j - 1] + 1,
                cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    ops: list[tuple[str, int, int]] = []
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("D", i - 1, j))
            i -= 1
        else:
            ops.append(("I", i, j - 1))
            j -= 1
    return ops[::-1]


def _errors(ref: list[str], hyp: list[str]) -> int:
    return sum(op != "=" for op, _, _ in _alignment(ref, hyp))


def _lost_or_added_at_joins(ref: list[str], pieces: list[str], whole: str, reach: int = 2) -> list[int]:
    """Reference positions where the pieces drop or add a word beside a join and
    the whole-turn decode does not."""
    hyp: list[str] = []
    joins: list[int] = []
    for piece in pieces:
        words = _words(piece)
        if hyp and words:
            joins.append(len(hyp))
        hyp += words
    whole_misses = {
        near for op, at, _ in _alignment(ref, _words(whole)) if op in "DI" for near in (at - 1, at, at + 1)
    }
    return [
        at for op, at, hyp_at in _alignment(ref, hyp)
        if op in "DI" and any(abs(hyp_at - join) <= reach for join in joins) and at not in whole_misses
    ]


class _LiveTurn:
    """A recording streamed as server ingest gives it, optionally at the speed it was spoken."""

    rate = RATE

    def __init__(self, turn_id: str, pcm: bytes, span: tuple[int, int], *, real_time: bool = False) -> None:
        self.turn_id = turn_id
        self._pcm = pcm
        self._span = span
        self._real_time = real_time
        self.ended_at: float | None = None

    async def events(self) -> AsyncIterator[StreamEvent]:
        started_at = time.monotonic()
        total = len(self._pcm) // 2
        for index, offset in enumerate(range(0, total, FRAME)):
            yield PcmFrame(offset, self._pcm[offset * 2 : (offset + FRAME) * 2])
            delay = started_at + (index + 1) * FRAME / RATE - time.monotonic() if self._real_time else 0.0
            await asyncio.sleep(max(0.0, delay))
        first, end = self._span
        for lo, hi in ((0, first), (end, total)):
            if hi > lo:
                yield SpanMark("trimmed", lo, hi)
        stored = self._pcm[first * 2 : end * 2]
        self.ended_at = time.monotonic()
        yield TurnEnded("accepted", None, first, end, len(stored) // 2, hashlib.sha256(stored).hexdigest())

    async def __aiter__(self) -> AsyncIterator[PcmFrame]:
        async for event in self.events():
            if isinstance(event, PcmFrame):
                yield event

    async def final_span(self) -> tuple[int, int] | None:
        return self._span


@asynccontextmanager
async def _whisper_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[Path]:
    socket_path = Path("/tmp") / f"therapy-inference-{uuid.uuid4().hex}.sock"
    monkeypatch.delenv("THERAPY_INFERENCE_DECODER_FACTORY", raising=False)
    monkeypatch.setenv("THERAPY_INFERENCE_SYNTHESIZER_FACTORY", _SYNTH)
    monkeypatch.setenv("THERAPY_INFERENCE_EMBEDDER_FACTORY", _RECALL)
    monkeypatch.setenv("THERAPY_INFERENCE_FIXTURE_RECALL_LOG_PATH", str(tmp_path / "recall.log"))
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "therapy.inference", "--socket", str(socket_path),
    )
    client = InferenceClient(socket_path, deadline_s=60.0)
    try:
        await started(socket_path.exists, "service socket was not created")
        await warm_hello(client)
        yield socket_path
    finally:
        await client.close()
        if process.returncode is None:
            process.terminate()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), 5.0)
        if process.returncode is None:
            process.kill()
            await process.wait()


class _Product:
    """Main's segmenter and the worker's request, as two clients of one service."""

    def __init__(self, socket_path: Path) -> None:
        self.main = InferenceClient(socket_path, deadline_s=60.0)
        self.worker = InferenceClient(socket_path, deadline_s=60.0)

    async def close(self) -> None:
        await self.main.close()
        await self.worker.close()

    async def stream(self, turn: _LiveTurn) -> None:
        async def piece(pcm: bytes, language: str | None, span: tuple[int, int]) -> DecodedUtterance:
            return await self.main.transcribe(
                pcm, no_speech=NO_SPEECH, priority="live_stt", language=language,
                turn_id=turn.turn_id, turn_piece=span,
            )

        async def forget() -> None:
            await self.main.forget_turn(turn.turn_id)

        await streaming_stt.LiveSegmenter(piece, forget).run(turn)

    async def read_without_the_turn(self, stored: bytes) -> str:
        """The stored audio's pieces, each decoded fresh, as the service would join them."""
        language: str | None = None
        texts: list[str] = []
        for start, end in streaming_stt.plan_pieces(stored):
            piece = await self.worker.transcribe(
                stored[start * 2 : end * 2], no_speech=NO_SPEECH, priority="live_stt", language=language,
            )
            texts.append(piece.text.strip())
            if language is None:
                language = streaming_stt._locked_language(piece)  # pyright: ignore[reportPrivateUsage]
        return " ".join(text for text in texts if text)

    async def transcribe(self, audio: bytes, turn_id: str | None) -> DecodedUtterance:
        return await self.worker.transcribe(audio, no_speech=NO_SPEECH, priority="live_stt", turn_id=turn_id)


def test_reading_while_spoken_loses_no_words_against_the_whole_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        async with _whisper_service(tmp_path, monkeypatch) as socket_path:
            product = _Product(socket_path)
            try:
                for clip, ref in sorted(REFS.items()):
                    pcm = _pcm(clip)
                    reference = _words(ref["text"])
                    whole = (await product.transcribe(PREROLL + pcm, None)).text
                    await product.stream(_LiveTurn(clip, pcm, (0, len(pcm) // 2)))
                    live = (await product.transcribe(PREROLL + pcm, clip)).text
                    pieces = streaming_stt.plan_pieces(pcm)
                    alone = [
                        (await product.transcribe(pcm[s * 2 : e * 2], None)).text for s, e in pieces
                    ]
                    rows.append({
                        "clip": clip,
                        "pieces_s": [round((e - s) / RATE, 2) for s, e in pieces],
                        "words": len(reference),
                        "whole_errors": _errors(reference, _words(whole)),
                        "live_errors": _errors(reference, _words(live)),
                        "join_errors": _lost_or_added_at_joins(reference, alone, whole),
                        "whole": whole,
                        "live": live,
                    })
            finally:
                await product.close()
        return rows

    rows = asyncio.run(exercise())
    _report("accuracy", rows)
    words = sum(int(str(row["words"])) for row in rows)
    whole_errors = sum(int(str(row["whole_errors"])) for row in rows)
    live_errors = sum(int(str(row["live_errors"])) for row in rows)

    assert all(len(row["pieces_s"]) >= 2 for row in rows), "a clip was not read in pieces"  # type: ignore[arg-type]
    assert [row["clip"] for row in rows if row["join_errors"]] == [], rows
    assert live_errors <= whole_errors, (
        f"live WER {live_errors / words:.2%} against whole-turn {whole_errors / words:.2%}"
    )


def test_after_the_turn_ends_only_the_tail_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 20 s turn spoken at real time: end to words is about the tail's own decode."""
    pcm = _pcm(TIMED)
    tail_start = streaming_stt.plan_pieces(pcm)[-1][0]

    async def exercise() -> dict[str, float]:
        async with _whisper_service(tmp_path, monkeypatch) as socket_path:
            product = _Product(socket_path)
            try:
                await product.transcribe(pcm[: RATE * 2], None)
                started_at = time.monotonic()
                await product.transcribe(PREROLL + pcm, None)
                whole_s = time.monotonic() - started_at
                started_at = time.monotonic()
                await product.transcribe(pcm[tail_start * 2 :], None)
                tail_s = time.monotonic() - started_at
                turn = _LiveTurn("timed", pcm, (0, len(pcm) // 2), real_time=True)
                await product.stream(turn)
                assert turn.ended_at is not None
                await product.transcribe(PREROLL + pcm, "timed")
                end_to_words_s = time.monotonic() - turn.ended_at
            finally:
                await product.close()
        return {"whole_turn_decode_s": whole_s, "tail_decode_s": tail_s, "end_to_transcript_s": end_to_words_s}

    timing = asyncio.run(exercise())
    _report("latency", {"clip": TIMED, **{k: round(v, 3) for k, v in timing.items()}})

    assert timing["end_to_transcript_s"] <= timing["tail_decode_s"] * 1.3 + 0.3, timing
    assert timing["end_to_transcript_s"] < timing["whole_turn_decode_s"], timing


@pytest.mark.parametrize("trim_s", [2.5, 6.0])
def test_a_trimmed_turn_reads_exactly_as_its_trimmed_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trim_s: float,
) -> None:
    pcm = _pcm("es-3503_2162_000015.wav")
    total = len(pcm) // 2
    end = total - int(trim_s * RATE)
    trimmed = pcm[: end * 2]

    async def exercise() -> tuple[str, str, str]:
        async with _whisper_service(tmp_path, monkeypatch) as socket_path:
            product = _Product(socket_path)
            try:
                await product.stream(_LiveTurn("trimmed", pcm, (0, end)))
                streamed = (await product.transcribe(PREROLL + trimmed, "trimmed")).text
                reference = await product.read_without_the_turn(trimmed)
                await product.stream(_LiveTurn("untrimmed", pcm, (0, total)))
                untrimmed = (await product.transcribe(PREROLL + pcm, "untrimmed")).text
            finally:
                await product.close()
        return streamed, reference, untrimmed

    streamed, reference, untrimmed = asyncio.run(exercise())

    assert streamed == reference
    assert streamed != untrimmed
