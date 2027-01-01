"""Unit and HTTP contract tests for background voice continuity server foundations.

Covers:
1. Per-tab lapse-checked `Catalog.presence(visible=False, active=True)` vs idle 5-min lock.
2. Multi-segment stitched voice recording staging, finalize, idempotency, missing-segment 409,
   discard cleanup, session/all deletion cleanup, and >32 MB head-row intake claiming.
3. `UserFloorLease` advancing `sample_offset` past 600 s vs legacy cap and 5 s stall TTL.
4. Streamed-TTS `AssistantVoiceArchiver` `_LiveAnswerPlayout` creation, `_bind()`, deferred end,
   and byte-identical non-streamed payloads.
5. `HeldTurnBuffer` scheduler replay (>10 min) vs raw DC cap, and windowed STT decode (>5 min).
6. FastAPI `/api/sessions/{id}/voice-segments/` staging, finalize, and discard endpoints.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient

from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import Catalog
from therapy.inference.types import DecodedUtterance
from therapy.integrations.pipecat.pipeline import (
    AssistantVoiceArchiver,
    HeldTurnBuffer,
    MultilingualWhisperSTTService,
    UserFloorLease,
    _BindSynthesisTurnFrame,  # pyright: ignore[reportPrivateUsage]
    _SynthesisExecutionFrame,  # pyright: ignore[reportPrivateUsage]
)
from therapy.memory.store import (
    MemoryStore,
    SessionDeletedError,
    VoiceSegmentsMissingError,
)


@dataclass
class _Clock:
    now: float = 1_000.0

    def __call__(self) -> float:
        return self.now


def _protected_sign_in(catalog: Catalog) -> str:
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    account = catalog.sign_in_with_provider(
        "https://accounts.google.com", "speaker", None, invitation=token
    )
    signed_in = catalog.resolve_session(catalog.issue_session(account, method="google"))
    assert signed_in is not None
    catalog.set_pin(signed_in.session_id, "2468")
    return signed_in.session_id


def test_hidden_active_presence_keeps_active_tab_unlocked_while_idle_tab_locks(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    catalog = Catalog(tmp_path / "accounts.db", now=clock, lock_after_seconds=300.0)
    session = _protected_sign_in(catalog)

    # Tab A hides at t=1000 and reports active conversation every 120s for 6 minutes.
    assert catalog.presence(session, visible=False, tab="tab-a", active=False, seq=1) is True
    for step in range(2, 6):
        clock.now += 120.0
        assert catalog.presence(session, visible=False, tab="tab-a", active=True, seq=step) is True
        assert catalog.session_locked(session) is False

    # Returning after 8 total minutes (120s since last active tick) stays unlocked!
    clock.now += 120.0
    assert catalog.presence(session, visible=True, tab="tab-a", active=False, seq=6) is True
    assert catalog.session_locked(session) is False

    # Now hide with active=False (idle): locks at 300s even with passive checks.
    assert catalog.presence(session, visible=False, tab="tab-a", active=False, seq=7) is True
    clock.now += 300.0
    assert catalog.session_locked(session) is True
    # Active hidden heartbeat can NEVER revive an already-lapsed session.
    assert catalog.presence(session, visible=False, tab="tab-a", active=True, seq=8) is False


def test_hidden_active_presence_rejects_expired_tab_without_locking_active_sibling_tab(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    catalog = Catalog(tmp_path / "accounts.db", now=clock, lock_after_seconds=300.0)
    session = _protected_sign_in(catalog)

    assert catalog.presence(session, visible=False, tab="tab-a", active=False, seq=1) is True
    assert catalog.presence(session, visible=True, tab="tab-b", active=True, seq=1) is True

    # Tab B keeps aggregate unlocked at t+150s, while Tab A sits idle for 305s.
    clock.now += 150.0
    assert catalog.presence(session, visible=True, tab="tab-b", active=True, seq=2) is True
    clock.now += 155.0
    assert catalog.session_locked(session) is False

    # A late background heartbeat from already-expired Tab A is rejected locally,
    # WITHOUT locking the shared sign-in while Tab B is actively sustaining it.
    assert catalog.presence(session, visible=False, tab="tab-a", active=True, seq=2) is False
    assert catalog.session_locked(session) is False
    assert catalog.presence(session, visible=True, tab="tab-b", active=True, seq=3) is True

    # Returning to foreground on expired Tab A still locks the sign-in (preserving existing lock rule).
    assert catalog.presence(session, visible=True, tab="tab-a", active=False, seq=3) is False
    assert catalog.session_locked(session) is True


def test_multi_segment_staging_stitching_and_cleanup(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    group_id = f"latch-{uuid.uuid4().hex}"
    seg0 = b"\x01\x00" * 1600
    seg1 = b"\x02\x00" * 1600
    seg2 = b"\x03\x00" * 800
    digests = [hashlib.sha256(chunk).hexdigest() for chunk in (seg0, seg1, seg2)]

    # Stage out of order and verify idempotency + conflict rejection.
    r1 = store.stage_voice_segment(session_id, group_id, 1, seg1)
    assert r1["sha256"] == digests[1]
    assert store.stage_voice_segment(session_id, group_id, 1, seg1)["sha256"] == digests[1]
    with pytest.raises(ValueError, match="conflicts"):
        store.stage_voice_segment(session_id, group_id, 1, b"\x09\x00" * 1600)

    # Finalize before all segments arrive names exact missing indices.
    with pytest.raises(VoiceSegmentsMissingError) as missing_exc:
        store.finalize_voice_segments(
            session_id, group_id, total_segments=3, segment_sha256s=digests
        )
    assert missing_exc.value.missing_segments == (0, 2)

    store.stage_voice_segment(session_id, group_id, 0, seg0)
    store.stage_voice_segment(session_id, group_id, 2, seg2)

    expected_pcm = seg0 + seg1 + seg2
    expected_sha = hashlib.sha256(expected_pcm).hexdigest()
    record = store.finalize_voice_segments(
        session_id,
        group_id,
        total_segments=3,
        segment_sha256s=digests,
        stitched_sha256=expected_sha,
        client_turn_id=group_id,
        capture_mode="manual",
    )
    assert record.client_turn_id == group_id
    assert record.pcm == expected_pcm
    assert record.sha256 == expected_sha
    assert record.sample_count == len(expected_pcm) // 2

    # Staging directory is removed after commit, and re-finalize is idempotent with matching manifest.
    assert not (tmp_path / "audio" / session_id / ".segments" / group_id).exists()
    repeat = store.finalize_voice_segments(
        session_id,
        group_id,
        total_segments=3,
        segment_sha256s=digests,
        client_turn_id=group_id,
    )
    assert repeat.sha256 == expected_sha

    # A changed segment manifest for the same turn_id must conflict even without stitched_sha256.
    with pytest.raises(ValueError, match="conflicts"):
        store.finalize_voice_segments(
            session_id,
            group_id,
            total_segments=3,
            segment_sha256s=[digests[0], digests[1], hashlib.sha256(b"\x09\x00" * 800).hexdigest()],
            client_turn_id=group_id,
        )

    # Staged segments never auto-commit on cancel/discard or session delete.
    cancelled_group = f"cancel-{uuid.uuid4().hex}"
    store.stage_voice_segment(session_id, cancelled_group, 0, seg0)
    assert store.discard_voice_segments(session_id, cancelled_group) is True
    assert store.discard_voice_segments(session_id, cancelled_group) is False
    assert store.voice_intake(cancelled_group) is None

    # Session deletion wipes staged segments and rejects subsequent staging.
    dangling_group = f"del-{uuid.uuid4().hex}"
    store.stage_voice_segment(session_id, dangling_group, 0, seg0)
    store.delete_session(session_id)
    assert not (tmp_path / "audio" / session_id).exists()
    with pytest.raises(SessionDeletedError):
        store.stage_voice_segment(session_id, dangling_group, 1, seg1)


def test_claim_pending_voice_intakes_admits_oversized_stitched_head_row(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    big_pcm = b"\x01\x00" * 1024  # 2048 bytes, claimed with max_bytes=512
    store.accept_voice_intake(session_id, "stitched-big", big_pcm, 16_000, capture_mode="manual")
    store.accept_voice_intake(session_id, "second-turn", big_pcm, 16_000, capture_mode="manual")

    claimed = store.claim_pending_voice_intakes(
        session_id, claimant="worker-1", max_bytes=512
    )
    assert [row.client_turn_id for row in claimed] == ["stitched-big"]


def test_user_floor_advancing_sample_offset_extends_past_600s_while_stall_lapses() -> None:
    clock = _Clock(now=100.0)
    floor = UserFloorLease(ttl_s=5.0, now=clock)

    # Legacy caller without sample_offset stays capped at 600s.
    assert floor.acquire("legacy-turn", 1, manual=True) is True
    clock.now += 601.0
    assert floor.acquire("legacy-turn", 2, manual=True) is False

    # Advancing sample_offset rolls the manual ceiling forward past 600s.
    assert floor.acquire("long-latch", 1, manual=True, sample_offset=16_000) is True
    for step in range(2, 200):
        clock.now += 4.0
        assert (
            floor.acquire("long-latch", step, manual=True, sample_offset=step * 64_000)
            is True
        )
    assert floor.active is True
    # Total elapsed is 792s (> 600s) and still active!
    assert clock.now - 701.0 > 700.0

    # Once heartbeats stop, the 5s TTL still lapses promptly.
    clock.now += 5.1
    assert floor.active is False


def test_held_turn_buffer_allows_scheduler_replay_above_600s_but_caps_raw_dc() -> None:
    ten_minutes_plus = b"\x01\x00" * (16_000 * 601)
    raw_dc = HeldTurnBuffer()
    raw_dc.begin(16_000, 0)
    raw_dc.add_chunk(ten_minutes_plus, 1)
    assert raw_dc.refused == "too_long"

    scheduler = HeldTurnBuffer()
    scheduler.begin(16_000, 0)
    scheduler.add_chunk(ten_minutes_plus, 1, enforce_limit=False)
    assert scheduler.refused is None
    assert len(scheduler.pcm) == len(ten_minutes_plus)


def test_streamed_tts_archiver_emits_and_binds_answer_playout_including_pre_bind_end() -> None:
    from pipecat.frames.frames import (
        BotStoppedSpeakingFrame,
        OutputTransportMessageUrgentFrame,
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    async def _run() -> list[dict[str, object]]:
        emitted: list[dict[str, object]] = []

        def _persist(*_args: object) -> bool:
            return True

        archiver = AssistantVoiceArchiver(persist=_persist)

        async def _capture_push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            del direction
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                emitted.append(dict(frame.message))

        archiver.push_frame = _capture_push
        archiver._playout_generation = lambda: "gen-1"  # pyright: ignore[reportPrivateUsage]

        # 1) Streamed reply finishes transport playout BEFORE _BindSynthesisTurnFrame arrives.
        execution = _SynthesisExecutionFrame(
            turn_id=None,
            claim_token="c1",
            execution_id="exec-stream-1",
            stream_id="stream-1",
            session_id="a" * 32,
        )
        await archiver.process_frame(execution, FrameDirection.DOWNSTREAM)
        started = TTSStartedFrame(context_id="ctx-1")
        audio = TTSAudioRawFrame(audio=b"\x01\x00" * 2400, sample_rate=24_000, num_channels=1)
        audio.context_id = "ctx-1"
        stopped = TTSStoppedFrame(context_id="ctx-1")
        bot_stopped = BotStoppedSpeakingFrame()
        bot_stopped.broadcast_sibling_id = 1

        await archiver.process_frame(started, FrameDirection.DOWNSTREAM)
        await archiver.process_frame(audio, FrameDirection.DOWNSTREAM)
        await archiver.process_frame(stopped, FrameDirection.DOWNSTREAM)

        # Simulate output transport observing start, audio, BotStopped, TTSStopped.
        await archiver._observe_transport_playout(archiver, started)  # pyright: ignore[reportPrivateUsage]
        assert archiver.playout_in_progress is True
        await archiver._observe_transport_playout(archiver, audio)  # pyright: ignore[reportPrivateUsage]
        await archiver._observe_transport_playout(archiver, bot_stopped)  # pyright: ignore[reportPrivateUsage]
        await archiver._observe_transport_playout(archiver, stopped)  # pyright: ignore[reportPrivateUsage]
        assert archiver.playout_in_progress is False

        # End emits immediately at the true transport boundary (even pre-bind),
        # carrying stream_id + execution_id so the client samples RTP right at audio end.
        playouts_at_end = [m for m in emitted if m.get("type") == "answer_playout"]
        assert len(playouts_at_end) == 2
        assert playouts_at_end[0]["phase"] == "start"
        assert playouts_at_end[0]["stream_id"] == "stream-1"
        assert playouts_at_end[0]["execution_id"] == "exec-stream-1"
        assert "answer_turn_id" not in playouts_at_end[0]
        assert playouts_at_end[1]["phase"] == "end"
        assert playouts_at_end[1]["stream_id"] == "stream-1"
        assert playouts_at_end[1]["execution_id"] == "exec-stream-1"
        assert playouts_at_end[1]["completed"] is True
        assert playouts_at_end[1]["audio_ms"] == 100

        # Bind arriving afterward updates execution turn_id without emitting a duplicate delayed end.
        await archiver.process_frame(
            _BindSynthesisTurnFrame(
                execution_id="exec-stream-1",
                stream_id="stream-1",
                turn_id=42,
                claim_token="c1",
                client_turn_id="u-1",
            ),
            FrameDirection.DOWNSTREAM,
        )
        return [m for m in emitted if m.get("type") == "answer_playout"]

    playouts = asyncio.run(_run())
    assert len(playouts) == 2


def test_decode_audio_windows_recordings_at_pause_valleys_and_renews_claims() -> None:
    stt = MultilingualWhisperSTTService.__new__(MultilingualWhisperSTTService)
    seen_chunks: list[bytes] = []
    seen_languages: list[str | None] = []
    renewals: list[tuple[str | None, str | None]] = []

    def _record_renewal(turn_id: str | None, claim: str | None) -> None:
        renewals.append((turn_id, claim))

    stt._on_decode_started = _record_renewal  # pyright: ignore[reportPrivateUsage]
    stt._decode_dependencies = {}  # pyright: ignore[reportPrivateUsage]

    async def _fake_single(
        pcm_int16: bytes,
        samples: object,
        no_speech: float,
        *,
        remote: bool,
        claim: str | None,
        language: str | None = None,
        turn_id: str | None = None,
        billing_turn_id: str | None = None,
        redecode: bool = False,
    ) -> DecodedUtterance:
        del samples, no_speech, remote, claim, turn_id, billing_turn_id, redecode
        seen_chunks.append(pcm_int16)
        seen_languages.append(language)
        idx = len(seen_chunks)
        return DecodedUtterance(
            text=f"part {idx}",
            language=language or ("es" if idx == 2 else "en"),
            language_probability=0.95,
            segments=2,
            implausible=0,
            rejected=False,
            quality="high",
            recognizer="whisper",
        )

    stt._decode_audio_single = _fake_single  # pyright: ignore[reportPrivateUsage]
    # Build 11 minutes of loud audio with an explicit 1s silence valley at 290s (10s before 5m mark).
    loud = b"\x00\x20" * 16_000  # 1s loud
    quiet = b"\x00\x00" * 16_000  # 1s silence
    eleven_minutes = loud * 290 + quiet + loud * 369
    result = asyncio.run(
        stt._decode_audio(eleven_minutes, None, 0.6, remote=True, claim="c1", turn_id="t-long")  # pyright: ignore[reportPrivateUsage]
    )
    assert b"".join(seen_chunks) == eleven_minutes
    assert len(seen_chunks) == 3
    # First cut lands inside the 290s..291s silence valley, not mid-speech at 300s!
    assert 290 * 32_000 <= len(seen_chunks[0]) <= 291 * 32_000
    assert all(len(chunk) <= stt._STT_WINDOW_BYTES for chunk in seen_chunks)  # pyright: ignore[reportPrivateUsage]
    # Auto-language is never forced from window 0 onto later windows.
    assert seen_languages == [None, None, None]
    # Claim ownership is renewed on every subsequent window!
    assert renewals == [("t-long", "c1"), ("t-long", "c1")]
    assert result.text == "part 1 part 2 part 3"
    assert result.segments == 6
    assert result.quality == "high"

    # Forced-language redecode (billing_turn_id only, turn_id=None) also renews claims
    # and preserves billing_turn_id across every sub-window!
    renewals.clear()
    seen_billing: list[str | None] = []

    async def _fake_redecode(
        pcm_int16: bytes,
        samples: object,
        no_speech: float,
        *,
        remote: bool,
        claim: str | None,
        language: str | None = None,
        turn_id: str | None = None,
        billing_turn_id: str | None = None,
        redecode: bool = False,
    ) -> DecodedUtterance:
        del pcm_int16, samples, no_speech, remote, claim, redecode
        assert turn_id is None
        seen_billing.append(billing_turn_id)
        return DecodedUtterance(
            text="ok",
            language=language or "es",
            language_probability=0.9,
            segments=1,
            implausible=0,
            rejected=False,
            quality="high",
            recognizer="whisper",
        )

    stt._decode_audio_single = _fake_redecode  # pyright: ignore[reportPrivateUsage]
    asyncio.run(
        stt._decode_audio(  # pyright: ignore[reportPrivateUsage]
            eleven_minutes, None, 0.6, remote=True, claim="c2", language="es",
            turn_id=None, billing_turn_id="t-bill", redecode=True,
        )
    )
    assert renewals == [("t-bill", "c2"), ("t-bill", "c2")]
    assert seen_billing == ["t-bill", "t-bill", "t-bill"]


def test_queued_second_synthesis_does_not_abort_first_sounding_playout() -> None:
    from pipecat.frames.frames import (
        BotStoppedSpeakingFrame,
        OutputTransportMessageUrgentFrame,
        TTSAudioRawFrame,
        TTSStartedFrame,
        TTSStoppedFrame,
    )
    from pipecat.processors.frame_processor import FrameDirection

    async def _run() -> list[dict[str, object]]:
        emitted: list[dict[str, object]] = []

        def _persist(*_args: object) -> bool:
            return True

        archiver = AssistantVoiceArchiver(persist=_persist)

        async def _capture_push(frame: object, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
            del direction
            if isinstance(frame, OutputTransportMessageUrgentFrame):
                emitted.append(dict(frame.message))

        archiver.push_frame = _capture_push
        archiver._playout_generation = lambda: "gen-1"  # pyright: ignore[reportPrivateUsage]

        # Reply A starts synthesis and transport output.
        exec_a = _SynthesisExecutionFrame(
            turn_id=10, claim_token="ca", execution_id="exec-a", stream_id="stream-a", session_id="a" * 32
        )
        exec_b = _SynthesisExecutionFrame(
            turn_id=11, claim_token="cb", execution_id="exec-b", stream_id="stream-b", session_id="a" * 32
        )
        await archiver.process_frame(exec_a, FrameDirection.DOWNSTREAM)
        start_a = TTSStartedFrame(context_id="ctx-a")
        audio_a = TTSAudioRawFrame(audio=b"\x01\x00" * 2400, sample_rate=24_000, num_channels=1)
        audio_a.context_id = "ctx-a"
        stop_a = TTSStoppedFrame(context_id="ctx-a")
        bot_stop_a = BotStoppedSpeakingFrame()
        bot_stop_a.broadcast_sibling_id = 2

        await archiver.process_frame(start_a, FrameDirection.DOWNSTREAM)
        await archiver.process_frame(audio_a, FrameDirection.DOWNSTREAM)
        await archiver.process_frame(stop_a, FrameDirection.DOWNSTREAM)

        # Transport starts playing A, while synthesis B already begins chunk 0 upstream!
        await archiver._observe_transport_playout(archiver, start_a)  # pyright: ignore[reportPrivateUsage]
        await archiver._observe_transport_playout(archiver, audio_a)  # pyright: ignore[reportPrivateUsage]

        await archiver.process_frame(exec_b, FrameDirection.DOWNSTREAM)
        start_b = TTSStartedFrame(context_id="ctx-b")
        audio_b = TTSAudioRawFrame(audio=b"\x02\x00" * 2400, sample_rate=24_000, num_channels=1)
        audio_b.context_id = "ctx-b"
        await archiver.process_frame(start_b, FrameDirection.DOWNSTREAM)
        await archiver.process_frame(audio_b, FrameDirection.DOWNSTREAM)

        # A must NOT have been aborted by B's start; when A completes on transport, A ends completed=True!
        await archiver._observe_transport_playout(archiver, bot_stop_a)  # pyright: ignore[reportPrivateUsage]
        await archiver._observe_transport_playout(archiver, stop_a)  # pyright: ignore[reportPrivateUsage]
        return [m for m in emitted if m.get("type") == "answer_playout"]

    playouts = asyncio.run(_run())
    ends_a = [m for m in playouts if m.get("phase") == "end" and m.get("answer_turn_id") == 10]
    assert len(ends_a) == 1
    assert ends_a[0]["completed"] is True


def test_corrupted_staged_segment_is_unlinked_on_409_so_retry_succeeds(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session_id = uuid.uuid4().hex
    group_id = f"repair-{uuid.uuid4().hex}"
    seg0 = b"\x05\x00" * 800
    bad_seg0 = b"\x09\x00" * 800
    store.stage_voice_segment(session_id, group_id, 0, bad_seg0)

    # Finalize expects real seg0 digest -> returns missing_segments=[0] AND unlinks bad_seg0!
    with pytest.raises(VoiceSegmentsMissingError) as exc_info:
        store.finalize_voice_segments(
            session_id,
            group_id,
            total_segments=1,
            segment_sha256s=[hashlib.sha256(seg0).hexdigest()],
        )
    assert exc_info.value.missing_segments == (0,)
    # Re-staging clean seg0 now succeeds instead of failing with a conflict!
    store.stage_voice_segment(session_id, group_id, 0, seg0)
    record = store.finalize_voice_segments(
        session_id,
        group_id,
        total_segments=1,
        segment_sha256s=[hashlib.sha256(seg0).hexdigest()],
    )
    assert record.pcm == seg0


def test_voice_segments_http_routes_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import therapy.server.app as server_app

    store = MemoryStore(tmp_path)
    monkeypatch.setattr(server_app, "_store", lambda: store)
    monkeypatch.setattr(server_app, "_voice_gateway", None)

    client = cast(HttpTestClient, TestClient(server_app.app))
    session_id = uuid.uuid4().hex
    group_id = f"http-{uuid.uuid4().hex}"
    seg0 = b"\x11\x00" * 1600
    seg1 = b"\x22\x00" * 1600
    sha0 = hashlib.sha256(seg0).hexdigest()
    sha1 = hashlib.sha256(seg1).hexdigest()
    stitched_sha = hashlib.sha256(seg0 + seg1).hexdigest()

    r0 = client.post(f"/api/sessions/{session_id}/voice-segments/{group_id}/0", content=seg0)
    assert r0.status_code == 202
    assert r0.json()["sha256"] == sha0

    # Missing segment 1 returns 409 naming [1].
    r_missing = client.post(
        f"/api/sessions/{session_id}/voice-segments/{group_id}/finalize",
        json={
            "total_segments": 2,
            "segment_sha256s": [sha0, sha1],
            "stitched_sha256": stitched_sha,
            "turn_id": group_id,
            "capture_mode": "manual",
        },
    )
    assert r_missing.status_code == 409
    assert r_missing.json()["missing_segments"] == [1]

    r1 = client.post(f"/api/sessions/{session_id}/voice-segments/{group_id}/1", content=seg1)
    assert r1.status_code == 202

    r_fin = client.post(
        f"/api/sessions/{session_id}/voice-segments/{group_id}/finalize",
        json={
            "total_segments": 2,
            "segment_sha256s": [sha0, sha1],
            "stitched_sha256": stitched_sha,
            "turn_id": group_id,
            "capture_mode": "manual",
        },
    )
    assert r_fin.status_code == 202
    body = r_fin.json()
    assert body["status"] == "accepted"
    assert body["sha256"] == stitched_sha
    assert body["sample_count"] == 3200
    stored = store.voice_intake(group_id)
    assert stored is not None
    assert stored.pcm == seg0 + seg1

    # Discard route cleans up a cancelled recording cleanly.
    cancel_id = f"cancel-{uuid.uuid4().hex}"
    assert (
        client.post(
            f"/api/sessions/{session_id}/voice-segments/{cancel_id}/0", content=seg0
        ).status_code
        == 202
    )
    r_del = client.delete(f"/api/sessions/{session_id}/voice-segments/{cancel_id}")
    assert r_del.status_code == 200
    assert r_del.json() == {"discarded": True}
    assert store.voice_intake(cancel_id) is None
