"""The landing snapshot and every requested older page belong to one owner."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.server import app as server
from therapy.voice.protocol import SESSION_STATE_LIMIT

pytestmark = pytest.mark.integration
HEADER = "X-Therapy-Tail"


def test_landing_pages_history_and_validates_exact_rows(data_dir: Path, client: HttpTestClient) -> None:
    store = MemoryStore(data_dir)
    active = store.create_session()
    for i in range(2 * SESSION_STATE_LIMIT + 1):
        store.add_turn(active, "user", "text", "pt", f"frase {i}")
    path = f"/api/sessions/{active}"
    original = client.get(path).json()
    assert len(original["turns"]) == 81
    state = client.get("/api/resumable", headers={HEADER: "1"}).json()
    assert state["session_id"] == active
    assert state["previous"] == []
    head = state["landing"]
    assert head["session"]["id"] == active
    assert head["turns"] == original["turns"][-40:]
    assert head["cursor"] == original["cursor"]
    assert head["publication_watermark"] == original["publication_watermark"]
    assert head["older_before"] == head["turns"][0]["presentation_seq"]
    headers = {HEADER: f"{'a' * 64},{head['tail_digest']}"}
    for cached in (client.get(path, headers=headers).json(),
                   client.get("/api/resumable", headers=headers).json()["landing"]):
        assert cached == {k: v for k, v in head.items() if k != "turns"}

    store.add_turn(active, "assistant", "text", "pt", "nova resposta")
    changed = client.get(path, headers=headers).json()
    assert changed["turns"][-1]["text"] == "nova resposta"
    assert changed["tail_digest"] != head["tail_digest"]
    delta = client.get(path, params={"after": head["cursor"]}).json()
    assert delta["delta"] is True
    assert delta["turns"] == changed["turns"][-1:]
    middle = client.get(path, params={"before": head["older_before"]}).json()
    oldest = client.get(path, params={"before": middle["older_before"]}).json()
    assert len(middle["turns"]) == 40
    assert oldest["older_before"] is None
    assert oldest["turns"] + middle["turns"] + head["turns"] == original["turns"]


def test_landing_never_opens_a_closed_session(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    monkeypatch.setattr(server, "resume_window_secs", lambda: 0)
    active = store.create_session()
    store.add_turn(active, "user", "text", "en", "old open")
    closed: list[str] = []
    for _ in range(3):
        sid = store.create_session()
        store.add_turn(sid, "user", "text", "en", "ended")
        store.end_session(sid)
        closed.append(sid)
    store.create_session()
    assert client.get("/api/resumable").json() == {"session_id": None}
    state = client.get("/api/resumable", headers={HEADER: "1"}).json()
    assert state["session_id"] is None
    assert state["landing"]["session"]["id"] == active
    assert state["previous"] == closed[:0:-1]
    store.end_session(active)
    blank = client.get("/api/resumable", headers={HEADER: "1"}).json()
    assert blank == {"session_id": None, "landing": None, "previous": closed[:0:-1]}


def test_private_http_responses_cannot_be_stored(data_dir: Path, client: HttpTestClient) -> None:
    store = MemoryStore(data_dir)
    sid = store.create_session()
    turn = store.add_turn(sid, "user", "voice", "en", "hi", audio=b"\x00\x00" * 16000)
    path = f"/api/sessions/{sid}"
    for url in ("/api/resumable", "/api/sessions", path, "/api/graph", "/api/extension/state"):
        response = client.get(url)
        assert "no-store" in response.headers.get("cache-control", ""), url
    audio = client.get(f"{path}/turns/{turn}/audio", headers={"Range": "bytes=0-3"})
    assert audio.status_code == 206
    assert audio.content == b"RIFF"
    assert "no-store" in audio.headers["cache-control"]


def test_a_route_that_states_its_own_cache_rule_keeps_it() -> None:
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse, Response
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from therapy.server.app import (
        _ApiRequestEventMiddleware,  # pyright: ignore[reportPrivateUsage]
    )

    def public(_: object) -> Response:
        return PlainTextResponse("icon", headers={"Cache-Control": "private, no-cache"})

    def private(_: object) -> Response:
        return PlainTextResponse("words")

    served = cast(HttpTestClient, TestClient(_ApiRequestEventMiddleware(Starlette(routes=[
        Route("/api/extension/icon", public), Route("/api/extension/words", private),
    ]))))
    assert served.get("/api/extension/icon").headers["cache-control"] == "private, no-cache"
    assert served.get("/api/extension/words").headers["cache-control"] == "private, no-store"


def test_stale_recording_is_refused_before_creating_a_conversation(
    client: HttpTestClient, data_dir: Path,
) -> None:
    store = MemoryStore(data_dir)
    sid = "a" * 32
    path = f"/api/sessions/{sid}/voice-turns/message"
    key = "X-Therapy-Owner-Generation"
    pcm = b"\x01\x02" * 16000
    denied = client.post(path, headers={key: "pre-restore"}, content=pcm)
    assert denied.status_code == 412
    assert not store.has_session(sid)
    accepted = client.post(path, headers={key: store.transcript_generation()}, content=pcm)
    assert accepted.status_code == 202
    assert store.has_session(sid)


def test_landing_keeps_unsettled_recordings_even_before_the_latest_page(
    data_dir: Path, client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    sid = store.create_session()
    for index in range(SESSION_STATE_LIMIT + 1):
        store.accept_voice_intake(sid, f"voice-{index}", b"\x01\x00" * 1600, 16_000)
        store.add_turn(sid, "user", "text", "en", f"message {index}")
    launch = client.get("/api/resumable", headers={HEADER: "1"}).json()["landing"]
    assert [row["turn_id"] for row in launch["voice_intakes"]] == [
        f"voice-{index}" for index in range(SESSION_STATE_LIMIT + 1)
    ]
    older = client.get(f"/api/sessions/{sid}", params={"before": launch["older_before"]}).json()
    assert older["voice_intakes"] == []


def test_an_old_tab_cannot_fetch_another_accounts_transcript(
    data_dir: Path, client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "private words")
    for path in ("/api/resumable", f"/api/sessions/{sid}", f"/api/sessions/{sid}?before=3"):
        denied = client.get(path, headers={HEADER: "1", "X-Therapy-Account": "former-user"})
        assert denied.status_code == 403
        assert "private words" not in denied.text
        accepted = client.get(path, headers={HEADER: "1", "X-Therapy-Account": "local"})
        assert accepted.status_code == 200
        assert "private words" in accepted.text
