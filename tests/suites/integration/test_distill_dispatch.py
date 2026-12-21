"""A queued transcript can lose permission before an initial send or a retry."""

import asyncio
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from therapy import extensions
from therapy.dialogue.dispatch import ProviderNotAdmitted
from therapy.knowledge import distill
from therapy.knowledge.user_model import SessionLeaseRevokedError, UserModel
from therapy.memory import MemoryStore, summarizer


@pytest.mark.parametrize("phase", ["queued", "retry"])
@pytest.mark.parametrize(
    ("route_mode", "change"),
    [(route, change) for route in ("direct", "routed", "protected")
     for change in ("never_store", "lease", "source", "revision", "none")]
    + [("protected", "consent"), ("protected", "capture_policy"), ("direct", "turn")],
)
def test_appended_source_rechecked_before_each_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_mode: str, phase: str, change: str,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "en", "Hello", pending_observation=True)
    model.drain_pending_turn_observations()

    async def empty(_transcript: str, _notes: list[str]) -> list[distill.RawCandidate]:
        return []

    asyncio.run(distill.distill_session(model, store.session_turns(sid), sid, extractor=empty))
    text = "I enjoy restoring clocks."
    turn = store.add_turn(sid, "user", "voice", "en", text, pending_observation=True)
    model.drain_pending_turn_observations()
    lease = store.session_lease(sid)
    sends: list[bytes] = []

    allowed = True
    capture_revision = "original"

    def revoke() -> None:
        nonlocal allowed, capture_revision
        if change == "never_store":
            model.add_boundary("never_store", "clocks")
        elif change == "lease":
            assert store.commit_session_lease(sid, lease + 1)
        elif change == "source":
            with sqlite3.connect(tmp_path / "therapy-v2.db") as db:
                assert db.execute("DELETE FROM observation_sources WHERE turn_id=?", (turn,)).rowcount == 1
        elif change == "turn":
            with sqlite3.connect(tmp_path / "therapy-v2.db") as db:
                assert db.execute("UPDATE turns SET text='Corrected' WHERE id=?", (turn,)).rowcount == 1
        elif change == "revision":
            model.add_boundary("never_initiate", "clocks")
        elif change == "consent":
            allowed = False
        elif change == "capture_policy":
            capture_revision = "changed"

    @asynccontextmanager
    async def queue(_kind: str) -> AsyncGenerator[None]:
        if phase == "queued":
            revoke()
        yield

    async def send(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        sends.append(request.content)
        if phase == "retry" and len(sends) == 1:
            revoke()
            return httpx.Response(400, json={"error": "unsupported reasoning_effort"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

    route = extensions.LLMRoute(
        "ollama", "fixture", base_url="https://gateway.invalid/v1", retention_policy="local_only",
    )
    policy = extensions.WorkerPolicy(
        resolve_llm=lambda _owner, _purpose: route,
        background_capture_policy=lambda _owner: extensions.CapturePolicy(
            route_mode == "protected", "background", capture_revision,
        ),
        admit_provider=lambda _ctx, _identity: allowed,
    )
    monkeypatch.setattr(extensions, "_worker_policies", () if route_mode == "direct" else (policy,))
    monkeypatch.setattr(summarizer.attention, "my_turn_at_the_machine", queue)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setenv("THERAPY_TEST_MODE", "0")
    monkeypatch.setenv("THERAPY_LLM", "ollama")

    def run() -> None:
        asyncio.run(distill.distill_session(model, store.session_turns(sid), sid, lease_g=lease))

    if change == "none":
        run()
        run()
        assert len(sends) == 1 + int(phase == "retry")
        assert not model.pending_observations(sid)
    else:
        with pytest.raises(SessionLeaseRevokedError if change == "lease" else ProviderNotAdmitted):
            run()
        assert len(sends) == int(phase == "retry")
        if change in {"lease", "source"}:
            assert [row["text"] for row in model.pending_observations(sid)] == [text]
    assert all(text.encode() in body and b"Hello" not in body for body in sends)
    assert not model.nodes()


def test_initial_extraction_rejects_a_previously_blocked_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    sid = store.create_session()
    store.add_turn(sid, "user", "text", "pt", "Gosto de relógios.", pending_observation=True)
    model.drain_pending_turn_observations()
    original = store.session_turns(sid)
    model.add_boundary("never_store", "relogios")

    async def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("The blocked turn reached provider dispatch")

    monkeypatch.setattr(summarizer, "_dispatch", unexpected)
    with pytest.raises(ProviderNotAdmitted):
        asyncio.run(distill.distill_session(model, original, sid, lease_g=store.session_lease(sid)))
