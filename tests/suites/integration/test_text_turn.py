"""The production text turn over HTTP: one message in, the whole reply out.

D-6 approved a real text turn — the typed counterpart to a spoken one. It runs
the same persona and the same assembled memory a voice turn does and writes the
same history into the same store, but it is keyed to an authenticated principal
rather than a WebRTC ``pc_id`` and is safe to call while a voice session is live.
The scripted ``/api/testing/agent/turn`` is test-only and gated on
``THERAPY_TEST_MODE``; this is the production path and stands on its own.

These run the production endpoint with the deterministic responder that test
mode selects — the same swap the voice pipeline makes — so the turn's real
behaviour is exercised without a provider: it answers, it validates its body
like every owner write, it opens and continues one session, it is idempotent per
``client_turn_id``, and it refuses an unknown caller once principal tokens are
configured. TTS audio for a text turn is a later, additive layer and is not
asserted here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.type_contracts import HttpTestClient

pytestmark = pytest.mark.integration

TURN_PATH = "/api/turn"


@pytest.fixture
def test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select the deterministic responder before the app starts, as voice does."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


@pytest.fixture
def turn_client(test_mode: None, client: HttpTestClient) -> HttpTestClient:
    """The isolated client with the deterministic turn boundary active."""
    del test_mode
    return client


def _without_recall(
    _topic: str, _session: str, *, require_stored_session: bool = False
) -> dict[str, object]:
    assert require_stored_session
    return {}


def _turn(
    client: HttpTestClient,
    text: str,
    *,
    session_id: str | None = None,
    language: str = "en",
    client_turn_id: str | None = None,
    headers: dict[str, str] | None = None,
):
    body: dict[str, object] = {"text": text, "language": language}
    if session_id is not None:
        body["session_id"] = session_id
    if client_turn_id is not None:
        body["client_turn_id"] = client_turn_id
    return client.post(TURN_PATH, json=body, headers=headers or {})


def test_a_text_turn_answers_with_the_whole_reply(turn_client: HttpTestClient) -> None:
    """A well-formed turn returns the entire assistant reply and a session to keep.

    The whole point of the endpoint: one request, one complete reply — not a
    stream, not a 404. The session id it returns is how the next turn continues.
    """
    response = _turn(turn_client, "hello, are you there?")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reply"], "the turn returned no reply"
    assert body["session_id"], "the turn returned no session to continue"


def test_a_text_turn_requires_some_text(client: HttpTestClient) -> None:
    """An empty turn is a malformed turn: the same structured 422 siblings return."""
    response = client.post(
        TURN_PATH,
        json={"text": "", "language": "en"},
    )
    assert response.status_code == 422, "an empty text was not rejected as invalid"


def test_a_text_turn_bounds_its_input(client: HttpTestClient) -> None:
    """Unbounded input is a denial-of-service surface, so text is capped at 5000."""
    response = client.post(
        TURN_PATH,
        json={"text": "x" * 5_001, "language": "en"},
    )
    assert response.status_code == 422, "an oversized text was not rejected"


def test_a_text_turn_forbids_unknown_fields(client: HttpTestClient) -> None:
    """The contract forbids invented fields: no smuggling a ``pc_id`` through it."""
    response = client.post(
        TURN_PATH,
        json={
            "text": "hello",
            "language": "en",
            "pc_id": "not-allowed-here",
        },
    )
    assert response.status_code == 422, "an unknown field was accepted"


def test_a_text_turn_opens_and_then_continues_one_session(
    turn_client: HttpTestClient,
) -> None:
    """A turn with no session opens one; a turn naming it continues the same one.

    Both exchanges land in one transcript — two user turns and two assistant
    turns — so a text client builds the same history a voice client would.
    """
    opened = _turn(turn_client, "the first thing").json()
    session = opened["session_id"]

    continued = _turn(turn_client, "the second thing", session_id=session)
    assert continued.status_code == 200, continued.text
    assert continued.json()["session_id"] == session, "the turn opened a second session"

    detail = turn_client.get(f"/api/sessions/{session}").json()
    roles = [turn["role"] for turn in detail["turns"]]
    assert roles.count("user") == 2, roles
    assert roles.count("assistant") == 2, roles


def test_a_repeated_client_turn_id_returns_the_first_reply(
    turn_client: HttpTestClient,
) -> None:
    """A retried submit returns the first reply instead of speaking twice.

    Idempotency is keyed by ``client_turn_id``: the second call with the same id
    replays the stored reply and does not add another exchange to the transcript.
    """
    first = _turn(turn_client, "only once", client_turn_id="c-1").json()
    session = first["session_id"]

    again = _turn(
        turn_client, "only once", session_id=session, client_turn_id="c-1"
    ).json()
    assert again["reply"] == first["reply"], "the retry produced a different reply"
    assert again["session_id"] == session, "the retry opened a different session"

    detail = turn_client.get(f"/api/sessions/{session}").json()
    assert len(detail["turns"]) == 2, detail["turns"]


def test_a_distinct_client_turn_id_runs_a_fresh_turn(
    turn_client: HttpTestClient,
) -> None:
    """The inverse: a new id is a new turn, not a replay of the last reply.

    This is what fails if idempotency over-reaches and swallows distinct turns —
    two different submissions must both reach the transcript.
    """
    first = _turn(turn_client, "one", client_turn_id="a").json()
    session = first["session_id"]

    second = _turn(turn_client, "two", session_id=session, client_turn_id="b")
    assert second.status_code == 200, second.text

    detail = turn_client.get(f"/api/sessions/{session}").json()
    assert len(detail["turns"]) == 4, detail["turns"]


def test_a_turn_is_refused_without_a_valid_credential_when_tokens_are_set(
    turn_client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With principal tokens configured, a turn needs a credential that resolves.

    The multi-user seam: absent tokens the single owner is assumed, but once they
    exist an anonymous caller is a 401 and an unknown token a 403 — only a known
    bearer runs the turn.
    """
    monkeypatch.setenv("THERAPY_PRINCIPAL_TOKENS", "s3cret=alice")

    anonymous = _turn(turn_client, "let me in")
    assert anonymous.status_code == 401, anonymous.text

    unknown = _turn(turn_client, "let me in", headers={"Authorization": "Bearer nope"})
    assert unknown.status_code == 403, unknown.text

    allowed = _turn(
        turn_client, "let me in", headers={"Authorization": "Bearer s3cret"}
    )
    assert allowed.status_code == 200, allowed.text


def test_http_reply_receipt_follows_body_handoff(turn_client: HttpTestClient) -> None:
    import asyncio
    import json
    import sqlite3
    from typing import cast

    from starlette.responses import Response
    from starlette.types import Message

    from therapy.memory import MemoryStore
    from therapy.server import app as server
    from therapy.server.schemas import TurnRequest

    del turn_client
    store = MemoryStore()

    def state(answer_id: int) -> str:
        with sqlite3.connect(store.db_path) as connection:
            [value] = connection.execute(
                "SELECT state FROM answer_display_outbox WHERE answer_id = ?", (answer_id,),
            ).fetchone()
        return cast(str, value)

    async def exercise() -> None:
        reply = await server.text_turn(
            TurnRequest(text="Please deliver the HTTP reply.", language="en"), "test",
        )
        assert isinstance(reply, Response)
        body = json.loads(bytes(reply.body))
        answer_id = cast(int, body["answer_id"])
        assert state(answer_id) == "pending", "HTTP reply cleared the head before the body was handed off"
        sent: list[Message] = []

        async def receive() -> Message:
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            sent.append(message)
            assert state(answer_id) == "pending"

        await reply({"type": "http"}, receive, send)
        assert any(message["type"] == "http.response.body" for message in sent)
        assert state(answer_id) == "delivered"

    asyncio.run(exercise())


def test_inflight_http_reply_cannot_settle_a_reused_row_after_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    import httpx

    from therapy.data import DataSovereignty
    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import TurnContext
    from therapy.server import app as server

    async def exercise() -> None:
        live = DataSovereignty(tmp_path / "live")
        archive = DataSovereignty(tmp_path / "archive")
        session = archive.store.create_session()
        adopted_question = archive.store.add_turn(session, "user", "text", "en", "Adopted Y")
        live.store.ensure_session(session)
        entered, release = asyncio.Event(), asyncio.Event()

        class PausedResponder:
            async def respond(
                self, text: str, context: TurnContext, *, history: list[dict[str, str]],
                language: str, persona: str | None, style: str = "standard",
            ) -> str:
                del context, history, language, persona, style
                entered.set()
                await release.wait()
                return f"Answer to {text}"

        service = TextTurnService(store=live.store, model=live.model)
        monkeypatch.setattr(service, "responder", PausedResponder())
        def inert_recall(
            _text: str, _session: str, *, require_stored_session: bool = False
        ) -> dict[str, object]:
            assert require_stored_session
            return {}

        monkeypatch.setattr(service.context, "assemble", inert_recall)
        monkeypatch.setattr(server, "_text_turn_service", lambda: service)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://testserver",
        ) as client:
            original = asyncio.create_task(client.post(TURN_PATH, json={
                "session_id": session, "text": "Original X", "language": "en",
            }))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                [queued] = live.store.session_turns(session)
                assert queued["id"] == adopted_question
                live.restore_snapshot(archive.export_snapshot())
            finally:
                release.set()
            response = await original
        rows = live.store.session_turns(session)
        assert [(row["id"], row["text"]) for row in rows] == [(adopted_question, "Adopted Y")]
        assert response.status_code == 409

    asyncio.run(exercise())


def test_http_submission_replays_durable_answer_after_app_cache_reset(
    turn_client: HttpTestClient,
) -> None:
    from therapy.memory import MemoryStore
    from therapy.server import app as server

    store = MemoryStore()
    first = _turn(turn_client, "Durably accepted HTTP question", client_turn_id="resume-http").json()
    cache = getattr(server, "_turn_replies", None)
    if cache is not None:
        cache.cache_clear()

    replay = _turn(turn_client, "Durably accepted HTTP question", client_turn_id="resume-http")
    assert replay.status_code == 200, replay.text
    assert replay.json() == first, "a resend without a session created a second HTTP exchange"
    assert [row["role"] for row in store.session_turns(first["session_id"])] == ["user", "assistant"]


def test_overlapping_http_questions_enter_provider_in_acceptance_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    import httpx

    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import TurnContext
    from therapy.knowledge.user_model import UserModel
    from therapy.memory import MemoryStore
    from therapy.server import app as server

    async def exercise() -> None:
        store = MemoryStore(tmp_path)
        service = TextTurnService(store=store, model=UserModel(tmp_path))
        session = store.create_session()
        older_entered, release_older, younger_checked = (
            asyncio.Event(), asyncio.Event(), asyncio.Event()
        )
        prompts: list[tuple[str, list[dict[str, str]]]] = []

        class Responder:
            async def respond(
                self, text: str, context: TurnContext, *, history: list[dict[str, str]],
                language: str, persona: str | None, style: str = "standard",
            ) -> str:
                del context, language, persona, style
                prompts.append((text, history))
                if text == "Older question":
                    older_entered.set()
                    await release_older.wait()
                else:
                    younger_checked.set()
                return f"Answer to {text}"

        admit = store.admit_reconnect_answer

        def observe_admit(session_id: str, row: int, token: str, **options: object) -> bool:
            allowed = admit(session_id, row, token, **options)  # pyright: ignore[reportArgumentType]
            if not allowed and len(store.session_turns(session_id)) == 2:
                younger_checked.set()
            return allowed

        monkeypatch.setattr(service, "responder", Responder())
        monkeypatch.setattr(service.context, "assemble", _without_recall)
        monkeypatch.setattr(store, "admit_reconnect_answer", observe_admit)
        monkeypatch.setattr(server, "_text_turn_service", lambda: service)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://testserver",
        ) as client:
            def body(text: str) -> dict[str, str]:
                return {"session_id": session, "text": text, "language": "en"}
            older = asyncio.create_task(client.post(TURN_PATH, json=body("Older question")))
            younger: asyncio.Task[httpx.Response] | None = None
            try:
                await asyncio.wait_for(older_entered.wait(), 5)
                younger = asyncio.create_task(client.post(TURN_PATH, json=body("Younger question")))
                await asyncio.wait_for(younger_checked.wait(), 5)
                before_release = prompts.copy()
            finally:
                release_older.set()
                responses = await asyncio.gather(older, *([younger] if younger is not None else []))
        assert before_release == [("Older question", [])], "younger unanswered HTTP work overtook the head"
        assert [response.status_code for response in responses] == [200, 200]
        assert prompts == [
            ("Older question", []),
            ("Younger question", [
                {"role": "user", "content": "Older question"},
                {"role": "assistant", "content": "Answer to Older question"},
            ]),
        ]
        assert [row["text"] for row in store.session_turns(session)] == [
            "Older question", "Younger question", "Answer to Older question", "Answer to Younger question",
        ]

    asyncio.run(exercise())


def test_http_exhaustion_settles_failed_head_and_allows_next_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import sqlite3

    import httpx

    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import TurnContext
    from therapy.knowledge.user_model import UserModel
    from therapy.memory import MemoryStore
    from therapy.server import app as server
    from therapy.voice.recovery_policy import VOICE_RECOVERY_ATTEMPTS

    async def exercise() -> None:
        store = MemoryStore(tmp_path)
        session = store.create_session()
        service = TextTurnService(store=store, model=UserModel(tmp_path))
        calls: list[str] = []

        class Responder:
            async def respond(
                self, text: str, context: TurnContext, *, history: list[dict[str, str]],
                language: str, persona: str | None, style: str = "standard",
            ) -> str:
                del context, history, language, persona, style
                calls.append(text)
                if text == "Failed HTTP head":
                    raise TimeoutError("injected provider timeout")
                return "The HTTP tail ran."

        monkeypatch.setattr(service, "responder", Responder())
        monkeypatch.setattr(service.context, "assemble", _without_recall)
        monkeypatch.setattr(server, "_text_turn_service", lambda: service)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app, raise_app_exceptions=False), base_url="http://testserver",
        ) as client:
            failed = await client.post(TURN_PATH, json={
                "text": "Failed HTTP head", "client_turn_id": "http-head", "session_id": session,
            })
            assert calls == ["Failed HTTP head"] * VOICE_RECOVERY_ATTEMPTS, (
                "the HTTP handler did not drive the existing attempt budget to disposition"
            )
            assert failed.status_code == 503
            disposition = failed.json()
            assert disposition["processing_failed"] is True
            assert "couldn't be processed" in disposition["reply"]
            replay = await client.post(TURN_PATH, json={
                "text": "Failed HTTP head", "client_turn_id": "http-head", "session_id": session,
            })
            assert replay.status_code == 503
            assert replay.json() == disposition

            tail = await client.post(TURN_PATH, json={"text": "HTTP tail", "session_id": session})
            assert tail.status_code == 200
            assert tail.json()["reply"] == "The HTTP tail ran."

        assert calls == ["Failed HTTP head"] * VOICE_RECOVERY_ATTEMPTS + ["HTTP tail"]
        with sqlite3.connect(store.db_path) as connection:
            [row] = connection.execute(
                "SELECT head.reconnect_attempt_count, head.reconnect_failure_turn, note.answers_turn_id "
                "FROM turns AS head JOIN turns AS note ON note.id = head.reconnect_failure_turn "
                "WHERE head.text = 'Failed HTTP head'",
            )
            assert row == (VOICE_RECOVERY_ATTEMPTS, disposition["answer_id"], None)

    asyncio.run(exercise())


def test_http_resend_redelivers_after_interrupted_body_handoff(turn_client: HttpTestClient) -> None:
    import asyncio
    import json

    import httpx
    from starlette.types import Message

    from therapy.memory import MemoryStore
    from therapy.server import app as server
    from therapy.server.schemas import TurnRequest

    del turn_client
    store = MemoryStore()

    async def exercise() -> None:
        payload = {"text": "Please resend this committed answer.", "client_turn_id": "body-break"}
        reply = await server.text_turn(TurnRequest.model_validate(payload), server.OWNER_PRINCIPAL)
        committed = json.loads(bytes(reply.body))
        assert committed["reply"]

        async def receive() -> Message:
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.body":
                raise BrokenPipeError("client closed before the reply body")

        with pytest.raises(BrokenPipeError, match="before the reply body"):
            await reply({"type": "http"}, receive, send)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://testserver",
        ) as client:
            try:
                replay = await asyncio.wait_for(client.post(TURN_PATH, json=payload), 2.0)
            except TimeoutError as error:
                raise AssertionError("the interrupted HTTP handoff kept the old outbox reservation") from error
        assert replay.status_code == 200
        assert replay.json() == committed
        assert [row["role"] for row in store.session_turns(committed["session_id"])] == ["user", "assistant"]

    asyncio.run(exercise())


def test_http_negotiated_receipt_waits_for_explicit_display_and_resends_same_token(
    turn_client: HttpTestClient,
) -> None:
    import sqlite3

    from therapy.memory import MemoryStore

    store = MemoryStore()
    payload = {
        "text": "I will persist this answer before acknowledging.",
        "client_turn_id": "durable-http-receiver",
        "display_receipts": True,
    }
    first = turn_client.post(TURN_PATH, json=payload)
    assert first.status_code == 200, first.text
    body = first.json()
    receipt = {
        "session_id": body["session_id"], "answer_id": body["answer_id"],
        "owner_generation": body["owner_generation"], "display_token": body["display_token"],
    }

    def state() -> object:
        with sqlite3.connect(store.db_path) as connection:
            return connection.execute(
                "SELECT state FROM answer_display_outbox WHERE answer_id = ?",
                (receipt["answer_id"],),
            ).fetchone()

    assert state() == ("pending",), "HTTP transport handoff was counted as a receiver receipt"
    replay = turn_client.post(TURN_PATH, json=payload)
    assert replay.status_code == 200
    assert replay.json() == body
    wrong = turn_client.post("/api/turn/displayed", json={**receipt, "display_token": "http:" + "0" * 32})
    assert wrong.status_code == 409
    assert state() == ("pending",)
    assert turn_client.post("/api/turn/displayed", json=receipt).status_code == 204
    assert turn_client.post("/api/turn/displayed", json=receipt).status_code == 204
    assert state() == ("delivered",)


def test_http_text_turn_degrades_softly_when_recall_fails_or_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    from therapy.dialogue import text_turn as text_turn_mod
    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import ContextAssembler
    from therapy.knowledge.user_model import UserModel
    from therapy.memory import MemoryStore

    class _EchoResponder:
        async def respond(
            self, text: str, context: object, **_kwargs: object
        ) -> str:
            del context
            return f"Answered without memory: {text}"

    store = MemoryStore(tmp_path)
    model = UserModel(tmp_path)
    assembler = ContextAssembler(model, store)

    def fail_assemble(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("recall backend unavailable")

    monkeypatch.setattr(assembler, "assemble", fail_assemble)
    service = TextTurnService(
        store=store, model=model, context=assembler, responder=_EchoResponder()
    )
    first = asyncio.run(service.turn("Hello after recall error.", "en"))
    assert first.reply == "Answered without memory: Hello after recall error."

    def slow_assemble(*_args: object, **_kwargs: object) -> dict[str, object]:
        time.sleep(0.5)
        return {"note": "too late"}

    monkeypatch.setattr(text_turn_mod, "_TEXT_RECALL_DEADLINE_S", 0.05)
    monkeypatch.setattr(assembler, "assemble", slow_assemble)
    second = asyncio.run(
        service.turn("Hello after recall timeout.", "en", session_id=first.session_id)
    )
    assert second.reply == "Answered without memory: Hello after recall timeout."


def test_http_recall_stays_read_only_across_timeout_cancel_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding #3: timed-out, cancelled, or stale-generation HTTP recall never delivers or confirms."""
    import asyncio
    import threading

    from tests.suites.integration.test_context import SemanticTestEmbedder
    from therapy.data import DataSovereignty
    from therapy.dialogue import text_turn as text_turn_mod
    from therapy.dialogue.text_turn import TextTurnService
    from therapy.knowledge.context import ContextAssembler, TurnContext
    from therapy.knowledge.insight import InsightService
    from therapy.knowledge.user_model import UserModel
    from therapy.memory import MemoryStore
    from therapy.memory.store import StaleTranscriptGenerationError

    # 1. Timeout: delayed worker must not mark insight delivered, so next "Yes" cannot confirm it.
    d1 = tmp_path / "timeout"
    d1.mkdir()
    store = MemoryStore(d1)
    model = UserModel(d1)
    session = store.create_session()
    claim: int | None = None
    for sid in ("s1", "s1", "s2"):
        claim = model.upsert_node("pattern", "Skips lunch", session_id=sid)
    assert claim is not None
    assert model.propose(claim)
    insights = InsightService(model)
    insights.sync_proposals()
    assembler = ContextAssembler(
        model, store, embedder=SemanticTestEmbedder(), insight_service=insights
    )
    real_assemble = assembler.assemble
    release = threading.Event()
    finished = threading.Event()

    def slow_assemble(*args: object, **kwargs: object) -> object:
        try:
            assert release.wait(5.0)
            return real_assemble(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            finished.set()

    class _ReflectionResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del text
            ins = context.get("insight")
            if ins is not None:
                return ins["reflection"]
            return "No reflection"

    service = TextTurnService(
        store=store, model=model, context=assembler, responder=_ReflectionResponder()
    )

    async def run_timeout_case() -> None:
        with monkeypatch.context() as mp:
            mp.setattr(text_turn_mod, "_TEXT_RECALL_DEADLINE_S", 0.08)
            mp.setattr(assembler, "assemble", slow_assemble)
            try:
                res = await service.turn("lunch", "en", session_id=session)
                assert res.reply == "No reflection", (res, store.session_transcript(session))
            finally:
                release.set()
            assert await asyncio.to_thread(finished.wait, 5.0)
            queued = insights.list()
            assert queued[0]["state"] == "queued", queued
        await service.turn("Yes", "en", session_id=session)

    asyncio.run(run_timeout_case())
    node = model.get_node(claim)
    assert node is not None
    assert node["status"] == "proposed"

    # 2. Cancellation during responder leaves zero assistant turns and zero delivered rows.
    d2 = tmp_path / "cancel"
    d2.mkdir()
    store2 = MemoryStore(d2)
    model2 = UserModel(d2)
    session2 = store2.create_session()
    claim2: int | None = None
    for sid in ("s1", "s1", "s2"):
        claim2 = model2.upsert_node("pattern", "Skips lunch", session_id=sid)
    assert claim2 is not None
    assert model2.propose(claim2)
    insights2 = InsightService(model2)
    insights2.sync_proposals()
    assembler2 = ContextAssembler(
        model2, store2, embedder=SemanticTestEmbedder(), insight_service=insights2
    )
    entered_responder = asyncio.Event()

    class _CancellingResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del text
            assert context.get("insight") is not None
            entered_responder.set()
            await asyncio.Event().wait()
            raise AssertionError("Suspended responder resumed without cancellation")

    service2 = TextTurnService(
        store=store2, model=model2, context=assembler2, responder=_CancellingResponder()
    )

    async def run_cancel_case() -> None:
        task = asyncio.create_task(service2.turn("lunch", "en", session_id=session2))
        await asyncio.wait_for(entered_responder.wait(), 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_cancel_case())
    transcript = store2.session_transcript(session2)
    assistant_turns = [turn for turn in transcript if turn["role"] == "assistant"]
    assert assistant_turns == [], transcript
    queued = insights2.list()
    assert queued[0]["state"] == "queued", queued

    # 3. Archive restore replacing the generation with the same session_id prevents
    # stale delivery AND stale conversational resolution in the replacement generation.
    d3 = tmp_path / "restore"
    d3.mkdir()
    data3 = DataSovereignty(d3)
    session3 = data3.store.create_session()
    claim3: int | None = None
    for sid in ("s1", "s1", "s2"):
        claim3 = data3.model.upsert_node("pattern", "Skips lunch", session_id=sid)
    assert claim3 is not None
    assert data3.model.propose(claim3)
    insights3 = InsightService(data3.model)
    insights3.sync_proposals()
    snapshot3 = data3.export_snapshot()

    assembler3 = ContextAssembler(
        data3.model, data3.store, embedder=SemanticTestEmbedder(), insight_service=insights3
    )

    class _RestoreMidTurnResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del text
            assert context.get("insight") is not None
            data3.restore_snapshot(snapshot3)
            return "Stale reflection"

    service3 = TextTurnService(
        store=data3.store,
        model=data3.model,
        context=assembler3,
        responder=_RestoreMidTurnResponder(),
    )
    with pytest.raises(StaleTranscriptGenerationError):
        asyncio.run(service3.turn("lunch", "en", session_id=session3))
    assert insights3.list()[0]["state"] == "queued"

    # Also prove stale "Yes" cannot confirm a delivered insight in a replacement generation.
    row3 = insights3.list()[0]
    lunch_uid = data3.store.add_turn(session3, "user", "text", "en", "lunch")
    ans3 = data3.store.commit_answer(
        session3,
        lunch_uid,
        "text",
        "en",
        "I have noticed this across 2 conversations: Skips lunch Does that feel accurate to you?",
    )
    assert ans3.inserted
    assert insights3.commit_delivery(
        row3["id"],
        "stale-confirm-token",
        session3,
        require_stored_session=True,
        delivery_turn_id=ans3.turn_id,
    )
    snapshot_with_delivered = data3.export_snapshot()

    class _RestoreOnConfirmResponder:
        async def respond(
            self, text: str, context: TurnContext, **_kwargs: object
        ) -> str:
            del text
            assert context.get("resolution") is not None
            data3.restore_snapshot(snapshot_with_delivered)
            return "Confirmed stale"

    service3_confirm = TextTurnService(
        store=data3.store,
        model=data3.model,
        context=assembler3,
        responder=_RestoreOnConfirmResponder(),
    )
    with pytest.raises(StaleTranscriptGenerationError):
        asyncio.run(service3_confirm.turn("Not now", "en", session_id=session3))
    reopened_node = data3.model.get_node(claim3)
    assert reopened_node is not None
    assert reopened_node["status"] == "proposed"
    assert insights3.list()[0]["state"] == "shown"
