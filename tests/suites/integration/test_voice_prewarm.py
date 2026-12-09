"""The first voice connection must not pay the speech model's load.

Whisper takes seconds to load, and Pipecat's service constructor loads it
synchronously — on the event loop, inside the first pipeline build after a
restart. While that load runs the loop answers nothing, ICE handshakes
included, so the first caller after every restart reaches a server that
negotiated and then went deaf. The 2026-07-24 field incident is exactly this:
a 7.75 s loop stall at the first connection, two negotiated peers that never
carried, and a held voice message that never left the phone.

The remedy this pins: the app warms the model at startup, in a worker thread,
so the load is finished (or at least off the loop) before any offer arrives.
Test mode ships no real model and must not pay a pretend load in every test.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from tests.utils.type_contracts import HttpTestClient

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from therapy.observability.gc_pauses import HeapFreeze

#: It starts the whole app, whose workers are pipecat's: the container half's (C2 S7f).
pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]


class _PrewarmRecorder:
    """Records each prewarm call and whether it ran on the event loop."""

    def __init__(self) -> None:
        self.calls: list[bool] = []

    def __call__(self) -> None:
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        self.calls.append(on_loop)


class _HeapFreezeRecorder:
    """Records the thread and readiness state at each heap freeze."""

    def __init__(self, state: Callable[[], tuple[str, bool]]) -> None:
        self._state = state
        self.calls: list[tuple[bool, str, bool]] = []

    def __call__(self) -> HeapFreeze:
        from therapy.observability.gc_pauses import HeapFreeze

        warmth, prewarm_done = self._state()
        self.calls.append(
            (
                threading.current_thread() is threading.main_thread(),
                warmth,
                prewarm_done,
            )
        )
        return HeapFreeze(frozen=60_000, collected=3, collect_ms=2.5)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _PrewarmRecorder:
    """Stub each model warm-up main runs, so no test ever loads real weights."""
    from therapy.dialogue import reply_warmth
    from therapy.knowledge import embeddings

    stub = _PrewarmRecorder()
    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", stub)
    monkeypatch.setattr(embeddings, "prewarm_embeddings", stub)
    return stub


@pytest.fixture
def llm_recorder(monkeypatch: pytest.MonkeyPatch) -> _PrewarmRecorder:
    """Record the language-model warm-up with unrelated predecessors stubbed.

    Gateway startup and model warm-ups are deliberately ordered. Standing down
    every predecessor keeps this test about whether LLM warm-up was requested.
    """
    from therapy.dialogue import reply_warmth
    from therapy.knowledge import embeddings
    from therapy.server import app as app_mod

    async def voice_gateway_ready() -> None:
        return None

    monkeypatch.setattr(embeddings, "prewarm_embeddings", lambda: None, raising=False)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", voice_gateway_ready)
    stub = _PrewarmRecorder()
    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", stub)
    return stub


def _started_app(data_dir: Path) -> TestClient:
    """A fresh app instance whose lifespan runs now, under the current env."""
    del data_dir  # the fixture's isolation is its effect
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    return TestClient(app_mod.app)


def test_startup_warms_the_model_that_answers_me_too(
    llm_recorder: _PrewarmRecorder,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """The point: the longest silence of my day is the model's first reply.

    Measured against the model this runs on: the same prompt costs fourteen
    seconds the first time and a third of a second every time after, because
    reading the weights into memory and reading the persona are paid once and
    then reused. Nothing warms it today, so that first payment lands in the
    middle of the first thing the owner says — they let go of the button and
    wait out a model load they could have paid for while nobody was speaking.

    The recogniser and the recall model are already warmed here for exactly
    this reason. This is the third of the three, and the largest.
    """
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    with _started_app(data_dir):
        _wait_for(
            lambda: bool(llm_recorder.calls),
            "startup never warmed the model that writes the replies",
        )

    assert len(llm_recorder.calls) == 1, "the model was warmed more than once"
    assert llm_recorder.calls == [False], "the warm-up ran on the event loop"


def test_the_reply_model_is_warmed_alongside_the_ones_read_on_this_machine(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """The point: a warm-up that finishes after I speak has cost me, not saved me.

    Three models are read into memory at startup and the reply model is by far
    the longest — and the only one I sit and wait for, because the model server
    answers one request at a time. Left until last it was still being warmed
    when I spoke: measured on a cold start, speech ready at seven seconds,
    recall at forty-nine because it had itself to download first, and the
    warm-up only beginning there — so the sentence I spoke at forty was
    answered at seventy-seven, most of that wait spent behind the very warm-up
    meant to spare me it.

    Which is not an argument for warming all three at once. That server runs on
    this same machine; tried that way, three loads filling the cores together
    starved each other badly enough that the connection had to be renegotiated
    mid-sentence, and the message spoken into it was never answered at all.
    They still take turns. The longest one simply takes its turn first.
    """
    import threading

    from therapy.dialogue import reply_warmth
    from therapy.knowledge import embeddings

    reply_warm_up_began = threading.Event()
    began_before_the_local_loads_finished = threading.Event()

    def local_load() -> None:
        if reply_warm_up_began.wait(5):
            began_before_the_local_loads_finished.set()

    monkeypatch.setattr(embeddings, "prewarm_embeddings", local_load, raising=False)
    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", reply_warm_up_began.set)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    with _started_app(data_dir) as started:
        _wait_for(
            lambda: _model_state(cast(HttpTestClient, started)) == "ready",
            "the warm-up never finished",
        )

    assert began_before_the_local_loads_finished.is_set(), (
        "the reply model was left until the local loads were done, so the "
        "first thing I say waits behind a warm-up that has not even started"
    )


def test_readiness_says_so_while_the_models_are_still_loading(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """The point: a server that says it is ready before it can hear loses a message.

    The warm-up runs in the background, so for the first half minute after a
    restart the app answers, serves the page and negotiates a call while the
    recogniser is still being read off disk. Everything looks up. What the owner
    gets is a screen that says "listening" over a server that cannot yet listen:
    measured here, a sentence spoken into that window took sixteen seconds to
    come back as words instead of one.

    Nothing about this makes the server refuse work — it is the same server, and
    it will load what it needs when it needs it. It just has to be able to say
    which of the two it is, so that whoever is waiting can wait for the right
    thing.
    """
    import threading

    from therapy.dialogue import reply_warmth
    from therapy.knowledge import embeddings

    still_loading = threading.Event()
    monkeypatch.setattr(
        embeddings,
        "prewarm_embeddings",
        lambda: still_loading.wait(10),
        raising=False,
    )
    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", lambda: None)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    with _started_app(data_dir) as started:
        client = cast(HttpTestClient, started)
        assert _model_state(client) == "warming", (
            "the server called itself ready to listen while it was still loading"
        )
        still_loading.set()
        _wait_for(
            lambda: _model_state(client) == "ready",
            "the server never admitted its models had finished loading",
        )


def test_a_startup_slower_than_the_old_five_seconds_still_ends_ready(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """R4ft6d gate-1: readiness is waited for as long as the startup takes.

    The gate's red: with the recall load released, the server was not `ready`
    inside a fixed 5 s, one of its two workers still coming up on a host at load
    25. Here the startup's last step is held (an event) until readiness has said
    `warming` for those 5 s and a second more after the release, then let go,
    inside the one wait for `ready`.

    Window: from the recall load's release to `ready`, under the warm-up horizon.
    Reddening values: `ready` while the step is held (readiness ahead of the
    warm-up), or never `ready` after it (the old window: "the server never
    admitted its models had finished loading", by construction, on any host).
    Mutation: the wait bounded by 5 s again.
    """
    from therapy.dialogue import reply_warmth
    from therapy.knowledge import embeddings
    from therapy.server import app as app_mod

    old_window_s = 5.0
    still_loading = threading.Event()
    let_the_startup_finish = threading.Event()
    freeze = app_mod._freeze_the_startup_heap  # pyright: ignore[reportPrivateUsage]

    async def held_before_the_freeze() -> None:
        await asyncio.to_thread(let_the_startup_finish.wait, 600.0)
        await freeze()

    monkeypatch.setattr(app_mod, "_freeze_the_startup_heap", held_before_the_freeze)
    monkeypatch.setattr(
        embeddings, "prewarm_embeddings", lambda: still_loading.wait(600.0), raising=False
    )
    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", lambda: None)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    with _started_app(data_dir) as started:
        client = cast(HttpTestClient, started)
        try:
            still_loading.set()
            released_at = time.monotonic()
            said_while_held: set[str] = set()

            def ready_once_let_go() -> bool:
                # Read first, so every state counted was said while still held.
                state = _model_state(client)
                if let_the_startup_finish.is_set():
                    return state == "ready"
                said_while_held.add(state)
                if time.monotonic() - released_at >= old_window_s + 1.0:
                    let_the_startup_finish.set()
                return False

            _wait_for(
                ready_once_let_go,
                "the server never admitted its models had finished loading",
            )
            assert said_while_held == {"warming"}, (
                f"readiness said {sorted(said_while_held)} while its warm-up was held"
            )
        finally:
            # Before the app is left: its shutdown waits for the held step.
            still_loading.set()
            let_the_startup_finish.set()


def test_readiness_does_not_wait_for_models_test_mode_never_loads(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Test mode ships stand-ins, so there is nothing to be warm or cold about."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    with _started_app(data_dir) as started:
        assert _model_state(cast(HttpTestClient, started)) == "disabled"


def _model_state(client: HttpTestClient) -> str:
    """What readiness says about the models the voice path needs."""
    body = cast("dict[str, object]", client.get("/ready").json())
    checks = cast("dict[str, object]", body["checks"])
    return str(checks.get("models"))


def test_test_mode_startup_does_not_prewarm(
    recorder: _PrewarmRecorder,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """Test mode has no real model, so its startup must not pretend to load one.

    Asked once its warm-up is over: the context exits at once, and a warm-up cancelled
    before it reached a model would have paid nothing either way.
    """
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "test mode's warm-up never finished",
        )
    assert recorder.calls == [], "test mode paid a model load it does not need"


def test_a_failed_prewarm_does_not_block_startup(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """A missing model degrades the first connection, never the whole app."""
    from therapy.dialogue import reply_warmth

    def explode() -> None:
        raise RuntimeError("no model on disk")

    monkeypatch.setattr(reply_warmth, "wake_the_reply_model", explode)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    with _started_app(data_dir) as started:
        response = cast(HttpTestClient, started).get("/health")
        assert response.status_code == 200


def _wait_for(condition: Callable[[], bool], message: str) -> None:
    """Poll for a background-startup effect without owning the loop.

    A hang guard, timing nothing: a real startup spawns the inference service and
    the workers, and how long that takes is the host's, bounded by the product's
    own warm-up horizon and by no five seconds.
    """
    from therapy.inference.client import warm_timeout_s

    deadline = time.monotonic() + warm_timeout_s()
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(message)


def _heap_frozen_events(stream: io.StringIO) -> list[dict[str, object]]:
    """Every `gc.heap_frozen` record captured so far, in order."""
    events: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record = json.loads(line)
        if isinstance(record, dict):
            payload = cast("dict[str, object]", record)
            if payload.get("event.name") == "gc.heap_frozen":
                events.append(payload)
    return events


def _stub_all_model_prewarms(monkeypatch: pytest.MonkeyPatch, app_mod: object) -> None:
    """Keep startup ordering real while replacing every expensive warm-up."""

    async def gateway_ready() -> None:
        return None

    async def model_ready() -> bool:
        return True

    monkeypatch.setattr(app_mod, "_observe_model_builds", lambda: None)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_preload_the_language_detector", lambda: None)
    monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", lambda: None)
    for name in (
        "_prewarm_llm",
        "_prewarm_stt",
        "_prewarm_memory",
    ):
        monkeypatch.setattr(app_mod, name, model_ready)


def test_startup_freezes_the_heap_off_loop_before_readiness(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    broad_log: io.StringIO,
) -> None:
    """The production warm-up freezes only after models, before the gate opens."""
    from therapy.server import app as app_mod

    recorder = _HeapFreezeRecorder(
        lambda: (
            app_mod._model_warmth,  # pyright: ignore[reportPrivateUsage]
            app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
        )
    )

    _stub_all_model_prewarms(monkeypatch, app_mod)
    monkeypatch.setattr(app_mod, "_freeze_heap_in_thread", recorder)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.delenv("THERAPY_GC_FREEZE", raising=False)

    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "startup never completed after freezing the heap",
        )

    assert recorder.calls == [(False, "warming", False)]
    events = _heap_frozen_events(broad_log)
    assert [(e.get("outcome"), e.get("count")) for e in events] == [
        ("success", 60_000)
    ], f"the freeze was not reported once with its count: {events}"


def test_test_mode_freezes_the_heap_off_loop_before_readiness(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """The lightweight startup branch freezes after its imports, before release."""
    from therapy.server import app as app_mod

    recorder = _HeapFreezeRecorder(
        lambda: (
            app_mod._model_warmth,  # pyright: ignore[reportPrivateUsage]
            app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
        )
    )

    async def gateway_ready() -> None:
        return None

    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_freeze_heap_in_thread", recorder)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.delenv("THERAPY_GC_FREEZE", raising=False)

    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "test-mode startup never completed after freezing the heap",
        )

    assert recorder.calls == [(False, "warming", False)]


def test_disabling_heap_freeze_keeps_readiness_and_skips_collection(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    broad_log: io.StringIO,
) -> None:
    """The opt-out releases readiness without invoking the collector helper."""
    from therapy.server import app as app_mod

    recorder = _HeapFreezeRecorder(
        lambda: (
            app_mod._model_warmth,  # pyright: ignore[reportPrivateUsage]
            app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
        )
    )

    suspended_during_warm_up: list[bool] = []

    async def gateway_ready() -> None:
        from therapy.observability.gc_pauses import full_collections_suspended

        suspended_during_warm_up.append(full_collections_suspended())

    _stub_all_model_prewarms(monkeypatch, app_mod)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_freeze_heap_in_thread", recorder)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_GC_FREEZE", "0")

    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "startup never completed with heap freezing disabled",
        )

    assert recorder.calls == []
    assert suspended_during_warm_up == [False], (
        "the opt-out still held full collections off during the warm-up"
    )
    outcomes = [e.get("outcome") for e in _heap_frozen_events(broad_log)]
    assert outcomes == ["skipped"], f"the opt-out was not reported: {outcomes}"


@pytest.mark.parametrize("test_mode", [False, True], ids=["production", "test-mode"])
def test_start_up_holds_collection_from_before_its_first_warm_step_to_the_freeze(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    test_mode: bool,
) -> None:
    """No full collection runs while the warm-up grows the heap it will freeze."""
    from therapy.server import app as app_mod

    order: list[str] = []

    def suspend() -> bool:
        order.append("suspend")
        return True

    async def gateway_ready() -> None:
        order.append("gateway")

    def freeze() -> HeapFreeze:
        from therapy.observability.gc_pauses import HeapFreeze

        order.append("freeze")
        return HeapFreeze(frozen=60_000, collected=3, collect_ms=2.5)

    if test_mode:
        monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    else:
        monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
        _stub_all_model_prewarms(monkeypatch, app_mod)
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    monkeypatch.setattr(app_mod, "_suspend_startup_collection", suspend)
    monkeypatch.setattr(app_mod, "_freeze_heap_in_thread", freeze)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.delenv("THERAPY_GC_FREEZE", raising=False)

    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "startup never completed",
        )

    assert order == ["suspend", "gateway", "freeze"]


@pytest.mark.parametrize("test_mode", [False, True], ids=["production", "test-mode"])
def test_start_up_reads_the_sentence_model_before_it_freezes_and_serves(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    test_mode: bool,
) -> None:
    """The first reply must not be what reads the Punkt model in (AC-14)."""
    from therapy.server import app as app_mod

    order: list[str] = []

    def freeze() -> HeapFreeze:
        from therapy.observability.gc_pauses import HeapFreeze

        order.append("freeze")
        return HeapFreeze(frozen=60_000, collected=3, collect_ms=2.5)

    if test_mode:
        monkeypatch.setenv("THERAPY_TEST_MODE", "1")

        async def gateway_ready() -> None:
            return None

        monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    else:
        monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
        _stub_all_model_prewarms(monkeypatch, app_mod)
    monkeypatch.setattr(
        app_mod, "_warm_the_sentence_splitter", lambda: order.append("sentences")
    )
    monkeypatch.setattr(app_mod, "_freeze_heap_in_thread", freeze)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.delenv("THERAPY_GC_FREEZE", raising=False)

    with _started_app(data_dir):
        _wait_for(
            lambda: app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
            "startup never completed",
        )

    assert order == ["sentences", "freeze"]


@pytest.mark.parametrize(
    ("test_mode", "missing"),
    [
        pytest.param(False, False, id="production"),
        pytest.param(True, False, id="test-mode"),
        pytest.param(False, True, id="missing-production-data"),
    ],
)
def test_a_cold_sentence_model_is_read_in_by_start_up_not_by_the_first_reply(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    test_mode: bool,
    missing: bool,
) -> None:
    """Real nltk, cold cache: attempt Punkt before admission, even if data is absent."""
    import threading

    from nltk import tokenize
    from nltk.tokenize import punkt

    from therapy.observability import inference_loads
    from therapy.observability import logging as event_log
    from therapy.server import app as app_mod

    real_warm = app_mod._warm_the_sentence_splitter  # pyright: ignore[reportPrivateUsage]
    real_gateway = app_mod._bring_the_voice_gateway_up  # pyright: ignore[reportPrivateUsage]
    loads: list[tuple[str, str, str, bool]] = []
    phases: list[str] = []
    failures: list[tuple[object, object]] = []

    def record(name: str, **fields: object) -> None:
        if name == "nlp.sentence_model.load":
            loads.append(
                (
                    str(fields["operation"]),
                    str(fields["artifact"]),
                    str(fields["outcome"]),
                    app_mod._prewarm_done,  # pyright: ignore[reportPrivateUsage]
                )
            )

    # The wrapper is installed on nltk's class; restore it after this test.
    monkeypatch.setattr(
        punkt.PunktTokenizer, "load_lang", punkt.PunktTokenizer.load_lang
    )
    monkeypatch.setattr(inference_loads, "_sentence_model_observed", False)
    monkeypatch.setattr(inference_loads, "_serving", threading.Event())
    monkeypatch.setattr(inference_loads, "emit_event", record)
    inference_loads.install_sentence_model_observer()
    tokenize._get_punkt_tokenizer.cache_clear()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]

    if test_mode:
        monkeypatch.setenv("THERAPY_TEST_MODE", "1")

        async def gateway_ready() -> None:
            return None

        monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_ready)
    else:
        monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
        _stub_all_model_prewarms(monkeypatch, app_mod)
        monkeypatch.setattr(app_mod, "_warm_the_sentence_splitter", real_warm)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)

    if missing:
        monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", real_gateway)

        def fail_lookup(resource_name: str) -> None:
            assert resource_name == "tokenizers/punkt_tab/english/"
            phases.append("splitter")
            raise LookupError("English Punkt is not provisioned")

        def track(phase: str) -> None:
            async def warm() -> bool:
                phases.append(phase)
                return True

            monkeypatch.setattr(app_mod, f"_prewarm_{phase}", warm)

        def record_failure(name: str, **fields: object) -> None:
            if name == "app.prewarm_failed":
                failures.append((fields.get("operation"), fields.get("error_type")))

        monkeypatch.setattr(import_module("nltk.data"), "find", fail_lookup)
        monkeypatch.setattr(event_log, "emit_event", record_failure)
        for phase in ("llm", "stt", "memory"):
            track(phase)

    async def join_prewarm() -> None:
        # Window: just this startup's retained task, not a sleep or a later retry.
        for task in asyncio.all_tasks():
            if task.get_name() in {"therapy-prewarm", "therapy-import"}:
                await task
                return

    with _started_app(data_dir) as started:
        assert started.portal is not None
        started.portal.call(join_prewarm)
        # RED on an escaped LookupError or a still-closed offer gate.
        app_mod._require_prewarm_done()  # pyright: ignore[reportPrivateUsage]
        if missing:
            assert phases == ["splitter", "llm", "stt", "memory"]
            assert failures == [("sentence_splitter", "LookupError")]
            client = cast(HttpTestClient, started)
            assert _model_state(client) == "unavailable"
            assert client.post("/api/offer", json={}).status_code == 422

    assert loads == [
        ("startup", "punkt_tab/english", "error" if missing else "success", False)
    ]


def test_collection_resumes_when_the_warm_up_fails(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
) -> None:
    """A warm-up that dies before the freeze must not leave full passes held off."""
    from therapy.observability.gc_pauses import full_collections_suspended
    from therapy.server import app as app_mod

    held_during_warm_up: list[bool] = []

    async def gateway_fails() -> None:
        held_during_warm_up.append(full_collections_suspended())
        raise RuntimeError("the warm-up failed")

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(app_mod, "_bring_the_voice_gateway_up", gateway_fails)
    monkeypatch.setattr(app_mod, "_prewarm_done", False)
    monkeypatch.setattr(app_mod, "_prewarm_task_failed", False, raising=False)
    monkeypatch.delenv("THERAPY_GC_FREEZE", raising=False)

    with _started_app(data_dir) as started:
        _wait_for(
            lambda: bool(held_during_warm_up) and not full_collections_suspended(),
            "full collections never resumed after the warm-up failed",
        )
        offer = cast(HttpTestClient, started).post(
            "/api/offer", json={"type": "offer", "sdp": "v=0\r\n"}
        )
        assert offer.status_code == 503
        assert offer.json()["detail"]["reason"] == "unavailable"
        assert "retry-after" not in offer.headers

    assert held_during_warm_up == [True]
