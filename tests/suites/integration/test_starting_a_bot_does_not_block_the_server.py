"""Answering one person must not stop the server answering anyone.

Starting a conversation builds the speech models: a voice detector, a speech
recogniser, a voice to reply in. They are ONNX files of a few hundred megabytes
and they take seconds to load. Built straight inside `run_bot`, which is awaited
on the event loop, those seconds are seconds in which the loop runs nothing —
no WebRTC timers, no keepalives, no health probe.

That is not a slow start, it is an outage. The peer connection the owner just
opened times out while its own server is loading the model meant to listen to
it; the client reconnects, which starts another load, which stalls the loop
again. From the owner's side the app connects, dies, reconnects, and every
voice message they have spoken sits on the phone reading "waiting for the
connection". The server's own watchdog sees health probes take a minute and
kills the process.

So the rule these tests hold: whatever a bot has to load, it loads somewhere
other than the loop everyone else is waiting on.
"""

from __future__ import annotations

import ast
import asyncio
import threading
import time
from pathlib import Path

import pytest

from therapy.integrations.pipecat import pipeline

# Everything a conversation has to read off disk before it can hear or answer.
# The speech recogniser is the worst of them: the code that shares one instance
# across connections says so itself — tens of seconds on CPU.
SPEECH_MODELS = frozenset(
    {"SileroVADAnalyzer", "KokoroTTSService", "MultilingualWhisperSTTService"}
)
HANDS_OFF_THE_LOOP = frozenset({"load_off_the_event_loop", "run_model_load_in_thread"})

# Long enough that a load on the loop is unmistakable, short enough to pay for.
# 2 s keeps the injected signal >=4x above the tolerated stall: canonical-gate
# co-load noise measured up to ~0.38 s on this host (VERIFICATION.md, 2026-08-21),
# while the guarded regression class is a multi-second on-loop model load.
BLOCKING_LOAD_S = 2.0
# The loop is sampled every 10ms; anything near the blocking load means the
# loop sat still through it. Tolerance sits ~2x above the measured canonical-
# gate co-load noise floor (~0.38s, 2026-08-21) so scheduler jitter on a busy
# host cannot red it, while staying far under the multi-second loads it guards.
TOLERATED_STALL_S = 0.75


def test_loading_a_model_leaves_the_loop_free_to_answer_everyone_else() -> None:
    """The point: while one person's models load, the server still responds.

    The measurement is deliberately about the loop rather than about wall time.
    A load that takes a second is fine. A load that takes a second during which
    nothing else on the server can run is the outage.
    """

    async def exercise() -> float:
        worst = 0.0
        stop = False

        async def watch_the_loop() -> None:
            nonlocal worst
            while not stop:
                before = time.monotonic()
                await asyncio.sleep(0.01)
                worst = max(worst, time.monotonic() - before - 0.01)

        watcher = asyncio.create_task(watch_the_loop())
        await asyncio.sleep(0.02)

        def load_a_model_the_slow_way() -> str:
            time.sleep(BLOCKING_LOAD_S)
            return "model"

        loaded = await pipeline.load_off_the_event_loop(load_a_model_the_slow_way)
        assert loaded == "model", "the model I waited for was not the one I got"

        stop = True
        await watcher
        return worst

    worst_stall = asyncio.run(exercise())
    assert worst_stall < TOLERATED_STALL_S, (
        f"the server stopped answering for {worst_stall:.2f}s while one "
        "conversation loaded its models"
    )


def test_a_load_handed_off_the_loop_is_seen_by_the_executor_queue_wait_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-15 blind spot 1: the offload is the one place a slow start queues.

    A connection's model loads wait for a BACKGROUND worker; if they waited
    where the queue-wait metric cannot see, the number that would explain a
    slow "connecting…" reads zero in exactly that incident.
    """
    from therapy.observability import telemetry

    samples: list[tuple[str, dict[str, str]]] = []
    real_record = telemetry.record_metric

    def record(name: str, value: float, dimensions: dict[str, str]) -> None:
        samples.append((name, dict(dimensions)))
        real_record(name, value, dimensions)

    monkeypatch.setattr(telemetry, "record_metric", record)

    async def exercise() -> tuple[int, int]:
        loop_thread = threading.get_ident()
        built_on = await pipeline.load_off_the_event_loop(threading.get_ident)
        return loop_thread, built_on

    loop_thread, built_on = asyncio.run(exercise())

    assert built_on != loop_thread, "the build ran on the loop, not off it"
    waits = [d for name, d in samples if name == "therapy_executor_queue_wait_seconds"]
    assert waits == [{"workload_class": "background", "kind": "task"}], (
        "a model load handed off the loop queued where the executor queue-wait "
        f"metric could not see it: {samples!r}"
    )


def test_every_speech_model_is_built_off_the_loop() -> None:
    """The point: the rule holds at the places that actually load models.

    Reading the source rather than running it is deliberate. The expensive
    constructions only happen outside test mode, behind real model files, so a
    behavioural test here would either skip in every lane that matters or take
    the very seconds it exists to forbid. What can be checked cheaply and
    always is that nobody builds one of these on the loop again.

    It reads the parsed code rather than the text of it, so that a class
    definition, a docstring naming the class, or an ``isinstance`` check is
    never mistaken for a construction, and so the formatter stays free to break
    a construction across as many lines as it likes.

    Only ``run_bot`` is read, because that is the path a connection takes. A
    loader written to be called in a thread — ``prewarm_stt`` is the one — is
    off the loop by virtue of its caller, and demanding the hand-off inside it
    would be asking for the same thread twice.
    """
    module = ast.parse(Path(pipeline.__file__).read_text(encoding="utf-8"))
    tree = next(
        (
            node
            for node in ast.walk(module)
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_bot"
        ),
        None,
    )
    assert tree is not None, "run_bot is where a connection builds its bot; it is gone"

    handed_off = [
        (node.lineno, node.end_lineno or node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in HANDS_OFF_THE_LOOP
    ]

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in SPEECH_MODELS:
            continue
        assert any(start <= node.lineno <= end for start, end in handed_off), (
            f"{node.func.id} is built on the event loop at line {node.lineno}, "
            "which stops the server answering anyone — including the connection "
            "waiting on it — for as long as the model takes to load"
        )
