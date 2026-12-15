"""Exercise the same bounded observations exported while answering a voice turn."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import closing, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal, TypedDict

import pytest

from scripts.observability import gen_dashboards
from tests.utils.fake_ser import FakeAnalyser, ser_record
from tests.utils.type_contracts import MetricCall
from therapy.memory import MemoryStore
from therapy.observability import clock, telemetry
from therapy.observability.metrics import INSTRUMENT_INDEX
from therapy.perception.ser_adapter import EmotionReadings


def test_local_lookup_emits_one_timing_per_lookup_while_native_is_held(
    metric_calls: list[MetricCall],
) -> None:
    from tests.utils.otel import tracing_enabled

    analyser = FakeAnalyser(["slow:ok", "ok"])
    readings = EmotionReadings(analyser, lambda _anchor, _record: 1)
    key = "private-turn-3e93"
    with tracing_enabled() as exporter:
        try:
            readings.at_boundary("private-absent", object())
            readings.start(key, b"\x02\x00" * 16000, language="en")
            assert analyser.entered.wait(5)
            assert readings.at_boundary(key, object()).status == "not_ready"
            analyser.release()
            assert readings.wait_idle(5)
            readings.start("private-second", b"\x03\x00" * 16000, language="en")
            assert readings.wait_idle(5)
            assert readings.at_boundary("private-second", object()).status == "ok"
        finally:
            analyser.release()
            readings.close()
    observations = [
        (value, attrs)
        for name, value, attrs in metric_calls
        if name == "therapy_ser_boundary_seconds"
    ]
    assert [attrs for _, attrs in observations] == [
        {"result": "miss"},
        {"result": "pending"},
        {"result": "hit"},
    ]
    assert all(0 <= value < 0.5 for value, _ in observations)
    outcomes = [
        attrs for name, _, attrs in metric_calls if name == "therapy_ser_turns_total"
    ]
    assert outcomes == [{"path": "offline", "status": "ok"}] * 2
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name == "voice.ser_boundary"
    ]
    assert len(spans) == 3
    assert all(
        (span.attributes or {}).get("operation") == "ser_lookup" for span in spans
    )
    assert key not in repr(metric_calls) + repr([s.attributes for s in spans])


@pytest.mark.parametrize("kind", ["hop", "final_tail"])
def test_queue_includes_time_runnable_before_scheduler_admission(
    metric_calls: list[MetricCall],
    kind: Literal["hop", "final_tail"],
) -> None:
    # Put admission two seconds behind runnable time. A stamp taken at executor
    # submission would report microseconds instead.
    result = asyncio.run(telemetry.run_ser_hop(clock.now() - 2, kind, len, b"canary"))
    assert result == 6
    waits = [
        value
        for name, value, _ in metric_calls
        if name == "therapy_executor_queue_wait_seconds"
    ]
    assert len(waits) == 1
    assert waits[0] >= 1.9
    active = [
        value for name, value, _ in metric_calls if name == "therapy_executor_active"
    ]
    assert active == [1, 0]
    assert {name for name, _, _ in metric_calls} >= {
        "therapy_executor_task_seconds",
        "therapy_executor_completed_total",
    }
    assert all(
        attrs.get("workload_class") == "ser_hop" and attrs.get("kind") == kind
        for name, _, attrs in metric_calls
        if name.startswith("therapy_executor_")
    )


def test_emotion_storage_span_and_measurements_hide_record(
    tmp_path: Path,
    metric_calls: list[MetricCall],
) -> None:
    from tests.utils.otel import tracing_enabled

    store = MemoryStore(tmp_path)
    with tracing_enabled() as exporter:
        # A missing historical message is still a real SQLite operation.
        assert (
            store.add_emotion_reading(
                63736, ser_record(model_id="private-canary"), max_threads=1
            )
            is None
        )
    spans = [s for s in exporter.get_finished_spans() if s.name == "db.operation"]
    assert any(
        (s.attributes or {}).get("operation") == "add_emotion_reading" for s in spans
    )
    assert (
        "therapy_storage_operations_total",
        1,
        {
            "component": "memory",
            "operation": "add_emotion_reading",
            "outcome": "success",
        },
    ) in metric_calls
    assert "private-canary" not in repr(metric_calls) + repr(
        [s.attributes for s in spans]
    )


def test_dashboard_queries_survive_regeneration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployed = gen_dashboards.OUT
    monkeypatch.setattr(gen_dashboards, "OUT", tmp_path)
    assert gen_dashboards.main() == 0
    assert len(list(tmp_path.glob("*.json"))) == 6
    for generated in tmp_path.glob("*.json"):
        assert generated.read_bytes() == (deployed / generated.name).read_bytes()
    conversation = (tmp_path / "conversation-latency.json").read_text()
    reliability = (tmp_path / "reliability.json").read_text()
    assert "therapy_ser_boundary_seconds_count" in conversation
    assert "therapy_ser_boundary_seconds_bucket" in conversation
    for metric in (
        "therapy_ser_turns_total",
        "therapy_ser_shed_total",
        "therapy_ser_stream_slots",
        "therapy_ser_fallback_queue_depth",
        "therapy_ser_sidecar_ready",
    ):
        assert metric in reliability
        assert metric in INSTRUMENT_INDEX
    for query in (
        "therapy_executor_queue_wait_seconds_bucket",
        "therapy_executor_task_seconds_bucket",
    ):
        assert any(
            query in target["expr"] and 'workload_class="ser_hop"' in target["expr"]
            for panel in json.loads(reliability)["panels"]
            for target in panel.get("targets", [])
        )
    assert any(
        "process_memory_usage" in target["expr"] and "therapy-ser" in target["expr"]
        for panel in json.loads(reliability)["panels"]
        for target in panel.get("targets", [])
    )


def test_a_recovered_sidecar_is_visible_inside_the_loss_rate_limit_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging

    from tests.utils.broad_log import capture_broad_log
    from therapy.observability.health import ComponentState, HealthRegistry
    from therapy.observability.logging import BROAD_LOGGER_NAME, RateLimitFilter
    from therapy.perception import ser_supervisor

    monkeypatch.setattr(ser_supervisor, "registry", HealthRegistry)
    with capture_broad_log() as broad:
        logger = logging.getLogger(BROAD_LOGGER_NAME)
        logger.handlers[0].addFilter(RateLimitFilter())
        for state in (
            ComponentState.DEGRADED,
            ComponentState.DEGRADED,
            ComponentState.READY,
        ):
            ser_supervisor.report_state(state)
        events = [json.loads(line) for line in broad.getvalue().splitlines()]
    assert [event["outcome"] for event in events] == ["degraded", "ready"]
    assert all(
        event["event.name"] == "ser.sidecar_state" and event["component"] == "ser"
        for event in events
    )


@pytest.mark.raw_metrics
def test_a_filesystem_path_or_private_status_cannot_become_a_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, str]] = []

    class Counter:
        def add(self, _amount: float, attrs: dict[str, str]) -> None:
            calls.append(attrs)

    monkeypatch.setattr(
        telemetry.state(), "instruments", {"therapy_ser_turns_total": Counter()}
    )
    for path, status in (
        ("/account/private", "ok"),
        ("stream", "voice may sound sad"),
        ("stream", "ok"),
    ):
        telemetry.record_metric(
            "therapy_ser_turns_total", 1, {"path": path, "status": status}
        )
    assert calls == [{"path": "stream", "status": "ok"}]


_WIRE_AUDIO = b"private-pcm-canary" * 1000
_WIRE_KEY = ("private-bear", "private-room", "private-turn", "private-generation")


class _Proof(TypedDict):
    rate: int
    samples: int
    digest: str


async def _exercise_exporting_child(path: Path) -> None:
    from therapy.perception.ser_streaming import SerClient, run_sidecar

    server = asyncio.create_task(run_sidecar(path, {"profile": "medium"}))
    try:
        async with asyncio.timeout(15):
            while not path.exists():
                if server.done():
                    await server
                await asyncio.sleep(0.01)
            async with SerClient(path) as producer, SerClient(path) as worker:
                proof: _Proof = {
                    "rate": 16_000,
                    "samples": len(_WIRE_AUDIO) // 2,
                    "digest": hashlib.sha256(_WIRE_AUDIO).hexdigest(),
                }
                assert (await producer.request("open", _WIRE_KEY, rate=16_000))[
                    "state"
                ] == "open"
                await producer.request("push_pcm", _WIRE_KEY, pcm=_WIRE_AUDIO, seq=0)
                await producer.request("accepted_end", _WIRE_KEY, **proof)
                result = await worker.request(
                    "claim", _WIRE_KEY, language="pt", **proof
                )
                while result["state"] == "pending":
                    await asyncio.sleep(0.005)
                    result = await worker.request("result", _WIRE_KEY)
                assert result["state"] == "result"
    finally:
        server.cancel()
        with suppress(asyncio.CancelledError):
            await server


def test_sidecar_exports_its_own_rss_hops_and_capacity_without_voice_content(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    bodies: dict[str, list[bytes]] = {}

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            bodies.setdefault(self.path, []).append(body)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    native_fixture = repo_root / "tests" / "fixtures" / "streaming_ser"
    assert (native_fixture / "ser" / "api.py").is_file()
    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as collector:
        thread = threading.Thread(target=collector.serve_forever)
        thread.start()
        try:
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.suites.integration.test_ser_streaming_observability",
                    str(tmp_path / "ser.sock"),
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(
                        map(str, (native_fixture, repo_root / "src", repo_root))
                    ),
                    "THERAPY_OTEL_ENABLED": "1",
                    "THERAPY_CAPTURE_MODE": "disabled",
                    "THERAPY_OTLP_BROAD_ENDPOINT": f"http://127.0.0.1:{collector.server_port}",
                    "OTEL_EXPORTER_OTLP_COMPRESSION": "none",
                    "OTEL_RESOURCE_ATTRIBUTES": "private=private-resource-canary",
                },
                capture_output=True,
                check=True,
                timeout=30,
            )
        finally:
            collector.shutdown()
            thread.join()
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )

    metrics = {
        metric.name: metric
        for body in bodies["/v1/metrics"]
        for resource in ExportMetricsServiceRequest.FromString(body).resource_metrics
        if any(
            a.key == "service.name" and a.value.string_value == "therapy-ser"
            for a in resource.resource.attributes
        )
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert metrics["process.memory.usage"].sum.data_points[0].as_int > 0
    assert metrics.keys() >= {
        "process.cpu.time",
        "process.thread.count",
        "therapy_ser_stream_slots",
        "therapy_ser_fallback_queue_depth",
        "therapy_executor_active",
        "therapy_executor_completed_total",
    }
    for timing in (
        "therapy_executor_queue_wait_seconds",
        "therapy_executor_task_seconds",
    ):
        counts = {
            attr.value.string_value: point.count
            for point in metrics[timing].histogram.data_points
            if any(
                a.key == "workload_class" and a.value.string_value == "ser_hop"
                for a in point.attributes
            )
            for attr in point.attributes
            if attr.key == "kind"
        }
        assert counts == {"hop": 1, "final_tail": 1}
    logs = b"".join(bodies["/v1/logs"])
    assert b"models.serving" in logs
    assert b"inference.session.load" in logs
    all_sinks = (
        child.stdout
        + child.stderr
        + b"".join(body for batch in bodies.values() for body in batch)
    )
    for forbidden in (
        *_WIRE_KEY,
        hashlib.sha256(_WIRE_AUDIO).hexdigest(),
        "private-resource-canary",
        "private-pcm-canary",
        "unaccepted_model_output",
        "proven_language_set_id",
        "top_label",
        "voice may sound",
        "voice-tone estimate",
    ):
        assert forbidden.encode() not in all_sinks


def test_busy_emotion_writer_counts_database_contention_and_drops_the_write(
    tmp_path: Path,
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.memory import store as memory

    monkeypatch.setattr(memory, "CONNECT_TIMEOUT_S", 0)
    store = MemoryStore(tmp_path)
    readings = EmotionReadings(
        FakeAnalyser(),
        lambda anchor, record: store.add_emotion_reading(anchor, record, max_threads=1),
    )
    try:
        with closing(sqlite3.connect(store.db_path)) as holder:
            holder.execute("BEGIN IMMEDIATE")
            readings.start("writer-canary", b"ab" * 16000, language="en")
            assert readings.wait_idle(5)
            assert readings.at_boundary("writer-canary", 123).status == "ok"
            assert readings.wait_idle(5)
            assert (
                "therapy_sqlite_busy_total",
                1,
                {"component": "memory"},
            ) in metric_calls
            assert (
                "therapy_ser_shed_total",
                1,
                {"reason": "store_busy"},
            ) in metric_calls
            assert readings.counts()["dropped.store_busy"] == 1
    finally:
        readings.close()


def test_queue_wait_includes_a_complete_hop_buffered_behind_a_blocked_ack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
) -> None:
    from tests.suites.integration.test_ser_stream_ingest import ReplayHub
    from tests.utils.fake_ser import StreamingModel
    from therapy.perception.ser_streaming import SerClient, StreamingService
    from therapy.perception.ser_wire import FIRST_HOP_BYTES, HOP_BYTES
    from therapy.voice import live_ser
    from therapy.voice.stream_ingest import LiveTurnStream
    from therapy.voice.stream_wire import PcmFrame, StreamEvent, TurnEnded

    class Monotonic:
        now = 100.0

        def monotonic(self) -> float:
            return self.now

    witness = Monotonic()
    monkeypatch.setattr(clock, "time", witness)
    path = tmp_path / "ser.sock"
    monkeypatch.setenv("THERAPY_SER_SOCKET", str(path))
    monkeypatch.setenv("THERAPY_SER_ENABLED", "1")
    model = StreamingModel()
    first, second = bytes(FIRST_HOP_BYTES), bytes(HOP_BYTES)
    count = (len(first) + len(second)) // 2
    digest = hashlib.sha256(first + second).hexdigest()
    observed = asyncio.Event()

    class Stream(LiveTurnStream):
        async def events(
            self, *, require_continuity: bool = False
        ) -> AsyncIterator[StreamEvent]:
            async for event in super().events(require_continuity=require_continuity):
                yield event
                if isinstance(event, PcmFrame) and event.first_sample > 0:
                    observed.set()

    async def traffic() -> None:
        stream = Stream(_WIRE_KEY[1], _WIRE_KEY[2], account_id=_WIRE_KEY[0])
        async with StreamingService(model).listen(path), SerClient(path) as worker:
            detach = live_ser.attach(ReplayHub(stream), lambda _: _WIRE_KEY[3])
            assert detach
            try:
                stream.publish(PcmFrame(0, first))
                assert await asyncio.to_thread(model.entered.wait, 2)
                stream.publish(PcmFrame(len(first) // 2, second))
                stream.publish(TurnEnded("accepted", None, 0, count, count, digest))
                await asyncio.wait_for(observed.wait(), 2)
                reply = await worker.request(
                    "claim",
                    _WIRE_KEY,
                    rate=16_000,
                    samples=count,
                    digest=digest,
                    language="en",
                )
                witness.now += 0.5
                model.release.set()
                async with asyncio.timeout(2):
                    while reply["state"] == "pending":
                        await asyncio.sleep(0.005)
                        reply = await worker.request("result", _WIRE_KEY)
                assert reply["state"] == "result"
            finally:
                model.release.set()
                await detach()

    asyncio.run(traffic())
    assert [
        v
        for n, v, attrs in metric_calls
        if n == "therapy_executor_queue_wait_seconds" and attrs["kind"] == "hop"
    ] == [0.0, 0.5]


def test_post_only_voice_note_counts_native_hops_and_tail(
    tmp_path: Path, metric_calls: list[MetricCall]
) -> None:
    from tests.utils.fake_ser import StreamingModel
    from therapy.perception.ser_streaming import SerClient, StreamingService
    from therapy.perception.ser_wire import FIRST_HOP_BYTES, HOP_BYTES

    async def post() -> None:
        model = StreamingModel()
        model.release.set()
        path = tmp_path / "ser.sock"
        async with StreamingService(model).listen(path), SerClient(path) as client:
            reply = await client.request(
                "fallback",
                _WIRE_KEY,
                language="en",
                rate=16_000,
                pcm=bytes(FIRST_HOP_BYTES + HOP_BYTES + 2),
            )
            assert reply["state"] == "result"

    asyncio.run(post())
    for metric in (
        "therapy_executor_task_seconds",
        "therapy_executor_queue_wait_seconds",
    ):
        assert [a["kind"] for n, _, a in metric_calls if n == metric] == [
            "hop",
            "hop",
            "final_tail",
        ]


def test_clock_refusal_keeps_ser_hop_execution_and_completion(
    metric_calls: list[MetricCall],
) -> None:
    assert asyncio.run(telemetry.run_ser_hop(None, "hop", len, b"abc")) == 3
    names = [name for name, _, _ in metric_calls]
    assert names.count("therapy_clock_incoherent_reads_total") == 1
    assert "therapy_executor_queue_wait_seconds" not in names
    assert "therapy_executor_task_seconds" in names
    assert "therapy_executor_completed_total" in names


if __name__ == "__main__":
    asyncio.run(_exercise_exporting_child(Path(sys.argv[1])))
