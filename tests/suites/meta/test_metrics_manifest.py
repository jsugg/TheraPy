"""Frozen instrument manifest and cardinality rules."""

import ast
import asyncio
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.utils.type_contracts import MetricCall
from therapy.observability.metrics import (
    INSTRUMENT_INDEX,
    INSTRUMENTS,
    InstrumentKind,
)


def test_names_are_unique_and_stable() -> None:
    assert len(INSTRUMENT_INDEX) == len(INSTRUMENTS)
    for spec in INSTRUMENTS:
        assert spec.name.startswith("therapy_"), spec.name
        assert spec.name == spec.name.lower()


def test_manifest_and_literal_metric_call_sites_stay_in_sync(repo_root: Path) -> None:
    """Every frozen metric is emitted, and no literal call bypasses the manifest."""
    called: set[str] = set()
    for path in (repo_root / "src" / "therapy").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = node.func
            is_metric_call = (
                isinstance(function, ast.Name)
                and function.id in {"record_metric", "_record_metric"}
            ) or (
                isinstance(function, ast.Attribute)
                and function.attr in {"record_metric", "create_observable_counter"}
            )
            first = node.args[0]
            if (
                is_metric_call
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
            ):
                called.add(first.value)

    assert called == set(INSTRUMENT_INDEX)


def test_literal_label_values_are_all_declared_by_the_manifest(
    repo_root: Path,
) -> None:
    """Every label a call site spells out is one the manifest already knows.

    A closed enum fails closed: a value the manifest has never heard of does
    not widen the series, it drops the whole observation. The metric then looks
    healthy at the call site and is simply absent from the dashboards, which is
    the one failure an operator cannot see. So the spelling has to agree here.
    """
    undeclared: list[str] = []
    for path in (repo_root / "src" / "therapy").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or len(node.args) < 3:
                continue
            function = node.func
            is_metric_call = (
                isinstance(function, ast.Name)
                and function.id in {"record_metric", "_record_metric"}
            ) or (
                isinstance(function, ast.Attribute) and function.attr == "record_metric"
            )
            name = node.args[0]
            labels = node.args[2]
            if not is_metric_call or not isinstance(name, ast.Constant):
                continue
            spec = INSTRUMENT_INDEX.get(str(name.value))
            if spec is None or not isinstance(labels, ast.Dict):
                continue
            for key, value in zip(labels.keys, labels.values, strict=True):
                if not isinstance(key, ast.Constant) or not isinstance(
                    value, ast.Constant
                ):
                    continue
                allowed = spec.attributes.get(str(key.value))
                if allowed and str(value.value) not in allowed:
                    undeclared.append(
                        f"{path.name}:{node.lineno} {spec.name} "
                        f"{key.value}={value.value!r} not in {allowed}"
                    )

    assert not undeclared, (
        "these observations are dropped before anyone sees them: "
        + ("; ".join(sorted(undeclared)))
    )


def test_enumerated_attribute_sets_stay_bounded() -> None:
    """Every label has an explicit finite value set."""
    for spec in INSTRUMENTS:
        for attr, values in spec.attributes.items():
            assert attr == attr.lower()
            assert values
            assert len(values) == len(set(values)), f"{spec.name}.{attr}"


def test_every_pipeline_transition_the_gateway_records_is_declared(
    repo_root: Path,
) -> None:
    """An undeclared label is rewritten to `unknown` on the way out, and says nothing.

    Mutation: drop a transition from the manifest -> this reds.
    """
    source = repo_root / "src/therapy/integrations/pipecat/runtime.py"
    calls = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_transition"
    ]
    declared = INSTRUMENT_INDEX["therapy_voice_pipeline_transitions_total"].attributes

    assert calls
    for call in calls:
        for attribute, argument in zip(
            ("transition", "outcome"), call.args, strict=True
        ):
            if isinstance(argument, ast.Constant):
                assert argument.value in declared[attribute], f":{call.lineno}"


#: What OTel uses when an instrument declares no boundaries, read in whatever
#: unit that instrument happens to be in.
_SDK_DEFAULT_BUCKETS = (
    0,
    5,
    10,
    25,
    50,
    75,
    100,
    250,
    500,
    750,
    1000,
    2500,
    5000,
    7500,
    10000,
)
#: The one histogram in seconds that is not a latency. It holds the lifetime a
#: push subscription's payload is configured to keep, which is set in hours and
#: days and which nothing waits on, so the sub-second resolution every other
#: seconds histogram owes would be resolution over a range it cannot occupy.
_NOT_A_LATENCY = frozenset({"therapy_webpush_ttl_seconds"})


def test_every_histogram_declares_its_own_bucket_boundaries() -> None:
    """No histogram is left on the SDK's default bucket ladder.

    That default is `[0, 5, 10, 25, ... 10000]`, read in the instrument's own
    unit. For a histogram in seconds it puts every reply, turn and request
    faster than five seconds into one bucket, and `histogram_quantile` then
    interpolates *inside* that bucket -- arithmetic on a bucket edge rather
    than a measurement of anything. It is equally wrong at the other end: a
    ratio bounded by 1 never leaves its first bucket, and a payload size in
    bytes never leaves its last.

    What makes it wrong is placement against each instrument's own range, and
    a test cannot know that range except through the ladder that declares it --
    so anything phrased directly in those terms would be circular. The checks
    here are the ones that hold without knowing it: the ladder was chosen
    rather than inherited, it is well formed, no single bucket swallows an
    order of magnitude, and every latency a person sits through can be told
    apart inside its first second. The rest of the judgement lives in the
    ladder definitions in `metrics.py`, each of which states the range it is
    for, and is a review gate rather than this one.
    """
    missing = [
        spec.name
        for spec in INSTRUMENTS
        if spec.kind is InstrumentKind.HISTOGRAM and spec.buckets is None
    ]
    assert not missing, f"histograms on the default ladder: {sorted(missing)}"

    for spec in INSTRUMENTS:
        if spec.kind is not InstrumentKind.HISTOGRAM:
            assert spec.buckets is None, f"{spec.name} is not a histogram"
            continue
        buckets = spec.buckets
        assert buckets is not None
        assert buckets != _SDK_DEFAULT_BUCKETS, (
            f"{spec.name}: the SDK default spelled out is still the SDK default"
        )
        assert len(buckets) >= 5, f"{spec.name}: too coarse to read a percentile from"
        assert list(buckets) == sorted(set(buckets)), (
            f"{spec.name}: boundaries must be strictly increasing"
        )
        assert buckets[0] >= 0, f"{spec.name}: negative boundary"
        for lower, upper in zip(buckets, buckets[1:], strict=False):
            assert lower == 0 or upper <= lower * 10, (
                f"{spec.name}: {lower} -> {upper} is more than a decade wide, so "
                "one bucket covers a range with nothing to distinguish inside it"
            )
        if spec.unit == "s" and spec.name not in _NOT_A_LATENCY:
            assert buckets[0] < 1, (
                f"{spec.name}: measures a wait in seconds but its first boundary "
                f"is {buckets[0]}, so nothing under a second is distinguishable"
            )


def test_the_meter_provider_carries_a_view_for_every_declared_ladder() -> None:
    """The manifest's boundaries reach the SDK, which only reads views.

    `create_histogram` takes no boundaries argument, so a ladder declared in
    the manifest and never turned into a view is a comment. This is the test
    that the two halves are wired together.
    """
    from opentelemetry.sdk.metrics.view import View

    from therapy.observability.telemetry import histogram_views

    views = histogram_views()
    assert all(isinstance(view, View) for view in views)
    assert len(views) == sum(
        1 for spec in INSTRUMENTS if spec.kind is InstrumentKind.HISTOGRAM
    )


@pytest.mark.raw_metrics
def test_shape_valid_unknown_value_cannot_mint_a_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label-looking value is still unknown unless the manifest lists it."""
    from therapy.observability import telemetry

    captured: dict[str, str] = {}

    class FakeCounter:
        def add(self, value: float, attributes: dict[str, str]) -> None:
            del value
            captured.update(attributes)

    monkeypatch.setattr(
        telemetry.state(), "instruments", {"therapy_llm_requests_total": FakeCounter()}
    )
    telemetry.record_metric(
        "therapy_llm_requests_total",
        1,
        {
            "provider": "synthetic-provider-123",
            "operation": "summary",
            "outcome": "success",
        },
    )
    assert captured["provider"] == "unknown"


@pytest.mark.raw_metrics
def test_invalid_closed_label_or_missing_dimension_drops_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Labels without an unknown bucket fail closed instead of minting a series."""
    from therapy.observability import telemetry

    observations: list[dict[str, str]] = []

    class FakeHistogram:
        def record(self, value: float, attributes: dict[str, str]) -> None:
            del value
            observations.append(attributes)

    monkeypatch.setattr(
        telemetry.state(),
        "instruments",
        {"therapy_webrtc_rtt_seconds": FakeHistogram()},
    )
    telemetry.record_metric(
        "therapy_webrtc_rtt_seconds", 0.01, {"candidate_type": "private-canary"}
    )
    telemetry.record_metric("therapy_webrtc_rtt_seconds", 0.01)
    assert observations == []


def test_no_forbidden_label_dimensions() -> None:
    """Labels never carry IDs, models under dynamic routing, URLs, paths,
    timestamps, or content."""
    forbidden = {
        "session_id",
        "turn_id",
        "interaction_id",
        "job_id",
        "document_id",
        "model",
        "actual_model",
        "url",
        "path",
        "endpoint",
        "timestamp",
        "message",
        "text",
        "error_message",
    }
    for spec in INSTRUMENTS:
        overlap = forbidden & set(spec.attributes)
        if spec.name == "therapy_ser_turns_total":
            # The path to a reading is a three-member dispatch enum.
            assert set(spec.attributes["path"]) == {"stream", "offline", "none"}
            overlap.discard("path")
        assert not overlap, f"{spec.name}: {overlap}"


@pytest.mark.raw_metrics
def test_record_metric_drops_undeclared_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.observability import telemetry

    captured: dict[str, dict[str, str]] = {}

    class FakeCounter:
        def add(self, value: float, attributes: dict[str, str]) -> None:
            del value
            captured["attrs"] = attributes

    monkeypatch.setattr(
        telemetry.state(), "instruments", {"therapy_llm_requests_total": FakeCounter()}
    )
    telemetry.record_metric(
        "therapy_llm_requests_total",
        1,
        {
            "provider": "ollama",
            "operation": "summary",
            "outcome": "success",
            "session_id": "sess-leak",  # undeclared: must be dropped
        },
    )
    assert captured["attrs"] == {
        "provider": "ollama",
        "operation": "summary",
        "outcome": "success",
    }

    # exact plan enums without an unknown bucket fail closed
    class FakeCounter2(FakeCounter):
        pass

    previous = captured["attrs"]
    monkeypatch.setattr(
        telemetry.state(), "instruments", {"therapy_llm_output_total": FakeCounter2()}
    )
    telemetry.record_metric(
        "therapy_llm_output_total",
        1,
        {"provider": "ollama", "operation": "summary", "result": "made-up"},
    )
    assert captured["attrs"] is previous

    # unknown instruments are ignored, never created ad hoc
    telemetry.record_metric("therapy_not_in_manifest", 1, {})


class _CoherentClock:
    """A clock whose readings only ever go forward, unlike this guest's.

    Readings advance by a millisecond each time and never repeat backwards. The
    increment is not locked: two threads racing it can lose an update and read
    the same value twice, which is an elapsed of zero. That is harmless here,
    because zero is still a *measurable* interval — the only thing this stand-in
    has to guarantee is that no reading ever comes back behind an earlier one.
    """

    def __init__(self) -> None:
        self._reading = 1_000.0

    def monotonic(self) -> float:
        self._reading += 0.001
        return self._reading


@pytest.fixture
def coherent_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the guest's non-monotonic TSC out of a test about the manifest.

    `run_in_thread` stamps the queue on the event loop and measures it again on
    the worker, so the pair straddles a thread hop — and under this guest a
    hop-straddling pair reads backwards a measured 4.2% of the time, because
    `tsc` is the only clocksource and the vCPUs do not agree. `clock.measure`
    answers `None` for exactly that case and production then declines to publish
    a duration it cannot stand behind, which is correct and is not being changed.

    The consequence for this test is that its subject disappears. It asserts
    which metrics the manifest emits and with which dimensions; it asserts
    nothing about clocks. A refusal is indistinguishable here from the metric
    never being wired up, so the guest's hardware gets a vote on a question it
    has no business in. Worse, the refusals correlate: both calls run on the same
    pooled worker, so a worker that lands on a lagging vCPU loses *both* samples
    rather than 4.2% of them independently. That is how this arrived — `0 == 2`,
    with two clock refusals recorded in their place.

    Substituting the time source leaves every line of the measurement path
    running, sign check included. It removes the hardware, not the code.
    """
    from therapy.observability import clock

    monkeypatch.setattr(clock, "time", _CoherentClock())


def test_instrumented_thread_records_queue_active_completion_and_failure(
    metric_calls: list[MetricCall],
    coherent_clock: None,
) -> None:
    del coherent_clock  # the fixture's substitution is its whole effect
    from therapy.observability import telemetry
    from therapy.observability.model import WorkloadClass

    def _identity(value: int) -> int:
        return value

    async def scenario() -> None:
        assert await telemetry.run_in_thread(WorkloadClass.BATCH, _identity, 7) == 7
        with pytest.raises(RuntimeError, match="private-thread-canary"):
            await telemetry.run_in_thread(
                WorkloadClass.BATCH,
                lambda: (_ for _ in ()).throw(RuntimeError("private-thread-canary")),
            )

    asyncio.run(scenario())

    names = [name for name, _, _ in metric_calls]
    assert names.count("therapy_executor_queue_wait_seconds") == 2
    assert names.count("therapy_executor_active") == 4
    completed = [
        attrs["outcome"]
        for name, _, attrs in metric_calls
        if name == "therapy_executor_completed_total"
    ]
    assert completed == ["success", "error"]
    assert all(
        attrs.get("workload_class") == "batch" for _, _, attrs in metric_calls if attrs
    )
    assert "private-thread-canary" not in repr(metric_calls)


def test_storage_operation_has_span_outcomes_and_bounded_result_rows(
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.observability import telemetry

    spans: list[tuple[str, str, str]] = []

    @contextmanager
    def capture_span(
        name: str, *, component: str, operation: str
    ) -> Generator[None, None, None]:
        spans.append((name, component, operation))
        yield

    monkeypatch.setattr(telemetry, "broad_span", capture_span)

    with telemetry.storage_operation("memory", "query"):
        result = [1, 2, 3]
    telemetry.record_storage_result("memory", "query", result)
    with pytest.raises(sqlite3.OperationalError, match="private-busy-canary"):
        with telemetry.storage_operation("memory", "query"):
            raise sqlite3.OperationalError("database busy private-busy-canary")

    assert spans == [
        ("db.operation", "memory", "query"),
        ("db.operation", "memory", "query"),
    ]
    assert (
        "therapy_storage_result_rows_total",
        1,
        {"component": "memory", "operation": "query", "bucket": "1-9"},
    ) in metric_calls
    assert any(
        name == "therapy_storage_operations_total" and attrs["outcome"] == "error"
        for name, _, attrs in metric_calls
    )
    assert "private-busy-canary" not in repr(metric_calls)
