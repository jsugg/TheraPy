"""Lane-scoped defaults for the integration suite."""

import os

import pytest

from tests.fixtures.metrics import (
    metric_calls,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)
from tests.fixtures.observability_guards import (
    broad_log,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    broad_log_isolation,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    every_observation_survives_the_manifest,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    otel_isolation,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    span_exporter,  # noqa: F401  # pyright: ignore[reportUnusedImport]
    telemetry_isolation,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)
from tests.utils.deadline import observed_deadline

#: How long a test in this lane may take before it is worth looking at.
#:
#: **Currently watched, not enforced** — see `observe_deadline`. The number is a
#: first proposal chosen against the lane's shape rather than its measurements:
#: these tests wire the app, the DB and HTTP together in-process with no browser
#: and no network, so the honest expectation is single-digit seconds and the
#: e2e lane's 420s ceiling would let a hang run for seven minutes before anyone
#: heard about it. Wide enough here that an ordinary slow test is not noise;
#: narrow enough that a hang is named while the run is still worth watching.
#:
#: The enforced ceiling replaces this one and comes from the distribution this
#: one measures, set above the observed p100 rather than at it — a limit picked
#: from a single run is wrong for the slowest legitimate test on a loaded host.
_OBSERVED_DEADLINE_S = 30.0

#: Watched around all 939 tests in this lane, none of which had any limit of
#: their own: one hang took the whole half with it and a CI timeout names no
#: node, so the lane reported "the pipeline is broken" for "one test is broken".
integration_test_deadline = pytest.fixture(
    autouse=True, name="integration_test_deadline"
)(observed_deadline(_OBSERVED_DEADLINE_S))


@pytest.fixture(autouse=True)
def inference_decoder_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep production-lifecycle tests from loading speech or recall weights.

    The conversation workers such a lifecycle starts get a stand-in warm-up
    too, so none of them builds the speech detectors or the pipeline.
    """
    if "THERAPY_INFERENCE_DECODER_FACTORY" not in os.environ:
        monkeypatch.setenv(
            "THERAPY_INFERENCE_DECODER_FACTORY",
            "tests.suites.integration.inference_decoder_fixture:create_decoder",
        )
        monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    if "THERAPY_INFERENCE_SYNTHESIZER_FACTORY" not in os.environ:
        monkeypatch.setenv(
            "THERAPY_INFERENCE_SYNTHESIZER_FACTORY",
            "tests.suites.integration.inference_decoder_fixture:create_synthesizer",
        )
        monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    if "THERAPY_INFERENCE_EMBEDDER_FACTORY" not in os.environ:
        monkeypatch.setenv(
            "THERAPY_INFERENCE_EMBEDDER_FACTORY",
            "tests.suites.integration.inference_recall_fixture:create_embedder",
        )
        monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    if "THERAPY_WORKER_WARMUP_FACTORY" not in os.environ:
        monkeypatch.setenv(
            "THERAPY_WORKER_WARMUP_FACTORY",
            "tests.suites.integration.worker_warmup_fixture:create_warmup",
        )
        monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")


@pytest.fixture(autouse=True)
def fast_session_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default the reconnect grace off so finalizer drains race work, not clocks.

    `finalize_session()` sleeps `reconnect_grace_secs()` — five seconds unless
    overridden — before any finalization work, while dozens of tests here drain
    session finalizers on a five-second budget: a near-zero margin that has
    already red twice on a quiet host. Tests that pin their own grace set
    `THERAPY_RECONNECT_GRACE_SECS` themselves and win over this default.
    Scoped to this lane: the e2e lane exercises the real grace window for
    reload-resume semantics and must keep production timing.
    """
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
