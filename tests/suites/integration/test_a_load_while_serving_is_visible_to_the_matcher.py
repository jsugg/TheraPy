"""AC-14 counts request-path engine loads, and can only count what is emitted.

The e2e matcher
(`tests/suites/e2e/test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect.py`)
is deliberately structural: any `<something>.load` carrying `operation: connection`
is a session built while somebody waits. Structural matching does not help if
only one engine emits such an event -- and today only TTS does
(`src/therapy/integrations/pipecat/pipeline.py:5370`). Every other engine can
build a session on the request path and the assertion still reports zero,
which is the spec's own G-8 hazard: green with the defect intact.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.utils.broad_log import capture_broad_log


@pytest.fixture
def capture() -> Iterator[io.StringIO]:
    """DEBUG-level broad capture; the shared helper restores the logger."""
    with capture_broad_log(logging.DEBUG) as stream:
        yield stream


@pytest.fixture
def a_process_that_has_not_read_the_weights_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Empty both process-level caches so the next read is honestly the first."""
    from therapy.knowledge import embeddings

    workers: dict[Path, object] = {}
    monkeypatch.setattr(embeddings, "_loaded_models", {}, raising=False)
    monkeypatch.setattr(embeddings, "_workers", workers, raising=False)
    yield
    for worker in workers.values():
        getattr(worker, "close", lambda: None)()


def _request_path_load_events(stream: io.StringIO) -> list[dict[str, object]]:
    """Exactly what the e2e matcher looks for, read from this process's stdout."""
    events: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = event.get("event.name")
        if isinstance(name, str) and name.endswith(".load"):
            if event.get("operation") == "connection":
                events.append(event)
    return events


def test_a_model_read_while_serving_emits_what_the_matcher_counts(
    a_process_that_has_not_read_the_weights_yet: None,
    capture: io.StringIO,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation window, stated before the run.

    One `embed_query` through the production backend with nothing warmed, i.e.
    exactly the request-path load AC-14 exists to forbid: a real weights read
    that happens while a caller would be waiting, not during startup warm-up.
    The window is that single call. The server must emit one event whose name
    ends `.load` and whose `operation` is `connection`, carrying the measured
    duration -- the spec requires the build be "EMITTED UNCONDITIONALLY ... so
    the matcher observes it rather than passing because it is invisible".

    A pass means the e2e assertion can see this class of load. A red means the
    zero it reports is a zero about TTS only.
    """
    pytest.importorskip("fastembed")
    from therapy.knowledge.embeddings import backend_for
    from therapy.observability import inference_loads

    monkeypatch.setattr(inference_loads, "_serving", threading.Event())
    inference_loads.declare_serving()
    backend_for(data_dir).embed_query("I had a long day")

    events = _request_path_load_events(capture)
    assert len(events) == 1, (
        "a weights read on the request path emitted nothing the AC-14 matcher "
        f"counts; it saw {len(events)} such event(s). The matcher is structural, "
        "so an engine that stays silent is an engine it cannot police."
    )
    assert isinstance(events[0].get("duration_ms"), (int, float)), (
        f"the load event carries no measured duration: {events[0]}"
    )
