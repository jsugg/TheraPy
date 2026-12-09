"""AC-14's 50 ms budget for the one build allowed on the request path.

Each conversation's voice is bound once in the inference service: its own Kokoro
wrapper over the shared ONNX session plus its voice style (allowlisted as
`tts.voice.load`, owner rulings 2026-10-09 and 2026-11-04 "AC-14 witness"). The
budget exists to catch a GIL-holding constructor sneaking into that build; it is
proven here on the service's own binding and the duration it reports, in a warm
process, because in-server wall time under the e2e lane's VM load measures the
machine, not the build (2026-10-09).
"""

from __future__ import annotations

import uuid

import pytest

from therapy.inference import service
from therapy.integrations.pipecat import pipeline

BUDGET_MS = 50.0
BUILDS = 20


def test_every_per_connection_voice_build_fits_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reported: list[dict[str, object]] = []

    def record(event_name: str, **fields: object) -> None:
        if event_name == "tts.voice.load":
            reported.append(fields)

    monkeypatch.setattr(service, "emit_event", record)
    synthesizer = pipeline.load_tts_synthesizer()
    voice = pipeline.voice_for("en", None)

    for _ in range(BUILDS):
        service._bind_voice(synthesizer, voice, uuid.uuid4().hex)  # pyright: ignore[reportPrivateUsage]

    durations = [
        float(duration)
        for load in reported
        if isinstance(duration := load.get("duration_ms"), int | float)
    ]
    # Wall time is the contract; CPU time tells a slow build from a stalled machine.
    cpu = [
        round(float(spent), 1) if isinstance(spent := load.get("cpu_ms"), int | float) else None
        for load in reported
    ]
    print(
        f"AC14_BUILD_BUDGET budget_ms={BUDGET_MS} "
        f"max_ms={max(durations, default=float('nan')):.1f} builds={len(durations)} "
        f"cpu_ms={cpu}",
        flush=True,
    )
    assert [load.get("outcome") for load in reported] == ["success"] * BUILDS, (
        f"not every binding was made and reported: {reported}"
    )
    assert len(durations) == BUILDS
    assert max(durations) < BUDGET_MS, (
        f"a per-conversation voice binding took {max(durations):.1f} ms of a "
        f"{BUDGET_MS} ms budget: {[round(d, 1) for d in durations]}; cpu_ms: {cpu}"
    )
