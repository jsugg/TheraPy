"""Readiness must answer, never raise, while the voice model is mid-import.

`/ready` is polled several times a second during startup. CPython inserts a
module into ``sys.modules`` *before* running its body, so in the window between
those two moments a lookup returns a live module whose names are not yet bound.
The pre-`4525f2d` guard only checked ``module is None`` and then read
``module.tts_is_warm`` directly, so a poll landing mid-import raised
``AttributeError`` out of ``/ready`` as an unhandled 500 — 12-18 per e2e run.

The product's own docstring already says what "not imported yet" answers: not
warm. So the assertion is not a duration or an accuracy claim (those are the
gameable shape the spec warns about) — it is that the endpoint returns a 200
with ``tts`` in a truthful not-warm state, never a 500, while the pipeline
module is present but still binding its names.

This is the G-14 regression for the mid-import raise: removing the
``getattr(module, "tts_is_warm", None) is None`` guard (reverting `4525f2d`)
restores ``module.tts_is_warm`` and 500s here.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from types import ModuleType

import pytest

from tests.utils.type_contracts import HttpTestClient

pytestmark = [pytest.mark.integration, pytest.mark.needs_pipecat]

PIPELINE_MODULE = "therapy.integrations.pipecat.pipeline"


@pytest.fixture
def mid_import_pipeline(
    client: HttpTestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ModuleType]:
    """Install a live pipeline module whose names are not yet bound.

    Mirrors the interpreter's own mid-import state: present in ``sys.modules``
    but without ``tts_is_warm`` (or any other attribute) defined.

    Test mode short-circuits the warmth probe to ``tts: disabled`` and never
    reaches the guard under test, so force production mode here — that is the
    state in which the 500 actually occurred, and the one the fix is for.
    """
    from therapy.server import app as app_module

    half_built = ModuleType(PIPELINE_MODULE)
    with monkeypatch.context() as patch:
        patch.delenv("THERAPY_TEST_MODE", raising=False)
        patch.setattr(app_module, "_inference_supervisor", None)
        patch.setitem(sys.modules, PIPELINE_MODULE, half_built)
        yield half_built


def test_readiness_answers_not_warm_while_pipeline_module_mid_import(
    client: HttpTestClient,
    mid_import_pipeline: ModuleType,
) -> None:
    """`/ready` must return 200 with tts truthful, never a 500, mid-import."""
    response = client.get("/ready")

    assert response.status_code == 200, (
        "/ready raised instead of answering while the pipeline module was "
        f"mid-import (AttributeError out of the warmth probe) — status "
        f"{response.status_code}"
    )

    checks = response.json()["checks"]
    # "warming" is the truthful not-warm answer the docstring promises for the
    # not-yet-imported state; it is the exact branch the guard added by 4525f2d
    # returns when tts_is_warm is unbound.
    assert checks.get("tts") == "warming", (
        "/ready did not report the not-warm state for a mid-import pipeline "
        f"module — checks were {checks}"
    )
