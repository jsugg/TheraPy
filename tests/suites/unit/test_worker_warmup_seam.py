"""The stand-in worker warm-up is a test seam, and only a test deployment has it."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from therapy.voice.workers.service import WARMUP_FACTORY_ENV


def create_warmup() -> Callable[[int], dict[str, float]]:
    """A stand-in warm-up, for the side of the boundary that allows one."""
    return lambda _index: {"stand_in": 0.0}


@pytest.mark.parametrize("environment", ["production", "development", ""])
def test_a_stand_in_warm_up_is_ignored_outside_a_test_environment(
    environment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.voice.workers.service import (
        _stand_in_warmup,  # pyright: ignore[reportPrivateUsage]
    )

    # Importable on purpose: ignored is not the same as failing to load.
    monkeypatch.setenv(
        WARMUP_FACTORY_ENV, "tests.suites.unit.test_worker_warmup_seam:create_warmup"
    )
    monkeypatch.setenv("THERAPY_ENVIRONMENT", environment)

    assert _stand_in_warmup() is None


def test_a_stand_in_warm_up_replaces_the_real_one_under_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice.workers.service import (
        _stand_in_warmup,  # pyright: ignore[reportPrivateUsage]
    )

    monkeypatch.setenv(
        WARMUP_FACTORY_ENV, "tests.suites.unit.test_worker_warmup_seam:create_warmup"
    )
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")

    warmup = _stand_in_warmup()

    assert warmup is not None
    assert warmup(1) == {"stand_in": 0.0}
