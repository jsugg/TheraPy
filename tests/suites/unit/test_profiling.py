"""Continuous profiling: configuration contract and the always-safe seam.

Profiling is the one instrument that runs *inside* the process it measures, so
the contract this file pins is mostly about staying out of the way: off unless
asked for, never fatal when the SDK or the server is absent, and a tagging
helper that costs nothing when disabled.
"""

from collections.abc import Iterator

import pytest

from therapy.observability import profiling
from therapy.observability.config import ConfigError, ObservabilityConfig

_PROFILING_VARS = (
    "THERAPY_PROFILING",
    "THERAPY_PYROSCOPE_ENDPOINT",
    "THERAPY_PROFILING_SAMPLE_HZ",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    for name in (*_PROFILING_VARS, "THERAPY_ENVIRONMENT", "THERAPY_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch
    profiling.stop_profiling()


def test_profiling_is_off_unless_asked_for(clean_env: pytest.MonkeyPatch) -> None:
    """Nothing samples this process by default, on any deployment."""
    config = ObservabilityConfig.from_env()

    assert config.profiling_enabled is False
    assert config.profiling_endpoint is None


def test_enabling_profiling_without_a_destination_is_refused(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """Silently sampling into nowhere would cost the co-load and return nothing."""
    clean_env.setenv("THERAPY_PROFILING", "1")

    with pytest.raises(ConfigError) as raised:
        ObservabilityConfig.from_env()

    assert "THERAPY_PYROSCOPE_ENDPOINT" in str(raised.value)


def test_the_profiling_endpoint_may_not_carry_credentials(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """Same rule the OTLP endpoints already obey; the value never reaches a log."""
    clean_env.setenv("THERAPY_PROFILING", "1")
    clean_env.setenv("THERAPY_PYROSCOPE_ENDPOINT", "http://user:secret@lgtm:4040")

    with pytest.raises(ConfigError) as raised:
        ObservabilityConfig.from_env()

    assert "secret" not in str(raised.value)


def test_the_sample_rate_is_bounded(clean_env: pytest.MonkeyPatch) -> None:
    """An unbounded rate turns a diagnostic into the thing being diagnosed."""
    clean_env.setenv("THERAPY_PROFILING", "1")
    clean_env.setenv("THERAPY_PYROSCOPE_ENDPOINT", "http://lgtm:4040")
    clean_env.setenv("THERAPY_PROFILING_SAMPLE_HZ", "5000")

    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()


def test_a_configured_profile_run_keeps_its_settings(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("THERAPY_PROFILING", "1")
    clean_env.setenv("THERAPY_PYROSCOPE_ENDPOINT", "http://lgtm:4040/")
    clean_env.setenv("THERAPY_PROFILING_SAMPLE_HZ", "25")

    config = ObservabilityConfig.from_env()

    assert config.profiling_enabled is True
    assert config.profiling_endpoint == "http://lgtm:4040"
    assert config.profiling_sample_hz == 25


def test_starting_a_disabled_profiler_does_nothing_and_says_so(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The disabled path must not import the SDK, so a host without it still runs."""
    config = ObservabilityConfig.from_env()

    assert profiling.start_profiling(config, build_version="0.0.0") is False
    assert profiling.is_profiling() is False


def test_a_missing_sdk_degrades_instead_of_killing_startup(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """Profiling is optional; an absent wheel must never take the server down."""
    clean_env.setenv("THERAPY_PROFILING", "1")
    clean_env.setenv("THERAPY_PYROSCOPE_ENDPOINT", "http://127.0.0.1:4040")
    clean_env.setattr(profiling, "_load_sdk", lambda: None)
    config = ObservabilityConfig.from_env()

    assert profiling.start_profiling(config, build_version="0.0.0") is False
    assert profiling.is_profiling() is False


def test_tagging_is_a_no_op_when_profiling_is_off(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """Call sites tag unconditionally; the cost has to land on the enabled path."""
    with profiling.profiled(workload_class="realtime"):
        pass

    assert profiling.is_profiling() is False


def test_tags_reach_the_sdk_when_profiling_is_on(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The tag seam is what makes a flamegraph answer 'which stage', so pin it."""
    seen: list[dict[str, str]] = []

    class _FakeSdk:
        @staticmethod
        def configure(**kwargs: object) -> None:
            seen.append({"configured": "yes", **{k: str(v) for k, v in kwargs.items()}})

        @staticmethod
        def tag_wrapper(tags: dict[str, str]) -> object:
            class _Ctx:
                def __enter__(self) -> None:
                    seen.append(dict(tags))

                def __exit__(self, *_: object) -> None:
                    return None

            return _Ctx()

        @staticmethod
        def shutdown() -> None:
            return None

    clean_env.setenv("THERAPY_PROFILING", "1")
    clean_env.setenv("THERAPY_PYROSCOPE_ENDPOINT", "http://127.0.0.1:4040")
    clean_env.setenv("THERAPY_ENVIRONMENT", "test")
    clean_env.setattr(profiling, "_load_sdk", lambda: _FakeSdk)
    config = ObservabilityConfig.from_env()

    assert profiling.start_profiling(config, build_version="9.9.9") is True
    assert profiling.is_profiling() is True
    with profiling.profiled(workload_class="realtime"):
        pass

    assert {"workload_class": "realtime"} in seen
    configured = seen[0]
    assert configured["configured"] == "yes"
    assert "9.9.9" in repr(configured)
