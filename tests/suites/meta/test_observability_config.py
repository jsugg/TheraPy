"""ObservabilityConfig contract."""

from pathlib import Path

import pytest

from therapy.observability.config import (
    SUPPORTED_BACKENDS,
    ConfigError,
    ObservabilityConfig,
)
from therapy.observability.model import CaptureMode


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "THERAPY_CAPTURE_MODE",
        "THERAPY_INTERACTION_JOURNAL",
        "THERAPY_INTERACTION_BACKEND",
        "THERAPY_INTERACTION_REMOTE_EXPORT",
        "THERAPY_INTERACTION_RETENTION_DAYS",
        "THERAPY_INTERACTION_QUEUE_SIZE",
        "THERAPY_INTERACTION_GROUP_COMMIT_MS",
        "THERAPY_OTEL_ENABLED",
        "THERAPY_OTLP_BROAD_ENDPOINT",
        "THERAPY_OTLP_RESTRICTED_ENDPOINT",
        "THERAPY_OTEL_EXPORT_TIMEOUT_SECS",
        "THERAPY_ENVIRONMENT",
        "THERAPY_LOG_LEVEL",
        "THERAPY_CLIENT_TELEMETRY",
        "THERAPY_DATA_DIR",
        "THERAPY_STALL_THRESHOLD_MS",
        "THERAPY_STALL_POLL_MS",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults_match_the_contract_table(clean_env: pytest.MonkeyPatch) -> None:
    config = ObservabilityConfig.from_env()
    assert config.capture_mode is CaptureMode.RUNTIME
    assert config.journal_path.name == "interaction-journal.sqlite3"
    assert config.interaction_backend == "journal"
    assert config.remote_export_enabled is False
    assert config.retention_days == 30
    assert config.queue_size == 256
    assert config.group_commit_ms == 50
    assert config.otel_enabled is False
    assert config.otlp_broad_endpoint == "http://localhost:4318"
    assert config.otlp_restricted_endpoint is None
    assert config.otel_export_timeout_secs == 3.0
    assert config.environment == "development"
    assert config.log_level == "INFO"
    assert config.client_telemetry_enabled is False
    assert config.stall_threshold_ms == 1000
    assert config.stall_poll_ms == 250


def test_the_stall_watch_can_be_told_to_look_for_shorter_stalls(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The watch's floor is configurable, because the defaults cannot see a
    breach of this app's own budgets.

    Four segment budgets in the voice spec are 500ms HARD. The watch ships at a
    1000ms threshold, so a stall that blows any of them by itself produces no
    record at all, and its absence has been read more than once as evidence the
    loop was fine. Lowering it costs sampling wake-ups, so it stays a per-lane
    decision rather than a new default — what must exist is the dial.
    """
    clean_env.setenv("THERAPY_STALL_THRESHOLD_MS", "100")
    clean_env.setenv("THERAPY_STALL_POLL_MS", "20")
    config = ObservabilityConfig.from_env()
    assert config.stall_threshold_ms == 100
    assert config.stall_poll_ms == 20


def test_journal_defaults_under_data_dir(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("THERAPY_DATA_DIR", "/data")
    config = ObservabilityConfig.from_env()
    assert str(config.journal_path) == "/data/interaction-journal.sqlite3"


def test_journal_must_not_be_a_product_db(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("THERAPY_INTERACTION_JOURNAL", "/data/memory.sqlite3")
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()


def test_unknown_backend_rejected(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("THERAPY_INTERACTION_BACKEND", "kafka")
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()
    # journal + exactly the one O0-ADR winner; never a third SDK path
    assert SUPPORTED_BACKENDS == ("journal", "phoenix")


def test_backend_requires_explicit_restricted_endpoint(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("THERAPY_INTERACTION_BACKEND", "phoenix")
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()  # never inferred from the broad endpoint
    clean_env.setenv("THERAPY_OTLP_RESTRICTED_ENDPOINT", "http://localhost:6006")
    config = ObservabilityConfig.from_env()
    assert config.interaction_backend == "phoenix"
    assert config.otlp_restricted_endpoint == "http://localhost:6006"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("THERAPY_CAPTURE_MODE", "yolo"),
        ("THERAPY_INTERACTION_RETENTION_DAYS", "0"),
        ("THERAPY_INTERACTION_RETENTION_DAYS", "-3"),
        ("THERAPY_INTERACTION_QUEUE_SIZE", "0"),
        ("THERAPY_INTERACTION_QUEUE_SIZE", "abc"),
        ("THERAPY_INTERACTION_GROUP_COMMIT_MS", "999999"),
        ("THERAPY_OTEL_ENABLED", "maybe"),
        ("THERAPY_OTEL_EXPORT_TIMEOUT_SECS", "-1"),
        ("THERAPY_ENVIRONMENT", "production"),
        ("THERAPY_LOG_LEVEL", "TRACE"),
        ("THERAPY_STALL_THRESHOLD_MS", "0"),
        ("THERAPY_STALL_THRESHOLD_MS", "half a second"),
        ("THERAPY_STALL_POLL_MS", "-20"),
    ],
)
def test_invalid_values_fail_fast(
    clean_env: pytest.MonkeyPatch, name: str, value: str
) -> None:
    clean_env.setenv(name, value)
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()


@pytest.mark.parametrize(
    "endpoint",
    [
        "ftp://collector:4318",
        "http://user:secret@collector:4318",
        "http://collector:4318/v1?token=abc",
        "http:///nohost",
    ],
)
def test_otlp_endpoint_rejects_credentials_query_and_bad_schemes(
    clean_env: pytest.MonkeyPatch, endpoint: str
) -> None:
    clean_env.setenv("THERAPY_OTLP_BROAD_ENDPOINT", endpoint)
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()


def test_error_messages_never_echo_values(clean_env: pytest.MonkeyPatch) -> None:
    secret_ish = "http://user:sekrit-token@collector:4318"
    clean_env.setenv("THERAPY_OTLP_BROAD_ENDPOINT", secret_ish)
    with pytest.raises(ConfigError) as excinfo:
        ObservabilityConfig.from_env()
    assert "sekrit" not in str(excinfo.value)


def test_fingerprint_is_deterministic_and_short(
    clean_env: pytest.MonkeyPatch,
) -> None:
    first = ObservabilityConfig.from_env().fingerprint()
    second = ObservabilityConfig.from_env().fingerprint()
    assert first == second
    assert len(first) == 16
    clean_env.setenv("THERAPY_ENVIRONMENT", "test")
    assert ObservabilityConfig.from_env().fingerprint() != first


def test_restricted_endpoint_never_inferred_from_broad(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("THERAPY_OTLP_BROAD_ENDPOINT", "http://collector:4318")
    config = ObservabilityConfig.from_env()
    assert config.otlp_restricted_endpoint is None


def test_journal_rejects_the_actual_product_db(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real product DB, therapy.db, is refused by name and
    by resolved path."""
    clean_env.setenv("THERAPY_DATA_DIR", str(tmp_path))
    clean_env.setenv("THERAPY_INTERACTION_JOURNAL", str(tmp_path / "therapy.db"))
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()
    clean_env.setenv(
        "THERAPY_INTERACTION_JOURNAL", str(tmp_path / "sub" / ".." / "therapy.db")
    )
    with pytest.raises(ConfigError):
        ObservabilityConfig.from_env()
