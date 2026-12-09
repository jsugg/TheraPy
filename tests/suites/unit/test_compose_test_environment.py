from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import ensure_turn_password

KEY = "THERAPY_TURN_PASSWORD"
PRIVATE = "real-project-credential"


@pytest.mark.parametrize(("export", "dotenv", "expected"), [
    (None, None, "therapy-test-fixture"),
    ("", "", "therapy-test-fixture"),
    ("therapy-local", "therapy-local", "therapy-test-fixture"),
    ("", PRIVATE, "therapy-test-fixture"),
    ("therapy-local", PRIVATE, "therapy-test-fixture"),
    (None, PRIVATE, PRIVATE),
    (PRIVATE, "other-dotenv", PRIVATE),
])
def test_test_lane_uses_a_fixture_only_without_a_private_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export: str | None,
    dotenv: str | None, expected: str,
) -> None:
    from tests.scripts import compose_test_env

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(KEY, raising=False)
    for key in ("COMPOSE_FILE", "COMPOSE_ENV_FILES", "COMPOSE_DISABLE_ENV_FILE"):
        monkeypatch.delenv(key, raising=False)
    if export is not None:
        monkeypatch.setenv(KEY, export)
    if dotenv is not None:
        (tmp_path / ".env").write_text(f"{KEY}={dotenv}\n")
    monkeypatch.setattr(ensure_turn_password, "read_dotenv", Mock(return_value={KEY: dotenv}))

    environment = compose_test_env.test_compose_environment()

    assert environment[KEY] == expected
    assert compose_test_env.os.environ.get(KEY) == export
