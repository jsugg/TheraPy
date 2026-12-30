"""Check invitation and reset forms against the password policy before the browser shards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable

from tests.utils.password_policy import SHORTEST_PASSWORD, assert_password_minimum


def test_new_password_forms() -> None:
    node, _ = compute_driver_executable()
    script = Path(__file__).with_name("password-policy.mjs")
    result = subprocess.run(
        [node, str(script), str(len(SHORTEST_PASSWORD))], text=True, capture_output=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    messages: list[str] = json.loads(result.stdout)
    assert len(messages) == 12
    for message in messages:
        assert_password_minimum(message)


def test_server_password_boundary() -> None:
    from therapy.accounts.routes import (
        _password_problem,  # pyright: ignore[reportPrivateUsage]
    )

    assert _password_problem(SHORTEST_PASSWORD[:-1]) == "password_too_short"
    assert _password_problem(SHORTEST_PASSWORD) is None


if __name__ == "__main__":
    test_new_password_forms()
    test_server_password_boundary()
