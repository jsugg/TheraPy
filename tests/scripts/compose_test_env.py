"""Supply interpolation input for Compose commands in the test lanes."""

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FIXTURE_PASSWORD = "therapy-test-fixture"


def test_compose_environment(
    compose: list[str] | None = None, *,  # noqa: PT028
    environment: Mapping[str, str] | None = None, cwd: Path | None = None,  # noqa: PT028
) -> dict[str, str]:
    """Return the child's environment using Compose's credential precedence."""
    from scripts.ensure_turn_password import (
        PASSWORD,
        PUBLIC_PASSWORD,
        dotenv_config,
        read_dotenv,
    )

    child = dict(os.environ if environment is None else environment)
    password = child.get(PASSWORD)
    if password is None:
        parser, files = dotenv_config(
            compose if compose is not None else ["docker", "compose"], environment=child, cwd=cwd
        )
        dotenv = read_dotenv(parser, files, environment=child, cwd=cwd)
        password = (dotenv.get(PASSWORD) or "").replace("$$", "$")
    child[PASSWORD] = FIXTURE_PASSWORD if not password or password == PUBLIC_PASSWORD else password
    return child


def main() -> int:
    command = sys.argv[1:]
    try:
        operation = next(index for index, arg in enumerate(command) if arg in {"exec", "ps"})
        if any(arg in {"up", "down", "restart", "build", "run", "logs"} for arg in command[:operation]):
            raise ValueError
        environment = test_compose_environment(command[:operation])
        os.execvpe(command[0], command, environment)
    except (OSError, subprocess.CalledProcessError, StopIteration, ValueError, KeyError, TypeError):
        print("Could not prepare the Compose test environment.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
