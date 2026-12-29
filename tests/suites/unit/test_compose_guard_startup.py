import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("part", ["command", "interpreter"])
def test_compose_guard_can_launch_the_image_command(part: str) -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["therapy"]
    if part == "command":
        command = next(line for line in (ROOT / "Dockerfile").read_text().splitlines()
                       if line.startswith("CMD "))
        assert service.get("command") == json.loads(command.removeprefix("CMD "))
    else:
        assert service["entrypoint"][0] == "/app/.venv/bin/python"


def test_compose_publishes_the_app_on_ipv4_loopback():
    services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]

    assert "127.0.0.1:8000:8000" in services["therapy"]["ports"]
    assert "8000:8000" not in services["therapy"]["ports"]


@pytest.mark.parametrize("target", ["up", "rebuild", "restart"])
def test_make_lifecycle_targets_use_the_turn_guard(target: str) -> None:
    makefile = (ROOT / "Makefile").read_text()
    recipe = makefile.split(f"\n{target}:", 1)[1].split("\n\n", 1)[0].splitlines()[1:]

    assert recipe == [f"\t@python3 scripts/ensure_turn_password.py {target} $(SVC) $(COMPOSE)"]


def test_compose_publishes_isolated_test_servers_on_ipv4_loopback() -> None:
    services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
    ports = services["therapy"]["ports"]

    assert "127.0.0.1:8100-8120:8100-8120" in ports
    assert "8100-8120:8100-8120" not in ports


def test_startup_uses_built_environment() -> None:
    import shlex
    import sys
    import tomllib

    from scripts.watchdog import DEFAULT_CMD

    dockerfile = (ROOT / "Dockerfile").read_text()
    assert 'CMD ["/app/.venv/bin/python", "scripts/watchdog.py"]' in dockerfile
    assert shlex.split(DEFAULT_CMD) == [sys.executable, "-m", "therapy.server"]
    assert dockerfile.index("RUN /app/.venv/bin/playwright install --with-deps chrome") < dockerfile.index("COPY . .")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "regex>=2026.6.28" in project["project"]["dependencies"]


def test_voice_service_has_cpu_priority() -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["therapy"]
    assert service.get("cpu_shares") == 2048
