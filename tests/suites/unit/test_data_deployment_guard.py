from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from tests.utils.historical_source import historical_text

ROOT = Path(__file__).resolve().parents[3]


def deployment_launch(
    command: list[str],
    root: Path,
    execute: Callable[..., Any],
    *,
    guard_path: Path | None = None,
    target_source: Path | None = None,
) -> Any:
    config: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["therapy"]
    if "entrypoint" not in config:
        return execute(command[0], command)
    path = ROOT / "scripts/data_control_entrypoint.py"
    spec = importlib.util.spec_from_file_location("deployment_guard", path)
    assert spec is not None
    assert spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if target_source is not None:
        module.TARGET_FORMAT_SOURCE = target_source
    return module.main(command, data_dir=root, guard_path=guard_path or ROOT / "src/therapy/control_format.py", execute=execute)


@pytest.mark.parametrize("pin", ["78277fb4", "1f13d05b", "339cd791"])
def test_deployment_refuses_the_actual_unguarded_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str) -> None:
    source = historical_text(f"{pin}:src/therapy/server/__main__.py")
    target: Any = ModuleType("selected_rollback")
    exec(compile(source, f"{pin}:server-launcher", "exec"), target.__dict__)
    reached: list[str] = []
    monkeypatch.setattr(target, "announce_e2e_startup", lambda: reached.append(pin))
    import uvicorn
    def run(*args: Any, **kwargs: Any) -> None:
        reached.append("listener")
    monkeypatch.setattr(uvicorn, "run", run)
    (tmp_path / ".data-control-format.json").write_text(json.dumps({"format_version":1}))
    def execute(*args: Any) -> None:
        target.main()
    with pytest.raises(RuntimeError, match="control format", check=lambda exc: type(exc).__name__ == "ControlFormatError"):
        deployment_launch(["python", "-m", "therapy.server"], tmp_path, execute)
    assert reached == []


def test_unmarked_deployment_preserves_command_and_health(tmp_path: Path) -> None:
    observed: list[tuple[str, list[str]]] = []
    command = ["/app/.venv/bin/python", "scripts/watchdog.py"]
    def execute(program: str, arguments: list[str]) -> int:
        observed.append((program, arguments))
        return 23
    from therapy.server.app import health
    plain_health = health()
    plain_start = execute(command[0], command)
    assert deployment_launch(command, tmp_path, execute) == plain_start
    assert observed == [(command[0], command), (command[0], command)]
    assert health() == plain_health
    config: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["therapy"]
    assert config["healthcheck"]["test"] == ["CMD", "python3", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8).status == 200 else 1)"]
    assert config["healthcheck"]["interval"] == "30s"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("declared", [None, 0, 2])
def test_new_guard_still_checks_the_selected_executables_own_support(tmp_path: Path, declared: int | None) -> None:
    target = tmp_path/"selected_control.py"
    if declared is not None:
        target.write_text(f"SUPPORTED_CONTROL_FORMAT = {declared}\n")
    guard = tmp_path/"independent_guard.py"
    source = (ROOT/"src/therapy/control_format.py").read_text()
    guard.write_text(source.replace("SUPPORTED_CONTROL_FORMAT = 0", "SUPPORTED_CONTROL_FORMAT = 2"))
    (tmp_path/".data-control-format.json").write_text('{"format_version":2}')
    launched: list[list[str]] = []
    def execute(program: str, arguments: list[str]) -> int:
        launched.append(arguments)
        return 23
    if declared == 2:
        assert deployment_launch(["selected-app"],tmp_path,execute,guard_path=guard,target_source=target) == 23
        assert launched == [["selected-app"]]
    else:
        with pytest.raises(RuntimeError,match="control format",check=lambda exc:type(exc).__name__ == "ControlFormatError"):
            deployment_launch(["selected-app"],tmp_path,execute,guard_path=guard,target_source=target)
        assert launched == []
