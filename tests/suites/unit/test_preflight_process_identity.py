"""Process names in arguments do not identify a competing executable."""

import shlex
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import cast

import psutil
import pytest

from tests.scripts import preflight_quiet_host as preflight


@pytest.mark.parametrize(
    "command",
    [
        "python tests/scripts/preflight_quiet_host.py ADB=/opt/adb",
        "/usr/bin/sleep 600 NOTE=qemu-system-x86_64",
        "/usr/bin/python report.py /opt/android/emulator/emulator",
        "/usr/bin/sleep 600 NOTE=java NOTE2=android",
        "/usr/bin/notadb",
        "java -jar jenkins.war ANDROID_HOME=/opt/android",
    ],
)
def test_arguments_and_environment_do_not_name_a_competitor(command: str) -> None:
    executable, *arguments = shlex.split(command)
    assert not preflight._is_nongui_competitor(executable, arguments)  # pyright: ignore[reportPrivateUsage]


def test_gui_names_in_arguments_do_not_name_a_gui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(
        monkeypatch, "/usr/bin/python", ["python", "report.py", "BROWSER=/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"],
        "python report.py BROWSER=/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    result = preflight._competing_gui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE competing GUI" not in result.detail


def test_browser_arguments_do_not_hide_an_unknown_heavy_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(
        monkeypatch, "/usr/bin/python", ["python", "report.py", "BROWSER=chromium"],
        "python report.py BROWSER=chromium",
    )
    result = preflight._competing_nongui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE unknown process burning a core" in result.detail


_RENDERER = (
    "/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/"
    "Versions/145.0.0.0/Helpers/Google Chrome Helper (Renderer).app/Contents/MacOS/"
    "Google Chrome Helper (Renderer)"
)


def _identity_row(
    monkeypatch: pytest.MonkeyPatch, executable: str, argv: list[str], displayed: str,
) -> None:
    class Process:
        def __init__(self, _pid: int) -> None:
            self._proc = self

        def exe(self) -> str:
            return executable

        def cmdline(self) -> list[str]:
            return argv

    def process_table(args: list[str]) -> subprocess.CompletedProcess[str]:
        table = "123 95\n" if args[-1] == "pid=,pcpu=" else f"95 {displayed}\n"
        return subprocess.CompletedProcess(args, 0, stdout=table)

    monkeypatch.setattr(preflight, "_run", process_table)
    monkeypatch.setattr("psutil.Process", Process)


def test_chrome_renderer_is_classified_as_a_gui_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(monkeypatch, _RENDERER, [_RENDERER, "--type=renderer"], _RENDERER)
    result = preflight._competing_gui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE competing GUI" in result.detail


def test_chrome_renderer_is_not_mistaken_for_unknown_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(monkeypatch, _RENDERER, [_RENDERER, "--type=renderer"], _RENDERER)
    result = preflight._competing_nongui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE unknown process" not in result.detail


def test_a_python_argument_cannot_supply_the_gui_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(
        monkeypatch, "/usr/bin/python3",
        ["/usr/bin/python3", "Firefox.app/Contents/MacOS/firefox"],
        "/usr/bin/python3 Firefox.app/Contents/MacOS/firefox",
    )
    result = preflight._competing_gui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE competing GUI" not in result.detail


def test_a_quoted_java_environment_assignment_is_one_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _identity_row(
        monkeypatch, "/usr/bin/java",
        ["java", "-jar", "jenkins.war", "NOTE=Build for Android"],
        '/usr/bin/java -jar jenkins.war NOTE="Build for Android"',
    )
    result = preflight._competing_nongui()  # pyright: ignore[reportPrivateUsage]
    assert "NOTE competing non-GUI" not in result.detail


@pytest.mark.parametrize("lookup", ["denied", "empty"])
@pytest.mark.parametrize("probe", ["gui", "nongui"])
def test_unavailable_native_identity_never_uses_a_firefox_argv_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lookup: str, probe: str,
    wait_until: Callable[..., None],
) -> None:
    sleep = shutil.which("sleep")
    assert sleep is not None
    disguised = tmp_path / "Firefox.app/Contents/MacOS/firefox"
    disguised.parent.mkdir(parents=True)
    disguised.symlink_to(sleep)
    child = subprocess.Popen([str(disguised), "30"])
    try:
        process = psutil.Process(child.pid)
        wait_until(lambda: bool(process.cmdline()))
        native = process._proc
        native_type = type(native)
        native_exe = cast("Callable[[object], str]", native_type.exe)
        assert Path(native_exe(native)).resolve() == Path(sleep).resolve()
        assert process.cmdline()[0] == str(disguised)

        def unavailable(instance: object) -> str:
            if getattr(instance, "pid", None) == child.pid:
                if lookup == "denied":
                    raise psutil.AccessDenied(child.pid)
                return ""
            return native_exe(instance)

        def process_table(args: list[str]) -> subprocess.CompletedProcess[str]:
            assert args == ["ps", "-A", "-o", "pid=,pcpu="]
            return subprocess.CompletedProcess(args, 0, stdout=f"{child.pid} 95\n")

        monkeypatch.setattr(native_type, "exe", unavailable)
        monkeypatch.setattr(preflight, "_run", process_table)
        if probe == "gui":
            result = preflight._competing_gui()  # pyright: ignore[reportPrivateUsage]
        else:
            result = preflight._competing_nongui()  # pyright: ignore[reportPrivateUsage]
        assert "NOTE" not in result.detail, result.detail
    finally:
        child.terminate()
        child.wait(timeout=5)
