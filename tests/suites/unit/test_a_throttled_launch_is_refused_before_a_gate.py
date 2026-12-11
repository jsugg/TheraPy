"""A gate launched where macOS throttles it measures the launch, not the product.

A process spawned under a background-class LaunchAgent can run QoS-clamped:
the realtime audio DOM lane then reds 8-12 of 61 at double wall
time. A soft NOFILE of 256 (launchd's default) makes sqlite fail to open its files
mid-suite. Both reds are the host's, so the gate refuses to start under either.
"""

from __future__ import annotations

import ctypes
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.scripts import launch_context


def _install_mach(
    monkeypatch: pytest.MonkeyPatch,
    *,
    current: int,
    maximum: int,
    kr: int = 0,
    returned_words: int = 28,
) -> None:
    byref_type = type(ctypes.byref(ctypes.c_uint()))

    def thread_info(port: int, flavor: int, info: object, count: object) -> int:
        assert (port, flavor) == (7, 5)
        assert isinstance(info, byref_type)
        assert isinstance(count, byref_type)
        words = ctypes.cast(count, ctypes.POINTER(ctypes.c_uint))
        assert words.contents.value == 28
        # SDK layout, independent of the binding's own ctypes structure.
        record = ctypes.cast(info, ctypes.POINTER(ctypes.c_int32 * 28)).contents
        record[9], record[10], record[11] = current, 31, maximum
        words.contents.value = returned_words
        return kr

    lib = SimpleNamespace(
        pthread_self=Mock(return_value=123),
        pthread_mach_thread_np=Mock(return_value=7),
        thread_info=Mock(side_effect=thread_info),
    )

    def load(path: str) -> SimpleNamespace:
        assert path == "/usr/lib/libSystem.B.dylib"
        return lib

    monkeypatch.setattr(launch_context.ctypes, "CDLL", load)


def _probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str,
    priority: int,
    nofile: int,
    ceiling: int = 63,
) -> launch_context.LaunchContext:
    monkeypatch.setattr(launch_context.sys, "platform", platform)
    monkeypatch.setattr(launch_context, "_priority", lambda: priority)
    monkeypatch.setattr(launch_context, "_soft_nofile", lambda: nofile)
    _install_mach(monkeypatch, current=priority, maximum=ceiling)
    return launch_context.check()


def test_an_interactive_launch_with_room_for_files_may_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _probe(monkeypatch, platform="darwin", priority=31, nofile=1_048_576)
    assert result.ok, result.detail


@pytest.mark.parametrize("priority", [21, 26, 30])
def test_an_interactive_launch_decayed_by_host_load_may_gate(
    monkeypatch: pytest.MonkeyPatch, priority: int
) -> None:
    result = _probe(monkeypatch, platform="darwin", priority=priority, nofile=1_048_576)
    assert result.ok, result.detail


@pytest.mark.parametrize("priority", [17, 18])
def test_current_priority_below_utility_without_a_clamp_may_gate(
    monkeypatch: pytest.MonkeyPatch, priority: int
) -> None:
    result = _probe(monkeypatch, platform="darwin", priority=priority, nofile=1_048_576)
    assert result.ok, result.detail
    assert f"priority {priority}" in result.detail


@pytest.mark.parametrize(
    ("priority", "ceiling", "nofile", "named"),
    [
        (20, 20, 1_048_576, "priority 20"),
        (31, 63, 256, "NOFILE 256"),
        (20, 20, 256, "priority 20"),
        (17, 20, 1_048_576, "ceiling 20"),
        (17, 4, 1_048_576, "ceiling 4"),
    ],
)
def test_a_throttled_or_file_starved_launch_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    priority: int,
    ceiling: int,
    nofile: int,
    named: str,
) -> None:
    result = _probe(
        monkeypatch,
        platform="darwin",
        priority=priority,
        nofile=nofile,
        ceiling=ceiling,
    )
    assert not result.ok
    assert named in result.detail


def test_main_refuses_with_exit_2_and_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(launch_context.sys, "platform", "darwin")
    monkeypatch.setattr(launch_context, "_priority", lambda: 20)
    monkeypatch.setattr(launch_context, "_soft_nofile", lambda: 1_048_576)
    _install_mach(monkeypatch, current=20, maximum=20)
    assert launch_context.main() == 2
    assert "BLOCK" in capsys.readouterr().out


@pytest.mark.parametrize(("kr", "count"), [(5, 28), (0, 27)])
def test_unreadable_policy_blocks_without_claiming_a_clamp(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kr: int,
    count: int,
) -> None:
    monkeypatch.setattr(launch_context.sys, "platform", "darwin")
    monkeypatch.setattr(launch_context, "_priority", lambda: 31)
    monkeypatch.setattr(launch_context, "_soft_nofile", lambda: 1_048_576)
    _install_mach(monkeypatch, current=31, maximum=63, kr=kr, returned_words=count)
    assert launch_context.main() == 2
    output = capsys.readouterr().out
    assert "BLOCK" in output
    assert f"policy unknown: thread_info returned kr={kr}, count={count}/28" in output
    assert "QoS-clamped" not in output


def test_other_platforms_are_not_judged_by_darwin_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _probe(monkeypatch, platform="linux", priority=0, nofile=256)
    assert result.ok, result.detail


def test_stalled_ps_does_not_prevent_the_authoritative_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(
        args: list[str], *, timeout: float, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert 0 < timeout <= 3
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(launch_context.sys, "platform", "darwin")
    monkeypatch.setattr(launch_context, "_soft_nofile", lambda: 1_048_576)
    monkeypatch.setattr(launch_context.subprocess, "run", run)
    _install_mach(monkeypatch, current=17, maximum=63)
    result = launch_context.check()
    assert result.ok, result.detail
    assert "priority unknown" in result.detail
