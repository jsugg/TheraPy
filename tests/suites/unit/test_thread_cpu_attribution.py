"""Per-thread CPU snapshots name the threads that ran across a window."""

from __future__ import annotations

from pathlib import Path

from therapy.observability import thread_cpu


def _task(root: Path, tid: int, comm: str, utime: int, stime: int) -> None:
    fields = ["S", "1", "1", "1", "0", "-1", "0", "0", "0", "0", "0"]
    stat = f"{tid} ({comm}) " + " ".join([*fields, str(utime), str(stime), "0", "0"])
    (root / str(tid)).mkdir(parents=True, exist_ok=True)
    (root / str(tid) / "stat").write_text(stat)


def test_the_threads_that_spent_cpu_are_named_largest_first(tmp_path: Path) -> None:
    _task(tmp_path, 10, "python", 100, 10)
    _task(tmp_path, 11, "onnx worker (1)", 50, 0)
    before = thread_cpu.snapshot(tmp_path)
    _task(tmp_path, 10, "python", 103, 10)
    _task(tmp_path, 11, "onnx worker (1)", 70, 5)
    _task(tmp_path, 12, "ThreadPool-0", 4, 0)  # born inside the window
    after = thread_cpu.snapshot(tmp_path)

    consumers = thread_cpu.top_consumers(before, after)
    ranked = [item.rsplit(":", 1) for item in consumers.split(",")]

    assert before[11] == ("onnx worker (1)", 50), (
        "a comm with parentheses was misparsed"
    )
    assert [name for name, _ in ranked] == ["onnx worker (1)", "ThreadPool-0", "python"]
    assert float(ranked[0][1]) > float(ranked[1][1]) > float(ranked[2][1]), consumers


def test_no_proc_tree_means_an_empty_snapshot(tmp_path: Path) -> None:
    assert thread_cpu.snapshot(tmp_path / "absent") == {}
    assert thread_cpu.top_consumers({}, {}) == ""


def test_python_threads_are_named_and_the_rest_is_native() -> None:
    before = thread_cpu.PythonThreadCpu(
        process_s=1.000, threads={10: ("MainThread", 0.500), 11: ("decoder", 0.200)}
    )
    after = thread_cpu.PythonThreadCpu(
        process_s=1.400,
        threads={
            10: ("MainThread", 0.520),
            11: ("decoder", 0.350),
            12: ("born-inside", 0.030),
        },
    )

    assert thread_cpu.python_consumers(before, after) == (
        "native:200,decoder:150,born-inside:30,MainThread:20"
    )


def test_no_native_entry_when_python_threads_account_for_everything() -> None:
    before = thread_cpu.PythonThreadCpu(
        process_s=1.0, threads={10: ("MainThread", 0.5)}
    )
    after = thread_cpu.PythonThreadCpu(process_s=1.1, threads={10: ("MainThread", 0.6)})

    assert thread_cpu.python_consumers(before, after) == "MainThread:100"
