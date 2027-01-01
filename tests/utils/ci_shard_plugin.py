"""Pytest plugin for deterministic CI node sharding and shard-verdict reporting.

Inactive unless ``--ci-shard-file``, ``--ci-shard-report``, or ``--ci-collect-out`` is passed.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import cast

import pytest

_OUTCOME_CATEGORIES = ("passed", "failed", "error", "skipped", "xfailed", "xpassed")


def _detect_coverage_core() -> dict[str, str | None]:
    """Inspect the active coverage.py instance, if any, without starting one."""
    cov_mod = sys.modules.get("coverage")
    if cov_mod is None:
        return {"configured": None, "tracer": None}
    cov_cls = getattr(cov_mod, "Coverage", None)
    current_fn = getattr(cov_cls, "current", None)
    active = current_fn() if callable(current_fn) else None
    if active is None:
        return {"configured": None, "tracer": None}
    config = getattr(active, "config", None)
    configured = getattr(config, "core", None)
    collector = getattr(active, "_collector", None)
    tracers = getattr(collector, "tracers", None)
    tracer_name: str | None = None
    if isinstance(tracers, list) and tracers:
        tracer_name = type(cast(list[object], tracers)[0]).__name__
    return {
        "configured": str(configured) if configured is not None else None,
        "tracer": tracer_name,
    }


class _ShardRecorder:
    def __init__(
        self,
        shard_file: Path | None,
        report_file: Path | None,
        collect_out: Path | None,
    ) -> None:
        self.shard_file = shard_file
        self.report_file = report_file
        self.collect_out = collect_out
        self.shard_index: int | None = None
        self.shard_count: int | None = None
        self.allowed_nodeids: frozenset[str] | None = None
        self.priority_nodeids: frozenset[str] = frozenset()
        self.selected = 0
        self.coverage_core: dict[str, str | None] = {"configured": None, "tracer": None}
        self.phases: dict[str, dict[str, float]] = {}
        self.outcomes: dict[str, str] = {}
        self._pending_failures: dict[str, list[str]] = {}

    def load_manifest(self) -> None:
        if self.shard_file is None:
            return
        raw = json.loads(self.shard_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise pytest.UsageError(f"--ci-shard-file must contain a JSON object: {self.shard_file}")
        data = cast(dict[str, object], raw)
        nodeids = data.get("nodeids")
        if not isinstance(nodeids, list) or not all(isinstance(n, str) for n in cast(list[object], nodeids)):
            raise pytest.UsageError(f"--ci-shard-file has invalid nodeids: {self.shard_file}")
        self.shard_index = int(cast(int, data.get("shard_index", 0))) or None
        self.shard_count = int(cast(int, data.get("shard_count", 0))) or None
        self.allowed_nodeids = frozenset(cast(list[str], nodeids))
        priority = data.get("priority_nodeids", [])
        if not isinstance(priority, list) or not all(
            isinstance(n, str) and n in self.allowed_nodeids for n in cast(list[object], priority)
        ):
            raise pytest.UsageError(f"--ci-shard-file has invalid priority_nodeids: {self.shard_file}")
        self.priority_nodeids = frozenset(cast(list[str], priority))

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item],
    ) -> None:
        if self.allowed_nodeids is not None:
            collected_ids = {item.nodeid for item in items}
            missing = sorted(self.allowed_nodeids - collected_ids)
            if missing:
                preview = ", ".join(missing[:5])
                raise pytest.UsageError(
                    f"--ci-shard-file names {len(missing)} node(s) not collected "
                    f"(first: {preview})"
                )
            kept = [item for item in items if item.nodeid in self.allowed_nodeids]
            deselected = [item for item in items if item.nodeid not in self.allowed_nodeids]
            if deselected:
                config.hook.pytest_deselected(items=deselected)
            if self.priority_nodeids:
                kept.sort(key=lambda item: item.nodeid not in self.priority_nodeids)
            items[:] = kept
        self.selected = len(items)
        if self.collect_out is not None:
            self.collect_out.parent.mkdir(parents=True, exist_ok=True)
            self.collect_out.write_text(
                json.dumps([item.nodeid for item in items], indent=2) + "\n",
                encoding="utf-8",
            )

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if self.report_file is not None and self.coverage_core["tracer"] is None:
            detected = _detect_coverage_core()
            if detected["tracer"] is not None or detected["configured"] is not None:
                self.coverage_core = detected
        nodeid = report.nodeid
        phases = self.phases.setdefault(nodeid, {"setup_s": 0.0, "call_s": 0.0, "teardown_s": 0.0})
        phase_key = f"{report.when}_s"
        if phase_key in phases:
            phases[phase_key] = float(report.duration)
        if report.when == "call":
            if getattr(report, "wasxfail", None) is not None:
                self.outcomes[nodeid] = "xpassed" if report.passed else "xfailed"
            else:
                self.outcomes[nodeid] = str(report.outcome)
        elif report.when == "setup":
            if report.failed:
                self.outcomes[nodeid] = "error"
            elif report.skipped:
                self.outcomes[nodeid] = "xfailed" if getattr(report, "wasxfail", None) is not None else "skipped"
        elif report.when == "teardown":
            if report.failed:
                self.outcomes[nodeid] = "error"
            elif report.skipped:
                if self.outcomes.get(nodeid) in (None, "passed"):
                    self.outcomes[nodeid] = (
                        "xfailed" if getattr(report, "wasxfail", None) is not None else "skipped"
                    )

        # Only teardown can certify a runner fault, even when setup or the call failed.
        if report.failed:
            crash = getattr(report.longrepr, "reprcrash", None)
            message = getattr(crash, "message", None) or str(report.longrepr or "no failure details")
            if len(message) > 300 and message.startswith("playwright."):
                # Keep exception notes ahead of Playwright's log in the bounded summary.
                message = re.sub(r"(?ms)^=+ logs =+\n(.*?)\n=+\n(.+)\Z", r"\2\n\1", message, count=1)
            reason = " ".join(message.split())[:300]
            outcome = "failed" if report.when == "call" else "error"
            self._pending_failures.setdefault(nodeid, []).append(f"{outcome} {nodeid} [{report.when}] {reason}")
        if report.when == "teardown" and nodeid in self._pending_failures:
            from tests.utils.gate_void import GATE_VOID_ATTR

            failures = self._pending_failures.pop(nodeid)
            if not any(key == GATE_VOID_ATTR for key, _ in report.user_properties):
                for failure in failures:
                    print(f"\nci-shard: {failure}", flush=True)

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        del exitstatus
        if self.report_file is None or session.config.getoption("collectonly", False):
            return
        if self.coverage_core["tracer"] is None:
            self.coverage_core = _detect_coverage_core()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--ci-shard-file",
        action="store",
        default=None,
        metavar="PATH",
        help="JSON shard manifest listing the exact nodeids this CI shard must execute.",
    )
    parser.addoption(
        "--ci-shard-report",
        action="store",
        default=None,
        metavar="PATH",
        help="Write per-node outcomes, timings, coverage core, and verdict JSON to PATH.",
    )
    parser.addoption(
        "--ci-collect-out",
        action="store",
        default=None,
        metavar="PATH",
        help="Write exact collected nodeids (post-deselection) as a JSON list to PATH.",
    )


def pytest_configure(config: pytest.Config) -> None:
    shard_raw = config.getoption("--ci-shard-file")
    report_raw = config.getoption("--ci-shard-report")
    collect_raw = config.getoption("--ci-collect-out")
    if not shard_raw and not report_raw and not collect_raw:
        return
    recorder = _ShardRecorder(
        Path(shard_raw) if shard_raw else None,
        Path(report_raw) if report_raw else None,
        Path(collect_raw) if collect_raw else None,
    )
    recorder.load_manifest()
    config.pluginmanager.register(recorder, name="ci_shard_recorder")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    del exitstatus
    config = session.config
    if hasattr(config, "workerinput") or config.getoption("collectonly", False):
        return
    recorder = config.pluginmanager.get_plugin("ci_shard_recorder")
    if not isinstance(recorder, _ShardRecorder) or recorder.report_file is None:
        return
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    executed_ids: set[str] = set()
    if reporter is not None:
        for category in _OUTCOME_CATEGORIES:
            for rep in reporter.stats.get(category, ()):
                if isinstance(rep, pytest.TestReport):
                    executed_ids.add(rep.nodeid)
    selected = len(session.items) or recorder.selected
    executed = len(executed_ids)
    verdict = "VALID" if selected and executed >= selected else "VOID"
    from tests.utils.gate_void_plugin import GateVoidPlugin

    voids = GateVoidPlugin.of(config)
    reds = voids.reds(reporter) if reporter is not None else 0
    node_outcomes: dict[str, dict[str, object]] = {}
    for nodeid in sorted(executed_ids | set(recorder.outcomes)):
        phases = recorder.phases.get(nodeid, {"setup_s": 0.0, "call_s": 0.0, "teardown_s": 0.0})
        total = phases["setup_s"] + phases["call_s"] + phases["teardown_s"]
        node_outcomes[nodeid] = {
            "outcome": recorder.outcomes.get(nodeid, "unknown"),
            "setup_s": round(phases["setup_s"], 4),
            "call_s": round(phases["call_s"], 4),
            "teardown_s": round(phases["teardown_s"], 4),
            "total_s": round(total, 4),
        }
    payload = {
        "shard_index": recorder.shard_index,
        "shard_count": recorder.shard_count,
        "selected": selected,
        "executed": executed,
        "verdict": verdict,
        "void": voids.voids,
        "voided": voids.signals,
        "sound_tests": sum(
            item.get_closest_marker("realtime_audio") is not None for item in session.items
        ),
        "red": reds,
        "exitstatus": int(session.exitstatus),
        "coverage_core": recorder.coverage_core,
        "node_outcomes": node_outcomes,
    }
    recorder.report_file.parent.mkdir(parents=True, exist_ok=True)
    recorder.report_file.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
