"""Pytest hooks for `tests.utils.gate_void`: certify on the worker, report at the end.

- **Worker** (or the only process): every phase report of a node is kept, and at
  its teardown `certify` decides N1-N5 against the node's captured stdout. A
  certified void becomes the JUnit property `gate_void` on the teardown report,
  which is the report junitxml finalizes from and the one xdist serializes to the
  controller with its `user_properties`.
- **Controller** (or the only process): the properties are collected from the
  reports it receives; `tests/conftest.py` asks this plugin for the counts it
  appends to the run line and prints the `GATE_VOID` lines through it.

A declared void that does not stand is a red and is said to be one, with the
criterion it broke, so its marker-headed message is never read as a void.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from typing import Final

import pytest

from tests.utils.gate_void import (
    GATE_VOID_ATTR,
    Phase,
    PhaseOutcome,
    certify,
    encode_json,
)

PLUGIN_NAME: Final = "therapy_gate_void"
_SIGNAL_PREFIX: Final = "GATE_VOID "
#: The teardown property naming why a declared void was refused.
_REFUSED_PROPERTY: Final = "gate_void_refused"
_RED_CATEGORIES: Final = ("failed", "error")
_OUTCOMES: Final = pytest.StashKey[list[PhaseOutcome]]()


class GateVoidPlugin:
    """Certifies each node's declared void and tallies what the run reported."""

    def __init__(self) -> None:
        self._signals: dict[str, str] = {}
        self._refusals: dict[str, str] = {}

    @classmethod
    def of(cls, config: pytest.Config) -> GateVoidPlugin:
        """The registered instance; an empty one when the plugin is not loaded."""
        plugin = config.pluginmanager.get_plugin(PLUGIN_NAME)
        return plugin if isinstance(plugin, cls) else cls()

    @property
    def voids(self) -> int:
        return len(self._signals)

    @property
    def signals(self) -> dict[str, dict[str, object]]:
        """What each certified void reported, by node."""
        return {node_id: json.loads(signal) for node_id, signal in self._signals.items()}

    # Outermost, so it reads the report after `skipping` has turned an xfail's
    # failure into a skip (N5).
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item, call: pytest.CallInfo[None]
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        if call.when == "collect":
            return report
        when: Phase = call.when
        outcomes = item.stash.setdefault(_OUTCOMES, [])
        outcomes.append(
            PhaseOutcome(
                when=when,
                failed=report.failed,
                skipped=report.skipped,
                xfail=hasattr(report, "wasxfail"),
                error=call.excinfo.value if call.excinfo is not None else None,
            )
        )
        if when == "teardown":
            del item.stash[_OUTCOMES]
            capture_off = item.config.getoption("capture", "no") == "no"
            certification = certify(outcomes, None if capture_off else report.capstdout)
            if certification.certified:
                signal = encode_json(certification.signal(item.nodeid))
                report.user_properties.append((GATE_VOID_ATTR, signal))
            elif certification.refusal is not None:
                report.user_properties.append(
                    (_REFUSED_PROPERTY, certification.refusal)
                )
        return report

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when != "teardown":
            return
        for name, value in report.user_properties:
            if name == GATE_VOID_ATTR:
                self._signals[report.nodeid] = str(value)
            elif name == _REFUSED_PROPERTY:
                self._refusals[report.nodeid] = str(value)

    def reds(self, reporter: pytest.TerminalReporter) -> int:
        """Failed or errored nodes, collection included, that are not certified voids."""
        failing = {
            node_id
            for category in _RED_CATEGORIES
            for report in reporter.stats.get(category, ())
            if isinstance(node_id := getattr(report, "nodeid", None), str)
        }
        return len(failing - self._signals.keys())

    def write_lines(self, reporter: pytest.TerminalReporter) -> None:
        """One `GATE_VOID` line per certified node, then each refused declaration."""
        for node_id in sorted(self._signals):
            reporter.write_line(f"{_SIGNAL_PREFIX}{self._signals[node_id]}")
        for node_id in sorted(self._refusals):
            reporter.write_line(
                f"VOID refused, read as red: {node_id}: {self._refusals[node_id]}"
            )


def pytest_configure(config: pytest.Config) -> None:
    config.pluginmanager.register(GateVoidPlugin(), PLUGIN_NAME)
