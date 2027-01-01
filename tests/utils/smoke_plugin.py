"""Every case in make test-smoke must run and pass."""

import sys

import pytest


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    if session.exitstatus or hasattr(session.config, "workerinput"):
        return
    reporter: pytest.TerminalReporter | None = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter else {}
    passed = {report.nodeid for report in stats.get("passed", ()) if isinstance(report, pytest.TestReport)}
    incomplete = {kind: len(stats[kind]) for kind in ("skipped", "xfailed", "xpassed", "deselected") if stats.get(kind)}
    if not passed or len(passed) != session.testscollected or incomplete:
        print(
            f"Incomplete smoke run: {len(passed)}/{session.testscollected} passed, {incomplete}",
            file=sys.stderr,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
