"""The shared metric-spy fixture, used across the unit and integration suites.

`record_metric` is the one telemetry seam every metric flows through, so a test
that asserts on emitted metrics swaps it for a list-appending double rather than
standing up a real backend. A dozen suites had each grown their own copy of the
same thing — the same closure, the same ``type MetricCall`` alias, the same
``monkeypatch.setattr(telemetry, "record_metric", …)`` — which is precisely the
"widely used" case that belongs in ``tests/fixtures/`` behind one definition.

The double itself (``metric_recorder``) and its ``MetricCall`` shape live in
``tests.utils.type_contracts`` beside the other typed test doubles; this module only
adds the pytest fixture that installs it for the length of a test. Lane conftests
expose it only to suites that use it.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.utils.type_contracts import MetricCall, metric_recorder


def wants_raw_metrics(request: pytest.FixtureRequest) -> bool:
    """Whether this test opted out of manifest validation.

    Wrapped because `FixtureRequest.node` is typed as `Any` by pytest, and under
    `strict` that unknown propagates into every caller as a type error. One cast
    at the boundary keeps it from spreading.
    """
    node = cast(pytest.Item, request.node)  # pyright: ignore[reportUnknownMemberType]
    return node.get_closest_marker("raw_metrics") is not None


@pytest.fixture
def metric_calls(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> list[MetricCall]:
    """Every ``telemetry.record_metric`` call this test makes, as ``(name, value, attrs)``.

    The import is deferred so loading this plugin never drags the app in before a
    test asks for the fixture; ``monkeypatch`` restores the real recorder at
    teardown, so nothing leaks into the next test.

    The recorder validates against the manifest unless the test is marked
    ``raw_metrics``; see ``tests/utils/manifest_contract.py`` for why a sink that
    accepts anything makes every assertion written against it weaker than the
    code it covers.
    """
    from therapy.observability import telemetry

    calls: list[MetricCall] = []
    validate = not wants_raw_metrics(request)
    monkeypatch.setattr(
        telemetry, "record_metric", metric_recorder(calls, validate=validate)
    )
    return calls
