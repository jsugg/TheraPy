"""Strict structural contracts for partially typed test dependencies."""

from collections.abc import Callable, MutableMapping
from typing import Protocol

import httpx


class HttpTestClient(Protocol):
    """HTTP surface used by FastAPI integration tests."""

    headers: MutableMapping[str, str]

    def request(self, method: str, url: str, **kwargs: object) -> httpx.Response: ...

    def get(self, url: str, **kwargs: object) -> httpx.Response: ...

    def post(self, url: str, **kwargs: object) -> httpx.Response: ...

    def put(self, url: str, **kwargs: object) -> httpx.Response: ...

    def patch(self, url: str, **kwargs: object) -> httpx.Response: ...

    def delete(self, url: str, **kwargs: object) -> httpx.Response: ...


class MarkerNode(Protocol):
    """The parts of a pytest item a fixture reads: its markers, and its name."""

    @property
    def name(self) -> str: ...

    def get_closest_marker(self, name: str) -> object | None: ...


class MarkerRequest(Protocol):
    """A `FixtureRequest` narrowed to the item lookup, which its stubs leave untyped."""

    @property
    def node(self) -> MarkerNode: ...


type FreePort = Callable[[], int]
type MetricCall = tuple[str, float, dict[str, str]]
type EventCall = tuple[str, dict[str, object]]


class MetricRecorder(Protocol):
    """Callable metric sink used by observability tests."""

    def __call__(
        self,
        name: str,
        value: float,
        attributes: dict[str, str] | None = None,
    ) -> None: ...


class EventRecorder(Protocol):
    """Callable event sink used by structured-event tests."""

    def __call__(self, event_name: str, **kwargs: object) -> None: ...


def metric_recorder(
    calls: list[MetricCall], *, validate: bool = True
) -> MetricRecorder:
    """Create a typed metric sink that appends calls to ``calls``.

    Validating by default, because a sink that records anything it is handed
    makes the assertions written against it weaker than the code they cover:
    `record_metric` fails closed, so a test could assert an observation the
    manifest would silently discard and stay green over the whole life of the
    bug. `assert_observation_survives` applies the real rules first, which is
    what extends manifest coverage to the two thirds of label bindings that are
    expressions rather than literals.

    Pass ``validate=False`` only where the discard itself is under test.
    """

    def record(
        name: str,
        value: float,
        attributes: dict[str, str] | None = None,
    ) -> None:
        if validate:
            from tests.utils.manifest_contract import assert_observation_survives

            assert_observation_survives(name, attributes)
        calls.append((name, value, attributes or {}))

    return record


def event_recorder(calls: list[EventCall]) -> EventRecorder:
    """Create a typed event sink that appends calls to ``calls``."""

    def record(event_name: str, **kwargs: object) -> None:
        calls.append((event_name, kwargs))

    return record


class PointerDispatcher(Protocol):
    """A Playwright locator narrowed to the one call its stubs leave untyped.

    `Locator.dispatch_event` takes a bare `Dict`, so every dispatch through it
    is a partially unknown call. Browser tests press the shipped control with
    real pointer events, and this is the contract they press it through.
    """

    def dispatch_event(
        self,
        event_type: str,
        event_init: dict[str, object],
        *,
        timeout: float | None = None,
    ) -> None: ...


class CdpCommands(Protocol):
    """The CDP surface a browser test drives, typed the way it is used.

    Playwright types `CDPSession.send` with bare `Dict`s in both directions, so
    a command and its result are both unknown without this.
    """

    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...


class WaitUntil(Protocol):
    """Polling fixture contract."""

    def __call__(self, predicate: Callable[[], bool], timeout: float = 3.0) -> None: ...
