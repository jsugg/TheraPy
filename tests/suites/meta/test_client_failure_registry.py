"""Check both clients before the browser shards start."""

from tests.suites.dom.test_no_failure_is_told_on_the_way import (
    assert_client_failure_registry,
)


def test_client_failure_registry() -> None:
    assert_client_failure_registry()
