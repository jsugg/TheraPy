"""A revoked retry releases the lock held by the page that staged it."""

import pytest
from playwright.sync_api import Page

from tests.suites.dom.test_capture_v62_live_owner import (
    _OPEN,  # pyright: ignore[reportPrivateUsage]
    _owner,  # pyright: ignore[reportPrivateUsage]
    _second,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_owner_release import (
    _held,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.mark.parametrize("settlement", ["attempt", "accept"])
def test_another_pages_discard_releases_the_revoked_retry_owner(
    static_page: Page,
    settlement: str,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    static_page.evaluate(_OPEN, name)
    assert (
        static_page.evaluate("""async () => {
      const retry = await store.prepareRetry('a');
      window.publication = await store.stagePublication({...retry,id:retry.turnId,ordinal:1,revision:0});
      return Boolean(publication);
    }""")
        is True
    )
    assert _held(static_page, name) == 1
    second = _second(static_page, name)
    assert second.evaluate("async () => [store.discard('a'),await store.flush()]") == [
        True,
        True,
    ]
    assert (
        static_page.evaluate(
            """async settlement => settlement === 'attempt'
      ? store.markPublicationAttempted(publication.id,publication.revision,publication.digest)
      : store.acceptPublication(publication)
    """,
            settlement,
        )
        is False
    )
    assert _held(static_page, name) == 0
    assert static_page.evaluate("() => store.publications()") == []
