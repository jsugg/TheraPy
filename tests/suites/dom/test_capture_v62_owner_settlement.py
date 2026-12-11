"""Cancellation while the first ownership request is pending stays durable."""

from uuid import uuid4

import pytest
from playwright.sync_api import Page

from tests.suites.dom.test_capture_v62_live_owner import (
    _OPEN,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


def test_cancel_during_first_checkpoint_fences_later_publication(
    static_page: Page,
) -> None:
    static_page.evaluate(_OPEN, f"own1-{uuid4().hex}")
    assert static_page.evaluate("""async () => {
      const pending = store.checkpoint(checkpoint);
      store.discard('a');
      await store.flush();
      await pending;
      return {discarded:store.wasDiscarded('a'),publication:await store.stagePublication(intent)};
    }""") == {"discarded": True, "publication": None}
