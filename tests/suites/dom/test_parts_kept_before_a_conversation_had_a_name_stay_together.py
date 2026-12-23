"""A hands-free message spoken offline in a brand-new conversation, sent by a later page.

The page cut it into parts and closed before the conversation had a name. The next open
used to send each part to a conversation of its own, so each got its own reply. The page
posts to the real endpoint over a real store.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.server import app as app_module

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("clean_app_singletons")]

OWNER = "0b9f6c1e-6d0f-4c55-9a53-0f3f4a1c7d21"
PARTS = ["part-one", "part-two", "part-three"]

_SEED = """async ({owner, parts}) => {
  const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
  const database = await openRecoveryDatabase();
  await new Promise((resolve, reject) => {
    const tx = database.transaction('records', 'readwrite');
    parts.forEach((id, index) => {
      const pcm = new Int16Array(16000).map((_, i) => Math.round(8000 * Math.sin(i / (7 + index))));
      tx.objectStore('records').put({
        id, ids: [id], owner, session: null, createdAt: Date.now() - 60_000 + index * 3000,
        draftPcmVersion: 1, captureMode: 'hands_free',
        effect: {type: 'draft', id, owner, session: null, first: 0, end: pcm.length,
          disposition: 'unsent-incomplete', granted: true, rate: 16000, reason: 'deadline', pcm},
      });
    });
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
  database.close();
}"""


def test_the_parts_reach_one_conversation_in_spoken_order(app: AppHarness, data_dir: Path) -> None:
    posted: list[str] = []
    with closing(TestClient(app_module.app)) as raw_client:
        client = cast(HttpTestClient, raw_client)

        def answer(route: Route) -> None:
            parts = urlsplit(route.request.url)
            response = client.request(
                "POST", f"{parts.path}?{parts.query}", content=route.request.post_data_buffer,
                headers={"content-type": "application/octet-stream"},
            )
            posted.append(parts.path)
            route.fulfill(
                status=response.status_code, body=response.content,
                content_type="application/json",
            )

        app.page.route("**/api/sessions/*/voice-turns/*", answer)
        app.page.evaluate(_SEED, {"owner": OWNER, "parts": PARTS})
        app.reopen()
        for _ in range(100):
            if len(posted) == len(PARTS):
                break
            app.page.wait_for_timeout(100)

    store = MemoryStore(data_dir)
    intakes = [store.voice_intake(part, include_pcm=False) for part in PARTS]
    stored = [intake for intake in intakes if intake is not None]
    assert len(stored) == len(PARTS), posted
    assert len({intake.session_id for intake in stored}) == 1, posted
    assert [intake.session_ordinal for intake in stored] == [1, 2, 3], posted
    assert all(intake.hands_free for intake in stored)
