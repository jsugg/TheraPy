"""Read the persisted voice turns through the storage used by each sender."""

from __future__ import annotations

from typing import cast

from tests.suites.dom.harness import AppHarness
from tests.utils.page_waits import wait_for_async_predicate

READ_STORED_TURNS = """async () => {
    await audioTurnOutboxHydration;
    await Promise.all([...audioTurnStorageOperations.values()]);
    const db = await audioTurnStorageDatabase;
    if (!db) return null;
    const legacy = await new Promise((resolve, reject) => {
        const transaction = db.transaction(AUDIO_TURN_OUTBOX_STORE, "readonly");
        const request = transaction.objectStore(AUDIO_TURN_OUTBOX_STORE).getAll();
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
    const publications = await captureRecoveryStore.publications();
    return publications ? [...legacy, ...publications.map(p => ({...p, turn_id: p.id}))] : null;
}"""


def wait_for_storage_count(app: AppHarness, count: int) -> None:
    """Wait until the recovery store holds exactly the requested turn count."""
    wait_for_async_predicate(
        app.page,
        f"async (want) => (await ({READ_STORED_TURNS})())?.length === want",
        count,
        timeout=3000,
    )


def stored_voice_turns(app: AppHarness) -> list[dict[str, object]]:
    """Read recovery records after the app's own storage work settles."""
    records = app.page.evaluate(READ_STORED_TURNS)
    assert records is not None, "the outbox could not be read"
    return cast("list[dict[str, object]]", records)


