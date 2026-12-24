"""Recovery ownership ends when storage or a pending write can no longer settle it."""

from uuid import uuid4

import pytest
from playwright.sync_api import Page

from tests.suites.dom.test_capture_v62_live_owner import (
    _OPEN,  # pyright: ignore[reportPrivateUsage]
    _SENDABLE,  # pyright: ignore[reportPrivateUsage]
    _owner,  # pyright: ignore[reportPrivateUsage]
    _second,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


def _open_with_database(page: Page, name: str) -> None:
    page.evaluate(_OPEN, name)
    page.evaluate(
        """async name => {
      store.close();
      const {RecoveryStore,openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      window.store = new RecoveryStore({open:async () => {
        window.database = await openRecoveryDatabase(name);
        return database;
      },newId:()=> 'retry-a'});
      await store.ready;
    }""",
        name,
    )


def _held(page: Page, name: str) -> int:
    return page.evaluate(
        "async name => (await navigator.locks.query()).held.filter(lock=>lock.name.includes(name+':turn:')).length",
        name,
    )


def test_database_loss_releases_owner_and_allows_another_page_to_recover(
    static_page: Page,
) -> None:
    name = f"own1-{uuid4().hex}"
    _open_with_database(static_page, name)
    assert static_page.evaluate("() => store.checkpoint(checkpoint)") is True
    assert _held(static_page, name) == 1
    static_page.evaluate("() => database.onclose()")
    assert static_page.evaluate("() => store.storageState") == "lost"
    second = _second(static_page, name)
    assert second.evaluate(_SENDABLE) is True
    assert second.evaluate(
        "async () => Array.from((await store.prepareRetry('a')).pcm)"
    ) == [-2, -3]
    assert _held(static_page, name) == 0


def test_close_during_checkpoint_adoption_closes_the_unadopted_database(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    assert static_page.evaluate(
        """async name => {
      const {RecoveryStore,openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
      const db = await openRecoveryDatabase(name);
      const close = db.close.bind(db);
      let closes = 0;
      db.close = () => {closes++;close();};
      const request = navigator.locks.request.bind(navigator.locks);
      let recovering;
      navigator.locks.request = (name, options, callback) => {
        if (name.endsWith(':turn:a')) recovering.close();
        return request(name, options, callback);
      };
      try {
        recovering = new RecoveryStore({open:()=>Promise.resolve(db)});
        const ready = await recovering.ready;
        return {ready,closes,durable:recovering.storageState === 'durable'};
      } finally {navigator.locks.request = request;recovering?.close();}
    }""",
        name,
    ) == {"ready": False, "closes": 1, "durable": False}


@pytest.mark.parametrize("operation", ["checkpoint", "publication"])
@pytest.mark.parametrize("failure", ["revoked", "abort"])
def test_a_failed_first_write_releases_its_new_owner_lock(
    static_page: Page,
    operation: str,
    failure: str,
) -> None:
    name = f"own1-{uuid4().hex}"
    _open_with_database(static_page, name)
    result = static_page.evaluate(
        """async ({operation,failure}) => {
      if (failure === 'revoked') await new Promise((resolve,reject) => {
        const tx = database.transaction('revocations','readwrite');
        tx.objectStore('revocations').put({id:'a'});
        tx.oncomplete = resolve;tx.onabort = () => reject(tx.error);
      });
      const transaction = database.transaction.bind(database);
      let aborted = false;
      database.transaction = (...args) => {
        const tx = transaction(...args);
        if (failure === 'abort' && args[1] === 'readwrite' && !aborted) {
          aborted = true;tx.abort();
        }
        return tx;
      };
      try {
        const saved = operation === 'checkpoint' ? await store.checkpoint(checkpoint) : await store.stagePublication(intent);
        return {saved,aborted};
      } finally {database.transaction = transaction;}
    }""",
        {"operation": operation, "failure": failure},
    )
    assert result == {
        "saved": False if operation == "checkpoint" else None,
        "aborted": failure == "abort",
    }
    assert _held(static_page, name) == 0


@pytest.mark.parametrize("operation", ["checkpoint", "publication"])
def test_a_failed_later_write_keeps_the_existing_live_owner(
    static_page: Page,
    operation: str,
) -> None:
    name = _owner(static_page)
    result = static_page.evaluate(
        "async operation => operation === 'checkpoint' ? store.checkpoint(checkpoint) : store.stagePublication({...intent,recoveryId:'missing'})",
        operation,
    )
    assert result is (False if operation == "checkpoint" else None)
    second = _second(static_page, name)
    assert second.evaluate("() => store.items().length") == 0
    assert _held(static_page, name) == 1


def test_a_revoked_retained_draft_releases_its_original_owner(
    static_page: Page,
) -> None:
    name = f"own1-{uuid4().hex}"
    _open_with_database(static_page, name)
    assert static_page.evaluate("() => store.checkpoint(checkpoint)") is True
    static_page.evaluate("""async () => {
      await new Promise((resolve,reject) => {
        const tx = database.transaction('revocations','readwrite');
        tx.objectStore('revocations').put({id:'a'});
        tx.oncomplete = resolve;tx.onabort = () => reject(tx.error);
      });
      store.retain({type:'draft',id:'a',owner:'owner',session:'conversation',rate:16000,
        disposition:'unsent-incomplete',pcm:Int16Array.of(-1,-2),granted:true});
      await store.flush();
    }""")
    assert static_page.evaluate("() => store.wasDiscarded('a')") is True
    assert _held(static_page, name) == 0


def test_discarding_an_unattempted_retry_releases_its_publication_owner(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    static_page.evaluate(_OPEN, name)
    assert (
        static_page.evaluate("""async () => {
      const retry = await store.prepareRetry('a');
      return Boolean(await store.stagePublication({...retry,id:retry.turnId,ordinal:1,revision:0}));
    }""")
        is True
    )
    assert _held(static_page, name) == 1
    static_page.evaluate("async () => {store.discard('a');await store.flush();}")
    assert static_page.evaluate(
        "async () => [store.items().length,(await store.publications()).length]"
    ) == [0, 0]
    assert _held(static_page, name) == 0


def test_reload_without_close_recovers_the_original_checkpoint(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    assert _held(static_page, name) == 1
    static_page.reload()
    static_page.evaluate(_OPEN, name)
    assert static_page.evaluate(_SENDABLE) is True
    assert static_page.evaluate(
        "async () => Array.from((await store.prepareRetry('a')).pcm)"
    ) == [-2, -3]


def test_an_aborted_first_write_keeps_a_concurrent_successful_checkpoint_owned(
    static_page: Page,
) -> None:
    name = f"own1-{uuid4().hex}"
    _open_with_database(static_page, name)
    assert static_page.evaluate("""async () => {
      const transaction = database.transaction.bind(database);
      let aborted = false;
      database.transaction = (...args) => {
        const tx = transaction(...args);
        if (args[1] === 'readwrite' && !aborted) {aborted = true;tx.abort();}
        return tx;
      };
      try {
        return await Promise.all([store.checkpoint(checkpoint),store.checkpoint(checkpoint)]);
      } finally {database.transaction = transaction;}
    }""") == [False, True]
    assert _held(static_page, name) == 1
    second = _second(static_page, name)
    assert second.evaluate("() => store.items().length") == 0
