"""A second page cannot take a live recording's durable checkpoint."""

from __future__ import annotations

import json
from typing import Any, Protocol, cast
from uuid import uuid4

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_OPEN = """async name => {
  const {RecoveryStore,openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
  window.openStore = () => new RecoveryStore({open:()=>openRecoveryDatabase(name),newId:()=> 'retry-a'});
  window.store = openStore();
  await store.ready;
  window.checkpoint = {type:'checkpoint',id:'a',epoch:'epoch',owner:'owner',session:'conversation',
    rate:16000,revision:1,pressUs:20,releaseUs:null,nativeReleaseUs:null,granted:true,
    raw:{first:90,end:94,pcm:Int16Array.of(-1,-2,-3,-4)},safe:{first:91,end:93}};
  window.intent = {id:'a',owner:'owner',session:'conversation',ordinal:1,rate:16000,revision:2,
    pcm:Int16Array.of(-1,-2,-3,-4)};
}"""


_SENDABLE = """() => store.items().some(({record}) => record.id === 'a' && record.effect.canSend)"""


def _hold_original(page: Page, name: str) -> None:
    page.evaluate(
        """name => new Promise(resolve => {
      const released = new Promise(done => {window.releaseOwner = done;});
      window.ownerLock = navigator.locks.request(`capture-v62:${name}:turn:a`, async () => {
        resolve();await released;
      });
    })""",
        name,
    )


def _release_original(page: Page) -> None:
    page.evaluate("async () => {releaseOwner();await ownerLock;}")


def _second(first: Page, name: str) -> Page:
    second = first.context.new_page()
    second.goto(first.url)
    second.evaluate(_OPEN, name)
    return second


def _owner(first: Page) -> str:
    name = f"own1-{uuid4().hex}"
    first.evaluate(_OPEN, name)
    assert first.evaluate("() => store.checkpoint(checkpoint)") is True
    return name


def _settle(page: Page) -> object:
    return page.evaluate("""async () => {
      const staged = await store.stagePublication(intent);
      if (!staged) return null;
      const attempted = await store.markPublicationAttempted('a',staged.revision,staged.digest);
      const accepted = await store.acceptPublication(staged);
      return {pcm:Array.from(staged.pcm),attempted,accepted,remaining:(await store.publications()).length};
    }""")


def test_second_page_does_not_offer_or_pin_a_live_checkpoint(static_page: Page) -> None:
    second = _second(static_page, _owner(static_page))
    assert second.evaluate("() => store.items().length") == 0
    assert second.evaluate("() => store.prepareRetry('a')") is None
    assert second.evaluate("() => store.recoverCheckpoint('a')") is None
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }


def test_second_page_discard_cannot_revoke_a_live_checkpoint(static_page: Page) -> None:
    second = _second(static_page, _owner(static_page))
    second.evaluate("async () => {store.discard('a');await store.flush();}")
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }
    assert second.evaluate("() => store.wasDiscarded('a')") is False


def test_stale_recovery_card_cannot_pin_while_an_owner_holds_the_turn(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    second = _second(static_page, name)
    assert second.evaluate(_SENDABLE) is True
    static_page.evaluate(_OPEN, name)
    _hold_original(static_page, name)
    assert second.evaluate("() => store.prepareRetry('a')") is None
    _release_original(static_page)
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }


class _Cdp(Protocol):
    def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, Any]: ...

    def detach(self) -> None: ...


def test_killed_owner_is_recovered_after_second_page_reload(static_page: Page) -> None:
    name = _owner(static_page)
    second = _second(static_page, name)
    browser = static_page.context.browser
    assert browser is not None
    session = cast(_Cdp, browser.new_browser_cdp_session())
    target = cast(_Cdp, static_page.context.new_cdp_session(static_page)).send(
        "Target.getTargetInfo"
    )["targetInfo"]["targetId"]
    attached = session.send(
        "Target.attachToTarget", {"targetId": target, "flatten": False}
    )["sessionId"]
    with static_page.expect_event("crash", timeout=10000):
        session.send(
            "Target.sendMessageToTarget",
            {
                "sessionId": attached,
                "message": json.dumps({"id": 1, "method": "Page.crash"}),
            },
        )
    assert second.evaluate("() => 42") == 42
    second.reload()
    second.evaluate(_OPEN, name)
    assert second.evaluate(_SENDABLE) is True
    assert second.evaluate(
        "async () => Array.from((await store.prepareRetry('a')).pcm)"
    ) == [-2, -3]
    session.detach()


def test_single_page_close_reload_recovery_and_owner_settlement(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    static_page.reload()
    static_page.evaluate(_OPEN, name)
    assert static_page.evaluate(_SENDABLE) is True
    assert static_page.evaluate(
        "async () => Array.from((await store.prepareRetry('a')).pcm)"
    ) == [-2, -3]
    assert _settle(static_page) is None  # Explicit recovery owns this original id now.


def test_missing_web_locks_uses_memory_only_recovery(static_page: Page) -> None:
    static_page.evaluate(
        "() => Object.defineProperty(navigator,'locks',{value:undefined,configurable:true})"
    )
    static_page.evaluate(_OPEN, f"own1-{uuid4().hex}")
    assert static_page.evaluate("() => store.storageState") == "never-opened"
    assert static_page.evaluate("() => store.checkpoint(checkpoint)") is False
    assert static_page.evaluate("""async () => {
      store.retain({type:'draft',id:'local',owner:'owner',session:'conversation',disposition:'unsent-incomplete',
        granted:true,continuity:'unconfirmed',
        rate:16000,pcm:Int16Array.of(-7,-8)});
      const retry = await store.prepareRetry('local');
      return {memoryOnly:retry.memoryOnly,pcm:Array.from(retry.pcm)};
    }""") == {"memoryOnly": True, "pcm": [-7, -8]}


def test_stale_card_discard_cannot_revoke_a_newly_live_owner(static_page: Page) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    second = _second(static_page, name)
    assert second.evaluate("() => store.items().map(({record}) => record.id)") == ["a"]
    static_page.evaluate(_OPEN, name)
    _hold_original(static_page, name)
    second.evaluate("async () => {store.discard('a');await store.flush();}")
    _release_original(static_page)
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }
    assert second.evaluate("() => store.wasDiscarded('a')") is False


def test_owner_settles_while_second_page_is_open_and_releases_its_lock(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    second = _second(static_page, name)
    assert (
        static_page.evaluate(
            "async name => (await navigator.locks.query()).held.filter(lock=>lock.name.includes(name+':turn:')).length",
            name,
        )
        == 1
    )
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }
    assert (
        static_page.evaluate(
            "async name => (await navigator.locks.query()).held.filter(lock=>lock.name.includes(name+':turn:')).length",
            name,
        )
        == 0
    )
    second.reload()
    second.evaluate(_OPEN, name)
    assert second.evaluate("() => store.items().length") == 0


def test_rejected_web_locks_uses_memory_only_recovery(static_page: Page) -> None:
    static_page.evaluate(
        "() => Object.defineProperty(navigator,'locks',{value:{request(){throw Error('denied')}},configurable:true})"
    )
    static_page.evaluate(_OPEN, f"own1-{uuid4().hex}")
    assert static_page.evaluate("() => store.storageState") == "never-opened"
    assert static_page.evaluate("() => store.checkpoint(checkpoint)") is False


def test_owner_acquired_after_retry_read_still_fences_the_pin_transaction(
    static_page: Page,
) -> None:
    name = _owner(static_page)
    static_page.evaluate("() => store.close()")
    second = _second(static_page, name)
    static_page.evaluate(_OPEN, name)
    second.evaluate("""() => {
      const digest = crypto.subtle.digest.bind(crypto.subtle);
      crypto.subtle.digest = (...args) => {
        const computed = digest(...args);
        window.digestStarted = true;
        return new Promise(resolve => {window.resumeDigest = () => computed.then(resolve);});
      };
      window.selection = store.prepareRetry('a');
    }""")
    second.wait_for_function("() => window.digestStarted === true")
    _hold_original(static_page, name)
    assert second.evaluate("async () => {resumeDigest();return selection;}") is None
    _release_original(static_page)
    assert _settle(static_page) == {
        "pcm": [-1, -2, -3, -4],
        "attempted": True,
        "accepted": True,
        "remaining": 0,
    }
