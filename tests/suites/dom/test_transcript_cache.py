"""A local copy can supply only server-confirmed text on an unlocked, personal phone."""

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SETUP = """() => {
  document.documentElement.classList.add("therapy-covered");
  window.TherapyAccountGate = {accountId:"one", ownerGeneration:"v1", signedIn:true};
  window.calls = [];
  window.issue = "A".repeat(43);
  window.fetch = async (path, init) => {
    calls.push([path, init.cache]);
    return Response.json({account_id:"one", owner_generation:"v1", key:issue});
  };
  window.detail = id => ({session:{id}, owner_generation:"v1", tail_digest:id.repeat(64),
    turns:Array.from({length:40}, (_,i) => ({id:i,session_id:id, role:"user",text:"private "+i,
      audio_url:"never", display_token:"never"}))});
  window.readSessionTail = async id => { calls.push(id); return detail(id); };
  window.cover = yes => {
    document.documentElement.classList.toggle("therapy-covered", yes);
    document.dispatchEvent(new Event(yes ? "therapy:covered" : "therapy:uncovered"));
  };
  window.readCache = () => new Promise((resolve,reject) => {
    const open = indexedDB.open("therapy-transcript-cache");
    open.onsuccess = () => {
      const db = open.result;
      const req = db.transaction("view").objectStore("view").get("encrypted");
      req.onsuccess = () => { db.close(); resolve(req.result || null); };
    };
    open.onerror = reject;
  });
}"""


def _start(page: Page) -> None:
    page.evaluate(_SETUP)
    page.add_script_tag(url="/ui/transcript-cache.js")


def test_only_three_encrypted_server_matched_tails_survive_reload(static_page: Page) -> None:
    page = static_page
    page.evaluate("localStorage.setItem('transcript:legacy','private')")
    _start(page)
    assert page.evaluate("Object.keys(localStorage)") == []
    assert page.evaluate("calls") == []
    page.evaluate("""async () => {
      cover(false);
      await TranscriptCache.remember(detail("d"));
      await TranscriptCache.remember(detail("a"));
      await TranscriptCache.warm(["b","c","d"], "a");
    }""")
    assert page.evaluate("calls") == [["/api/auth/transcript-cache", "no-store"], "b", "c"]
    assert page.evaluate("""async () => {
      const row = await readCache();
      return row.data instanceof ArrayBuffer && row.data.byteLength < 451*1024
        && !new TextDecoder().decode(row.data).includes("private")
        && !JSON.stringify(row).includes("private");
    }""")
    page.reload()
    _start(page)
    assert page.evaluate("TranscriptCache.hydrate(detail('a'))") is None
    assert page.evaluate("calls") == []
    page.evaluate("cover(false)")
    page.wait_for_function("async () => (await TranscriptCache.headers())['X-Therapy-Tail'].includes('aaa')")
    for name in "abc":
        rows = page.evaluate("async id => (await TranscriptCache.hydrate(detail(id))).turns", name)
        assert len(rows) == 40
        assert rows[-1] == {"id": 39, "session_id": name, "role": "user", "text": "private 39"}
    assert page.evaluate("TranscriptCache.hydrate(detail('d'))") is None
    assert page.evaluate("TranscriptCache.hydrate({...detail('b'),tail_digest:'a'.repeat(64)})") is None
    assert page.evaluate("TranscriptCache.hydrate({...detail('a'),owner_generation:'v2'})") is None
    page.evaluate("cover(true)")
    assert page.evaluate("TranscriptCache.hydrate(detail('a'))") is None
    page.evaluate("issue=null; cover(false)")
    page.wait_for_function("async () => !(await readCache())")
    assert page.evaluate("TranscriptCache.hydrate(detail('a'))") is None


@pytest.mark.parametrize("event", [
    "therapy:data-reset", "therapy:session-deleted", "therapy:device-sharing", "therapy:account-changed",
])
def test_purge_fences_late_warm_results(static_page: Page, event: str) -> None:
    page = static_page
    _start(page)
    page.evaluate("""async () => {
      cover(false);
      await TranscriptCache.remember(detail("a"));
      window.readSessionTail = () => new Promise(r => { window.release = r; });
      window.delayed = TranscriptCache.warm(["b"], "a");
    }""")
    page.wait_for_function("() => !!window.release")
    page.evaluate("""async event => {
      if (event === "therapy:account-changed") TherapyAccountGate.accountId = "two";
      document.dispatchEvent(new CustomEvent(event,{detail:{shared:true,sessionId:"a"}}));
      release(detail("b"));
      await delayed;
    }""", event)
    page.wait_for_function("async () => !(await readCache())")
    assert page.evaluate("TranscriptCache.hydrate(detail('b'))") is None
    assert page.evaluate("TranscriptCache.hydrate(detail('a'))") is None


def test_preferences_follow_the_account_without_changing_device_language(static_page: Page) -> None:
    page = static_page
    _start(page)
    page.evaluate("""() => {
      localStorage.setItem("uiLanguage", "es");
      AccountPrefs.set("replyLanguage", "pt");
      AccountPrefs.set("archivedSessions", '["old"]');
      TherapyAccountGate.accountId = "two";
      document.dispatchEvent(new Event("therapy:account-changed"));
    }""")
    assert page.evaluate("AccountPrefs.get('replyLanguage')") is None
    assert page.evaluate("AccountPrefs.get('archivedSessions')") is None
    assert page.evaluate("localStorage.getItem('acct:one:archivedSessions')") is None
    assert page.evaluate("localStorage.getItem('uiLanguage')") == "es"


_EARLIER = {"replyLanguage": "pt", "memoryNoteSeen": "1", "archivedSessions": '["old"]'}


@pytest.mark.parametrize("known", ["at_load", "later"])
def test_choices_made_before_accounts_kept_their_own_reach_the_account(
    static_page: Page, known: str,
) -> None:
    page = static_page
    page.evaluate("values => Object.entries(values).forEach(([k, v]) => localStorage.setItem(k, v))", _EARLIER)
    page.evaluate(_SETUP)
    if known == "later":
        page.evaluate("TherapyAccountGate.accountId = undefined")
    page.add_script_tag(url="/ui/transcript-cache.js")
    if known == "later":
        assert page.evaluate("AccountPrefs.get('replyLanguage')") is None
        page.evaluate("""() => {
          TherapyAccountGate.accountId = "one";
          document.dispatchEvent(new Event("therapy:account-changed"));
        }""")
    read = "names => Object.fromEntries(names.map(name => [name, AccountPrefs.get(name)]))"
    assert page.evaluate(read, list(_EARLIER)) == _EARLIER
    assert page.evaluate("name => localStorage.getItem(name)", "replyLanguage") == "pt"

    page.evaluate("AccountPrefs.set('replyLanguage', '')")
    page.reload()
    _start(page)
    assert page.evaluate("AccountPrefs.get('replyLanguage')") == ""

    page.evaluate("""() => document.dispatchEvent(
      new CustomEvent("therapy:signed-out", {detail: {accountId: "one"}}))""")
    page.evaluate("""() => {
      TherapyAccountGate.accountId = "two";
      document.dispatchEvent(new Event("therapy:account-changed"));
    }""")
    assert page.evaluate(read, list(_EARLIER)) == dict.fromkeys(_EARLIER)


def test_choices_survive_a_reload_while_accounts_are_off(static_page: Page) -> None:
    page = static_page
    page.evaluate("localStorage.setItem('replyLanguage', 'pt')")
    page.evaluate(_SETUP)
    page.evaluate("TherapyAccountGate.accountId = null")
    page.add_script_tag(url="/ui/transcript-cache.js")
    assert page.evaluate("AccountPrefs.get('replyLanguage')") == "pt"


def test_browsing_an_older_thread_never_evicts_the_latest_two(static_page: Page) -> None:
    page = static_page
    _start(page)
    page.evaluate("""async () => {
      cover(false);
      await TranscriptCache.remember(detail("a"));
      await TranscriptCache.warm(["b","c"], "a");
      await TranscriptCache.remember(detail("d"));
      await TranscriptCache.remember(detail("e"));
    }""")
    for name in "abc":
        assert page.evaluate("id => !!TranscriptCache.hydrate(detail(id))", name)
    assert page.evaluate("TranscriptCache.hydrate(detail('e'))") is None


def test_over_budget_or_wrong_key_cannot_supply_cached_text(static_page: Page) -> None:
    page = static_page
    _start(page)
    page.evaluate("""async () => {
      cover(false);
      const huge = detail("a");
      huge.turns[0].text = "é".repeat(80000);
      await TranscriptCache.remember(huge);
      const long = detail("b");
      long.turns.push(long.turns[0]);
      await TranscriptCache.remember(long);
      await TranscriptCache.remember(detail("c"));
    }""")
    assert page.evaluate("TranscriptCache.headers()['X-Therapy-Tail']") == "c" * 64
    page.evaluate("cover(true); issue='B'.repeat(42)+'A'; cover(false)")
    page.wait_for_function("async () => !(await readCache())")
    assert page.evaluate("TranscriptCache.hydrate(detail('c'))") is None
