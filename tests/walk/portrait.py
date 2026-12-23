# ruff: noqa
# type: ignore
"""portrait.py <engine>: talk in the full-screen portrait with a real server, on a phone and a laptop width."""
import json
import sys
import time
import traceback

from pw import *
from sound import compare, load

eng = sys.argv[1]
t0 = time.time()
RESULTS = []
STATE = """()=>({view:!document.querySelector('#focus-mode').hidden,handsFree:document.querySelector('#hands-free').getAttribute('aria-pressed'),
mic:micTrack?[micTrack.readyState,micTrack.enabled]:null,says:document.querySelector('#focus-presence').textContent,hint:document.querySelector('#focus-hint').checkVisibility(),
warning:document.querySelector('#microphone-notice').classList.contains('sr-only')?null:document.querySelector('#microphone-notice').innerText.replace(/\\s+/g,' '),
focus:document.activeElement.id||document.activeElement.tagName,kind:captureGraph?.kind??null,asks:window.__asks.length})"""


def say(*a):
    print(f"[{time.time() - t0:6.1f}]", *a, flush=True)


def look(p):
    return json.dumps(p.evaluate(STATE), ensure_ascii=False)


def rows(p):
    return p.evaluate("""()=>[...document.querySelectorAll('#chat .msg')].map(e=>(e.classList.contains('user')?'ME ':'IT ')+(e.innerText||'').replace(/\\n+/g,' | ').slice(0,70))""")


def held():
    return set((state() / "held").glob("*.wav"))


def sound(before):
    found = [compare(*load(SPEECH), *load(f)) for f in held() - before]
    return [{k: r[k] for k in ("worst", "bad", "jumps", "recorded_s", "reference_s", "longest_dead_ms")} for r in found]


def open_view(p):
    box = p.locator("#avatar-frame").bounding_box()
    p.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    p.locator("#focus-mode").wait_for()


def listening(p):
    p.wait_for_function("()=>micTrack?.readyState==='live'&&micTrack.enabled&&document.querySelector('#focus-avatar-frame').dataset.presence==='listening'", timeout=30000)
    p.wait_for_timeout(700)


def answered(p, n):
    p.wait_for_function("n=>document.querySelectorAll('#chat .msg.assistant').length>n", arg=n, timeout=45000)


def quiet(p):
    p.wait_for_function("()=>document.querySelector('#presence').dataset.presence==='listening'", timeout=45000)
    p.wait_for_timeout(800)


def replies(p):
    return p.locator("#chat .msg.assistant").count()


def person(b, size, tag):
    c = context(b, size=size)
    p = watch(c.new_page())
    sign_up(p, invite(), f"portrait{eng}{tag}{size[0]}@example.test")
    p.locator("#therapy-lock-offer-later").click(timeout=30000)
    p.locator("#avatar-frame").wait_for()
    p.wait_for_timeout(1500)
    return c, p


def case(name, size, b, run):
    c, p = person(b, size, name)
    try:
        out = run(p)
        RESULTS.append((name, size[0], "OK"))
        say("OK  ", name, size, json.dumps(out, ensure_ascii=False))
    except Exception as error:
        RESULTS.append((name, size[0], "FAIL"))
        say("FAIL", name, size, str(error)[:300], look(p), rows(p)[-4:])
        traceback.print_exc()
        shot(p, f"{eng}/fail-{name}-{size[0]}")
    for line in p.log:
        if "preload" not in line and "candidate" not in line and "disconnect" not in line:
            print("      ", line[:220])
    c.close()
    time.sleep(6)


def talk(p):
    size = p.viewport_size["width"]
    out = {"before": look(p)}
    open_view(p)
    listening(p)
    out["open"] = look(p)
    shot(p, f"{eng}/{size}-1-open")
    before = held()
    p.evaluate("()=>window.__speak()")
    answered(p, 0)
    shot(p, f"{eng}/{size}-2-answered")
    quiet(p)
    out["first"] = [rows(p)[-2:], sound(before)]
    n, before = replies(p), held()
    p.evaluate("()=>window.__speak()")
    answered(p, n)
    quiet(p)
    out["second"] = [rows(p)[-2:], sound(before)]
    p.locator("#focus-exit").click()
    p.wait_for_timeout(1500)
    out["closed"] = look(p)
    shot(p, f"{eng}/{size}-3-closed")
    count = p.locator("#chat .msg").count()
    p.evaluate("()=>window.__speak()")
    p.wait_for_timeout(7000)
    out["said after closing"] = p.locator("#chat .msg").count() - count
    state_now = p.evaluate(STATE)
    assert len(rows(p)) == 4 and out["said after closing"] == 0, rows(p)
    assert state_now["handsFree"] == "false" and not (state_now["mic"] and state_now["mic"][1]), state_now
    for _, found in (out["first"], out["second"]):
        assert len(found) == 1 and found[0]["worst"] > 0.9 and not found[0]["bad"] and not found[0]["jumps"], found
    return out


def closing(p, how):
    open_view(p)
    listening(p)
    before = held()
    p.evaluate("()=>window.__speak()")
    p.wait_for_timeout(1300)
    p.keyboard.press("Escape") if how == "Escape" else p.locator("#focus-exit").click()
    out = {"closed while speaking": look(p)}
    answered(p, 0)
    quiet(p)
    p.wait_for_timeout(1000)
    out |= {"rows": rows(p), "sound": sound(before), "after": look(p)}
    now = p.evaluate(STATE)
    assert len(rows(p)) == 2 and now["handsFree"] == "false" and not now["mic"][1], (rows(p), now)
    assert len(out["sound"]) == 1 and out["sound"][0]["worst"] > 0.9 and not out["sound"][0]["bad"], out["sound"]
    return out


def stays_on(p):
    p.locator("#hands-free").click()
    open_view(p)
    listening(p)
    p.keyboard.press("Escape")
    p.wait_for_timeout(500)
    out = {"closed": look(p)}
    p.evaluate("()=>window.__speak()")
    answered(p, 0)
    out["rows"] = rows(p)
    assert p.evaluate(STATE)["handsFree"] == "true"
    return out


def refused(p, name):
    size = p.viewport_size["width"]
    p.evaluate("name=>{window.__micError=name}", name)
    open_view(p)
    p.wait_for_function("()=>!document.querySelector('#microphone-notice').classList.contains('sr-only')", timeout=20000)
    p.wait_for_timeout(1500)
    out = {"refused": look(p)}
    shot(p, f"{eng}/{size}-4-{name}")
    now = p.evaluate(STATE)
    assert now["warning"] and not now["hint"] and now["handsFree"] == "false", now
    if name == "NotAllowedError":
        p.locator("#focus-exit").click()
        p.wait_for_timeout(500)
        out["closed"] = look(p)
        shot(p, f"{eng}/{size}-5-{name}-closed")
        p.evaluate("()=>{window.__micError=null}")
        if not p.locator("#avatar-frame").is_visible():
            return out
        open_view(p)
    else:
        p.evaluate("()=>{window.__micError=null}")
        p.locator("#microphone-retry").click()
    listening(p)
    out["allowed"] = look(p)
    p.evaluate("()=>window.__speak()")
    answered(p, 0)
    out["rows"] = rows(p)
    return out


with browser(eng) as b:
    for size in ((390, 844), (1366, 633)):
        case("talk", size, b, talk)
        case("closing", size, b, lambda p: closing(p, "Escape" if size[0] > 1000 else "button"))
        case("NotAllowedError", size, b, lambda p: refused(p, "NotAllowedError"))
        case("NotFoundError", size, b, lambda p: refused(p, "NotFoundError"))
    case("stays-on", (1366, 633), b, stays_on)
say(RESULTS)
sys.exit(any(r[2] != "OK" for r in RESULTS))
