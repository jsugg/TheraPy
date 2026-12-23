"""A silent hold does not survive as a recording through any exit.

Real browser, real v62 app. Lead rulings on the R11 review of the first-sound change: nothing
durable is written while a turn's normalized range is all zero; an interrupted turn whose known
range is all zero ends as `no_sound` with the same notice as a release; an old all-zero checkpoint
found on hydration or retry is discarded, not offered; the outbox never sends an all-zero
payload. Input whose samples are missing is not silence and keeps today's outcome.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_judged_input_had_no_gap,
    go_live,
    hold,
    open_ramp_microphone,
    release,
    wait_for_phase,
)
from tests.suites.dom.test_a_hold_is_live_from_its_first_sound import (
    _STORED,  # pyright: ignore[reportPrivateUsage]
    _live,  # pyright: ignore[reportPrivateUsage]
    _microphone_ran,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_every_begin_is_ended import (
    _hide,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_NO_SOUND = "[data-voice-no-sound]"


@pytest.fixture(params=CAPTURE_KIND_PARAMS)
def producer(request: pytest.FixtureRequest) -> str:
    return cast("str", request.param)


def test_hiding_a_silent_hold_keeps_nothing_and_says_no_sound_reached_the_microphone(
    app: AppHarness, producer: str
) -> None:
    """Observation window: a 2.2 s silent hold (past the 2 s checkpoint), then the page hides.
    Reds when a card or anything in the capture database remains, when the turn counts toward the
    recording limit, or when the no-sound notice does not appear."""
    app.show_debug_notices()
    _live(app, producer, continuous=True)
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, 2.2)
    _hide(app)
    assert_judged_input_had_no_gap(app, producer)
    app.page.locator(_NO_SOUND).wait_for(timeout=8_000)
    assert app.page.locator("[data-voice-unsent]").count() == 0
    assert app.page.evaluate("() => unresolvedAudioTurnCount()") == 0
    assert app.page.evaluate(_STORED) == {
        "kept": 0,
        "records": 0,
        "checkpoints": 0,
        "checkpoint-pcm": 0,
        "publications": 0,
    }


#: One quiet 10 ms block never reaches the audio thread, as when a busy device drops one.
_LOSES_A_QUIET_BLOCK = """
const write = WritableStreamDefaultWriter.prototype.write;
let written = 0;
WritableStreamDefaultWriter.prototype.write = function (frame) {
  if (!(frame instanceof AudioData) || ++written !== 100) return write.call(this, frame);
  frame.close();
  self.postMessage({type: "__lost"});
  return Promise.resolve();
};
"""


@pytest.mark.parametrize("ended", ["released", "hidden"])
def test_a_silent_hold_says_no_sound_although_the_audio_thread_lost_a_block(
    app: AppHarness, ended: str
) -> None:
    """Reddening value: the page says the recording failed, although it still has the lost block and
    knows that it was silent too."""

    def losing(route: Route) -> None:
        path = route.request.url.split("localhost", 1)[-1].removesuffix("?shipped")
        route.fulfill(status=200, content_type="text/javascript",
                      body=f'import "{path}?shipped-whole";\n{_LOSES_A_QUIET_BLOCK}')

    app.page.context.route(lambda url: url.endswith("/mic-capture-worker.js?shipped"), losing)
    app.show_debug_notices()
    _live(app, "mstp", continuous=True)
    app.page.evaluate("""() => captureGraph.worker.addEventListener("message", ({data}) => {
      if (data?.type === "__lost") window.__lost = true;
    })""")
    hold(app)
    wait_for_phase(app, "begin")
    _microphone_ran(app, 2.2)
    assert app.page.evaluate("() => window.__lost") is True
    if ended == "released":
        release(app)
    else:
        _hide(app)
    app.page.locator(_NO_SOUND).wait_for(timeout=8_000)
    assert app.page.locator("[data-voice-unsent]").count() == 0


def _live_on_the_pages_producer(app: AppHarness) -> None:
    """Live on whichever producer the page picked: these nodes read only the store."""
    open_ramp_microphone(app)
    go_live(app, cast("str", app.page.evaluate("() => window.__therapyCaptureKind")))


_CHECKPOINT = """async ({id, sample}) => {
  const pcm = new Int16Array(16000);
  if (sample) pcm[8000] = sample;
  const saved = await captureRecoveryStore.checkpoint({type: 'checkpoint', id, epoch: 'old-page',
    owner: conversationOwnershipToken, session: 'old-session', revision: 1, rate: 16000,
    granted: true, releaseUs: null, nativeReleaseUs: null, pressUs: 0, nativePressUs: null,
    safe: {first: 0, end: 16000}, createdAt: Date.now(), raw: {first: 0, end: 16000, pcm}});
  await captureRecoveryStore.flush();
  return saved;
}"""

_REHYDRATE = """async () => {
  const store = new CaptureV62.RecoveryStore();
  await store.ready;
  try {
    const offered = store.items().map(({record}) => ({id: record.id, canSend: record.effect.canSend ?? null}));
    const retried = {};
    for (const {id} of offered) {
      const intent = await store.prepareRetry(id);
      retried[id] = intent ? Array.prototype.some.call(intent.pcm, x => x !== 0) : null;
    }
    await store.flush();
    return {offered, retried};
  } finally { store.close(); }
}"""


def test_an_old_all_zero_checkpoint_is_discarded_on_hydration(app: AppHarness) -> None:
    """Observation window: two checkpoints an older page left (one all zero, one with a sample),
    then a fresh store hydrates them and tries each. Reds when the all-zero one is offered,
    retryable or still stored, or when the sounded one is lost."""
    _live_on_the_pages_producer(app)
    assert app.page.evaluate(_CHECKPOINT, {"id": "silent-old", "sample": 0}) is True
    assert app.page.evaluate(_CHECKPOINT, {"id": "sounded-old", "sample": 900}) is True
    app.page.evaluate("() => captureRecoveryStore.close()")
    result = app.page.evaluate(_REHYDRATE)
    assert result == {
        "offered": [{"id": "sounded-old", "canSend": True}],
        "retried": {"sounded-old": True},
    }, result
    stored = app.page.evaluate(_STORED)
    assert stored["checkpoints"] == 1, stored


_RETAIN = """({id, type, sample}) => {
  const pcm = new Int16Array(16000);
  if (sample) pcm[8000] = sample;
  const common = {id, owner: conversationOwnershipToken, session: 'kept-session', rate: 16000,
    granted: true, createdAt: Date.now()};
  const effect = type === 'overlap'
    ? {...common, type: 'overlap', ids: [id, id + '-b'], merge: true, audible: [],
       parts: [{first: 0, end: 8000, candidates: [id], pcm: pcm.slice(0, 8000)},
               {first: 8000, end: 16000, candidates: [id + '-b'], pcm: pcm.slice(8000)}]}
    : {...common, type: 'draft', disposition: 'unsent-incomplete', continuity: 'unconfirmed', pcm};
  return captureRecoveryStore.retain(effect);
}"""


def test_the_outbox_never_sends_an_all_zero_payload(app: AppHarness) -> None:
    """Observation window: an all-zero released draft, an all-zero mergeable overlap and a
    sounded released draft, each handed to the outbox. Reds when an all-zero payload is posted
    or left in the store, or when the sounded one is not posted exactly as recorded."""
    _live_on_the_pages_producer(app)
    posted: list[tuple[str, bytes]] = []

    def accept(route: Route, request: Request) -> None:
        posted.append((request.url, request.post_data_buffer or b""))
        route.fulfill(status=202, content_type="application/json", body="{}")

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    for spec in (
        {"id": "zero-draft", "type": "draft", "sample": 0},
        {"id": "zero-overlap", "type": "overlap", "sample": 0},
        {"id": "sounded-draft", "type": "draft", "sample": 900},
    ):
        assert app.page.evaluate(_RETAIN, spec) is True, spec
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=8_000)
    app.page.wait_for_timeout(500)
    sounded = bytearray(16_000 * 2)
    sounded[16_000:16_002] = (900).to_bytes(2, "little", signed=True)
    assert [(url.rsplit("/", 3)[-3:], body) for url, body in posted] == [
        (["kept-session", "voice-turns", "sounded-draft"], bytes(sounded))
    ], [(url, len(body)) for url, body in posted]
