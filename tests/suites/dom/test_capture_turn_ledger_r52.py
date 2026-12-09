from pathlib import Path

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness

_REPLAYS = Path(__file__).with_name("capture_turn_ledger_r52_replays.js").read_text()


@pytest.mark.parametrize(
    ("replay", "producer"),
    [
        (replay, producer)
        for replay in (
            "composer",
            "deadline-cancel",
            "deadline-release",
            "contested-only",
            "reverse-composer",
            "independent-losses-cap",
            "successor-deadline",
        )
        for producer in ("processor", "worklet")
    ]
    + [
        (replay, "worklet")
        for replay in (
            "backdated-composer",
            "late-120-quiet",
            "stopped-eof",
            "stopped-suspend",
            "stopped-hide-quiet",
            "stopped-covered",
            "stopped-covered-plus-one-quantum",
        )
    ]
    + [
        (replay, producer)
        for replay in ("late-20-quiet", "late-20-sound")
        for producer in ("processor", "worklet")
    ]
    + [
        (replay, "processor")
        for replay in (
            "counter-edge",
            "counter-paced",
            "counter-partial",
            "counter-matched",
        )
    ],
)
def test_overlapping_holds_keep_their_audio(
    static_page: Page, producer: str, replay: str
) -> None:
    static_page.evaluate(
        """async ({replays, name, producer}) => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replays + ')')(TurnLedger, name, producer);
        }""",
        {"replays": _REPLAYS, "name": replay, "producer": producer},
    )


def test_a_refused_capture_reports_failure(app: AppHarness) -> None:
    notice = app.page.locator("[data-voice-capture-failed]")
    assert notice.count() == 0
    app.page.evaluate("() => applyCaptureEffect({type: 'refused', id: 'refused-A'})")
    assert notice.count() == 1
    assert notice.inner_text().strip()


def test_discard_sends_a_card_release_to_the_ledger(
    static_page: Page
) -> None:
    lifecycle = (
        Path(__file__).with_name("capture_turn_ledger_unknown_assignment_cases.js").read_text()
    )
    result = static_page.evaluate(
        """async ({lifecycle}) => {
          const ledgerModule = await import('/capture-v62/turn-ledger.js');
          const {CaptureRuntime} = await import('/capture-v62/capture-runtime.js');
          const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
          const released = [];
          class Runtime extends CaptureRuntime {
            graph(options) {
              const post = options.worker.postMessage.bind(options.worker);
              options.worker.postMessage = event => {
                if (event.type === "release-card") released.push(event.id);
                post(event);
              };
              return super.graph(options);
            }
          }
          const out = await (0, eval)(lifecycle).discard({
            TurnLedger: ledgerModule.TurnLedger, CaptureRuntime: Runtime, RecoveryStore,
          });
          return {...out, released};
        }""",
        {"lifecycle": lifecycle},
    )
    assert result["released"] == [f"A{i}" for i in range(8)], result
    assert result["discarded"] == 8, result
    assert result["ninth"].count("sealed") == 1, result
    assert result["exact"], result



def test_unknown_assignment_cards_do_not_exhaust_later_capture(static_page: Page) -> None:
    source = Path(__file__).with_name("capture_turn_ledger_unknown_assignment_cases.js").read_text()
    result = static_page.evaluate("""async source => {
      const ledgerModule=await import('/capture-v62/turn-ledger.js');
      return (0,eval)(source).capacity(ledgerModule.TurnLedger);
    }""", source)
    assert result["cards"] == 8, result
    assert result["ninth"].count("sealed") == 1, result
    assert result["exact"], result


def test_sending_a_card_releases_its_ledger_rows(static_page: Page) -> None:
    result = static_page.evaluate(
        """async () => {
          const {CaptureRuntime} = await import('/capture-v62/capture-runtime.js');
          const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
          const store = new RecoveryStore();
          const messages = [], sent = [];
          const listeners = new Set();
          const worker = {
            addEventListener(type, callback) { if (type === "message") listeners.add(callback); },
            removeEventListener(type, callback) { listeners.delete(callback); },
            postMessage(event) { messages.push(event); },
            terminate() {},
          };
          let completed;
          const completion = new Promise(resolve => { completed = resolve; });
          const runtime = new CaptureRuntime({
            store, route: () => ({owner: "O", session: "S"}), legacy: Promise.resolve([]),
            onEffect(effect) { if (effect.type === "completed-end") completed(); },
          });
          try {
            await runtime.ready;
            runtime.graph({worker, admit: () => true, requestFrame() {}});
            const post = effect => {
              for (const listener of listeners) listener({data: {type: "effect", effect}});
            };
            post({type: "ready"});
            post({type: "overlap", id: "A", ids: ["A", "B"], owner: "O", session: "S", rate: 16000, merge: true,
              parts: [{first: 0, end: 3, candidates: ["A", "B"], pcm: Int16Array.of(1, 2, 3)}]});
            await store.flush();
            const selection = await store.prepareCombined("A");
            runtime.setPeer({lease: "L", owner: "O", session: "S",
              channel: {readyState: "open", bufferedAmount: 0, send(value) { sent.push(JSON.parse(value)); }}});
            const queued = await runtime.sendRecovery(selection);
            await Promise.race([completion, new Promise((_, reject) => setTimeout(() => reject(Error("send stalled")), 3000))]);
            return {queued, phases: sent.map(m => m.phase),
              released: messages.filter(m => m.type === "release-card").map(m => m.id)};
          } finally {
            runtime.close();
            store.close();
          }
        }"""
    )
    assert result == {
        "queued": True,
        "phases": ["begin", "chunk", "end"],
        "released": ["A"],
    }, result
