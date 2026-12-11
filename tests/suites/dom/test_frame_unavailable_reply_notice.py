"""Owner outcome when a still-open mark channel supplies no release reply."""

from pathlib import Path

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wire_turns,
)

pytestmark = pytest.mark.dom


@WORKLET_ONLY
@pytest.mark.parametrize("kind", ["worklet"])
def test_a_missing_release_reply_shows_sending_then_the_unproved_card(
    app: AppHarness,
    kind: str,
) -> None:
    source = (
        Path(__file__).parents[3]
        / "src/therapy/server/static/capture-v62/render-worklet.js"
    ).read_text()
    anchor = "this.port.postMessage(receipt);"
    assert source.count(anchor) == 1

    mark_anchor = "if (data.frameMark?.epoch === this.frameEpoch"
    assert source.count(mark_anchor) == 1
    body = source.replace(mark_anchor,
        "if(data.releaseFrames?.markId)(this.fixtureLostMarks??=new Set()).add(data.releaseFrames.markId);\n      "
        + mark_anchor).replace(anchor,
        "if(this.fixtureLostMarks?.has(markId))this.port.postMessage({type:'fixture-withheld-mark',markId});"
        "else this.port.postMessage(receipt);")
    app.page.add_init_script("""(() => {
      const evidence=window.__missingReleaseReply={withheld:[],errors:0,laterBlocks:0};
      const Node=window.AudioWorkletNode;
      window.AudioWorkletNode=new Proxy(Node,{construct(target,args){
        const node=Reflect.construct(target,args);
        if(args[1]==='capture-render'){
          node.addEventListener('processorerror',()=>evidence.errors++);
          node.port.addEventListener('message',({data})=>{
            if(data.type==='fixture-withheld-mark')evidence.withheld.push(data.markId);
            if(data.type==='render-frame'&&evidence.withheld.length)evidence.laterBlocks++;
          });
        }
        return node;
      }});
    })();""")

    def without_release_reply(route: Route) -> None:
        route.fulfill(
            content_type="application/javascript",
            body=body,
        )

    app.page.context.route("**/capture-v62/render-worklet.js", without_release_reply)
    open_ramp_microphone(app, kind, in_capture_context=True)
    go_live(app, kind)
    hold(app)
    play(app, 8000, 0)
    release(app)
    app.page.wait_for_timeout(200)
    rendering = app.page.evaluate("() => __missingReleaseReply")
    assert len(set(rendering["withheld"])) == 1, rendering
    assert rendering["errors"] == 0, rendering
    assert rendering["laterBlocks"] > 0, rendering
    waiting = app.page.evaluate("""() => ({state:Turn.state,rows:nativeRows.size,
        cards:document.querySelectorAll('[data-voice-unsent]').length,
        caption:document.body.innerText.includes('Ready to listen')})""")
    assert waiting == {"state": "sending", "rows": 1, "cards": 0, "caption": True}
    app.page.wait_for_function("() => nativeRows.size===0", timeout=14_000)
    card = app.page.locator("[data-voice-unsent]")
    assert card.get_by_text(
        "Voice message kept, not sent. Its start or end may be incomplete or uncertain. "
        "Record again, or send what was captured.",
        exact=True,
    ).is_visible()
    assert app.page.get_by_text(
        "Your message didn't reach me.", exact=True
    ).is_visible()
    assert app.page.evaluate("""() => captureRecoveryStore.items().map(
        ({record})=>record.effect.reason)""") == ["frame_mapping_unknown"]
    assert not wire_turns(app)
