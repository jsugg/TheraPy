"""Attach a real track processor through the candidate shell's versioned entry."""

from pathlib import Path

from tests.suites.dom.harness import ORIGIN, AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone

_INDEX = Path(__file__).parents[3] / "src/therapy/server/static/index.html"


def test_candidate_shell_attaches_the_microphone_to_the_worker_ledger(app: AppHarness) -> None:
    html = _INDEX.read_text()
    html = html.replace('src="/ui/i18n.js"', 'src="/capture-v62/i18n.js"')
    html = html.replace('src="/ui/turn.js"', 'src="/capture-v62/turn.js"')
    for asset in ("/ui/voice-dock.js", "/mic-capture-clock.js"):
        html = html.replace(f'<script src="{asset}"></script>', "")
    html = html.replace(
        '<script src="/app.js"></script>',
        '<script type="module" src="/capture-v62/bootstrap.js"></script>',
    )
    app.page.route(ORIGIN, lambda route: route.fulfill(
        status=200, content_type="text/html", body=html,
    ))
    app.page.add_init_script("""
      window.__captureInputs = [];
      window.Worker = new Proxy(Worker, {
        construct(target, args) {
          const worker = Reflect.construct(target, args);
          const post = worker.postMessage.bind(worker);
          worker.postMessage = (message, transfer) => {
            if (String(args[0]).endsWith('/mic-capture-worker.js')) {
              window.__captureInputs.push([String(args[0]), message.type ?? message.cmd]);
            }
            return post(message, transfer);
          };
          return worker;
        },
      });
    """)
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => window.__captureInputs.some(([path, kind]) =>
          path.endsWith('/capture-v62/mic-capture-worker.js') && kind === 'attach')""",
        timeout=8_000,
    )
