"""The track-processor worker's protocol, driven with synthetic microphone frames.

The page plays 10 ms frames of 16 kHz ramps into ReadableStreams transferred to
the shipped worker, exactly as `app.js` transfers a processor's readable. Source
A carries -1, -2, -3, ...; source B carries -10001, -10002, ...; a frame's
timestamp is its capture time on the epoch clock. The values survive PCM16
exactly, so every delivered sample names the frame it came from.
"""

from __future__ import annotations

from typing import Final, cast

import pytest
from playwright.sync_api import Page, Route

pytestmark = pytest.mark.dom

_WAIT_MS: Final = 8_000
_FRAME: Final = 160
_B_BASE: Final = 10_000

_HARNESS: Final = """(() => {
  const FRAME = 160;
  const epochMs = () => performance.timeOrigin + performance.now();
  const harness = { messages: [], sources: {}, marks: {} };
  const worker = new Worker('/capture-v61/mic-capture-worker.js', { type: 'module' });
  if (!window.__testMissingCaptureClockEvidence) {
    worker.postMessage({cmd:'evidence',lowerUs:0,upperUs:1000});
  }
  worker.onmessage = (event) => harness.messages.push(event.data);
  worker.onerror = (event) => harness.messages.push({ workerError: String(event.message) });
  harness.post = (message) => worker.postMessage(message);
  harness.command = (cmd, run, extra = {}) => worker.postMessage({ cmd, run, at: epochMs(), ...extra });
  // Like a device: frame n is captured over [t0 + 10n, t0 + 10n + 10) ms, its
  // timestamp says so, and it is delivered once captured — in a burst when a
  // tick runs late, never with a gap in the timestamps.
  harness.attach = (id, base) => {
    let controller = null;
    const source = { next: 0, timer: null, t0: epochMs() };
    // A cancelled readable is a released clone: it captures nothing more.
    const readable = new ReadableStream({
      start(value) { controller = value; },
      cancel() { source.pause(); },
    });
    source.push = () => {
      const n = source.next;
      source.next += 1;
      const data = Float32Array.from(
        { length: FRAME }, (_, j) => -(base + 1 + n * FRAME + j) / 32768,
      );
      controller.enqueue(new AudioData({
        format: 'f32-planar', sampleRate: 16000, numberOfFrames: FRAME,
        numberOfChannels: 1, data,
        timestamp: source.stampUs?.[n] ?? Math.round((source.t0 + n * 10) * 1000) + (source.skewUs?.[n] ?? 0),
      }));
    };
    source.tick = () => {
      const captured = Math.floor((epochMs() - source.t0) / 10);
      while (source.next < captured && source.next !== source.pauseAt) source.push();
      if (source.next === source.pauseAt) { source.pauseAt = null; source.pause(); }
    };
    source.play = () => {
      source.t0 = epochMs() - source.next * 10;
      source.timer = setInterval(source.tick, 4);
    };
    source.pause = () => clearInterval(source.timer);
    source.fail = () => controller.error(new Error('the device went away'));
    harness.sources[id] = source;
    worker.postMessage({ cmd: 'attach', source: id, readable }, [readable]);
  };
  harness.mark = (name, id) => { harness.marks[name] = harness.sources[id].next; };
  harness.pcm = (run) => harness.messages
    .filter((message) => message.pcm && message.run === run)
    .flatMap((message) => Array.from(message.pcm));
  harness.done = (run) => harness.messages.filter((message) => message.done && message.run === run);
  harness.terminate = () => {
    for (const source of Object.values(harness.sources)) source.pause();
    worker.terminate();
  };
  window.__worker = harness;
})()"""


def _start_harness(page: Page, *, evidence: bool = True) -> None:
    if not evidence:
        page.evaluate("() => { window.__testMissingCaptureClockEvidence = true; }")
    page.evaluate(_HARNESS)


def _wait_done(page: Page, run: int, count: int = 1) -> None:
    page.wait_for_function(
        "([run, count]) => window.__worker.done(run).length >= count",
        arg=[run, count],
        timeout=_WAIT_MS,
    )


def _ramp_index(sample: int, base: int = 0) -> int:
    """The 1-based ramp position a sample carries."""
    return -sample - base


def _assert_contiguous(samples: list[int], base: int = 0) -> None:
    assert samples, "no samples were delivered"
    first = _ramp_index(samples[0], base)
    expected = [-(base + first + offset) for offset in range(len(samples))]
    assert samples == expected, (
        "the delivered ramp has a hole, a repeat or a foreign sample"
    )


# Every `done` carries the run's tail and the worker's run report (`runReport`):
# what its start boundary saw, how its tail completed, and its source's reads.
_DONE_KEYS: Final = ("done", "run", "source", "stop", "tail", "gaps")
_RUN_REPORT_KEYS: Final = (
    "droppedAtStart",
    "firstRecord",
    "startAt",
    "tailBy",
    "anchored",
    "anchorWindow",
    "sourceFirstTimestampsUs",
    "sourceFirstDurationsUs",
    "sourceSampleRates",
    "readsTotal",
    "readsWaited",
    "stopCommand",
    "cut",
)


def _done_core(done: object) -> dict[str, object]:
    message = cast("dict[str, object]", done)
    assert set(message) == {*_DONE_KEYS, *_RUN_REPORT_KEYS}, message
    return {key: message[key] for key in _DONE_KEYS}


def _done_cores(done: object) -> list[dict[str, object]]:
    return [_done_core(message) for message in cast("list[object]", done)]


def test_a_run_delivers_exact_batches_then_done_after_the_last(
    static_page: Page,
) -> None:
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 30", timeout=_WAIT_MS
    )
    static_page.evaluate(
        "() => { window.__worker.mark('start', 1); window.__worker.command('start', 1); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 70", timeout=_WAIT_MS
    )
    static_page.evaluate(
        "() => { window.__worker.mark('stop', 1); window.__worker.command('stop', 1, { stop: 1 }); }"
    )
    _wait_done(static_page, 1)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const tagged = w.messages.filter((m) => m.run === 1);
              const result = {
                marks: w.marks,
                samples: w.pcm(1),
                batches: tagged.filter((m) => m.pcm).map((m) => [m.pcm.length, m.source]),
                done: w.done(1),
                lastIsDone: tagged.at(-1)?.done === true,
                levels: w.messages.filter((m) => typeof m.level === 'number').map((m) => m.source),
              };
              w.terminate();
              return result;
            }"""
        ),
    )
    samples = cast("list[int]", result["samples"])
    marks = cast("dict[str, int]", result["marks"])
    batches = cast("list[list[int]]", result["batches"])
    _assert_contiguous(samples)
    # Includes the frame being captured as the start landed, and at most a
    # bounded look-back: the 100 ms margin plus the clock's late error.
    assert _ramp_index(samples[0]) <= marks["start"] * _FRAME + 1
    assert _ramp_index(samples[0]) >= (marks["start"] - 30) * _FRAME + 1
    # Every frame captured before the stop is in the run.
    assert _ramp_index(samples[-1]) >= marks["stop"] * _FRAME
    assert all(size == 2048 for size, _ in batches[:-1]), batches
    assert 0 < batches[-1][0] <= 2048
    assert {source for _, source in batches} == {1}
    assert _done_cores(result["done"]) == [
        {"done": True, "run": 1, "source": 1, "stop": 1, "tail": "confirmed", "gaps": 0}
    ]
    report = cast("list[dict[str, object]]", result["done"])[0]
    first_record = cast("dict[str, float]", report["firstRecord"])
    timestamps = cast("list[int]", report["sourceFirstTimestampsUs"])
    dropped = report["droppedAtStart"]
    assert isinstance(dropped, int), report
    assert dropped >= 0, report
    assert set(first_record) == {"timestampUs", "mappedEndUs"}, report
    assert isinstance(report["startAt"], (int, float)), report
    # The harness source captures 10 ms frames back to back.
    assert len(timestamps) == 2, report
    assert 9_999 <= timestamps[1] - timestamps[0] <= 10_001, report
    assert result["lastIsDone"] is True
    assert result["levels"], result
    assert set(cast("list[int]", result["levels"])) == {1}


def test_a_stop_for_a_run_that_is_not_open_is_answered_at_once(
    static_page: Page,
) -> None:
    _start_harness(static_page)
    static_page.evaluate("() => window.__worker.command('stop', 9, { stop: 3 })")
    _wait_done(static_page, 9)
    done = static_page.evaluate("() => window.__worker.done(9)")
    static_page.evaluate("() => window.__worker.terminate()")
    assert _done_cores(done) == [
        {"done": True, "run": 9, "source": None, "stop": 3, "tail": "ended", "gaps": 0}
    ]


def test_a_run_started_while_another_stops_begins_where_it_ends(
    static_page: Page,
) -> None:
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 4)")
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 40", timeout=_WAIT_MS
    )
    # A release and a re-press inside one task: two runs, side by side.
    static_page.evaluate(
        """() => {
              const w=window.__worker;
              const source=w.sources[1];
              const at=Math.round((source.t0+source.next*10)*1000)/1000;
              w.mark('stop4', 1);
              w.command('stop', 4, { stop: 1, at });
              w.command('start', 5, { after: 4, at });
        }"""
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 60", timeout=_WAIT_MS
    )
    static_page.evaluate(
        "() => { window.__worker.mark('stop5', 1); window.__worker.command('stop', 5, { stop: 2 }); }"
    )
    _wait_done(static_page, 5)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const index = (predicate) => w.messages.findIndex(predicate);
              const result = {
                first: w.pcm(4),
                second: w.pcm(5),
                done: [...w.done(4), ...w.done(5)],
                firstDoneAt: index((m) => m.done && m.run === 4),
                secondPcmAt: index((m) => m.pcm && m.run === 5),
                marks: w.marks,
              };
              w.terminate();
              return result;
            }"""
        ),
    )
    first = cast("list[int]", result["first"])
    second = cast("list[int]", result["second"])
    marks = cast("dict[str, int]", result["marks"])
    # No overlap and no gap: the two runs together are one unbroken ramp.
    _assert_contiguous(first + second)
    assert _ramp_index(first[-1]) >= marks["stop4"] * _FRAME
    assert _ramp_index(second[-1]) >= marks["stop5"] * _FRAME
    assert cast("int", result["firstDoneAt"]) < cast("int", result["secondPcmAt"]), (
        "the successor delivered audio before its predecessor completed"
    )
    # Pressed at the release: the frame across it may be either run's, so both
    # are kept for review.
    assert _done_cores(result["done"]) == [
        {
            "done": True,
            "run": 4,
            "source": 1,
            "stop": 1,
            "tail": "unconfirmed",
            "gaps": 0,
        },
        {
            "done": True,
            "run": 5,
            "source": 1,
            "stop": 2,
            "tail": "unconfirmed",
            "gaps": 0,
        },
    ]


def test_a_run_after_one_that_ended_on_an_early_stamp_repeats_nothing(
    static_page: Page,
) -> None:
    """Run 4's last two frames are stamped out of read order (6 ms late, then
    5 ms early). Run 5 starts after run 4 is done, with a pre-roll that reaches
    back over both: the two runs together are still one unbroken ramp."""
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 4)")
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 40", timeout=_WAIT_MS
    )
    stop_at = cast(
        "float",
        static_page.evaluate(
            """() => {
              const w=window.__worker;
              const source=w.sources[1];
              const n=source.next;
              // Kept through frame n+9 (mapped start < stop + 100 ms); n+10 is cut.
              source.skewUs={[n+8]:6000,[n+9]:-5000};
              const at=Math.round((source.t0+n*10)*1000)/1000;
              w.command('stop', 4, { stop: 1, at });
              return at;
            }"""
        ),
    )
    _wait_done(static_page, 4)
    static_page.evaluate(
        "(at) => window.__worker.command('start', 5, { after: 4, at })",
        stop_at + 120,
    )
    static_page.wait_for_function(
        "() => window.__worker.pcm(5).length >= 1600", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('stop', 5, { stop: 2 })")
    _wait_done(static_page, 5)
    result = cast(
        "dict[str, list[int]]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const result = {first: w.pcm(4), second: w.pcm(5)};
              w.terminate();
              return result;
            }"""
        ),
    )
    first, second = result["first"], result["second"]
    repeated = sorted(set(first).intersection(second))
    assert not repeated, (
        f"run 5 repeats {len(repeated)} samples of run 4, "
        f"{_ramp_index(repeated[-1])}..{_ramp_index(repeated[0])}"
    )
    _assert_contiguous(first + second)


def test_a_run_after_one_that_ended_on_a_shared_stamp_starts_at_the_next_frame(
    static_page: Page,
) -> None:
    """Run 4 ends when its source goes quiet; the first frame after it carries the
    same stamp as run 4's last, as Chrome on Android delivers frames. Run 5,
    started after run 4 is done, still begins with that frame."""
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 4)")
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 40", timeout=_WAIT_MS
    )
    marks = cast(
        "dict[str, float]",
        static_page.evaluate(
            """() => {
              const w=window.__worker;
              const source=w.sources[1];
              const n=source.next;
              const at=Math.round((source.t0+n*10)*1000)/1000;
              // Five more frames, all before stop + 100 ms, then the source goes quiet.
              source.pauseAt=n+5;
              source.stampUs={[n+5]:Math.round((source.t0+(n+4)*10)*1000)};
              w.command('stop', 4, { stop: 1, at });
              return {at, n};
            }"""
        ),
    )
    _wait_done(static_page, 4)
    static_page.evaluate("() => window.__worker.sources[1].play()")
    static_page.wait_for_function(
        "(n) => window.__worker.sources[1].next >= n + 10",
        arg=marks["n"],
        timeout=_WAIT_MS,
    )
    static_page.evaluate(
        "(at) => window.__worker.command('start', 5, { after: 4, at })",
        marks["at"] + 120,
    )
    static_page.wait_for_function(
        "() => window.__worker.pcm(5).length >= 1600", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('stop', 5, { stop: 2 })")
    _wait_done(static_page, 5)
    result = cast(
        "dict[str, list[int]]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const result = {first: w.pcm(4), second: w.pcm(5)};
              w.terminate();
              return result;
            }"""
        ),
    )
    first, second = result["first"], result["second"]
    assert _ramp_index(first[-1]) == (cast("int", marks["n"]) + 5) * _FRAME, (
        "run 4 did not end at the frame before the quiet"
    )
    _assert_contiguous(first + second)


def test_a_source_attached_mid_run_waits_for_the_next_run(static_page: Page) -> None:
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 1)")
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 40", timeout=_WAIT_MS
    )
    # A reconnect re-acquires the microphone while the turn is held.
    static_page.evaluate(
        f"() => {{ window.__worker.attach(2, {_B_BASE}); window.__worker.sources[2].play(); }}"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 60", timeout=_WAIT_MS
    )
    static_page.evaluate(
        """() => {
          window.__worker.mark('stop', 1);
          window.__worker.releasedBeforeDone = window.__worker.messages
            .some((m) => m.release && m.source === 1);
          window.__worker.command('stop', 1, { stop: 1 });
        }"""
    )
    _wait_done(static_page, 1)
    static_page.wait_for_function(
        "() => window.__worker.messages.some((m) => m.release && m.source === 1)",
        timeout=_WAIT_MS,
    )
    static_page.evaluate(
        "() => { window.__worker.mark('start2', 2); window.__worker.command('start', 2); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[2].next >= window.__worker.marks.start2 + 20",
        timeout=_WAIT_MS,
    )
    static_page.evaluate("() => window.__worker.command('stop', 2, { stop: 2 })")
    _wait_done(static_page, 2)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const doneAt = w.messages.findIndex((m) => m.done && m.run === 1);
              const releaseAt = w.messages.findIndex((m) => m.release && m.source === 1);
              const result = {
                first: w.pcm(1), second: w.pcm(2), marks: w.marks,
                releasedBeforeDone: w.releasedBeforeDone,
                releaseAfterDone: releaseAt > doneAt,
                secondSources: [...new Set(w.messages
                  .filter((m) => m.pcm && m.run === 2).map((m) => m.source))],
              };
              w.terminate();
              return result;
            }"""
        ),
    )
    first = cast("list[int]", result["first"])
    second = cast("list[int]", result["second"])
    _assert_contiguous(first)
    assert (
        _ramp_index(first[-1])
        >= cast("dict[str, int]", result["marks"])["stop"] * _FRAME
    )
    _assert_contiguous(second, _B_BASE)
    assert result["secondSources"] == [2]
    assert result["releasedBeforeDone"] is False
    assert result["releaseAfterDone"] is True


def test_detach_releases_every_source_and_ends_the_run_silently(
    static_page: Page,
) -> None:
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 1)")
    static_page.wait_for_function(
        "() => window.__worker.messages.some((m) => m.pcm && m.run === 1)",
        timeout=_WAIT_MS,
    )
    static_page.evaluate(
        """() => {
          window.__worker.post({ cmd: 'detach' });
          window.__worker.command('start', 2);
          window.__worker.command('stop', 2, { stop: 1 });
        }"""
    )
    _wait_done(static_page, 2)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const detachedAt = w.messages.findIndex((m) => m.release && m.source === 1);
              const result = {
                released: detachedAt >= 0,
                afterDetach: w.messages.slice(detachedAt + 1)
                  .filter((m) => m.run === 1 || (m.pcm && m.run === 2)).length,
                done: w.done(2),
              };
              w.terminate();
              return result;
            }"""
        ),
    )
    assert result["released"] is True
    assert result["afterDetach"] == 0
    assert _done_cores(result["done"]) == [
        {"done": True, "run": 2, "source": None, "stop": 1, "tail": "ended", "gaps": 0}
    ]


def test_a_readable_that_errors_is_reported_as_a_failure(static_page: Page) -> None:
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 5", timeout=_WAIT_MS
    )
    static_page.evaluate(
        "() => { window.__worker.sources[1].pause(); window.__worker.sources[1].fail(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.messages.some((m) => m.failure)", timeout=_WAIT_MS
    )
    failures = static_page.evaluate(
        "() => window.__worker.messages.filter((m) => m.failure).map((m) => [m.failure, m.source])"
    )
    static_page.evaluate("() => window.__worker.terminate()")
    assert failures == [["readable_error", 1]]


def test_a_release_while_the_worker_is_stalled_delivers_everything_before_it(
    static_page: Page,
) -> None:
    """The worker is busy for 600 ms across the release: nothing before it is lost."""

    def stallable(route: Route) -> None:
        # Imported statically, so the shipped handler is installed before any
        # message is delivered; this listener only adds a busy loop.
        route.fulfill(
            status=200,
            content_type="text/javascript",
            body=(
                'import "/capture-v61/mic-capture-worker.js?shipped";\n'
                'self.addEventListener("message", (event) => {\n'
                '  if (event.data?.cmd !== "__stall") return;\n'
                "  const until = performance.now() + event.data.ms;\n"
                "  while (performance.now() < until) { /* busy */ }\n"
                "});\n"
            ),
        )

    static_page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), stallable
    )
    _start_harness(static_page)
    static_page.evaluate(
        "() => { window.__worker.attach(1, 0); window.__worker.sources[1].play(); }"
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 20", timeout=_WAIT_MS
    )
    static_page.evaluate("() => window.__worker.command('start', 1)")
    static_page.wait_for_function(
        "() => window.__worker.messages.some((m) => m.pcm && m.run === 1)",
        timeout=_WAIT_MS,
    )
    static_page.evaluate(
        """() => {
          window.__worker.post({ cmd: '__stall', ms: 600 });
          window.__worker.stallFrom = window.__worker.sources[1].next;
        }"""
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= window.__worker.stallFrom + 30",
        timeout=_WAIT_MS,
    )
    static_page.evaluate(
        "() => { window.__worker.mark('stop', 1); window.__worker.command('stop', 1, { stop: 1 }); }"
    )
    _wait_done(static_page, 1)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
              const w = window.__worker;
              const result = { samples: w.pcm(1), done: w.done(1), marks: w.marks };
              w.terminate();
              return result;
            }"""
        ),
    )
    samples = cast("list[int]", result["samples"])
    _assert_contiguous(samples)
    assert (
        _ramp_index(samples[-1])
        >= cast("dict[str, int]", result["marks"])["stop"] * _FRAME
    )
    assert _done_cores(result["done"]) == [
        {"done": True, "run": 1, "source": 1, "stop": 1, "tail": "confirmed", "gaps": 0}
    ]


def test_a_48k_source_that_ends_delivers_its_resampler_tail(static_page: Page) -> None:
    """C3: the converter's lookahead is owed for frames already read."""
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """async () => {
              const FRAMES = 50;
              const RATE = 48000;
              const SAMPLES = RATE / 100;
              const epochMs = () => performance.timeOrigin + performance.now();
              const worker = new Worker('/capture-v61/mic-capture-worker.js', { type: 'module' });
              const messages = [];
              const done = new Promise((resolve) => {
                worker.onmessage = (event) => {
                  messages.push(event.data);
                  if (event.data?.done) resolve();
                };
              });
              let controller = null;
              const readable = new ReadableStream({ start(value) { controller = value; } });
              // Captured over the last half second, then the device goes away.
              const t0 = epochMs() - FRAMES * 10;
              worker.postMessage({cmd:'evidence',lowerUs:0,upperUs:1000});
              worker.postMessage({ cmd: 'start', run: 1, at: t0 - 1000, after: null });
              worker.postMessage({ cmd: 'attach', source: 1, readable }, [readable]);
              for (let n = 0; n < FRAMES; n += 1) {
                controller.enqueue(new AudioData({
                  format: 'f32-planar', sampleRate: RATE, numberOfFrames: SAMPLES,
                  numberOfChannels: 1, timestamp: Math.round((t0 + n * 10) * 1000),
                  data: new Float32Array(SAMPLES).fill(0.25),
                }));
              }
              controller.close();
              worker.postMessage({ cmd: 'stop', run: 1, at: epochMs(), stop: 1 });
              await done;
              worker.terminate();
              const pcm = messages.filter((m) => m.pcm && m.run === 1)
                .reduce((total, m) => total + m.pcm.length, 0);
              return {
                pcm,
                expected: FRAMES * SAMPLES / 3,
                done: messages.find((m) => m.done) ?? null,
              };
            }"""
        ),
    )
    assert _done_core(result["done"]) == {
        "done": True,
        "run": 1,
        "source": 1,
        "stop": 1,
        "tail": "ended",
        "gaps": 0,
    }, result
    assert result["pcm"] == result["expected"], f"the resampler tail was lost: {result}"


def test_late_clock_evidence_releases_the_same_workers_held_run(
    static_page: Page,
) -> None:
    _start_harness(static_page, evidence=False)
    static_page.evaluate(
        """() => {
          const w=window.__worker;
          w.attach(1,0);w.sources[1].play();w.command('start',1);
        }"""
    )
    static_page.wait_for_function(
        "() => window.__worker.sources[1].next >= 40", timeout=_WAIT_MS
    )
    before = static_page.evaluate("() => window.__worker.pcm(1).length")
    static_page.evaluate(
        """() => {
          const w=window.__worker;
          w.mark('stop',1);w.command('stop',1,{stop:1});
          w.post({cmd:'evidence',lowerUs:0,upperUs:1000});
        }"""
    )
    _wait_done(static_page, 1)
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            """() => {
          const w=window.__worker;
          const result={samples:w.pcm(1),done:w.done(1),marks:w.marks};
          w.terminate();return result;
        }"""
        ),
    )
    assert before == 0, result
    assert cast("dict[str, int]", result["marks"])["stop"] >= 40, result
    assert _done_cores(result["done"]) == [
        {"done": True, "run": 1, "source": 1, "stop": 1, "tail": "confirmed", "gaps": 0}
    ], result
    samples = cast("list[int]", result["samples"])
    _assert_contiguous(samples)
    assert (
        _ramp_index(samples[-1])
        >= cast("dict[str,int]", result["marks"])["stop"] * _FRAME
    ), result


def test_clock_failure_releases_only_already_classified_pcm(static_page: Page) -> None:
    """13x160 samples cross a 2048 batch, leaving 32 owned samples buffered.

    The first batch proves all 13 frames were classified. A contradictory
    interval must release that remainder before failure, without a confirmed
    done.
    """
    result = cast(
        "dict[str,object]",
        static_page.evaluate(
            """async ()=>{
      const worker=new Worker('/capture-v61/mic-capture-worker.js',{type:'module'});
      const messages=[];
      let firstBatch,failed;
      const batch=new Promise(resolve=>{firstBatch=resolve;});
      const failure=new Promise(resolve=>{failed=resolve;});
      worker.onmessage=({data})=>{messages.push(data);if(data.pcm)firstBatch();if(data.failure)failed();};
      const now=performance.timeOrigin+performance.now();
      let controller;
      const readable=new ReadableStream({start(c){controller=c;}});
      worker.postMessage({cmd:'evidence',lowerUs:0,upperUs:1000});
      worker.postMessage({cmd:'start',run:1,at:now-1000});
      worker.postMessage({cmd:'attach',source:1,readable},[readable]);
      const frames=13,samples=160;
      for(let n=0;n<frames;n++)controller.enqueue(new AudioData({
        format:'f32-planar',sampleRate:16000,numberOfFrames:samples,numberOfChannels:1,
        timestamp:Math.round((now-500+n*samples/16)*1000),
        data:Float32Array.from({length:samples},(_,j)=>-(n*samples+j+1)/32768)
      }));
      const bound=p=>Promise.race([p,new Promise(resolve=>setTimeout(resolve,1500))]);
      try{
        await bound(batch);
        worker.postMessage({cmd:'evidence',lowerUs:1e6,upperUs:2e6});
        await bound(failure);
        return {pcm:messages.filter(m=>m.pcm).flatMap(m=>Array.from(m.pcm)),
          batchSizes:messages.filter(m=>m.pcm).map(m=>m.pcm.length),
          failure:messages.find(m=>m.failure)?.failure??null,
          done:messages.filter(m=>m.done).length};
      }finally{worker.terminate();}
    }"""
        ),
    )
    assert result["failure"] == "clock_error", result
    assert result["done"] == 0, result
    assert result["batchSizes"] == [2048, 32], result
    assert result["pcm"] == [-i for i in range(1, 2081)], result
