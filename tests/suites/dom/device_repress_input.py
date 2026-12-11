import math
from types import SimpleNamespace
from typing import Any, cast

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE, route_stallable_worker
from tests.suites.dom.render_relay import (
    frame_turn_input,
    render_inputs,
    render_sources,
    resolved_mapping,
)
from tests.suites.dom.scheduled_render_ramp import (
    assert_scheduled_render_pcm,
    observe_scheduled_render,
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp


def observe_device_source(app: AppHarness, rate: int) -> None:
    add = app.page.add_init_script

    def install(script: str) -> None:
        # A closed context must not leave its last quanta unreported by the tap.
        if '++this.quanta === 16' in script:
            script = script.replace('++this.quanta === 16', '++this.quanta === 1')
        add(script)

    proxy = cast(AppHarness, SimpleNamespace(page=SimpleNamespace(add_init_script=install)))
    observe_scheduled_render(proxy, rate, direct_mic=True, tap_input=True)
    add("""(() => {
      window.__deviceSources = {};
      window.__deviceBoundaryCommands = [];
      const Worker = window.Worker;
      window.Worker = new Proxy(Worker, {construct(target,args) {
        const worker = Reflect.construct(target,args), post = worker.postMessage.bind(worker);
        worker.postMessage = (message,...rest) => {
          if (['interrupt','source-cutoff','draft','frame-mapping'].includes(message.type)) {
            window.__deviceBoundaryCommands.push({type:message.type,id:message.id,
              source:message.source,markId:message.markId,atUs:message.atUs,
              frameMapping:message.frameMapping ? {...message.frameMapping} : null});
          }
          if (['arm','late-input','release','draft'].includes(message.type)) {
            const graph = typeof captureGraph === 'undefined' ? null : captureGraph;
            const epoch = message.frameMapping?.sourceEpoch ??
              window.__captureInputObservation?.commands.findLast(row =>
                row.type === 'attach' && row.source === graph?.source?.id)?.sourceEpoch;
            if (epoch && window.__rampMic?.input)
              window.__deviceSources[epoch] ??= window.__rampMic.input;
          }
          return post(message,...rest);
        };
        return worker;
      }});
    })();""")


def open_device_repress(app: AppHarness, rate: int, *, hands_free: bool = False) -> None:
    route_stallable_worker(app)
    observe_capture_input(app)
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    observe_device_source(app, rate)
    app.reopen()
    connect_worklet_ramp(app)
    assert app.page.evaluate('() => __rampMic.input.context.sampleRate') == rate
    if not hands_free:
        return
    app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent('therapy:hands-free', {detail:{enabled:true}}));
    }""")
    app.page.wait_for_function("""() => !pushToTalk && captureGraph?.source
      && __rampMic.input.track.enabled""", timeout=8000)
    app.page.evaluate("""() => {
      const dock = captureGraph.ledger.mountDock(), deliver = dock.effect;
      dock.effect = effect => { if (effect.type !== 'detector') deliver(effect); };
      window.__deviceDetectorEdges = [];
      window.__waitForFixtureDetectorAnchor = async () => {
        const deadline = performance.now() + 8000;
        while (!__captureInputObservation.raw.some(b => b.channel?.some(v => v !== 0))) {
          if (performance.now() > deadline) throw Error('fixture source never sounded');
          await new Promise(resolve => setTimeout(resolve, 5));
        }
      };
      window.__fixtureDetectorEdge = edge => {
        const source = captureGraph.source;
        const attached = __captureInputObservation.commands.findLast(row =>
          row.type === 'attach' && row.source === source.id);
        if (!attached?.sourceEpoch) throw Error('detector has no observed source epoch');
        const blocks = __captureInputObservation.raw.filter(b => b.sourceEpoch === attached.sourceEpoch);
        if (!blocks.length) throw Error('detector has no independent raw input');
        const first = blocks[0].stamp;
        const sample = blocks.reduce((total, block) => total + block.length, 0);
        __deviceDetectorEdges.push({edge,source:source.id,epoch:attached.sourceEpoch,sample,first});
        deliver({type:'detector',edge,source:source.id,sample,nativeUs:Date.now()*1000});
      };
    }""")


def observed_device_input(app: AppHarness) -> dict[str, Any]:
    return app.page.evaluate("""() => ({...__captureInputObservation, origin:performance.timeOrigin,
      detector:window.__deviceDetectorEdges ?? []})""")


def expected_device_span(
    app: AppHarness, turn: str, *, previous_end: int = 0, incomplete: bool = False,
) -> tuple[int, int, str]:
    inputs = [row for row in cast(list[dict[str, Any]], render_inputs(app)) if row.get('id') == turn]
    press = next(row for row in inputs if row['type'] in ['arm', 'late-input'])
    if press.get('pressSample') is None:
        if incomplete:
            opening = cast(dict[str, Any], resolved_mapping(app, press['frameMapping'], inputs))
            release = next(row for row in inputs if row['type'] == 'release')
            ending = cast(dict[str, Any], resolved_mapping(app, release['frameMapping'], inputs))
            assert opening['mappingValid'], opening
            assert ending['mappingValid'], ending
            source = next(row for row in cast(list[dict[str, Any]], render_sources(app, include_pcm=False))
                          if row['sourceEpoch'] == opening['sourceEpoch'])
            assert source.get('end'), ('incomplete turn has no producer stop receipt', turn)
            quanta = list(zip(source['frames'], source['lengths'], strict=True))
            release_end = next(first + length for first, length in quanta
                               if first <= ending['frameHigh'] < first + length)
            target = release_end + math.ceil(ending['rate'] / 10)
            covered = next((first + length for first, length in quanta if first + length >= target), None)
            end = covered if covered is not None else quanta[-1][0] + quanta[-1][1]
            return max(previous_end, opening['frameLow']), end, source['sourceEpoch']
        case = cast(dict[str, Any] | None, frame_turn_input(app, turn))
        assert case is not None, ('no complete contiguous input through the release tail', turn)
        return max(previous_end, case['frameFirst']), case['frameEnd'], next(
            row['sourceEpoch'] for row in cast(list[dict[str, Any]], render_sources(app, include_pcm=False))
            if row['source'] == case['source'])
    observed = observed_device_input(app)
    onset = next(row for row in observed['detector']
                 if row['edge'] == 'onset' and row['sample'] == press['pressSample'])
    source = next(row for row in cast(list[dict[str, Any]], render_sources(app, include_pcm=False))
                  if row['sourceEpoch'] == onset['epoch'])
    fixture = app.page.evaluate("epoch => ({schedule:__deviceSources[epoch].scheduledRamp})", onset['epoch'])
    rate = fixture['schedule']['rate']
    quanta = list(zip(source['frames'], source['lengths'], strict=True))

    def physical_frame(sample: int) -> int:
        cursor = 0
        for frame, length in quanta:
            if cursor <= sample < cursor + length:
                return frame + sample - cursor
            cursor += length
        raise AssertionError(('sample outside observed input', turn, sample, cursor))

    assert physical_frame(0) == onset['first'], ('input origin differs', onset['first'], physical_frame(0))
    first = max(previous_end, physical_frame(max(0, press['pressSample'] - round(0.4 * rate))))
    release = next((row for row in inputs if row['type'] == 'release'), None)
    if release is not None and release.get('releaseSample') is not None:
        end = physical_frame(release['releaseSample'] - 1) + 1
    else:
        commands: list[dict[str, Any]] = app.page.evaluate('() => __deviceBoundaryCommands')
        interrupt = next(row for row in commands if row['type'] == 'interrupt'
                         and cast(dict[str, Any], row.get('frameMapping') or {}).get('sourceEpoch') == onset['epoch'])
        mapping = cast(dict[str, Any], resolved_mapping(app, interrupt['frameMapping'], commands))
        assert mapping['mappingValid'], mapping
        quanta = list(zip(source['frames'], source['lengths'], strict=True))
        cut_end = next(first + length for first, length in quanta
                       if first <= mapping['frameHigh'] < first + length)
        target = cut_end + math.ceil(rate / 10)
        end = next(first + length for first, length in quanta if first + length >= target)
    assert first < end, (turn, first, end)
    covered = first
    for frame, length in quanta:
        if frame + length <= first or frame >= end:
            continue
        assert max(frame, first) == covered, ('owned input is not contiguous', turn, covered, frame)
        covered = min(frame + length, end)
    assert covered == end, ('owned input is not contiguous', turn, covered, end)
    return first, end, onset['epoch']


def assert_device_audio(app: AppHarness, pcm: list[int], first: int, end: int, epoch: str) -> None:
    fixture = app.page.wait_for_function("""({epoch,end}) => {
      const input = __deviceSources[epoch];
      return input?.scheduledRamp && input.audibility?.through >= end
        ? {schedule:input.scheduledRamp,audibility:input.audibility} : null;
    }""", arg={'epoch': epoch, 'end': end}, timeout=8000).json_value()
    source = next(row for row in cast(list[dict[str, Any]], render_sources(app, include_pcm=False))
                  if row['sourceEpoch'] == epoch)
    positions = [frame + offset for frame, length in zip(source['frames'], source['lengths'], strict=True)
                 for offset in range(length)]
    cut: dict[str, int] = {'source': source['source'], 'first': positions.index(first), 'end': positions.index(end - 1) + 1}
    assert assert_scheduled_render_pcm(app, pcm, cut, fixture['schedule'],
                                       audibility=fixture['audibility']) == (first, end)
