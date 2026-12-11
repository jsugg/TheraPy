"""Additional injected-player guards for the standalone E16b module."""

import os
from base64 import b64encode
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page

from tests.suites.dom.reply_playback_audio import reply_wav

pytestmark = pytest.mark.realtime_audio


def _load_player(page: Page, mutation: tuple[str, str]) -> None:
    if not os.getenv("THERAPY_PLAYBACK_MUTATIONS"):
        page.add_script_tag(url="/ui/reply-playback.js")
        return
    source = (
        Path(__file__).parents[3] / "src/therapy/server/static/ui/reply-playback.js"
    ).read_text()
    before, after = mutation
    assert source.count(before) == 1
    page.add_script_tag(content=source.replace(before, after))


def test_contacts_and_speech_keep_their_current_identity(static_page: Page) -> None:
    static_page.add_script_tag(url="/ui/reply-playback.js")
    result = static_page.evaluate("""async () => {
      const gate = ReplyPlayback.create({registration: "page", createPlayer() {
        throw new Error("no player should be needed");
      }});
      const states = [];
      gate.setHandsFree(true);
      gate.bindSource("microphone A");
      gate.speechStarted("microphone A", 1);
      states.push(gate.blocked());
      gate.speechEnded("retired microphone", 1);
      gate.speechEnded("microphone A", 0);
      states.push(gate.blocked());
      gate.contactStarted("current press");
      gate.bindSource("microphone B");
      gate.contactEnded("older press");
      states.push(gate.blocked());
      gate.contactEnded("current press");
      states.push(gate.blocked());
      gate.speechStarted("microphone A", 2);
      states.push(gate.blocked());
      gate.speechStarted("microphone B", 2);
      states.push(gate.blocked());
      gate.setHandsFree(false);
      states.push(gate.blocked());
      gate.close();
      gate.contactStarted("after close");
      gate.setHandsFree(true);
      gate.speechStarted("microphone B", 3);
      return {states, closed: gate.blocked(), play: await gate.play("clip")};
    }""")
    assert result == {
        "states": [True, True, True, False, False, True, False],
        "closed": False,
        "play": False,
    }


def test_offers_recheck_permission_and_instances_own_their_players(
    static_page: Page,
) -> None:
    static_page.add_script_tag(url="/ui/reply-playback.js")
    result = static_page.evaluate("""async () => {
      const records = [];
      let prepare;
      let eligible = true;
      const gate = ReplyPlayback.create({registration: "A", createPlayer(url, ended) {
        const record = {url, plays: 0, stops: 0, ended};
        records.push(record);
        return {
          ready: url === "pending" ? new Promise(resolve => { prepare = resolve; }) : undefined,
          play() { record.plays++; return Promise.resolve(); },
          stop() { record.stops++; },
        };
      }});
      let unregisteredPlayers = 0;
      const unregistered = ReplyPlayback.create({createPlayer() {
        unregisteredPlayers++;
        return {play() { return Promise.resolve(); }, stop() {}};
      }});
      const invalid = [
        await gate.offer(null, "missing identity"),
        await gate.offer({registration: "A"}, "missing answer"),
        await unregistered.offer({id: 1}, "missing registration"),
      ];
      const identity = {registration: "A", id: 1, eligible: () => eligible};
      const pending = gate.offer(identity, "pending");
      const duplicate = await gate.offer(identity, "duplicate");
      const occupied = await gate.offer({registration: "A", id: 2}, "occupied");
      eligible = false;
      prepare();
      const revokedByPermission = await pending;
      const spent = await gate.offer({registration: "A", id: 2}, "occupied-again");
      gate.setSpeaker(false);
      const manual = await gate.play("manual");
      let otherStops = 0;
      const other = ReplyPlayback.create({registration: "B", createPlayer() {
        return {play() { return Promise.resolve(); }, stop() { otherStops++; }};
      }});
      const otherStarted = await other.offer({registration: "B", id: 1}, "other");
      gate.contactStarted(1);
      const wrongRegistration = await gate.offer({registration: "B", id: 3}, "stale");
      const blockedPlay = await gate.play("blocked");
      gate.contactEnded(1);
      gate.close();
      const local = otherStops;
      other.close();
      return {invalid, unregisteredPlayers, duplicate, occupied, revokedByPermission, spent, manual, otherStarted,
        wrongRegistration, blockedPlay, local, closedOther: otherStops,
        players: records.map(({url, plays, stops}) => ({url, plays, stops}))};
    }""")
    assert result == {
        "invalid": [False, False, False],
        "unregisteredPlayers": 0,
        "duplicate": False,
        "occupied": False,
        "revokedByPermission": False,
        "spent": False,
        "manual": True,
        "otherStarted": True,
        "wrongRegistration": False,
        "blockedPlay": False,
        "local": 0,
        "closedOther": 1,
        "players": [
            {"url": "pending", "plays": 0, "stops": 1},
            {"url": "manual", "plays": 1, "stops": 1},
        ],
    }


@pytest.mark.parametrize("permission", ["denied", "throws"])
def test_ineligible_offer_cannot_load_or_occupy_the_player(
    static_page: Page,
    permission: str,
) -> None:
    _load_player(
        static_page, ("        if (!eligible()) return Promise.resolve(false);", "")
    )
    result = static_page.evaluate(
        """async permission => {
      const created = [];
      const played = [];
      let release;
      const gate = ReplyPlayback.create({registration: "page", createPlayer(url) {
        created.push(url);
        return {
          ready: url === "denied" ? new Promise(resolve => { release = resolve; }) : undefined,
          play() { played.push(url); return Promise.resolve(); },
          stop() {},
        };
      }});
      const eligible = () => {
        if (permission === "throws") throw new Error("permission unavailable");
        return false;
      };
      const denied = gate.offer({registration: "page", id: 1, eligible}, "denied");
      const accepted = gate.offer({registration: "page", id: 2}, "accepted");
      const duringLoad = [...created];
      release?.();
      const results = [await denied, await accepted];
      const spent = await gate.offer({registration: "page", id: 1}, "denied-again");
      gate.close();
      return {duringLoad, created, played, results, spent};
    }""",
        permission,
    )
    assert result == {
        "duringLoad": ["accepted"],
        "created": ["accepted"],
        "played": ["accepted"],
        "results": [False, True],
        "spent": False,
    }


@pytest.mark.parametrize("phase", ["preparing", "play-pending", "playing"])
def test_speech_onset_stops_each_player_synchronously_without_resuming(
    static_page: Page,
    phase: str,
) -> None:
    _load_player(
        static_page, ("      episode = token;\n      stop();", "      episode = token;")
    )
    result = static_page.evaluate(
        """async phase => {
      let release;
      let reachedPlay;
      const enteredPlay = new Promise(resolve => { reachedPlay = resolve; });
      let plays = 0;
      let stops = 0;
      const gate = ReplyPlayback.create({registration: "page", createPlayer() {
        return {
          ready: phase === "preparing" ? new Promise(resolve => { release = resolve; }) : undefined,
          play() {
            plays++;
            reachedPlay();
            return phase === "play-pending" ? new Promise(resolve => { release = resolve; }) : Promise.resolve();
          },
          stop() { stops++; },
        };
      }});
      gate.setHandsFree(true);
      gate.bindSource("microphone");
      const attempt = gate.offer({registration: "page", id: 1}, "reply");
      if (phase === "play-pending") await enteredPlay;
      if (phase === "playing") await attempt;
      gate.speechStarted("microphone", 0);
      const stoppedAtOnset = stops;
      const blocked = gate.blocked();
      gate.speechEnded("microphone", 0);
      release?.();
      const started = await attempt;
      await Promise.resolve();
      const afterEndpoint = {plays, stops};
      gate.close();
      return {stoppedAtOnset, blocked, started, afterEndpoint};
    }""",
        phase,
    )
    assert result == {
        "stoppedAtOnset": 1,
        "blocked": True,
        "started": phase == "playing",
        "afterEndpoint": {
            "plays": 0 if phase == "preparing" else 1,
            "stops": 1 if phase == "playing" else 2,
        },
    }


def test_speaker_off_stops_active_output_but_allows_explicit_play(
    static_page: Page,
) -> None:
    _load_player(static_page, ("      if (!speaker) stop();", ""))
    result = static_page.evaluate("""async () => {
      let stops = 0;
      const played = [];
      const gate = ReplyPlayback.create({registration: "page", createPlayer(url) {
        return {play() { played.push(url); return Promise.resolve(); }, stop() { stops++; }};
      }});
      const automatic = await gate.offer({registration: "page", id: 1}, "automatic");
      gate.setSpeaker(false);
      const stoppedAtSwitch = stops;
      const refused = await gate.offer({registration: "page", id: 2}, "muted");
      const manual = await gate.play("manual");
      gate.close();
      return {automatic, stoppedAtSwitch, refused, manual, played, stops};
    }""")
    assert result == {
        "automatic": True,
        "stoppedAtSwitch": 1,
        "refused": False,
        "manual": True,
        "played": ["automatic", "manual"],
        "stops": 2,
    }


def test_late_play_completion_cannot_stop_the_next_attempt(static_page: Page) -> None:
    static_page.add_script_tag(url="/ui/reply-playback.js")
    result = static_page.evaluate("""async () => {
      let started;
      let complete;
      const reachedPlay = new Promise(resolve => { started = resolve; });
      const records = [];
      const gate = ReplyPlayback.create({registration: "A", createPlayer(url, ended) {
        const record = {url, stops: 0, ended};
        records.push(record);
        return {
          play() {
            if (url !== "old") return Promise.resolve();
            started();
            return new Promise(resolve => { complete = resolve; });
          },
          stop() { record.stops++; },
        };
      }});
      const old = gate.offer({registration: "A", id: 1}, "old");
      await reachedPlay;
      gate.contactStarted(1);
      const synchronousStop = records[0].stops;
      gate.contactEnded(1);
      const manual = await gate.play("current");
      complete();
      const oldResult = await old;
      records[0].ended();
      const currentBeforeClose = records[1].stops;
      gate.close();
      return {synchronousStop, manual, oldResult, currentBeforeClose,
        oldStops: records[0].stops, currentStops: records[1].stops};
    }""")
    assert result == {
        "synchronousStop": 1,
        "manual": True,
        "oldResult": False,
        "currentBeforeClose": 0,
        "oldStops": 2,
        "currentStops": 1,
    }


def test_revocation_and_player_failures_leave_capture_notifications_synchronous(
    static_page: Page,
) -> None:
    static_page.add_script_tag(url="/ui/reply-playback.js")
    result = static_page.evaluate("""async () => {
      let prepare;
      let plays = 0;
      const gate = ReplyPlayback.create({registration: "A", createPlayer(url) {
        if (url === "create failure") throw new Error("create");
        return {
          ready: url === "pending" ? new Promise(resolve => { prepare = resolve; }) : undefined,
          play() {
            plays++;
            if (url === "play failure") return Promise.reject(new Error("play"));
            return Promise.resolve();
          },
          stop() { throw new Error("output failed"); },
        };
      }});
      const pending = gate.offer({registration: "A", id: 1}, "pending");
      gate.revoke(1);
      prepare();
      const revoked = await pending;
      const createFailure = await gate.play("create failure");
      const playFailure = await gate.play("play failure");
      const good = await gate.play("good");
      gate.contactStarted(1);
      const blocked = gate.blocked();
      gate.contactEnded(1);
      gate.close();
      return {revoked, createFailure, playFailure, good, blocked, plays};
    }""")
    assert result == {
        "revoked": False,
        "createFailure": False,
        "playFailure": False,
        "good": True,
        "blocked": True,
        "plays": 2,
    }


def _load_output_observer(page: Page) -> None:
    page.add_script_tag(path=str(Path(__file__).with_name("reply_playback_fixture.js")))
    page.evaluate("() => __replyProbe.ready")


def _calibrate_output(static_page: Page, target: float) -> dict[str, Any]:
    _load_output_observer(static_page)
    static_page.evaluate(
        """async encoded => {
          const audio = document.createElement("audio");
          audio.src = "data:audio/wav;base64," + encoded;
          document.body.appendChild(audio);
          __replyProbe.watch(audio, 77);
          window.__calibrationAudio = audio;
          await audio.play();
        }""",
        b64encode(reply_wav()).decode("ascii"),
    )
    static_page.wait_for_function("() => __replyProbe.peaks[77] >= 0.015")
    static_page.wait_for_function(
        "target => __calibrationAudio.currentTime >= target", arg=target
    )
    before = static_page.evaluate("() => __replyProbe.peaks[77]")
    before_carrier = static_page.evaluate(
        "() => __replyProbe.decoderReport(77).lastCarrierPeak"
    )
    quiet = static_page.evaluate("""() => {
      __replyProbe.markPosition(77);
      __calibrationAudio.muted = true;
      __calibrationAudio.pause();
      __replyProbe.reset(77);
      return new Promise(resolve => setTimeout(() => resolve({
        observation: __replyProbe.stopObservation(77), trace: __replyProbe.sampleTrace,
        decoder: __replyProbe.decoderReport(77), decodeMargins: __replyProbe.decodeTrace,
        state: {paused: __calibrationAudio.paused, muted: __calibrationAudio.muted,
          time: __calibrationAudio.currentTime},
      }), 240));
    }""")
    static_page.evaluate("""async () => {
      __calibrationAudio.currentTime = 0;
      __replyProbe.restart(77);
      __calibrationAudio.muted = false;
      await __calibrationAudio.play();
    }""")
    static_page.wait_for_function("() => __replyProbe.peaks[77] >= 0.015")
    static_page.wait_for_function(
        "() => __replyProbe.decoderReport(77).decodedBlocks >= 2",
    )
    after = static_page.evaluate("() => __replyProbe.peaks[77]")
    after_carrier = static_page.evaluate(
        "() => __replyProbe.decoderReport(77).lastCarrierPeak"
    )
    after_decoder = static_page.evaluate("() => __replyProbe.decoderReport(77)")
    after_margins = static_page.evaluate("() => __replyProbe.decodeTrace")
    result = {
        "target": target,
        "before": before,
        "quiet": quiet,
        "after": after,
        "beforeCarrier": before_carrier,
        "afterCarrier": after_carrier,
        "afterDecoder": after_decoder,
        "afterDecodeMargins": after_margins,
    }
    print({"positionCalibration": result})
    assert before >= 0.015
    assert after >= 0.015
    assert before_carrier >= 0.015
    assert after_carrier >= 0.015
    assert quiet["decoder"]["misdecodes"] == 0
    assert after_decoder["misdecodes"] == 0
    assert (
        quiet["decoder"]["minNonStraddleMargin"] >= quiet["decoder"]["levelSpacing"] / 4
    )
    assert after_decoder["minNonStraddleMargin"] >= after_decoder["levelSpacing"] / 4
    assert quiet["state"]["paused"] is True
    assert quiet["state"]["muted"] is True
    assert quiet["observation"]["silentBlocks"] > 0
    return result


@pytest.mark.parametrize("attempt", range(10))
def test_output_observer_detects_sound_on_both_sides_of_a_stop(
    static_page: Page,
    attempt: int,
) -> None:
    result = _calibrate_output(static_page, 0.05 + 0.4 * (attempt % 10))
    print({"attempt": attempt, **result})
    observation = result["quiet"]["observation"]
    assert observation["violationPeak"] < 0.015
    assert observation["reason"] is None
    assert observation["rawLagMs"] <= 1000 * observation["allowanceSeconds"]
    assert observation["decodeErrors"] == 0


@pytest.mark.parametrize("attempt", range(50))
def test_output_pipeline_tail_distribution(static_page: Page, attempt: int) -> None:
    result = _calibrate_output(static_page, 0.05 + 0.4 * (attempt % 10))
    observation = result["quiet"]["observation"]
    print(
        {
            "tailDistribution": {
                "attempt": attempt,
                "trailingFrames": observation["trailingFrames"],
                "lastDecodedSegment": observation["maxDecodedSegment"],
                "stopPositions": observation["stopPositions"],
                "segmentDelta": observation["maxSegmentDelta"],
                "rawLagMs": observation["rawLagMs"],
                "decoder": result["quiet"]["decoder"],
                "sampleRate": observation["sampleRate"],
                "reason": observation["reason"],
                "before": result["before"],
                "after": result["after"],
            }
        }
    )
    assert observation["violationPeak"] < 0.015
    assert observation["reason"] is None
    assert observation["rawLagMs"] <= 1000 * observation["allowanceSeconds"]
    assert observation["decodeErrors"] == 0


def test_output_observer_rejects_future_media_and_sound_after_silence(
    static_page: Page,
) -> None:
    _load_output_observer(static_page)
    result = static_page.evaluate(
        """extra => {
          const stop = 0.35;
          const last = stop + __replyProbe.positionAllowanceSeconds;
          return {
            quiet: __replyProbe.checkStopPositions([stop - 0.01, stop, last, ...(extra ? [last + 0.1] : []), null], stop),
            future: __replyProbe.checkStopPositions([last + 0.1, null], stop),
            recurrence: __replyProbe.checkStopPositions([stop, null, stop - 0.01], stop),
            delayed: __replyProbe.checkStopPositions([stop - 0.01, stop, null], stop, 1000000),
          };
        }""",
        bool(os.getenv("THERAPY_PLAYBACK_OBSERVER_FUTURE_SEGMENT")),
    )
    print(result)
    assert result["future"]["violationPeak"] >= 0.015
    assert result["future"]["reason"]["kind"] == "media_advanced_after_stop"
    assert result["recurrence"]["violationPeak"] >= 0.015
    assert result["recurrence"]["reason"]["kind"] == "sound_after_silence"
    assert result["delayed"]["violationPeak"] < 0.015
    assert result["delayed"]["reason"] is None
    assert result["quiet"]["violationPeak"] < 0.015
    assert result["quiet"]["reason"] is None
