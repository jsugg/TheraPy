#!/usr/bin/env python3
"""G-14 mutation catalog: apply ONE deliberate defect, restore it, prove the restore.

Spec G-14 (voice-messaging-spec.md:128-137): where an AC is already correct, the
behaviour is reverted on purpose, the AC's carrier must red for the AC's own
reason, then the source is restored and shown byte-identical. One mutation per
run: "Mutating two at once cost a proof and produced a VOID" (r14).

Stdlib only, no imports from the repository: safe under ``python3 -I``.

Subcommands
  check               read-only: every anchor is present exactly once on the tree
  list                catalog keys, status, file
  show KEY [FIELD]    one entry (or one field, for the runner)
  diff KEY            read-only unified diff the mutation would make now
  apply KEY           replace the anchor once; sidecar = original bytes + md5s
  verify KEY          the applied mutation is still exactly in place (md5)
  restore KEY | --any write the original back; verify md5 == pre-apply md5
  status              which mutation, if any, is applied
  red-check KEY LOG   own-reason check of a carrier log against the entry

Exit codes
  0 ok | 1 failed (anchor/md5/verify) | 2 usage or refused
  3 check: every scheduled anchor is fine, some entries have no anchor yet
  Restore refuses conflicting target edits and retains recovery state.
  5 red-check: not the AC's own reason (wrong conjunct, count, fragment, or a
    failed per-node control: an unsound or untraversed site)
  6 red-check: a witness conjunct (expected true) is false: blind window, a HOLE
"""

from __future__ import annotations

import argparse
import ast
import base64
import ctypes
import difflib
import fcntl
import hashlib
import json
import os
import re
import runpy
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

DEFAULT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_STATE = DEFAULT_REPO / ".e2e-tmp/g14-state"

# Status vocabulary. `apply` accepts only APPLICABLE without --force-status.
#   ready        scheduled by the runner snippet
#   scripted     also scripted by a legacy runner
#   alternative  registered fallback site, not scheduled
#   blocked      anchor exists, but the carrier cannot red for this reason yet (see note)
#   pending      the code the mutation targets does not exist yet (C2); anchor is None
#   no-carrier   a mutation exists, but no carrier can red for the AC's own reason (see note)
APPLICABLE = frozenset({"ready", "scripted", "alternative"})


@dataclass(frozen=True)
class Mutation:
    key: str
    ac: str
    status: str
    file: str
    symbol: str
    anchor: str | None
    replacement: str | None
    carrier: str
    lane: str  # e2e | test-integration | loaded (loaded_arm.py mutate)
    browser: str
    assertion_id: str  # GATE_ASSERTION id, "-" when the carrier prints none
    assertion_claim: str = ""
    # Own-reason expectations, all must hold (red-check):
    fragments_any: tuple[str, ...] = ()  # at least one appears in the log
    fragments_all: tuple[str, ...] = ()  # every one appears in the log
    # (path, value): every marker of `assertion_id` that has `path` reports
    # `value`, and at least one has it. Coherent ACs require all fields in one marker.
    # A bare name is conjuncts.<name>, else a top-level key.
    marker_expect: tuple[tuple[str, object], ...] = ()
    failed_nodes: tuple[str, ...] = ()  # -rA summary must list these FAILED
    passed_nodes: tuple[str, ...] = ()  # controls: -rA summary must list these PASSED
    restart: bool = False  # True only if a long-lived server imports the file
    c2: str = ""
    prior: str = ""
    note: str = ""
    expected: str = ""  # one-paragraph registration, printed into the step window


PIPELINE = "src/therapy/integrations/pipecat/pipeline.py"
RUNTIME = "src/therapy/integrations/pipecat/runtime.py"
APP_PY = "src/therapy/server/app.py"
APP_JS_V62 = "src/therapy/server/static/capture-v62/app.js"
CAPTURE_RUNTIME_JS_V62 = "src/therapy/server/static/capture-v62/capture-runtime.js"
E = "tests/suites/e2e"
INTEG = "tests/suites/integration"
LIFECYCLE_CARRIER = f"{E}/test_backgrounding_while_holding_preserves_an_unsent_partial.py"
AC17_CARRIER = (
    f"{E}/test_the_gap_between_the_answer_and_a_connected_peer_is_accounted_for.py"
    "::test_no_transport_is_torn_down_between_answer_and_connected"
)
AC17_ICE_LISTENERS = """    pc = connection;
    // Buffer every candidate the moment the peer exists, so none that arrives
    // before the answer is lost. The listener stays attached for the whole
    // attempt; after the answer flushes the buffer it keeps posting live.
    connection.addEventListener("icecandidate", (event) => {
      if (pc !== connection) return;
      if (!event.candidate) return; // end-of-candidates; the server needs none
      // A relay candidate proves the network has a path, and the no-relay
      // decision below can no longer read it from the posted SDP under trickle —
      // it now arrives on the wire here. Record it directly on the peer.
      if (event.candidate.candidate?.includes("typ relay")) {
        connection.__relayGathered = true;
      }
      if (!trickleFlushed) {
        pendingIceCandidates.push(event.candidate);
        return;
      }
      candidateDispatcher?.enqueue(event.candidate);
    });
    // Every reason a candidate failed to materialise, kept for the no-relay
    // error above to explain itself with. Deduplicated because the same relay
    // failing on both transports and every network interface says the same
    // thing several times over, and capped because a network that refuses
    // everything must not grow this for the length of the attempt.
    connection.addEventListener("icecandidateerror", (event) => {
      if (pc !== connection) return;
      const errors = connection.__candidateErrors || (connection.__candidateErrors = []);
      const reported =
        `${event.url || "?"} from ${event.address || "?"}:${event.port ?? "?"}`
        + ` -> ${event.errorCode} ${event.errorText || ""}`;
      if (errors.includes(reported) || errors.length >= 8) return;
      errors.push(reported);
    });
"""
AC5_STRANDED = (
    f"{E}/test_a_pending_voice_turn_does_not_survive_a_reload.py"
    "::test_a_pending_voice_turn_resolves_within_budget_after_a_reload[stranded]"
)

CATALOG: tuple[Mutation, ...] = (
    Mutation(
        key="AC-1",
        ac="AC-1",
        status="ready",
        file=APP_JS_V62,
        symbol="ensurePendingAudioTurnBubble",
        anchor=(
            '  const bubble = addMessage("user", I18n.t("voiceMessageSending"), null);\n'
            '  bubble.dataset.voicePending = "true";\n'
            "  bubble.dataset.clientTurnId = entry.turnId;\n"
        ),
        replacement=(
            '  const bubble = addMessage("user", I18n.t("voiceMessageWaiting"), null);\n'
            '  bubble.dataset.voicePending = "true";\n'
            "  bubble.dataset.clientTurnId = entry.turnId;\n"
        ),
        carrier="tests/suites/e2e/test_a_new_conversation_is_warm_before_the_first_press.py::test_a_press_before_warm_loses_nothing_and_shows_no_waiting_state",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-1",
        assertion_claim="press-before-warm-loses-nothing-and-shows-no-waiting-state",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
        ),
        fragments_any=(
            "the exact bubble from the field session",
            "flashed the 'waiting for the connection' state AC-1 forbids",
        ),
        failed_nodes=(
            "tests/suites/e2e/test_a_new_conversation_is_warm_before_the_first_press.py::test_a_press_before_warm_loses_nothing_and_shows_no_waiting_state",
        ),
        restart=False,
        note="Reverts the pending bubble to the forbidden waiting label while the offer answer is held. Window: release before channel open. Carrier execution on the pinned candidate is owed.",
        expected="RED only on the exact failed carrier and evaluated press-before-warm-loses-nothing-and-shows-no-waiting-state marker with a waiting-label failure at release or after confirmed delivery; each requires its corresponding assertion text and witnesses.",
    ),
    Mutation(
        key="AC-4",
        ac="AC-4",
        status="ready",
        file=APP_JS_V62,
        symbol="addMessage (voice playback metadata)",
        anchor="    div.dataset.audioUrl = audioUrl;\n",
        replacement='    div.dataset.audioUrl = "";\n',
        carrier="tests/suites/e2e/test_voice_real_pipeline.py::test_both_voice_messages_have_working_playback_live_and_after_returning",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-4",
        assertion_claim="playback_control",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("phase", "live"),
            ("role", "user"),
        ),
        fragments_all=("voice message had no working playback control",),
        failed_nodes=(
            "tests/suites/e2e/test_voice_real_pipeline.py::test_both_voice_messages_have_working_playback_live_and_after_returning",
        ),
        restart=False,
        note="Withholds the audio URL consumed by the shared playback observer. Window: first live user bubble through the 2 s control budget. Carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated playback_control marker with passed=False for the live user playback control; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-5",
        ac="AC-5",
        status="ready",
        file=APP_JS_V62,
        symbol="armAudioTurnResolutionBudget",
        anchor="function armAudioTurnResolutionBudget(entry) {\n  if (entry.resolutionTimer !== null) return;\n",
        replacement="function armAudioTurnResolutionBudget(entry) {\n  return;\n",
        carrier=AC5_STRANDED,
        lane="e2e",
        browser="chromium",
        assertion_id="AC-5",
        assertion_claim="a-pending-turn-settles-within-budget-after-a-reload",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("no_placeholder_left", False),
        ),
        fragments_all=("AC5_SETTLEMENT",),
        failed_nodes=(AC5_STRANDED,),
        restart=False,
        note="Disables the resolution timer without dropping the durable turn. Window: reload to the 35 s observation, beyond the unchanged 30 s budget. A delivered branch is VOID for this mutation; only a stranded pending bubble proves the reason. Carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated a-pending-turn-settles-within-budget-after-a-reload marker with no_placeholder_left=False; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-8",
        ac="AC-8",
        status="ready",
        file="src/therapy/integrations/pipecat/pipeline.py",
        symbol="run_bot.finish_the_answer_the_owner_left_behind",
        anchor="                while answer_work_in_flight():\n                    await asyncio.sleep(_ABANDONED_ANSWER_POLL_S)\n",
        replacement="                while False:\n                    await asyncio.sleep(_ABANDONED_ANSWER_POLL_S)\n",
        carrier="tests/suites/e2e/test_an_answer_being_written_survives_the_owner_backgrounding_the_app.py::test_an_answer_being_written_survives_the_owner_backgrounding_the_app",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-8",
        assertion_claim="an-answer-in-flight-when-the-app-hides-is-stored-with-its-own-audio",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("original_reply_detach_witnessed", True),
            ("original_reply_completed_after_detach", False),
        ),
        fragments_all=("and the answer did not survive",),
        failed_nodes=(
            "tests/suites/e2e/test_an_answer_being_written_survives_the_owner_backgrounding_the_app.py::test_an_answer_being_written_survives_the_owner_backgrounding_the_app",
        ),
        restart=True,
        note="Removes the worker-side departure wait, allowing teardown before the in-flight answer is durable. Window: hide during the witnessed model call through the carrier answer budget. Covers detach, not T1/T2 push transport. Carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated an-answer-in-flight-when-the-app-hides-is-stored-with-its-own-audio marker with a matched incomplete original reply after detach; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-9",
        ac="AC-9",
        status="ready",
        file="src/therapy/integrations/pipecat/pipeline.py",
        symbol="_text_only (transcript metadata projection)",
        anchor='def _text_only(message: Mapping[str, object]) -> dict[str, object]:\n    """A transcript message without its audio bookkeeping."""\n    text = dict(message)\n',
        replacement='def _text_only(message: Mapping[str, object]) -> dict[str, object]:\n    """A transcript message without its audio bookkeeping."""\n    text = {key: value for key, value in message.items() if key != "language"}\n',
        carrier="tests/suites/e2e/test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation.py::test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-9",
        assertion_claim="each-reply-follows-the-language-of-its-utterance",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("turns_heard_as_themselves", True),
            ("switch_detected_on_spoken_turns", True),
            ("each_turn_journalled_once", True),
            ("no_language_order_outlives_its_turn", True),
            ("reply_labels_match_full_text", False),
        ),
        fragments_all=(
            "the app labelled a reply with a language other than that of its full",
        ),
        failed_nodes=(
            "tests/suites/e2e/test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation.py::test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation[chromium]",
        ),
        restart=True,
        note="Drops the full-text language label when projecting held or direct assistant transcripts for publication. Text and synthesis are preserved. Window: before first utterance through second settled reply. Covers requirement 3; carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated each-reply-follows-the-language-of-its-utterance marker with reply_labels_match_full_text=False; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-11",
        ac="AC-11",
        status="ready",
        file=APP_JS_V62,
        symbol="renderPushState (unavailable paint)",
        anchor='  if (availability !== "available") {\n',
        replacement="  if (false) {\n",
        carrier="tests/suites/e2e/test_voice_messaging_still_works_in_the_foreground_when_push_cannot.py::test_missing_push_manager_labels_push_unavailable_in_real_app",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-11",
        assertion_claim="no-push-manager-labels-push-unavailable",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("push_control_not_inviting", False),
            ("no_page_errors_without_push_manager", True),
        ),
        fragments_all=(
            "PushManager is absent, yet the push control still invites a press",
        ),
        failed_nodes=(
            "tests/suites/e2e/test_voice_messaging_still_works_in_the_foreground_when_push_cannot.py::test_missing_push_manager_labels_push_unavailable_in_real_app",
        ),
        restart=False,
        note="Bypasses unavailable paint so a missing PushManager still offers the enable control. Window: page load through settled check-ins panel. Covers unavailable UI, not the foreground voice or denied-permission matrix. Carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated no-push-manager-labels-push-unavailable marker with push_control_not_inviting=False and no page errors; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-12",
        ac="AC-12",
        status="ready",
        file="src/therapy/voice/workers/arbitration.py",
        symbol="ArbitrationTable._broadcast",
        anchor="        holds = tuple(sorted(hold for slot in slots for hold in slot.holds))\n",
        replacement="        holds = ()\n",
        carrier="tests/suites/e2e/test_no_housekeeping_runs_while_i_wait_for_an_answer_in_another_worker.py::test_no_housekeeping_runs_while_i_wait_for_an_answer_in_another_worker",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-12",
        assertion_claim="no-housekeeping-runs-while-waiting-in-another-worker",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("conversations_in_two_workers", True),
            ("reply_started_in_window", True),
            ("housekeeping_in_flight_witnessed", True),
            ("in_flight_housekeeping_yielded", False),
        ),
        fragments_all=("a write-up on the model kept it while the owner waited",),
        failed_nodes=(
            "tests/suites/e2e/test_no_housekeeping_runs_while_i_wait_for_an_answer_in_another_worker.py::test_no_housekeeping_runs_while_i_wait_for_an_answer_in_another_worker",
        ),
        restart=True,
        note="Removes cross-worker floor holds from the arbitration broadcast, so running housekeeping no longer sees the floor that makes it yield. Owner-waiting admission state is preserved. Window: second-worker turn admission through its successful reply attempt. Covers the C2 arbitration mechanism, not the full control-segment timing matrix. Carrier execution is owed.",
        expected="RED only on the exact failed carrier and evaluated no-housekeeping-runs-while-waiting-in-another-worker marker with in_flight_housekeeping_yielded=False; unrelated failures are refused.",
    ),
    Mutation(
        key="AC-3",
        ac="AC-3",
        status="ready",
        file=PIPELINE,
        symbol="UserTurnAssembler._persist_and_confirm (claimed transcript publication)",
        anchor=(
            "            await self.push_frame(OutputTransportMessageUrgentFrame(message=message))\n"
            '            _count_data_channel("transcript", "sent")\n'
            "            if self._on_persisted is not None:\n"
        ),
        replacement=(
            "            transcripts = [message]\n"
            "            if claim_token is not None:\n"
            '                held: list[dict[str, object]] | None = getattr(self, "_ac3_held_transcripts", None)\n'
            "                if held is None:\n"
            "                    self._ac3_held_transcripts = [message]\n"
            "                    transcripts = []\n"
            "                else:\n"
            "                    transcripts.extend(held)\n"
            "                    held.clear()\n"
            "            for transcript in transcripts:\n"
            "                await self.push_frame(OutputTransportMessageUrgentFrame(message=transcript))\n"
            '                _count_data_channel("transcript", "sent")\n'
            "            if self._on_persisted is not None:\n"
        ),
        carrier=f"{E}/test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order.py"
        "::test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order",
        lane="loaded",
        browser="chromium",
        assertion_id="AC-3",
        fragments_any=(
            "the first utterance was not the first user message",
            "the second utterance did not arrive after the first user message",
            "the first utterance rendered in the wrong place or order",
            "the second utterance rendered in the wrong place or order",
            "the first utterance was stored outside its send-order position",
            "the second utterance was stored outside its send-order position",
        ),
        marker_expect=(
            ("passed", False),
            ("expected_count", 2),
            ("wire.count", 2),
            ("visible.count", 2),
            ("durable.count", 2),
        ),
        prior="V:43024-43146 (mutation #3, loaded mutate, RED on the ORDER clause); "
        "#1 VOID V:42780, #2 UNSOUND hang V:42884. At 94b984d4 the wait removal "
        "was VOID: A reached the wire before B was admitted.",
        note="Reverses publication of the first two persisted claimed transcripts in one "
        "assembler by holding the first until the second is ready, then publishing both "
        "on the ordered transport. Persistence, admission ACKs and reply scheduling "
        "continue while the first transcript is held. Runs as `loaded_arm.py mutate` "
        "against the shared calibration.",
        expected="RED on GATE_ASSERTION AC-3 `passed: false` with wire/visible/durable "
        "count == 2, both utterance identities in reverse wire order, and 'the first "
        "utterance was not the first user message'.",
    ),
    Mutation(
        key="AC-13",
        ac="AC-13",
        status="ready",
        file=RUNTIME,
        symbol="_default_pipeline_runner (launch seam inside watch_loop_around_seam)",
        anchor=(
            '    async with watch_loop_around_seam(blame="runtime._default_pipeline_runner"):\n'
            "        run_bot = await asyncio.to_thread(_load_run_bot)\n"
        ),
        replacement=(
            '    async with watch_loop_around_seam(blame="runtime._default_pipeline_runner"):\n'
            '        if target.persona == "luna":\n'
            "            run_bot = _load_run_bot()\n"
            '            __import__("time").sleep(2.0)\n'
            "        else:\n"
            "            run_bot = await asyncio.to_thread(_load_run_bot)\n"
        ),
        carrier=f"{E}/test_connecting_does_not_block_the_loop_that_drives_the_connection.py"
        "::test_the_first_connection_does_not_block_the_loop_it_is_negotiated_on",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-13",
        assertion_claim="launching-the-pipeline-does-not-stall-the-loop-it-was-negotiated-on",
        fragments_all=(
            "launching the pipeline blocked the event loop that had just negotiated that "
            "very connection",
        ),
        marker_expect=(
            ("pipeline_launched_in_window", True),
            ("launching_process_watcher_live_in_window", True),
            ("no_stall_blamed_on_the_launch_path", False),
        ),
        failed_nodes=("test_the_first_connection_does_not_block_the_loop_it_is_negotiated_on",),
        c2="S8 (runner starts in the worker under the slot's fence) + S6 (carrier gains a "
        "worker watcher-liveness witness) -> re-anchor at freeze",
        prior="V:35743-35764 (same edit, integration seam test only); real-e2e first time",
        note="The carrier explicitly selects the default persona Luna on the measured "
        "offer only. Priming keeps the off-loop load so it cannot rate-limit the "
        "measured stall. The 2 s sleep stands in for a cold import-lock wait on the "
        "warm server, as in V:35743.",
        expected="RED on GATE_ASSERTION AC-13 conjunct no_stall_blamed_on_the_launch_path "
        "= false, pipeline_launched_in_window = true; message 'launching the pipeline "
        "blocked the event loop that had just negotiated that very connection', "
        "connect_stalls[0].stalled_in startswith runtime._default_pipeline_runner, "
        "duration_ms ~2000. HOLE/VOID: launched witness false.",
    ),
    Mutation(
        key="AC-13-inference",
        ac="AC-13",
        status="no-carrier",
        file="src/therapy/inference/service.py",
        symbol="InferenceService._load -> pipeline.load_tts_synthesizer (one session, one engine)",
        anchor=None,
        replacement=None,
        carrier="(none)",
        lane="-",
        browser="-",
        assertion_id="-",
        c2="unchanged by C2 (inference is out of C2 scope)",
        prior="spec:825 / V:8384-8392 (designed against the in-process Kokoro session, never run)",
        note="No single mutation: (1) there is no per-request build to revert - the "
        "service builds one session + one Kokoro engine at _load and reuses them for "
        "its lifetime; un-sharing would be an injected build, not a revert; (2) even "
        "injected, it runs under the inference process's own GIL, so it cannot hold the "
        "loop that drives ICE/DTLS/SCTP (serving process now, worker after C2) - AC-13's "
        "property genuinely holds and a green is correct, not a VOID; (3) the loop "
        "carrier only watches the _default_pipeline_runner seam and the cold carrier "
        "runs cold_server in test mode (no inference process). The natural carrier for "
        "an inference-side request-path build is AC-14's, after C2 S5 makes inference "
        "declare_serving() so its builds are labelled operation=connection.",
    ),
    Mutation(
        key="AC-14-m1",
        ac="AC-14",
        status="ready",
        file=PIPELINE,
        symbol="prewarm_turn_detection (process-wide Silero session)",
        anchor=(
            "    with _silero_session_lock:\n"
            "        if _silero_session is None:\n"
            "            _silero_session = SileroOnnxModel(\n"
        ),
        replacement=(
            "    with _silero_session_lock:\n"
            "        if False:  # G-14 AC-14 m1: the Silero session is never shared\n"
            "            _silero_session = SileroOnnxModel(\n"
        ),
        carrier=f"{E}/test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect.py"
        "::test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-14",
        fragments_all=(
            "unallowlisted model artifact(s) on the request path",
            "silero_vad.onnx",
        ),
        marker_expect=(
            ("per_connection_build_witnessed", True),
            ("no_unallowlisted_request_path_build", False),
        ),
        c2="S2 (per-pipeline smart-turn analyzer) landed; worker calls announce_serving "
        "(voice/workers/service.py:229) and inference emits tts.voice.load (inference/service.py:671)",
        prior="V:57340-57346 (m1 RED: inference.session.load silero_vad.onnx 236.6 ms)",
        note="Unblocked: tts.voice.load witness landed in src/therapy/inference/service.py:643-681 "
        "(_bind_voice) and announce_serving landed in service.py:809 and voice/workers/service.py:229.",
        expected="RED on GATE_ASSERTION AC-14 conjunct no_unallowlisted_request_path_build "
        "= false with per_connection_build_witnessed = true; 'built 1 unallowlisted model "
        "artifact(s) on the request path', unallowlisted = [inference.session.load "
        "silero_vad.onnx]. VOID: no .load operation=connection logged (process never "
        "declared serving).",
    ),
    Mutation(
        key="AC-14-m2",
        ac="AC-14",
        status="no-carrier",
        file=PIPELINE,
        symbol="_kokoro_built_from_the_shared_session.from_the_shared_session",
        anchor=(
            "    def from_the_shared_session(model_path: str, voices_path: str) -> Kokoro:\n"
            "        return Kokoro.from_session(session, voices_path)\n"
        ),
        replacement=(
            "    def from_the_shared_session(model_path: str, voices_path: str) -> Kokoro:\n"
            '        __import__("time").sleep(0.06)\n'
            "        return Kokoro.from_session(session, voices_path)\n"
        ),
        carrier=f"{INTEG}/test_the_per_connection_voice_build_fits_its_budget.py"
        "::test_every_per_connection_voice_build_fits_the_budget",
        lane="test-integration",
        browser="-",
        assertion_id="-",
        fragments_all=("a per-connection voice build took", "of a 50.0 ms budget"),
        failed_nodes=("test_every_per_connection_voice_build_fits_the_budget",),
        c2="superseded by AC-14-m2-inference now that the contract times service._bind_voice",
        prior="V:57391-57395 (60 ms sleep -> 'took 72.9 ms of a 50.0 ms budget')",
        note="Superseded by AC-14-m2-inference: test_the_per_connection_voice_build_fits_its_budget.py "
        "now calls service._bind_voice directly instead of _SharedVoiceKokoroTTSService.",
        expected="Superseded; see AC-14-m2-inference.",
    ),
    Mutation(
        key="AC-14-m2-inference",
        ac="AC-14",
        status="ready",
        file="src/therapy/inference/service.py",
        symbol="_bind_voice (inference-side per-connection voice bind that emits tts.voice.load)",
        anchor=(
            "    try:\n"
            "        bound = synthesizer.bind(voice)\n"
            '        outcome = "success"\n'
            "        return bound\n"
        ),
        replacement=(
            "    try:\n"
            '        __import__("time").sleep(0.06)\n'
            "        bound = synthesizer.bind(voice)\n"
            '        outcome = "success"\n'
            "        return bound\n"
        ),
        carrier=f"{INTEG}/test_the_per_connection_voice_build_fits_its_budget.py"
        "::test_every_per_connection_voice_build_fits_the_budget",
        lane="test-integration",
        browser="-",
        assertion_id="-",
        fragments_all=("a per-conversation voice binding took", "of a 50.0 ms budget"),
        failed_nodes=("test_every_per_connection_voice_build_fits_the_budget",),
        c2="landed in src/therapy/inference/service.py:643-681 (_bind_voice)",
        prior="V:59459 (60 ms sleep -> 'took 64.6 ms of a 50.0 ms budget')",
        note="Times the inference-side _bind_voice path that emits tts.voice.load "
        "(src/therapy/inference/service.py:663-681).",
        expected="FAIL_K_UNKNOWN (no marker) on the contract node: 'a per-conversation voice "
        "binding took >=60 ms of a 50.0 ms budget'; AC14_BUILD_BUDGET max_ms >= 60.",
    ),
    Mutation(
        key="AC-16-midimport",
        ac="AC-16",
        status="ready",
        file=APP_PY,
        symbol="_the_voice_is_warm (no-supervisor branch: getattr guard)",
        anchor=(
            '    is_warm = getattr(module, "tts_is_warm", None)\n'
            "    if is_warm is None:\n"
            "        return False\n"
        ),
        replacement=(
            "    is_warm = module.tts_is_warm\n    if is_warm is None:\n        return False\n"
        ),
        carrier=f"{INTEG}/test_readiness_answers_while_models_import.py"
        "::test_readiness_answers_not_warm_while_pipeline_module_mid_import",
        lane="test-integration",
        browser="-",
        assertion_id="-",
        fragments_any=(
            "has no attribute 'tts_is_warm'",
            "/ready raised instead of answering while the pipeline module was mid-import",
        ),
        failed_nodes=(
            "test_readiness_answers_not_warm_while_pipeline_module_mid_import",
        ),
        c2="app.py is C1 WIP and moves under S5 (inference declares serving before warm) "
        "-> re-anchor at freeze",
        prior="V:1979-1990 (same edit -> AttributeError 500)",
        note="Covers only the no-inference-supervisor path (test mode / in-process). It "
        "does NOT discharge the plan's AC-16 G-14 on inference/worker readiness: see "
        "AC-16-inference.",
        expected="FAIL_K_UNKNOWN (no marker) on the mid-import node: AttributeError "
        "\"module 'therapy.integrations.pipecat.pipeline' has no attribute 'tts_is_warm'\" "
        "out of /ready.",
    ),
    Mutation(
        key="AC-16-inference",
        ac="AC-16",
        status="ready",
        file=APP_PY,
        symbol="_settled_model_warmth (models line requires the inference service warm)",
        anchor=(
            "    if not _inference_warm or (supervisor is not None and not supervisor.models_ready):\n"
            '        return "unavailable"\n'
        ),
        replacement=(
            "    if False:  # G-14 AC-16: models line ignores the inference service\n"
            '        return "unavailable"\n'
        ),
        carrier=f"{E}/test_an_inference_service_that_cannot_answer_is_never_reported_ready.py"
        "::test_ready_never_claims_the_speech_models_while_the_inference_service_cannot_answer",
        lane="e2e",
        browser="-",
        assertion_id="AC-16",
        fragments_all=(
            "/ready reported models: ready in",
            "while the inference service could not answer",
        ),
        marker_expect=(
            ("inference_outage_declared", True),
            ("outage_spanned_the_replacement", True),
            ("inference_warm_again", True),
            ("models_never_ready_while_inference_cannot_answer", False),
            ("tts_never_ready_while_inference_cannot_answer", True),
            ("ready_again_with_a_warm_replacement_hello", True),
        ),
        c2="re-anchored at app.py:199; carrier landed on supervised_fault_server",
        prior="V:59500 (RED, 166 of 166 /ready responses)",
        note="Carrier samples /ready across an inference GIL-hold outage until replacement "
        "is warm; disabling the inference guard in _settled_model_warmth leaves models: ready "
        "while tts: unavailable.",
        expected="RED on GATE_ASSERTION AC-16 conjunct "
        "models_never_ready_while_inference_cannot_answer=false while witnesses "
        "(inference_outage_declared, outage_spanned_the_replacement, inference_warm_again, "
        "tts_never_ready_while_inference_cannot_answer, "
        "ready_again_with_a_warm_replacement_hello) stay true.",
    ),
    Mutation(
        key="AC-2-lifecycle",
        ac="AC-10",
        status="ready",
        file=CAPTURE_RUNTIME_JS_V62,
        symbol="CaptureRuntime.#effect (retain a draft and omit its dispatch reservation)",
        anchor=(
            '      case "draft":\n'
            '      case "overlap":'
        ),
        replacement=(
            '      case "draft":\n'
            "        this.#store.retain(effect);\n"
            "        break;\n"
            '      case "overlap":'
        ),
        carrier=LIFECYCLE_CARRIER,
        lane="e2e",
        browser="chromium",
        assertion_id="AC-10",
        assertion_claim="backgrounding-left-no-orphaned-upload",
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("held_upload_reservation_observed", True),
            ("no_orphaned_upload", False),
        ),
        fragments_all=("orphaned voice upload",),
        failed_nodes=(f"{LIFECYCLE_CARRIER}::test_backgrounding_left_no_orphaned_upload",),
        passed_nodes=(
            f"{LIFECYCLE_CARRIER}::test_the_hold_started_and_the_button_reported_pressed",
            f"{LIFECYCLE_CARRIER}::test_hidden_ended_the_hold_as_lifecycle_not_cancel",
            f"{LIFECYCLE_CARRIER}::test_backgrounding_preserved_the_partial_audio",
            f"{LIFECYCLE_CARRIER}::test_backgrounding_released_the_recorder_and_audio_session",
        ),
        prior="V:42614-42645 (legacy outbox orphan red)",
        expected="RED on AC-10 no_orphaned_upload = false with the same held turn's "
        "dispatch reservation pending at drain expiry and the registered controls green.",
    ),
    Mutation(
        key="AC-2-lifecycle-commit",
        ac="AC-2",
        status="ready",
        file=APP_JS_V62,
        symbol="disconnectConversationForHiddenPage (release the native held turn before parking)",
        anchor="  const waitingForNativeCut = hasNativeReleasedTurn();\n",
        replacement=(
            "  if (ledgerCapture(captureGraph) && nativeGesture !== null) {\n"
            '    captureGraph.ledger.input({type: "release", id: nativeGesture, atUs: captureClockUs()});\n'
            "  }\n"
            "  const waitingForNativeCut = hasNativeReleasedTurn();\n"
        ),
        carrier=LIFECYCLE_CARRIER,
        lane="e2e",
        browser="chromium",
        assertion_id="AC-2",
        assertion_claim="backgrounded-partial-never-auto-committed",
        marker_expect=(
            ("foreground_window_closed", True),
            ("wire_messages_witnessed", True),
            ("passed", False),
        ),
        fragments_any=(
            "the unfinished recording was transcribed, so it was committed to the pipeline",
            "an assistant reply to the unfinished recording",
            "the server's own session history holds an assistant reply to the unfinished recording",
        ),
        failed_nodes=("test_backgrounded_partial_was_never_auto_committed_to_the_llm",),
        passed_nodes=(
            "test_the_hold_started_and_the_button_reported_pressed",
            "test_backgrounding_released_the_recorder_and_audio_session",
        ),
        prior="The r11 'slide back to commit' class (spec:521-523)",
        note="Release into the native ledger before the hide decides which released "
        "turns to drain and await.",
    ),
    Mutation(
        key="AC-17",
        ac="AC-17",
        status="ready",
        file=APP_JS_V62,
        symbol="connect() - BUNDLE policy and SCTP/audio creation order",
        anchor=(
            '    // `max-bundle`: a single DTLS transport carries every m-line, so the SCTP\n'
            "    // (data-channel) transport is never created standalone and then discarded\n"
            "    // during BUNDLE consolidation — which would emit a `dtls closed` on the\n"
            "    // discarded object mid-connect (AC-17).\n"
            '    connection = new RTCPeerConnection({ iceServers: servers, bundlePolicy: "max-bundle" });\n'
            + AC17_ICE_LISTENERS
            + "    // SCTP first makes the data-channel m-line the BUNDLE primary (mid 0). The\n"
            "    // browser/aiortc then discard the *audio* transport's standalone DTLS object\n"
            "    // during BUNDLE consolidation rather than `pc.sctp.transport` — which would\n"
            "    // otherwise emit an in-window `dtls closed` on the discarded object (AC-17).\n"
            '    dataChannel = connection.createDataChannel("chat", { ordered: true });\n'
            "    // Exactly one media transceiver. Pipecat assigns media by creation index\n"
            "    // (audio=0, video=1); the former addTrack + recvonly pair made a second\n"
            "    // audio m-line look like video. `sendrecv` carries the bot now and reserves\n"
            "    // the microphone sender that receives the late OS track without another\n"
            "    // offer. Keep it after SCTP: data-channel-first is AC-17's BUNDLE contract.\n"
            '    const audioTransceiver = connection.addTransceiver("audio", {\n'
            '      direction: "sendrecv",\n'
            "    });\n"
        ),
        replacement=(
            '    connection = new RTCPeerConnection({ iceServers: servers, bundlePolicy: "max-compat" });\n'
            + AC17_ICE_LISTENERS
            + '    const audioTransceiver = connection.addTransceiver("audio", {\n'
            '      direction: "sendrecv",\n'
            "    });\n"
            '    dataChannel = connection.createDataChannel("chat", { ordered: true });\n'
        ),
        carrier=AC17_CARRIER,
        lane="e2e",
        browser="chromium",
        assertion_id="AC-17",
        assertion_claim="no-dtls-teardown-between-the-answer-and-a-connected-peer",
        fragments_all=("AC-17 forbids a mid-connect teardown",),
        marker_expect=(
            ("evaluated", True),
            ("passed", False),
            ("answer_invocation_captured", True),
            ("answer_applied_captured", True),
            ("peer_reached_connected", True),
            ("dtls_listener_fired", True),
            ("no_dtls_teardown_mid_connect", False),
        ),
        failed_nodes=(AC17_CARRIER,),
        c2="client site untouched by C2 (section 7 item 3 only adds answer_shown=1 to the "
        "offer); the server-side BUNDLE consolidation runs in the worker after S8 - same "
        "aiortc -> stable",
        prior="V:40192-40238 (addTrack before createDataChannel -> dtls closed 68 ms after answer)",
        note="Create distinct audio and SCTP transports with max-compat and put audio first. "
        "Applying the bundled answer can discard the original SCTP transport and move "
        "SCTP to the audio transport. Audio stays transceiver index 0.",
        expected="RED on GATE_ASSERTION AC-17 conjunct no_dtls_teardown_mid_connect = false "
        "for the peer that applied the exact server answer, between invocation and "
        "that peer reaching connected.",
    ),
    Mutation(
        key="AC-7",
        ac="AC-7",
        status="ready",
        file=PIPELINE,
        symbol="_wrap_data_channel_send (after ordered display arbitration)",
        anchor=(
            "            await vendor_send(frame)\n"
            '            outcome = "written"\n'
        ),
        replacement=(
            "            await vendor_send(frame)\n"
            '            if type_class == "transcript" and isinstance(frame.message, dict) and frame.message.get("role") == "assistant":\n'
            "                await vendor_send(frame)\n"
            '            outcome = "written"\n'
        ),
        carrier=f"{E}/test_every_utterance_receives_exactly_one_assistant_reply.py"
        "::test_close_utterances_are_each_answered_exactly_once",
        lane="e2e",
        browser="chromium",
        assertion_id="AC-7",
        assertion_claim="client_receives_one_audio_reply_per_close_turn_boundary",
        marker_expect=(("evaluated", True), ("passed", False)),
        failed_nodes=(
            f"{E}/test_every_utterance_receives_exactly_one_assistant_reply.py"
            "::test_close_utterances_are_each_answered_exactly_once",
        ),
        fragments_all=(
            "the client must receive one audio-bearing transcript per reply boundary",
        ),
        prior="V:58271-58272 (archiver mutation, RED at 5fb4ffc)",
        note="The transport sees both inline-audio and preview transcripts after "
        "display arbitration. The existing audio attachment still applies to both copies.",
        expected="RED on excess client assistant transcripts, each with audio, "
        "while the reply boundaries and archives still complete once.",
    ),
    Mutation(
        key="AC-15-bs1",
        ac="AC-15",
        status="ready",
        file=PIPELINE,
        symbol="load_off_the_event_loop (instrumented background offload)",
        anchor="    return await run_in_thread(WorkloadClass.BACKGROUND, build)\n",
        replacement="    return await asyncio.to_thread(build)\n",
        carrier=f"{INTEG}/test_starting_a_bot_does_not_block_the_server.py"
        "::test_a_load_handed_off_the_loop_is_seen_by_the_executor_queue_wait_metric",
        lane="test-integration",
        browser="-",
        assertion_id="-",
        fragments_all=(
            "a model load handed off the loop queued where the executor queue-wait "
            "metric could not see it",
        ),
        failed_nodes=(
            "test_a_load_handed_off_the_loop_is_seen_by_the_executor_queue_wait_metric",
        ),
        prior="certification-map.md:330 cites historical BS1 RED at VERIFICATION.md:59376",
        note="Anchor audited on 7e93b19a. Carrier execution at the frozen candidate is owed; "
        "this covers BS1 only, not AC-15's other blind spots.",
        expected="The build still runs off the loop, but waits is empty instead of "
        "[{workload_class: background}]; the named queue-wait assertion must fail.",
    ),
)

BY_KEY = {m.key: m for m in CATALOG}

UNREGISTERED_ACS: dict[str, str] = {
    "AC-6": "the unheard reply AC-6 mutated no longer exists; no site reintroduces one",
}


# Source copies must match the audited candidate. Git checkouts use HEAD and index.
COPY_SHA256 = {
    "src/therapy/voice/workers/arbitration.py": "be99f467dd25d1b541af85807973d9681818c09721050d699a9e9189950cca20",
    "src/therapy/integrations/pipecat/pipeline.py": "5081918adfefe7a8c05a740673817b344e3e5f3749a8ad26475cfb184f1c0234",
    "src/therapy/integrations/pipecat/runtime.py": "f4a752c35bb9104b2248f85f846e831aeb41a31898530a787b291b40025e132f",
    "src/therapy/server/app.py": "2dad094fe0403d73fc100186343771c4b90f481a8435c24ff5d94caab98fd897",
    "src/therapy/server/static/app.js": "4a0f3294665717c2ad50c41affe65edb3e212fd5f7e7b385b03f65270ca5ec74",
    APP_JS_V62: "f2c43689372ab008135282e6f9f281e2b7684a023cff6371cbd28140bdc04ac5",
    CAPTURE_RUNTIME_JS_V62: "5f1f4477499fbc7b94d307e5e1cab1ca97ea9495aedccea42f9350f4f4677a2d",
    "src/therapy/inference/service.py": "5cb787bebbea9b1bd0926d87f7eb2e3e2833f8e456b1c9a310b11610c2ac746e",
}

# --- helpers -------------------------------------------------------------------


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # identity check, not security


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _line_of(text: str, needle: str) -> int:
    return text[: text.index(needle)].count("\n") + 1


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _control(repo: Path) -> Path:
    return repo / ".e2e-tmp/g14-control"


@contextmanager
def _candidate_lock(repo: Path) -> Generator[None]:
    control = _control(repo)
    control.mkdir(parents=True, exist_ok=True)
    with (control / "lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _exchange(first: Path, second: Path) -> None:
    if sys.platform != "linux":
        raise Refused("atomic source exchange requires Linux renameat2")
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError:
        raise Refused("atomic source exchange is unavailable") from None
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    # AT_FDCWD=-100, RENAME_EXCHANGE=2: retain the actual displaced inode.
    if rename(-100, os.fsencode(first), -100, os.fsencode(second), 2) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(second))


def _replace_target(
    repo: Path, path: Path, data: bytes, mode: int, expected: bytes
) -> None:
    staging = _control(repo)
    staging.mkdir(parents=True, exist_ok=True)
    if staging.stat().st_dev != path.parent.stat().st_dev:
        raise Refused("staging and target must be on the same filesystem")
    before = path.stat()
    if stat.S_IMODE(before.st_mode) != mode:
        raise Refused(f"{path}: source mode changed; recovery state retained")
    fd, name = tempfile.mkstemp(prefix="source-", dir=staging)
    temporary = Path(name)
    retained = False
    try:
        with os.fdopen(fd, "wb") as handle:
            if handle.write(data) != len(data):
                raise OSError("short source write")
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        if path.read_bytes() != expected:
            raise Refused(
                f"{path}: target changed while staging; recovery state retained"
            )
        print(f"RETAINED {temporary}", flush=True)
        retained = True
        _exchange(temporary, path)
        displaced = temporary.stat()
        if (
            displaced.st_dev,
            displaced.st_ino,
            displaced.st_mtime_ns,
            stat.S_IMODE(displaced.st_mode),
        ) != (
            before.st_dev,
            before.st_ino,
            before.st_mtime_ns,
            mode,
        ) or temporary.read_bytes() != expected:
            raise Refused(
                f"{path}: source changed during exchange; displaced file retained at {temporary}"
            )
    finally:
        if not retained:
            temporary.unlink(missing_ok=True)


def _target(repo: Path, m: Mutation) -> Path:
    path = (repo / m.file).resolve()
    if not path.is_relative_to(repo):
        raise Refused(f"{m.key}: target escapes the candidate root")
    return path


def _clean_baseline(repo: Path, m: Mutation, original: bytes, mode: int) -> None:
    root = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    )
    if root.returncode == 0 and Path(root.stdout.strip()).resolve() == repo:
        for revision in (f"HEAD:{m.file}", f":{m.file}"):
            blob = subprocess.run(
                ["git", "-C", str(repo), "show", revision],
                capture_output=True,
            )
            if blob.returncode != 0 or blob.stdout != original:
                raise Refused(f"{m.key}: dirty target relative to {revision}")
        expected_mode = b"100755" if mode & stat.S_IXUSR else b"100644"
        for command in (("ls-tree", "HEAD"), ("ls-files", "--stage")):
            entry = subprocess.run(
                ["git", "-C", str(repo), *command, "--", m.file],
                capture_output=True,
            )
            if entry.returncode != 0 or entry.stdout.split(b" ", 1)[0] != expected_mode:
                raise Refused(
                    f"{m.key}: dirty executable mode relative to {command[0]}"
                )
    elif hashlib.sha256(original).hexdigest() != COPY_SHA256[m.file]:
        raise Refused(f"{m.key}: source copy differs from the audited candidate blob")


def _bound_target(repo: Path, key: str, meta: dict[str, object]) -> Path:
    m = _entry(key)
    path = _target(repo, m)
    if (
        meta.get("repo") != str(repo)
        or meta.get("key") != key
        or meta.get("file") != m.file
        or meta.get("abs_path") != str(path)
    ):
        raise Refused(f"{key}: recovery state belongs to another checkout or target")
    return path


def _reservation(repo: Path, state: Path, key: str) -> Path:
    path = _control(repo) / "active"
    if path.exists():
        meta = json.loads(path.read_text())
        if meta != {"key": key, "state": str(state)}:
            raise Refused(
                "another mutation owns this candidate; recovery state retained"
            )
    return path


class Refused(Exception):
    """An unsafe operation was refused; source edits are preserved."""


def _entry(key: str) -> Mutation:
    try:
        return BY_KEY[key]
    except KeyError:
        raise Refused(f"unknown key {key!r}; known: {', '.join(BY_KEY)}") from None


def _sidecars(state: Path) -> list[Path]:
    return sorted(state.glob("*.json")) if state.is_dir() else []


def _sidecar_paths(state: Path, key: str) -> tuple[Path, Path]:
    return state / f"{key}.json", state / f"{key}.orig"


# --- subcommands ----------------------------------------------------------------


def cmd_list(_: argparse.Namespace) -> int:
    for m in CATALOG:
        print(f"{m.key:<24} {m.status:<11} {m.lane:<16} {m.file}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    m = _entry(args.key)
    record: dict[str, object] = asdict(m)
    if args.field is None:
        print(json.dumps(record, indent=2, default=str))
        return 0
    if args.field not in record:
        raise Refused(f"no field {args.field!r}; fields: {', '.join(record)}")
    value = record[args.field]
    if isinstance(value, bool):
        print("yes" if value else "no")
    elif isinstance(value, (list, tuple)):
        for item in cast(tuple[object, ...] | list[object], value):
            print(item if not isinstance(item, (list, tuple)) else json.dumps(item))
    elif value is None:
        print("")
    else:
        print(value)
    return 0


def _inspect(repo: Path, m: Mutation) -> tuple[str, str]:
    """(verdict, detail) for one entry on the current tree; never writes."""
    if m.anchor is None or m.replacement is None:
        if m.status == "no-carrier":
            return "NO-SITE", "no single revert-mutation exists (see catalog note)"
        return "PENDING", f"no anchor yet: {m.c2}"
    path = repo / m.file
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return "MISSING-FILE", str(path)
    count = text.count(m.anchor)
    if count == 1:
        line = _line_of(text, m.anchor)
        already = text.count(m.replacement) and m.replacement not in m.anchor
        flag = (
            " (replacement text ALSO present: tree already mutated?)" if already else ""
        )
        return "OK", f"{m.file}:{line} md5={_md5(text.encode())}{flag}"
    if count == 0:
        mutated = m.replacement in text
        return (
            "MISSING",
            f"{m.file}: anchor not found"
            + (
                " - replacement present: this mutation is APPLIED"
                if mutated
                else " - re-anchor"
            ),
        )
    return "DUPLICATE", f"{m.file}: anchor found {count} times - lengthen it"


def cmd_check(args: argparse.Namespace) -> int:
    repo: Path = args.repo
    errors = pending = 0
    print(f"G-14 catalog check @ {repo} (read-only) {_utc()}")
    for sidecar in _sidecars(args.state):
        print(
            f"  APPLIED  {sidecar.stem}: a mutation is currently applied (sidecar {sidecar})"
        )
        errors += 1
    for m in CATALOG:
        verdict, detail = _inspect(repo, m)
        if verdict in ("PENDING", "NO-SITE"):
            pending += 1
        elif verdict != "OK":
            errors += 1
        print(f"  {verdict:<12} {m.key:<22} [{m.status}] {detail}")
    for ac, reason in UNREGISTERED_ACS.items():
        print(f"  UNREGISTERED {ac:<22} {reason}")
        pending += 1
    print(f"result: {errors} error(s), {pending} pending")
    if errors:
        return 1
    return 3 if pending else 0


def cmd_diff(args: argparse.Namespace) -> int:
    m = _entry(args.key)
    verdict, detail = _inspect(args.repo, m)
    if verdict != "OK":
        raise Refused(f"{m.key}: {verdict} {detail}")
    assert m.anchor is not None
    assert m.replacement is not None
    text = (args.repo / m.file).read_text(encoding="utf-8")
    mutated = text.replace(m.anchor, m.replacement, 1)
    sys.stdout.writelines(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            mutated.splitlines(keepends=True),
            fromfile=f"a/{m.file}",
            tofile=f"b/{m.file}",
        )
    )
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    m = _entry(args.key)
    state: Path = args.state
    if (_control(args.repo) / "active").exists():
        raise Refused("one mutation per candidate: already applied; restore it first")
    if m.status not in APPLICABLE and not args.force_status:
        raise Refused(f"{m.key} is {m.status!r}: {m.note or m.c2}")
    active = _sidecars(state)
    if active:
        raise Refused(
            "one mutation per run (spec G-14 r14): already applied: "
            + ", ".join(p.stem for p in active)
        )
    if m.anchor is None or m.replacement is None:
        raise Refused(f"{m.key} has no anchor yet")
    path = _target(args.repo, m)
    mode = stat.S_IMODE(path.stat().st_mode)
    original = path.read_bytes()
    text = original.decode("utf-8")
    count = text.count(m.anchor)
    if count != 1:
        raise Refused(
            f"{m.key}: anchor found {count}x in {m.file} (need exactly 1); re-anchor"
        )
    mutated_text = text.replace(m.anchor, m.replacement, 1)
    mutated = mutated_text.encode("utf-8")
    if mutated == original:
        raise Refused(f"{m.key}: replacement equals anchor")
    _clean_baseline(args.repo, m, original, mode)
    meta_path, orig_path = _sidecar_paths(state, m.key)
    state.mkdir(parents=True, exist_ok=True)
    meta = {
        "key": m.key,
        "ac": m.ac,
        "file": m.file,
        "abs_path": str(path),
        "repo": str(args.repo),
        "line": _line_of(text, m.anchor),
        "md5_before": _md5(original),
        "md5_after": _md5(mutated),
        "size_before": len(original),
        "mode": mode,
        "applied_at": _utc(),
        "anchor_b64": base64.b64encode(m.anchor.encode()).decode(),
        "replacement_b64": base64.b64encode(m.replacement.encode()).decode(),
    }
    # Sidecar first, so a crash between the two writes is always restorable.
    _atomic_write(orig_path, original)
    if _md5(orig_path.read_bytes()) != meta["md5_before"]:
        orig_path.unlink(missing_ok=True)
        raise Refused("sidecar copy of the original did not verify; nothing applied")
    _atomic_write(meta_path, json.dumps(meta, indent=2).encode())
    _atomic_write(
        _control(args.repo) / "active",
        json.dumps({"key": m.key, "state": str(state)}).encode(),
    )
    _replace_target(args.repo, path, mutated, mode, original)
    print(
        f"APPLIED {m.key} {m.file}:{meta['line']} md5_before={meta['md5_before']} "
        f"md5_after={meta['md5_after']} at={meta['applied_at']}"
    )
    return 0


def _load_meta(state: Path, key: str) -> dict[str, object]:
    meta_path, _ = _sidecar_paths(state, key)
    if not meta_path.is_file():
        raise Refused(f"{key}: no sidecar in {state} (not applied by this tool)")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def cmd_verify(args: argparse.Namespace) -> int:
    meta = _load_meta(args.state, args.key)
    path = _bound_target(args.repo, args.key, meta)
    _reservation(args.repo, args.state, args.key)
    current = _md5(path.read_bytes())
    if current != meta["md5_after"]:
        print(
            f"CHANGED {args.key}: md5 {current} != applied {meta['md5_after']}",
            file=sys.stderr,
        )
        return 1
    print(f"IN-PLACE {args.key} md5={current}")
    return 0


def _restore_one(repo: Path, state: Path, key: str) -> int:
    meta = _load_meta(state, key)
    path = _bound_target(repo, key, meta)
    reservation = _reservation(repo, state, key)
    meta_path, orig_path = _sidecar_paths(state, key)
    original = orig_path.read_bytes()
    if _md5(original) != meta["md5_before"]:
        print(
            f"ERROR: {key}: sidecar original is corrupt; NOT restoring", file=sys.stderr
        )
        return 1
    mode = int(str(meta["mode"]))
    current = path.read_bytes()
    if stat.S_IMODE(path.stat().st_mode) != mode:
        raise Refused(
            f"{key}: target mode was locally edited; target and recovery state retained"
        )
    if _md5(current) not in (meta["md5_after"], meta["md5_before"]):
        raise Refused(
            f"{key}: target was locally edited; target and recovery state retained"
        )
    _replace_target(repo, path, original, mode, current)
    restored = _md5(path.read_bytes())
    restored_mode = stat.S_IMODE(path.stat().st_mode)
    if restored != meta["md5_before"] or restored_mode != mode:
        want = meta["md5_before"]
        print(
            f"ERROR: {key}: restored md5={restored}, mode={restored_mode:o}; "
            f"expected md5={want}, mode={mode:o}; sidecar kept",
            file=sys.stderr,
        )
        return 1
    meta_path.unlink()
    orig_path.unlink()
    reservation.unlink(missing_ok=True)
    print(f"RESTORED {key} {meta['file']} md5={restored} == md5_before")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    if args.any_applied:
        sidecars = _sidecars(args.state)
        if not sidecars:
            print("nothing applied")
            return 0
        return max(_restore_one(args.repo, args.state, p.stem) for p in sidecars)
    if args.key is None:
        raise Refused("restore needs KEY or --any")
    _entry(args.key)
    return _restore_one(args.repo, args.state, args.key)


def cmd_status(args: argparse.Namespace) -> int:
    sidecars = _sidecars(args.state)
    if not sidecars:
        print("nothing applied")
        return 0
    for p in sidecars:
        meta = json.loads(p.read_text(encoding="utf-8"))
        print(
            f"APPLIED {meta['key']} {meta['file']}:{meta['line']} since {meta['applied_at']}"
        )
    return 1


# --- red-check ------------------------------------------------------------------

_MARKER = re.compile(
    r"^(?:(?P<node>tests/\S+::\S+)[ \t]+)?GATE_ASSERTION (?P<body>\{[^\n]*\})[ \t]*$",
    re.MULTILINE,
)
_COHERENT_ACS = frozenset(
    {
        "AC-1", "AC-2-lifecycle", "AC-4", "AC-5", "AC-6", "AC-7", "AC-8",
        "AC-9", "AC-11", "AC-12", "AC-17",
    }
)
_SUMMARY = re.compile(r"^(PASSED|FAILED|ERROR)[ \t]+(\S+)", re.MULTILINE)
_MISSING = object()


def _resolve(marker: dict[str, object], path: str) -> object:
    """A dotted path into the marker; a bare name is conjuncts.<name>, else top level."""
    if "." not in path:
        conjuncts = marker.get("conjuncts")
        if isinstance(conjuncts, dict) and path in conjuncts:
            return cast(dict[str, object], conjuncts)[path]
        return marker.get(path, _MISSING)
    parts = path.split(".")
    node: object = marker.get(parts[0], _MISSING)
    for part in parts[1:]:
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = cast(dict[str, object], node)[part]
    return node


def _node_outcomes(text: str, *, exact: bool = False) -> dict[str, set[str]]:
    outcomes: dict[str, set[str]] = {}
    for status, nodeid in _SUMMARY.findall(text):
        if exact:
            outcomes.setdefault(nodeid, set()).add(status)
        else:
            name = nodeid.split("::")[-1].split("[")[0]
            outcomes.setdefault(name, set()).add(status)
            outcomes.setdefault(nodeid.split("[")[0], set()).add(status)
    return outcomes


def _matches(
    marker: dict[str, object], expected: tuple[tuple[str, object], ...]
) -> bool:
    for path, want in expected:
        value = (
            marker.get(path, _MISSING)
            if path in {"evaluated", "passed", "phase", "role"}
            else _resolve(marker, path)
        )
        if type(value) is not type(want) or value != want:
            return False
    return True


_PROGRESS_NODE = re.compile(r"^(tests/\S+::\S+)(?:[ \t]+|$)", re.MULTILINE)
_SECTION = re.compile(
    r"^_+ (?P<name>test_\S+) _+[ \t]*\n(?P<body>.*?)(?=^_+ test_\S+ _+[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)


def _known_nodes(text: str) -> set[str]:
    return set(_PROGRESS_NODE.findall(text)) | {
        node for _, node in _SUMMARY.findall(text) if "::" in node
    }


def _failure_sections(text: str) -> list[tuple[int, str, str]]:
    nodes = _known_nodes(text)
    sections: list[tuple[int, str, str]] = []
    for section in _SECTION.finditer(text):
        body = section.group("body")
        owners = [
            node
            for node in nodes
            if node.partition("::")[2] == section.group("name")
            and re.search(
                rf"^{re.escape(node.partition('::')[0])}:\d+:(?: \w+)?$",
                body,
                re.MULTILINE,
            )
        ]
        if len(owners) == 1:
            sections.append((section.start(), owners[0], body))
    return sections


def _carrier_evidence(m: Mutation, text: str) -> str:
    nodes = _known_nodes(text)
    owner = next(iter(nodes)) if len(nodes) == 1 else None
    sections = {start: node for start, node, _ in _failure_sections(text)}
    evidence: list[str] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        progress = _PROGRESS_NODE.match(line)
        summary = _SUMMARY.match(line)
        if progress:
            owner = progress.group(1)
        elif re.match(r"^_+ test_\S+ _+[ \t]*$", line):
            owner = sections.get(offset)
        elif line.startswith("="):
            owner = None
        if summary:
            if summary.group(2) in m.failed_nodes:
                evidence.append(line)
        elif owner in m.failed_nodes:
            evidence.append(line)
        if line.strip() in {"FAILED", "PASSED", "ERROR", "SKIPPED"}:
            owner = None
        offset += len(line)
    return "".join(evidence)


def _failure_messages(m: Mutation, text: str) -> list[str]:
    messages: list[str] = []
    section_nodes: set[str] = set()
    for _, node, body in _failure_sections(text):
        if node not in m.failed_nodes:
            continue
        section_nodes.add(node)
        body = re.split(
            r"^(?:The above exception was the direct cause of the following exception:|"
            r"During handling of the above exception, another exception occurred:)[ \t]*$",
            body,
            flags=re.MULTILINE,
        )[-1]
        terminals = list(
            re.finditer(r"^\S+:\d+: (?P<type>[\w.]+)$", body, re.MULTILINE)
        )
        if not terminals:
            continue
        terminal = terminals[-1]
        blocks = list(
            re.finditer(
                r"^E[ \t]+(?P<type>[A-Za-z_][\w.]*)(?::[ \t]*(?P<message>[^\n]*))?(?:\nE[ \t]+[^\n]*)*$",
                body[: terminal.start()],
                re.MULTILINE,
            )
        )
        if not blocks:
            continue
        failure = blocks[-1]
        if (
            failure.group("type").split(".")[-1]
            == terminal.group("type").split(".")[-1]
        ):
            messages.append(
                f"{failure.group('type')}: {failure.group('message') or ''}"
            )
    messages.extend(
        message
        for node, message in re.findall(
            r"^FAILED (\S+) - ([^\n]*)$", text, re.MULTILINE
        )
        if node in m.failed_nodes and node not in section_nodes
    )
    return messages


def _missing_playback_url(m: Mutation, text: str) -> bool:
    details = _failure_messages(m, text)
    for match in re.finditer(
        r"^(?:E\s+)?AssertionError: [^\n]*?\bdom=(\{[^\n]*\})[ \t]*$",
        "\n".join(details),
        re.MULTILINE,
    ):
        try:
            decoded = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(decoded, dict):
            continue
        bubbles = cast(dict[str, object], decoded).get("bubbles")
        if not isinstance(bubbles, list):
            continue
        users: list[dict[str, object]] = []
        for value in cast(list[object], bubbles):
            if not isinstance(value, dict):
                continue
            bubble = cast(dict[str, object], value)
            classes = str(bubble.get("className", "")).split()
            if "msg" in classes and "user" in classes:
                users.append(bubble)
        if len(users) != 1:
            continue
        bubble = users[0]
        dataset = bubble.get("dataset")
        if not isinstance(dataset, dict):
            continue
        data = cast(dict[str, object], dataset)
        if (
            bubble.get("audioUrl", _MISSING) is None
            and bubble.get("hasWave") is False
            and bool(bubble.get("transcript"))
            and data.get("audioUrl", "") == ""
            and not any(
                data.get(key) for key in ("voicePending", "voiceUnheard", "voiceUnsent")
            )
        ):
            return True
    return False


def _ac8_detach_evidence(marker: dict[str, object]) -> bool:
    events = _resolve(marker, "measured.server_answer_events")
    if not isinstance(events, list):
        return False
    seen = cast(list[object], events)
    return (
        _resolve(marker, "measured.original_reply_terminal_after_detach") == "incomplete"
        and "voice.answer_detached:started" in seen
        and "voice.answer_detached:success" in seen
        and "llm.attempt:incomplete" in seen
        and seen.index("voice.answer_detached:started")
        < seen.index("voice.answer_detached:success")
        < seen.index("llm.attempt:incomplete")
        and not any(
            isinstance(event, str) and event.startswith("voice.reply_stopped:")
            for event in seen[
                seen.index("voice.answer_detached:started") + 1 : seen.index(
                    "voice.answer_detached:success"
                )
            ]
        )
        and "voice.answer_detached:cancelled" not in seen
        and "voice.answer_detached:timeout" not in seen
        and "llm.attempt:error" not in seen
    )


def _mutation_reason(m: Mutation, marker: dict[str, object], text: str) -> bool:
    failures = _failure_messages(m, text)
    if m.key == "AC-2-lifecycle":
        held = _resolve(marker, "measured.held_reservation_ids")
        pending = _resolve(marker, "measured.dispatch_pending_at_drain")
        return (
            isinstance(held, list)
            and isinstance(pending, list)
            and any(
                isinstance(turn, str) and turn and turn in cast(list[object], pending)
                for turn in cast(list[object], held)
            )
            and any(
                failure.startswith("AssertionError: backgrounding left an orphaned voice upload")
                for failure in failures
            )
        )
    if m.key == "AC-17":
        peer = _resolve(marker, "witness.browser_peer")
        return (
            type(peer) is int
            and peer > 0
            and _matches(marker, (("measured.teardown_peer", peer),))
            and any(
                failure.startswith("AssertionError: a DTLS transport was torn down")
                and m.fragments_all[0] in failure
                for failure in failures
            )
        )
    if m.key == "AC-1":
        release = _matches(marker, (("no_waiting_state_at_release", False),))
        delivered = _matches(
            marker,
            (
                ("no_waiting_state_at_release", True),
                ("turn_confirmed_by_server", True),
                ("single_user_message_rendered", True),
                ("no_waiting_state_after_delivery", False),
            ),
        )
        return any(
            (release and "the exact bubble from the field session" in failure)
            or (
                delivered
                and "flashed the 'waiting for the connection' state AC-1 forbids"
                in failure
            )
            for failure in failures
            if failure.startswith("AssertionError:")
        )
    if m.key == "AC-4":
        return marker.get("control_at_ms", _MISSING) is None and _missing_playback_url(
            m, text
        )
    if m.key == "AC-5":
        return _matches(
            marker,
            (
                ("measured.settlement.pending", 1),
                ("measured.settlement.delivered", 0),
                ("measured.settlement.stranded", 0),
                ("measured.settlement.unheard", 0),
            ),
        ) and any(
            re.fullmatch(
                r"(?:playwright\._impl\._errors\.)?TimeoutError: "
                r"Page\.wait_for_function: Timeout 35000ms exceeded\.",
                failure,
            )
            is not None
            or failure.startswith("AssertionError: a placeholder outlived the budget")
            for failure in failures
        )
    if m.key == "AC-7":
        boundaries = _resolve(marker, "measured.boundary_count")
        replies = _resolve(marker, "measured.assistant_transcript_count")
        audio = _resolve(marker, "measured.assistant_reply_has_audio")
        return (
            type(boundaries) is int
            and boundaries in {1, 2}
            and type(replies) is int
            and replies > boundaries
            and isinstance(audio, list)
            and len(cast(list[object], audio)) == replies
            and all(value is True for value in cast(list[object], audio))
            and any(
                failure.startswith(f"AssertionError: {m.fragments_all[0]}")
                for failure in failures
            )
        )
    if m.key == "AC-8":
        prefix = (
            "AssertionError: the owner backgrounded the app while their answer was being written "
            "and the answer did not survive"
        )
        return _ac8_detach_evidence(marker) and any(
            failure.startswith(
                (
                    prefix + ": a reply model call was in flight",
                    prefix + " on the original attempt: ",
                )
            )
            for failure in failures
        )
    if m.key == "AC-9":
        languages = _resolve(marker, "measured.reply_languages")
        return (
            _resolve(marker, "measured.reply_labels") == [None, None]
            and isinstance(languages, list)
            and len(cast(list[object], languages)) == 2
            and all(
                isinstance(value, str) and bool(value)
                for value in cast(list[object], languages)
            )
        )
    return True


def _ac3_reversed_wire(marker: dict[str, object]) -> bool:
    pair = (_resolve(marker, "wire.texts"), marker.get("expected_texts"))
    for texts in pair:
        if not isinstance(texts, list):
            return False
        entries = cast(list[object], texts)
        if len(entries) != 2 or not all(isinstance(text, str) for text in entries):
            return False
    wire, expected = cast(tuple[list[str], list[str]], pair)
    # Resolve the carrier's pure predicate even when the CLI runs with python -I.
    identity = runpy.run_path(str(DEFAULT_REPO / "tests/suites/e2e/transcript_identity.py"))
    identify = cast(Callable[[list[str], list[str]], bool], identity["transcripts_identify"])
    return identify(wire, expected[::-1])


def cmd_red_check(args: argparse.Namespace) -> int:
    m = _entry(args.key)
    if not (m.fragments_any or m.fragments_all or m.marker_expect or m.failed_nodes):
        raise Refused(f"{m.key}: no own-reason expectations registered")
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    full_text = text
    if m.key in _COHERENT_ACS:
        text = _carrier_evidence(m, text)
    problems: list[str] = []
    blind: list[str] = []
    passed: list[str] = []

    if m.fragments_any:
        hit = [f for f in m.fragments_any if f in text]
        found = f"hit {hit[0]!r}" if hit else "none present"
        (passed if hit else problems).append(f"fragments_any {found}")
    for fragment in m.fragments_all:
        (passed if fragment in text else problems).append(f"fragment {fragment!r}")

    if m.marker_expect:
        markers: list[dict[str, object]] = []
        for match in _MARKER.finditer(text):
            try:
                if m.key in _COHERENT_ACS and match.group("node") not in (
                    None,
                    *m.failed_nodes,
                ):
                    continue
                decoded = json.loads(match.group("body"))
            except ValueError:
                problems.append("malformed GATE_ASSERTION line")
                continue
            if isinstance(decoded, dict):
                marker = cast(dict[str, object], decoded)
                if marker.get("ac", marker.get("id")) == m.assertion_id and (
                    not m.assertion_claim or marker.get("claim") == m.assertion_claim
                ):
                    markers.append(marker)
        if not markers:
            problems.append(f"no GATE_ASSERTION for {m.assertion_id}")
        if m.key in _COHERENT_ACS:
            complete = [mk for mk in markers if _matches(mk, m.marker_expect)]
            if any(_mutation_reason(m, mk, text) for mk in complete):
                passed.append("one complete own-reason observation")
            else:
                problems.append("no complete marker with the mutation's consequence")
                witnesses = tuple(
                    (path, want) for path, want in m.marker_expect if want is True
                )
                if markers and not any(_matches(mk, witnesses) for mk in markers):
                    blind.append("no single marker contains all observation witnesses")
                if m.key == "AC-8" and complete and not any(
                    _ac8_detach_evidence(mk) for mk in complete
                ):
                    blind.append(
                        "the original reply did not witness a successful detach wait followed by its incomplete terminal"
                    )
        else:
            for path, want in m.marker_expect if markers else ():
                seen = [
                    v
                    for v in (_resolve(mk, path) for mk in markers)
                    if v is not _MISSING
                ]
                ok = bool(seen) and all(v == want for v in seen)
                line = f"{path}={want!r} (seen {seen!r})"
                if ok:
                    passed.append(line)
                elif want is True:
                    # A witness the carrier asserts before its subject: the window was blind.
                    blind.append(line)
                else:
                    problems.append(line)
            if m.key == "AC-3":
                reversed_wire = any(
                    _matches(marker, m.marker_expect) and _ac3_reversed_wire(marker)
                    for marker in markers
                )
                (passed if reversed_wire else problems).append(
                    "wire identifies both utterances in reverse order"
                )
    outcomes = (
        _node_outcomes(full_text, exact=m.key in _COHERENT_ACS)
        if (m.failed_nodes or m.passed_nodes)
        else {}
    )
    for name in m.failed_nodes:
        seen = sorted(outcomes.get(name, set()))
        (passed if seen == ["FAILED"] else problems).append(
            f"FAILED {name} (seen {seen})"
        )
    for name in m.passed_nodes:
        seen = sorted(outcomes.get(name, set()))
        ok = seen == ["PASSED"]
        (passed if ok else problems).append(f"PASSED control {name} (seen {seen})")

    for line in passed:
        print(f"  ok   {line}")
    for line in blind:
        print(f"  BLIND {line}")
    for line in problems:
        print(f"  FAIL {line}")
    if blind:
        print(
            f"WITNESS-FAILED {m.key}: {len(blind)} witness conjunct(s) false: a HOLE, no verdict"
        )
        return 6
    if problems:
        print(f"NOT-OWN-REASON {m.key}: {len(problems)} expectation(s) unmet")
        return 5
    print(f"OWN-REASON-RED {m.key}: {len(passed)} expectation(s) met")
    return 0


# --- entry point ----------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--state-dir", dest="state", type=Path, default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("list").set_defaults(func=cmd_list)
    sub.add_parser("status").set_defaults(func=cmd_status)
    show = sub.add_parser("show")
    show.add_argument("key")
    show.add_argument("field", nargs="?")
    show.set_defaults(func=cmd_show)
    for name, func in (("diff", cmd_diff), ("verify", cmd_verify)):
        p = sub.add_parser(name)
        p.add_argument("key")
        p.set_defaults(func=func)
    apply = sub.add_parser("apply")
    apply.add_argument("key")
    apply.add_argument(
        "--force-status", action="store_true", help="lead only: apply a non-ready entry"
    )
    apply.set_defaults(func=cmd_apply)
    restore = sub.add_parser("restore")
    restore.add_argument("key", nargs="?")
    restore.add_argument(
        "--any", dest="any_applied", action="store_true", help="whatever is applied"
    )
    restore.set_defaults(func=cmd_restore)
    red = sub.add_parser("red-check")
    red.add_argument("key")
    red.add_argument("log")
    red.set_defaults(func=cmd_red_check)

    args = parser.parse_args(argv)
    args.repo = args.repo.resolve()
    args.state = args.state.resolve()
    try:
        if args.command in {"verify", "restore"}:
            keys = (
                [p.stem for p in _sidecars(args.state)]
                if getattr(args, "any_applied", False)
                else [args.key]
            )
            for key in keys:
                if key is not None:
                    _bound_target(args.repo, key, _load_meta(args.state, key))
        if args.command in {"apply", "verify", "restore"}:
            with _candidate_lock(args.repo):
                return int(args.func(args))
        return int(args.func(args))
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"ERROR: {exc}; recovery state retained", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
