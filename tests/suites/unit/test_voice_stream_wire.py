"""Both voice stream v2 codecs against the same golden vectors, and mutants that must fail them."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest

from therapy.voice import stream_wire
from therapy.voice.stream_wire import EMPTY_SHA256 as EMPTY
from therapy.voice.stream_wire import MAX_TURN_SAMPLES, BinaryFrame, TurnSpool

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
VECTORS = REPO / "tests/fixtures/voice_stream_v2"
PY_CODEC = REPO / "src/therapy/voice/stream_wire.py"
JS_CODEC = REPO / "src/therapy/server/static/capture-v62/stream-wire.js"
DOC = REPO / "docs/voice-stream-v2.md"

# Run with `wire` (the module) and `vectors` in scope; same shape as `python_results`.
_HARNESS_TEMPLATE = """
const hex = bytes => Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
const unhex = text => Uint8Array.from(text.match(/../g) ?? [], pair => parseInt(pair, 16));
const attempt = fn => {
  try { return fn(); } catch (error) {
    if (error instanceof wire.WireError) return {error: {code: error.code, field: error.field}};
    return {crash: String(error)};
  }
};
const frame = f => ({slot: f.slot, first_sample: f.first_sample, samples: Array.from(f.pcm)});
const unaligned = text => { const b = unhex("00" + text); return b.subarray(1); };
return {
  constants: Object.fromEntries(__CONSTANTS__.map(name =>
    [name, Array.isArray(wire[name]) ? [...wire[name]].sort() : (wire[name] ?? null)])),
  binary_valid: vectors.binary.valid.map(v => ({name: v.name,
    hex: attempt(() => hex(wire.encodeBinary({slot: v.slot, first_sample: v.first_sample,
      pcm: Int16Array.from(v.samples)}))),
    decoded: attempt(() => frame(wire.decodeBinary(unhex(v.hex)))),
    decoded_unaligned: attempt(() => frame(wire.decodeBinary(unaligned(v.hex)))),
    decoded_buffer: attempt(() => frame(wire.decodeBinary(unhex(v.hex).buffer)))})),
  binary_invalid: vectors.binary.invalid.map(v => ({name: v.name,
    result: attempt(() => frame(wire.decodeBinary(unhex(v.hex))))})),
  text_valid: vectors.text.valid.map(v => ({name: v.name,
    decoded: attempt(() => wire.decodeText(v.text)), encoded: attempt(() => wire.encodeText(v.message))})),
  normalized: vectors.text.normalized.map(v => ({name: v.name,
    decoded: attempt(() => wire.decodeText(v.input)),
    encoded: attempt(() => wire.encodeText(wire.decodeText(v.input)))})),
  text_invalid: vectors.text.invalid.map(v => ({name: v.name, result: attempt(() => wire.decodeText(v.input))})),
  encode_invalid: vectors.text.encode_invalid.map(v => ({name: v.name, result: attempt(() => wire.encodeText(v.message))})),
  unknown: vectors.text.unknown.map(text => attempt(() => wire.decodeText(text))),
};
"""

_NODE_MAIN = """
import {readFileSync} from "node:fs";
const wire = await import(process.argv[1]);
const vectors = JSON.parse(readFileSync(0, "utf8"));
const run = (wire, vectors) => {%s};
console.log(JSON.stringify(run(wire, vectors)));
"""


def load_vectors() -> dict[str, Any]:
    return {name: json.loads((VECTORS / f"{name}.json").read_text()) for name in ("binary", "text", "spool")}


def _samples(pcm: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))


def _attempt(wire: Any, fn: Any) -> Any:
    try:
        return fn()
    except wire.WireError as error:
        return {"error": {"code": error.code, "field": error.field}}
    except Exception as error:
        return {"crash": repr(error)}


def _constant(wire: Any, name: str) -> Any:
    value: Any = getattr(wire, name, None)
    return sorted(cast(Iterable[str], value)) if isinstance(value, frozenset | tuple) else value


def python_results(wire: Any, vectors: dict[str, Any]) -> dict[str, Any]:
    def frame(f: Any) -> dict[str, Any]:
        return {"slot": f.slot, "first_sample": f.first_sample, "samples": _samples(f.pcm)}

    binary, text = vectors["binary"], vectors["text"]
    return {
        "constants": {name: _constant(wire, name) for name in EXPECTED_CONSTANTS},
        "binary_valid": [
            {
                "name": v["name"],
                "hex": _attempt(wire, lambda v=v: wire.encode_binary(wire.BinaryFrame(
                    v["slot"], v["first_sample"], struct.pack(f"<{len(v['samples'])}h", *v["samples"])
                )).hex()),
                "decoded": _attempt(wire, lambda v=v: frame(wire.decode_binary(bytes.fromhex(v["hex"])))),
                "decoded_unaligned": _attempt(wire,
                    lambda v=v: frame(wire.decode_binary(memoryview(bytes.fromhex("00" + v["hex"]))[1:]))
                ),
                "decoded_buffer": _attempt(wire,
                    lambda v=v: frame(wire.decode_binary(bytearray.fromhex(v["hex"])))
                ),
            }
            for v in binary["valid"]
        ],
        "binary_invalid": [
            {"name": v["name"], "result": _attempt(wire, lambda v=v: frame(wire.decode_binary(bytes.fromhex(v["hex"]))))}
            for v in binary["invalid"]
        ],
        "text_valid": [
            {
                "name": v["name"],
                "decoded": _attempt(wire, lambda v=v: wire.decode_text(v["text"])),
                "encoded": _attempt(wire, lambda v=v: wire.encode_text(v["message"])),
            }
            for v in text["valid"]
        ],
        "normalized": [
            {
                "name": v["name"],
                "decoded": _attempt(wire, lambda v=v: wire.decode_text(v["input"])),
                "encoded": _attempt(wire, lambda v=v: wire.encode_text(wire.decode_text(v["input"]))),
            }
            for v in text["normalized"]
        ],
        "text_invalid": [
            {"name": v["name"], "result": _attempt(wire, lambda v=v: wire.decode_text(v["input"]))}
            for v in text["invalid"]
        ],
        "encode_invalid": [
            {"name": v["name"], "result": _attempt(wire, lambda v=v: wire.encode_text(v["message"]))}
            for v in text["encode_invalid"]
        ],
        "unknown": [_attempt(wire, lambda t=t: wire.decode_text(t)) for t in text["unknown"]],
    }


EXPECTED_CONSTANTS = {
    "PAUSE_CHECK_CAPABILITY": "voice_stream_v2_pause_check", "MAX_PAUSE_CHECK_SAMPLES": 128000,
    "WIRE_VERSION": 1, "CAPABILITY": "voice_stream_v2", "META_CAPABILITY": "voice_stream_v2_meta", "RATE": 16000, "HEADER_BYTES": 8,
    "MAX_FRAME_SAMPLES": 1600, "MAX_TEXT_BYTES": 8192, "U32_MAX": 2**32 - 1,
    "EMPTY_SHA256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "RECOVERABLE_REFUSALS": ["gap", "incomplete", "overlap", "unknown_turn"],
    "CLIENT_MARK_KINDS": ["cancelled", "gap", "reply_playing"], "CAPTURE_MODES": ["hands_free", "manual"],
    "CLOSE_PROTOCOL_ERROR": 4400, "CLOSE_UNSUPPORTED_VERSION": 4426,
    "MAX_TURN_SAMPLES": 9_600_000, "MAX_JSON_DEPTH": 8, "MAX_MARKS_PER_TURN": 16_384, "MARK_BYTES": 32,
    "MAX_CAPTURES_PER_TURN": 16, "MAX_OPEN_TURNS_PER_SOCKET": 4, "MAX_OPEN_TURNS_PER_SESSION": 8,
    "MAX_SPOOLED_BYTES": 64 * 1024 * 1024,
}
HARNESS = _HARNESS_TEMPLATE.replace("__CONSTANTS__", json.dumps(list(EXPECTED_CONSTANTS)))


def mismatches(results: dict[str, Any], vectors: dict[str, Any]) -> list[str]:
    """Every place a codec's results differ from the vectors, by vector name."""
    out: list[str] = []
    binary, text = vectors["binary"], vectors["text"]

    def check(label: str, actual: object, expected: object) -> None:
        if actual != expected:
            out.append(f"{label}: {json.dumps(actual)[:300]} != {json.dumps(expected)[:300]}")

    check("constants", results["constants"], EXPECTED_CONSTANTS)
    check("binary_valid count", len(results["binary_valid"]), len(binary["valid"]))
    for got, v in zip(results["binary_valid"], binary["valid"], strict=False):
        frame = {"slot": v["slot"], "first_sample": v["first_sample"], "samples": v["samples"]}
        check(f"{v['name']} encode", got["hex"], v["hex"])
        for key in ("decoded", "decoded_unaligned", "decoded_buffer"):
            check(f"{v['name']} {key}", got[key], frame)
    check("binary_invalid count", len(results["binary_invalid"]), len(binary["invalid"]))
    for got, v in zip(results["binary_invalid"], binary["invalid"], strict=False):
        check(v["name"], got["result"], {"error": {"code": v["code"], "field": None}})
    check("text_valid count", len(results["text_valid"]), len(text["valid"]))
    for got, v in zip(results["text_valid"], text["valid"], strict=False):
        check(f"{v['name']} decode", got["decoded"], v["message"])
        check(f"{v['name']} encode", got["encoded"], v["text"])
    check("normalized count", len(results["normalized"]), len(text["normalized"]))
    for got, v in zip(results["normalized"], text["normalized"], strict=False):
        check(f"{v['name']} decode", got["decoded"], v["message"])
        check(f"{v['name']} encode", got["encoded"], v["text"])
    check("text_invalid count", len(results["text_invalid"]), len(text["invalid"]))
    for got, v in zip(results["text_invalid"], text["invalid"], strict=False):
        check(v["name"], got["result"], {"error": {"code": v["code"], "field": v["field"]}})
    check("encode_invalid count", len(results["encode_invalid"]), len(text["encode_invalid"]))
    for got, v in zip(results["encode_invalid"], text["encode_invalid"], strict=False):
        check(v["name"], got["result"], {"error": {"code": v["code"], "field": None}})
    check("unknown", results["unknown"], [None] * len(text["unknown"]))
    return out


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.fail("node is not on PATH: the JS codec and its mutants would go unchecked")
    return node


def node_results(codec: Path, vectors: dict[str, Any]) -> dict[str, Any]:
    result = subprocess.run(
        [_node(), "--input-type=module", "-e", _NODE_MAIN % HARNESS, codec.as_uri()],
        input=json.dumps(vectors), capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _mutated_python(tmp_path: Path, old: str, new: str) -> Any:
    source = PY_CODEC.read_text()
    assert source.count(old) == 1, f"mutation anchor not unique: {old!r}"
    path = tmp_path / "stream_wire_mutant.py"
    path.write_text(source.replace(old, new))
    spec = importlib.util.spec_from_file_location("stream_wire_mutant", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def _mutated_js(tmp_path: Path, old: str, new: str) -> Path:
    source = JS_CODEC.read_text()
    assert source.count(old) == 1, f"mutation anchor not unique: {old!r}"
    path = tmp_path / "stream-wire.js"
    path.write_text(source.replace(old, new))
    return path


def test_vectors_are_the_generator_output() -> None:
    result = subprocess.run(
        [sys.executable, "-c",
         "import importlib.util,json,sys;"
         "s=importlib.util.spec_from_file_location('g',sys.argv[1]);m=importlib.util.module_from_spec(s);"
         "s.loader.exec_module(m);print(json.dumps({'binary':m.binary(),'text':m.text(),'spool':m.spool()}))",
         str(VECTORS / "generate.py")],
        capture_output=True, text=True, check=True, timeout=30,
    )
    assert json.loads(result.stdout) == load_vectors()


def test_vectors_cover_both_byte_orders_and_a_nonzero_offset() -> None:
    vectors = load_vectors()["binary"]["valid"]
    assert any(v["first_sample"] > 0xFFFFFF for v in vectors)
    assert any(any(s & 0xFF != (s >> 8) & 0xFF for s in v["samples"]) for v in vectors)
    assert any(len(v["samples"]) == 1600 for v in vectors)


def test_doc_example_is_the_golden_vector() -> None:
    vector = next(v for v in load_vectors()["binary"]["valid"] if v["name"] == "binary_two_samples_le")
    spaced = " ".join(re.findall("..", vector["hex"]))
    assert f"`{spaced}`" in DOC.read_text()


def test_python_codec_matches_every_vector() -> None:
    vectors = load_vectors()
    assert mismatches(python_results(stream_wire, vectors), vectors) == []


def test_javascript_codec_matches_every_vector_in_node() -> None:
    vectors = load_vectors()
    assert mismatches(node_results(JS_CODEC, vectors), vectors) == []


_PY_MUTANTS = {
    "offset_big_endian": ('_HEADER = struct.Struct("<BBHI")', '_HEADER = struct.Struct(">BBHI")'),
    "encode_drops_offset": ("WIRE_VERSION, frame.slot, 0, frame.first_sample)", "WIRE_VERSION, frame.slot, 0, 0)"),
    "decode_drops_offset": ("return BinaryFrame(slot, first_sample, pcm)", "return BinaryFrame(slot, 0, pcm)"),
    "bool_is_an_integer": ("    if isinstance(value, bool):\n        return None\n", ""),
    "no_reserved_check": ("    if reserved != 0:\n        raise WireError(\"reserved\")\n", ""),
    "device_id_allowed": ('frozenset({"deviceId", "groupId"})', "frozenset[str]()"),
    "no_depth_limit_on_decode": ("    _check_depth(text)\n", ""),
    "no_depth_limit_on_encode": ("    if _value_depth(dict(message)) > MAX_JSON_DEPTH:\n        raise WireError(\"depth\")\n", ""),
    "strings_count_toward_depth": ("        if in_string:\n", "        if False:\n"),
    "escapes_ignored_in_depth_scan": ('            elif char == "\\\\":\n                escaped = True\n', ""),
    "size_counts_characters": ('    if len(text.encode("utf-8", "surrogatepass")) > MAX_TEXT_BYTES:\n        raise WireError("too_large")\n    _check_depth(text)',
                               '    if len(text) > MAX_TEXT_BYTES:\n        raise WireError("too_large")\n    _check_depth(text)'),
    "extras_unsafe_integers": ("if number is not None and abs(number) <= MAX_SAFE_INTEGER:", "if number is not None:"),
    "extras_fractions": ("        number = _integer(value)\n", "        number = value\n"),
    "extras_lone_surrogates": ('if not any("\\ud800" <= char <= "\\udfff" for char in value):', "if True:"),
    "nested_keys_unchecked": ("        if _EXTRA_KEY.fullmatch(key) is None or key in _FORBIDDEN_CAPTURE_KEYS:", "        if key in _FORBIDDEN_CAPTURE_KEYS:"),
    "resume_without_session": ('        "session_id": r.matching("session_id", _SESSION_ID),\n        "slot": r.integer("slot", 0, 255),',
                               '        "slot": r.integer("slot", 0, 255),'),
    "any_capture_mode": ("if not isinstance(mode, str) or mode not in CAPTURE_MODES:", "if not isinstance(mode, str):"),
    "capture_mode_dropped": ('        message["capture_mode"] = mode\n', ""),
    "account_id_unbounded": ('r.matching("account_id", _LABEL)', 'str(r.get("account_id"))'),
    "owner_generation_dropped": ('        message["owner_generation"] = r.matching("owner_generation", _LABEL)\n', "        pass\n"),
    "existing_any_value": ('message["existing"] = r.boolean("existing")', 'message["existing"] = bool(r.get("existing"))'),
    "onset_pair_dropped": ('    if r.has("client_session_epoch_id") or r.has("onset_mono_ms"):', '    if False:'),
}


@pytest.mark.parametrize("mutant", sorted(_PY_MUTANTS))
def test_python_mutant_fails_the_vectors(tmp_path: Path, mutant: str) -> None:
    vectors = load_vectors()
    module = _mutated_python(tmp_path, *_PY_MUTANTS[mutant])
    found = mismatches(python_results(module, vectors), vectors)
    print(mutant, found[:3])
    assert found


_JS_MUTANTS = {
    "pcm_encoded_big_endian": ("pcm[index], true);", "pcm[index], false);"),
    "pcm_decoded_big_endian": ("view.getInt16(HEADER_BYTES + 2 * index, true)", "view.getInt16(HEADER_BYTES + 2 * index, false)"),
    "offset_encoded_big_endian": ("view.setUint32(4, first_sample, true);", "view.setUint32(4, first_sample, false);"),
    "offset_decoded_big_endian": ("view.getUint32(4, true)", "view.getUint32(4, false)"),
    "encode_drops_offset": ("view.setUint32(4, first_sample, true);", "view.setUint32(4, 0, true);"),
    "decode_drops_offset": ("return {slot, first_sample: firstSample, pcm};", "return {slot, first_sample: 0, pcm};"),
    "decode_ignores_view_offset": (
        "new Uint8Array(data.buffer, data.byteOffset, data.byteLength)", "new Uint8Array(data.buffer)"),
    "fractions_are_integers": ("if (!Number.isInteger(value) || value < low", "if (typeof value !== \"number\" || value < low"),
    "end_fields_reordered": (
        "return {turn_id: turnId, first_sample: firstSample, end_sample: endSample, sha256:",
        "return {turn_id: turnId, end_sample: endSample, first_sample: firstSample, sha256:"),
    "no_depth_limit_on_decode": ("  checkDepth(text);\n", ""),
    "no_depth_limit_on_encode": ("  if (valueDepth(message) > MAX_JSON_DEPTH) throw new WireError(\"depth\");\n", ""),
    "escapes_ignored_in_depth_scan": ("      else if (char === \"\\\\\") escaped = true;\n", ""),
    "resume_without_session": (" session_id: r.matching(\"session_id\", SESSION_ID),\n    slot:", "\n    slot:"),
    "size_counts_utf16_units": ("  if (encoder.encode(text).length > MAX_TEXT_BYTES) throw new WireError(\"too_large\");\n  checkDepth(text);",
                                "  if (text.length > MAX_TEXT_BYTES) throw new WireError(\"too_large\");\n  checkDepth(text);"),
    "extras_unsafe_integers": ("if (Number.isSafeInteger(value))", "if (Number.isInteger(value))"),
    "extras_fractions": ("if (Number.isSafeInteger(value))", "if (true)"),
    "extras_lone_surrogates": ("    if (!/\\p{Cs}/u.test(value)) return value;", "    return value;"),
    "shapes_on_a_plain_object": ("const shape = SHAPES.get(kind);", "const shape = Object.fromEntries(SHAPES)[kind];"),
    "any_capture_mode": ("if (!CAPTURE_MODES.includes(mode))", "if (typeof mode !== \"string\")"),
    "capture_mode_dropped": ("    message.capture_mode = mode;\n", ""),
    "account_id_unbounded": ("r.matching(\"account_id\", LABEL)", "String(r.get(\"account_id\"))"),
    "owner_generation_dropped": ("message.owner_generation = r.matching(\"owner_generation\", LABEL);", ";"),
    "existing_any_value": ("message.existing = r.boolean(\"existing\");", "message.existing = Boolean(r.get(\"existing\"));"),
    "onset_pair_dropped": ("  if (r.has(\"client_session_epoch_id\") || r.has(\"onset_mono_ms\")) {", "  if (false) {"),
}


@pytest.mark.parametrize("mutant", sorted(_JS_MUTANTS))
def test_javascript_mutant_fails_the_vectors(tmp_path: Path, mutant: str) -> None:
    vectors = load_vectors()
    found = mismatches(node_results(_mutated_js(tmp_path, *_JS_MUTANTS[mutant]), vectors), vectors)
    print(mutant, found[:3])
    assert found


def run_spool(spool_type: Any, scenario: dict[str, Any]) -> list[dict[str, Any]]:
    spool = spool_type(
        capture=scenario["capture"],
        **{key: scenario[key] for key in ("frame_samples", "max_samples", "max_marks", "max_captures")
           if key in scenario},
    )
    if "refuse" in scenario:
        spool.refuse(scenario["refuse"])
    observed: list[dict[str, Any]] = []
    for step in scenario["steps"]:
        op = step["op"]
        if op == "append":
            result = spool.append(step["first_sample"], bytes.fromhex(step["pcm_hex"]))
            observed.append({"op": op, "first_sample": step["first_sample"], "pcm_hex": step["pcm_hex"],
                             "result": result, "acked_samples": spool.acked_samples})
        elif op == "mark":
            result = spool.mark(step["kind"], step["first_sample"], step["end_sample"])
            observed.append({"op": op, "kind": step["kind"], "first_sample": step["first_sample"],
                             "end_sample": step["end_sample"], "result": result,
                             "acked_samples": spool.acked_samples})
        elif op == "capture":
            result = spool.capture(step["first_sample"], step["capture"], step["cause"])
            observed.append({"op": op, "first_sample": step["first_sample"], "capture": step["capture"],
                             "cause": step["cause"], "result": result, "acked_samples": spool.acked_samples})
        else:
            end = spool.end(step["first_sample"], step["end_sample"], step["sha256"])
            observed.append({
                "op": op, "first_sample": step["first_sample"], "end_sample": step["end_sample"],
                "sha256": step["sha256"], "outcome": end.outcome, "reason": end.reason,
                "pcm_hex": end.pcm.hex(), "samples": end.samples,
                "marks": [[m.kind, m.first_sample, m.end_sample] for m in end.marks],
                "captures": [[c.first_sample, c.cause, c.capture] for c in end.captures],
            })
    return observed


_SCENARIOS = {scenario["name"]: scenario for scenario in load_vectors()["spool"]}


@pytest.mark.parametrize("name", sorted(_SCENARIOS))
def test_turn_spool_follows_the_final_span_rules(name: str) -> None:
    scenario = _SCENARIOS[name]
    assert run_spool(TurnSpool, scenario) == scenario["steps"]


def erase_case(spool_type: Any) -> bytes:
    spool = spool_type(frame_samples=2)
    spool.append(0, struct.pack("<4h", 0x0102, 0x0304, 0x0506, 0x0708))
    spool.mark("cancelled", 1, 3)
    return b"".join(bytes(pcm) for _, pcm in spool._segments)


def test_cancelled_samples_are_erased_from_the_spool_not_only_skipped() -> None:
    assert erase_case(TurnSpool) == struct.pack("<2h", 0x0102, 0x0708)


def test_erasure_mutant_keeps_cancelled_samples(tmp_path: Path) -> None:
    module = _mutated_python(tmp_path, "            self._erase(first_sample, end_sample)\n", "            pass\n")
    assert erase_case(module.TurnSpool) != struct.pack("<2h", 0x0102, 0x0708)


def gap_footprint(spool_type: Any) -> int:
    spool = spool_type()
    spool.append(0, bytes(3_200))
    spool.mark("gap", 1_600, 9_600_000)
    spool.mark("reply_playing", 0, 9_600_000)
    return spool.spooled_bytes + sys.getsizeof(spool._segments[0][1])


def test_a_long_gap_costs_no_memory() -> None:
    assert gap_footprint(TurnSpool) < 8_000


def test_zero_filled_gap_mutant_is_caught(tmp_path: Path) -> None:
    module = _mutated_python(
        tmp_path,
        "                self._gaps.append((first_sample, end_sample))\n",
        "                self._gaps.append((first_sample, end_sample))\n"
        "                self._segments[-1][1].extend(bytes(2 * (end_sample - self._acked)))\n",
    )
    assert gap_footprint(module.TurnSpool) > 8_000


_SPOOL_MUTANTS = {
    "gap_accepted": ('        if first_sample > self._acked:\n            return "gap"\n', ""),
    "hash_unchecked": ("elif hashlib.sha256(pcm).hexdigest() != sha256:", "elif False:"),
    "no_trim_to_span": ("pcm = self._present(first_sample, end_sample)", "pcm = self._present(0, self.acked_samples)"),
    "duplicate_bytes_unchecked": ("self._read(first_sample, end) == pcm:", "self._read(first_sample, end) is not None:"),
    "absent_reads_as_silence": ("                return bytes(pcm[2 * (first_sample - start) : 2 * (end_sample - start)])\n        return None",
                                "                return bytes(pcm[2 * (first_sample - start) : 2 * (end_sample - start)])\n        return bytes(2 * (end_sample - first_sample))"),
    "incomplete_end_closes": ('                return SpoolEnd("incomplete", "incomplete")',
                              '                result = SpoolEnd("incomplete", "incomplete")'),
    "short_frames_anywhere": ("            if self._short_tail:\n", "            if False:\n"),
    "gap_mark_anywhere": ('            if kind == "gap" and first_sample != self._acked:\n                return "overlap"\n', ""),
    "no_trimmed_marks": ('                trimmed = [SpanMark("trimmed", 0, first_sample)] if first_sample else []',
                         "                trimmed: list[SpanMark] = []"),
    "capture_change_anywhere": ("        if first_sample != self._acked:\n            return \"gap\" if", "        if False:\n            return \"gap\" if"),
    "marks_uncapped": ("            if len(self._marks) >= self._max_marks:", "            if False:"),
    "gaps_not_coalesced": ('        if kind == "gap" and last is not None and last.kind == "gap" and last.end_sample == first_sample:',
                           "        if False:"),
    "captures_uncapped": ("        if len(self._captures) >= self._max_captures:", "        if False:"),
    "reply_playing_ahead_of_frontier": ("            if end_sample > self._acked:\n                return \"gap\"\n",
                                       "            if end_sample > self._acked:\n                pass\n"),
    "marks_not_clipped": ("SpanMark(m.kind, max(m.first_sample, first_sample), min(m.end_sample, end_sample))", "m"),
    "interior_cancel_is_a_boundary": ("            if end_sample >= self._acked:\n                self._acked = end_sample\n                self._short_tail = False",
                                      "            self._short_tail = False\n            if end_sample >= self._acked:\n                self._acked = end_sample"),
    "reply_playing_unbounded": ("        if end_sample > self._max_samples:\n            self.refuse(\"too_long\")\n            return \"refused\"\n        if kind == \"reply_playing\":",
                                "        if kind == \"reply_playing\":"),
}


@pytest.mark.parametrize("mutant", sorted(_SPOOL_MUTANTS))
def test_spool_mutant_fails_a_scenario(tmp_path: Path, mutant: str) -> None:
    module = _mutated_python(tmp_path, *_SPOOL_MUTANTS[mutant])
    failing: list[str] = []
    for name, scenario in _SCENARIOS.items():
        try:
            if run_spool(module.TurnSpool, scenario) != scenario["steps"]:
                failing.append(name)
        except RuntimeError:
            failing.append(name)
    print(mutant, failing)
    assert failing


def test_a_frame_survives_encode_then_decode_at_every_slot() -> None:
    pcm = struct.pack("<3h", 1, -1, 0x0102)
    for slot in range(256):
        frame = BinaryFrame(slot, 0x01020304, pcm)
        assert stream_wire.decode_binary(stream_wire.encode_binary(frame)) == frame


class _Socket:
    pass


def _table(module: Any = stream_wire, **caps: Any) -> Any:
    return module.TurnTable(**caps)


def _code(fn: Any) -> str | None:
    try:
        fn()
    except Exception as error:
        return getattr(error, "code", repr(error))
    return None


S1, S2 = "a" * 32, "b" * 32


def table_busy_slot(module: Any) -> str | None:
    table, sock = _table(module), _Socket()
    table.begin(sock, S1, "t1", 3, None)
    return _code(lambda: table.begin(sock, S1, "t2", 3, None))


def table_rebind_frees_slot(module: Any) -> str | None:
    table, sock = _table(module), _Socket()
    table.begin(sock, S1, "t1", 3, None)
    table.resume(sock, S1, "t1", 4)
    return _code(lambda: table.begin(sock, S1, "t2", 3, None))


def table_resume_elsewhere_drops_late_frames(module: Any) -> list[object]:
    table, old, new = _table(module), _Socket(), _Socket()
    table.begin(old, S1, "t1", 3, None)
    table.resume(new, S1, "t1", 0)
    return [table.frame(old, 3, 0, bytes(2)), table.superseded(old, "t1"), table.superseded(new, "t1"),
            _code(lambda: table.frame(old, 4, 0, bytes(2)))]


def table_rebind_respects_the_socket_cap(module: Any) -> list[object]:
    table, old, new = _table(module, per_socket=1), _Socket(), _Socket()
    table.begin(old, S1, "t1", 0, None)
    table.begin(new, S1, "t2", 0, None)
    return [table.resume(new, S1, "t1", 1)[0], table.begin(new, S1, "t1", 1, None), table.bound((S1, "t1")) is old]


def table_bytes_are_counted(module: Any) -> list[int]:
    capture = {"kind": "mstp", "note": "x" * 100}
    table, sock = _table(module), _Socket()
    table.begin(sock, S1, "t1", 0, capture)
    after_begin = table.spooled_bytes
    table.frame(sock, 0, 0, bytes(3_200))
    spool = table.spools[(S1, "t1")]
    spool.mark("reply_playing", 0, 10)
    after_frame = table.spooled_bytes
    spool.mark("cancelled", 0, 100)
    after_cancel = table.spooled_bytes
    spool.end(0, 1_600, hashlib.sha256(bytes(3_000)).hexdigest())
    return [after_begin, after_frame, after_cancel, table.spooled_bytes]


def table_resume_needs_the_session(module: Any) -> object:
    table = _table(module)
    table.begin(_Socket(), S1, "t1", 3, None)
    return table.resume(_Socket(), S2, "t1", 0)


def table_sessions_do_not_collide(module: Any) -> list[object]:
    table, a, b = _table(module), _Socket(), _Socket()
    table.begin(a, S1, "t1", 0, None)
    table.begin(b, S2, "t1", 0, None)
    table.frame(a, 0, 0, bytes(2))
    return [table.spools[(S1, "t1")].acked_samples, table.spools[(S2, "t1")].acked_samples,
            table.lookup(b, "t1")]


def table_same_turn_two_sessions_one_socket(module: Any) -> str | None:
    table, sock = _table(module), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    return _code(lambda: table.begin(sock, S2, "t1", 1, None))


def table_socket_cap(module: Any) -> list[str]:
    table, sock = _table(module, per_socket=2), _Socket()
    return [table.begin(sock, S1, f"t{i}", i, None) for i in range(3)]


def table_session_cap(module: Any) -> list[str]:
    table = _table(module, per_session=2)
    return [table.begin(_Socket(), S1, f"t{i}", 0, None) for i in range(3)]


def table_capacity(module: Any) -> list[object]:
    def spool(capture: Any, charge: Any) -> Any:
        return module.TurnSpool(capture, frame_samples=1, charge=charge)

    table = _table(module, max_bytes=4, spool=spool)
    sock = _Socket()
    table.begin(sock, S1, "t1", 0, None)
    return [table.frame(sock, 0, 0, bytes(4))[1], table.frame(sock, 0, 2, bytes(2))[1],
            table.spools[(S1, "t1")].refused]


def table_drop_socket(module: Any) -> list[object]:
    table, sock = _table(module, per_socket=1), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.begin(sock, S1, "t2", 1, None)
    table.drop_socket(sock)
    return sorted(table.spools)


_TABLE_CASES: dict[str, tuple[Any, object]] = {
    "busy_slot_is_a_protocol_error": (table_busy_slot, "slot_busy"),
    "rebinding_frees_the_old_slot": (table_rebind_frees_slot, None),
    "resume_elsewhere_drops_late_frames": (table_resume_elsewhere_drops_late_frames,
                                           [(None, "dropped"), True, False, "slot_unbound"]),
    "rebind_respects_the_socket_cap": (table_rebind_respects_the_socket_cap, ["busy", "busy", True]),
    "bytes_are_counted": (table_bytes_are_counted, [125, 125 + 3_200 + 32, 125 + 3_000 + 64, 0]),
    "resume_needs_the_session": (table_resume_needs_the_session, ("unknown", None)),
    "sessions_do_not_collide": (table_sessions_do_not_collide, [1, 0, (S2, "t1")]),
    "one_turn_id_twice_on_a_socket": (table_same_turn_two_sessions_one_socket, "turn_on_socket"),
    "open_turns_per_socket_capped": (table_socket_cap, ["opened", "opened", "busy"]),
    "open_turns_per_session_capped": (table_session_cap, ["opened", "opened", "busy"]),
    "spooled_bytes_capped": (table_capacity, ["appended", "refused", "capacity"]),
    "dropped_socket_keeps_open_spools_only": (table_drop_socket, [(S1, "t1")]),
}


@pytest.mark.parametrize("case", sorted(_TABLE_CASES))
def test_turn_table(case: str) -> None:
    run, expected = _TABLE_CASES[case]
    assert run(stream_wire) == expected


_TABLE_MUTANTS = {
    "busy_slot_rebinds": ("        if holder is not None and holder != key:\n            raise WireError(\"slot_busy\")\n", ""),
    "rebind_keeps_old_slot": ("        self._unbind(key)\n        if old is not None and old != (socket, slot):", "        if old is not None and old != (socket, slot):"),
    "rebind_ignores_socket_cap": ("        if self._socket_full(socket, key):\n            return False\n        self._bind", "        self._bind"),
    "late_frames_close_the_socket": ("            if (socket, slot) in self._stale_slots:\n", "            if False:\n"),
    "captures_not_counted": ("    return len(json.dumps(capture, separators=(\",\", \":\"), ensure_ascii=False).encode())", "    return 0"),
    "erased_bytes_not_released": ("        if erased:\n            self._charge(-erased)", "        if False:\n            self._charge(-erased)"),
    "keyed_on_turn_only": ("        key = (session_id, turn_id)\n        self._check_slot(socket, slot, key)\n        if key not in self.spools:",
                           "        key = next((k for k in self.spools if k[1] == turn_id), (session_id, turn_id))\n        self._check_slot(socket, slot, key)\n        if key not in self.spools:"),
    "socket_uncapped": ("        return held >= self._per_socket", "        return False"),
    "session_uncapped": (" or in_session >= self._per_session", ""),
    "bytes_uncapped": ("        if size > 0 and self._bytes + size > self._max_bytes:", "        if False:"),
    "same_turn_twice_allowed": ("            if bound is socket and other[1] == key[1] and other != key:", "            if False:"),
}


@pytest.mark.parametrize("mutant", sorted(_TABLE_MUTANTS))
def test_turn_table_mutant_fails_a_case(tmp_path: Path, mutant: str) -> None:
    module = _mutated_python(tmp_path, *_TABLE_MUTANTS[mutant])
    def differs(run: Any, expected: object) -> bool:
        try:
            return run(module) != expected
        except Exception:
            return True

    failing = [name for name, (run, expected) in _TABLE_CASES.items() if differs(run, expected)]
    print(mutant, failing)
    assert failing


def after_end(module: Any) -> list[object]:
    table, sock = _table(module), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.frame(sock, 0, 0, bytes(4))
    spool = table.spools[(S1, "t1")]
    first = spool.end(0, 2, hashlib.sha256(bytes(4)).hexdigest())
    late = [table.frame(sock, 0, 2, bytes(2))[1], spool.mark("gap", 2, 3), spool.capture(2, {}, None)]
    again = spool.end(0, 2, hashlib.sha256(bytes(4)).hexdigest())
    return [first.outcome, *late, again == first, table.bound((S1, "t1")) is sock,
            table.bound((S2, "t1"))]


def test_frames_after_turn_end_are_refused_until_the_ack() -> None:
    assert after_end(stream_wire) == ["accepted", "refused", "refused", "refused", True, True, None]


def test_raising_after_turn_end_mutant_is_caught(tmp_path: Path) -> None:
    module = _mutated_python(tmp_path, "        if self.closed or self.refused is not None:\n            return \"refused\"\n        samples",
                             "        if self.closed:\n            raise RuntimeError(\"turn spool is closed\")\n        samples")
    assert _code(lambda: after_end(module)) is not None


def dropout_turn(spool_type: Any) -> str:
    """A 600 s turn with a 10 ms capture dropout after every 100 ms frame (the Android field defect)."""
    spool, frame, at, digest = spool_type(), bytes(range(256)) * 12 + bytes(128), 0, hashlib.sha256()
    while at + 1_600 + 160 <= MAX_TURN_SAMPLES:
        assert spool.append(at, frame) == "appended"
        digest.update(frame)
        at += 1_600
        if spool.mark("gap", at, at + 160) != "recorded":
            return f"gap refused at {at}: {spool.refused}"
        at += 160
    return spool.end(0, at, digest.hexdigest()).outcome


def test_a_turn_full_of_dropouts_keeps_streaming() -> None:
    assert dropout_turn(TurnSpool) == "accepted"


def test_the_old_mark_cap_is_caught(tmp_path: Path) -> None:
    module = _mutated_python(tmp_path, "MAX_MARKS_PER_TURN = 16_384\n", "MAX_MARKS_PER_TURN = 256\n")
    assert dropout_turn(module.TurnSpool).startswith("gap refused")


_REPLAY = """
import {readFileSync} from "node:fs";
const wire = await import(process.argv[1]);
const {log, acked} = JSON.parse(readFileSync(0, "utf8"));
const items = log.map((item, index) => item.frame
  ? {index, frame: {first_sample: item.frame.first_sample, pcm: Int16Array.from(item.frame.samples)}}
  : {index, message: item.message});
console.log(JSON.stringify(acked.map(a => wire.resumeReplay(items, a).map(item => item.index))));
"""

_CAP2 = {"kind": "worklet", "note": "aec off"}
_RESUME_LOG: list[dict[str, Any]] = [
    {"frame": {"first_sample": 0, "samples": [1, 2]}},
    {"frame": {"first_sample": 2, "samples": [3, 4]}},
    {"message": {"type": "turn_capture", "first_sample": 4, "cause": "server_setting", "capture": _CAP2}},
    {"frame": {"first_sample": 4, "samples": [5, 6]}},
    {"message": {"type": "turn_mark", "kind": "cancelled", "first_sample": 1, "end_sample": 8}},
    {"frame": {"first_sample": 8, "samples": [9, 10]}},
    {"message": {"type": "turn_mark", "kind": "reply_playing", "first_sample": 0, "end_sample": 10}},
    {"frame": {"first_sample": 10, "samples": [11]}},
]


def _apply(spool: Any, item: dict[str, Any]) -> str:
    if "frame" in item:
        f = item["frame"]
        return spool.append(f["first_sample"], struct.pack(f"<{len(f['samples'])}h", *f["samples"]))
    m = item["message"]
    if m["type"] == "turn_mark":
        return spool.mark(m["kind"], m["first_sample"], m["end_sample"])
    return spool.capture(m["first_sample"], m["capture"], m.get("cause"))


def _final(spool: Any) -> tuple[Any, ...]:
    pcm = spool._present(0, spool.acked_samples)
    end = spool.end(0, spool.acked_samples, hashlib.sha256(pcm).hexdigest())
    return end.outcome, end.pcm, end.marks, end.captures


def resume_outcomes(codec: Path) -> list[tuple[int, list[str], bool]]:
    """For a drop after every prefix of the log: refusals seen during replay, and whether the turn matches an undropped one."""
    reference = TurnSpool({"kind": "mstp"}, frame_samples=2)
    for item in _RESUME_LOG:
        assert _apply(reference, item) in {"appended", "recorded"}
    expected = _final(reference)
    prefixes: list[tuple[int, TurnSpool]] = []
    for k in range(len(_RESUME_LOG) + 1):
        spool = TurnSpool({"kind": "mstp"}, frame_samples=2)
        for item in _RESUME_LOG[:k]:
            _apply(spool, item)
        prefixes.append((k, spool))
    result = subprocess.run(
        [_node(), "--input-type=module", "-e", _REPLAY, codec.as_uri()],
        input=json.dumps({"log": _RESUME_LOG, "acked": [s.acked_samples for _, s in prefixes]}),
        capture_output=True, text=True, check=True, timeout=30,
    )
    outcomes: list[tuple[int, list[str], bool]] = []
    replays: list[list[int]] = json.loads(result.stdout)
    for (k, spool), replay in zip(prefixes, replays, strict=True):
        refusals = [r for i in replay if (r := _apply(spool, _RESUME_LOG[i])) not in {"appended", "recorded", "duplicate"}]
        outcomes.append((k, refusals, _final(spool) == expected))
    return outcomes


def test_resume_replays_the_log_in_order_for_every_drop_point() -> None:
    assert resume_outcomes(JS_CODEC) == [(k, [], True) for k in range(len(_RESUME_LOG) + 1)]


def test_marks_first_replay_mutant_strands_the_capture_record(tmp_path: Path) -> None:
    mutant = _mutated_js(
        tmp_path,
        "  return log.filter(item => !item.frame || item.frame.first_sample + item.frame.pcm.length > ackedSamples);",
        "  return [...log.filter(item => !item.frame),\n"
        "    ...log.filter(item => item.frame && item.frame.first_sample + item.frame.pcm.length > ackedSamples)];",
    )
    outcomes = resume_outcomes(mutant)
    print(outcomes)
    _, refusals, same = outcomes[1]
    assert "overlap" in refusals
    assert not same


def test_every_message_type_is_a_row_of_its_table() -> None:
    lines = DOC.read_text().splitlines()
    for heading, types in (
        ("### Client to server", ("hello", "turn_begin", "turn_mark", "turn_capture", "turn_end", "turn_resume", "turn_pause_check")),
        ("### Server to client", ("hello", "turn_progress", "audio_turn_ack", "audio_turn_outcome", "turn_pause_result")),
    ):
        start = lines.index(heading) + 2
        end = start
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        rows = [line.split("|")[1].strip() for line in lines[start + 2 : end]]
        assert rows == [f"`{name}`" for name in types], heading


def _one_sample_table(module: Any, **caps: Any) -> Any:
    def spool(capture: Any, charge: Any) -> Any:
        return module.TurnSpool(capture, frame_samples=1, charge=charge)

    return _table(module, spool=spool, **caps)


def idle_then_frame(module: Any) -> list[object]:
    table, sock = _one_sample_table(module), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.frame(sock, 0, 0, bytes(2))
    table.idle((S1, "t1"))
    spool = table.spools[(S1, "t1")]
    return [_code(lambda: table.frame(sock, 0, 1, bytes(2))), table.frame(sock, 0, 1, bytes(2))[1],
            spool.end(0, 1, EMPTY).reason, table.spooled_bytes]


def abandon_then_frame(module: Any) -> list[object]:
    table, sock = _one_sample_table(module), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.abandon((S1, "t1"))
    return [table.frame(sock, 0, 0, bytes(2)), table.superseded(sock, "t1"), sorted(table.spools)]


def adjacent_one_sample_gaps(module: Any) -> list[object]:
    spool = module.TurnSpool(frame_samples=1)
    results = {spool.mark("gap", n, n + 1) for n in range(100_000)}
    return [sorted(results), len(spool._marks), len(spool._mark_set), spool.spooled_bytes,
            spool.mark("gap", 500, 501), spool.mark("gap", 99_999, 100_001), spool.mark("gap", 100_000, 100_002)]


def closed_spool_at_capacity(module: Any) -> list[object]:
    table, sock = _one_sample_table(module, max_bytes=4), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.frame(sock, 0, 0, bytes(2))
    spool = table.spools[(S1, "t1")]
    spool.end(0, 1, hashlib.sha256(bytes(2)).hexdigest())
    table.begin(sock, S1, "t2", 1, None)
    table.frame(sock, 1, 0, bytes(4))
    late = table.frame(sock, 0, 1, bytes(2))[1]
    spool.refuse("capacity")
    table.drop_socket(sock)
    return [late, spool.refused, (S1, "t1") in table.spools]


def begin_capture_past_the_cap(module: Any) -> str:
    return _table(module, max_bytes=10).begin(_Socket(), S1, "t1", 0, {"note": "x" * 20})


def superseded_after_close(module: Any) -> object:
    table, old, new = _table(module), _Socket(), _Socket()
    table.begin(old, S1, "t1", 0, None)
    table.resume(new, S1, "t1", 0)
    table.close((S1, "t1"))
    return table.frame(old, 0, 0, bytes(2))


def stale_turns_bounded(module: Any) -> list[object]:
    table, sock = _table(module), _Socket()
    for i in range(1_000):
        table.begin(sock, S1, f"t{i}", 0, None)
        table.abandon((S1, f"t{i}"))
    return [len(table._stale_turns[sock]), table.superseded(sock, "t999"), table.superseded(sock, "t0")]


def idle_races(module: Any) -> list[object]:
    table, sock = _one_sample_table(module), _Socket()
    table.begin(sock, S1, "t1", 0, None)
    table.frame(sock, 0, 0, bytes(2))
    spool = table.spools[(S1, "t1")]
    first = spool.end(0, 1, hashlib.sha256(bytes(2)).hexdigest())
    after_end = table.idle((S1, "t1"))
    again = spool.end(0, 1, hashlib.sha256(bytes(2)).hexdigest())
    table.close((S1, "t1"))
    return [after_end, spool.refused, again is first, table.idle((S1, "t1"))]


_FIX3_CASES: dict[str, tuple[Any, object]] = {
    "idle_is_refused_in_place": (idle_then_frame, [None, "refused", "idle", 0]),
    "abandoned_bound_turn_drops_late_frames": (abandon_then_frame, [(None, "dropped"), True, []]),
    "adjacent_gaps_cost_one_mark": (adjacent_one_sample_gaps, [["recorded"], 1, 0, 32, "duplicate", "overlap", "recorded"]),
    "closed_spool_stays_unrefused_at_capacity": (closed_spool_at_capacity, ["refused", None, True]),
    "begin_reports_a_capture_past_the_cap": (begin_capture_past_the_cap, "refused"),
    "superseded_socket_survives_close": (superseded_after_close, (None, "dropped")),
    "stale_turns_bounded_per_socket": (stale_turns_bounded, [256, True, False]),
    "idle_after_end_or_close_is_a_no_op": (idle_races, [False, None, True, False]),
}


@pytest.mark.parametrize("case", sorted(_FIX3_CASES))
def test_review_3_cases(case: str) -> None:
    run, expected = _FIX3_CASES[case]
    assert run(stream_wire) == expected


_FIX3_MUTANTS = {
    "idle_unbinds": ('        spool.refuse("idle")\n        return True', "        self.close(key)\n        return True"),
    "abandon_forgets_the_socket": ("        if binding is not None:\n            self._stale_slots[binding] = key\n", "        if False:\n            self._stale_slots[binding] = key\n"),
    "coalesced_gaps_remembered_each": ("            self._gaps[-1] = (last.first_sample, end_sample)\n",
                                       "            self._gaps[-1] = (last.first_sample, end_sample)\n            self._mark_set.add(mark)\n"),
    "no_gap_containment": ('or (kind == "gap" and self._within_gap(first_sample, end_sample))', "or False"),
    "closed_spool_refusable": ("        if self.refused is None and not self.closed:", "        if self.refused is None:"),
    "begin_reports_opened": ('        return "refused" if spool.refused is not None else "opened"', '        return "opened"'),
    "close_forgets_superseded_sockets": ("        self._unbind(key)\n\n    def idle(",
                                         "        self._unbind(key)\n        self._stale_slots = {k: v for k, v in self._stale_slots.items() if v != key}\n\n    def idle("),
    "stale_turns_unbounded": ("        while len(turns) > STALE_TURNS_PER_SOCKET:", "        while False:"),
    "idle_refuses_ended_turns": ("        if spool is None or spool.closed or spool.refused is not None:", "        if spool is None:"),
}


@pytest.mark.parametrize("mutant", sorted(_FIX3_MUTANTS))
def test_review_3_mutant_fails_a_case(tmp_path: Path, mutant: str) -> None:
    module = _mutated_python(tmp_path, *_FIX3_MUTANTS[mutant])

    def differs(run: Any, expected: object) -> bool:
        try:
            return run(module) != expected
        except Exception:
            return True

    failing = [name for name, (run, expected) in _FIX3_CASES.items() if differs(run, expected)]
    print(mutant, failing)
    assert failing


def test_gap_marks_at_the_frontier_erase_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    original = TurnSpool._erase  # pyright: ignore[reportPrivateUsage]

    def counting(self: TurnSpool, first_sample: int, end_sample: int) -> None:
        calls.append((first_sample, end_sample))
        original(self, first_sample, end_sample)

    monkeypatch.setattr(TurnSpool, "_erase", counting)
    spool = TurnSpool(frame_samples=1)
    for n in range(0, 1_000, 2):
        spool.append(n, bytes(2))
        spool.mark("gap", n + 1, n + 2)
    spool.mark("cancelled", 0, 4)
    assert calls == [(0, 4)]
