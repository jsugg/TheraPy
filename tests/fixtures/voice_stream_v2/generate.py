"""Write the voice stream v2 golden vectors: `python tests/fixtures/voice_stream_v2/generate.py`.

Deliberately independent of both codecs: bytes come from `struct` and the canonical text
frames are written out literally, so a codec cannot agree with itself and pass.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

HERE = Path(__file__).parent
U32_MAX = 2**32 - 1
SESSION = "0123456789abcdef0123456789abcdef"
TURN = "6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b"
EMPTY = hashlib.sha256(b"").hexdigest()
ACCOUNT = "acct_0123456789abcdef0123456789abcdef"


def pcm(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def frame(slot: int, first: int, samples: list[int], version: int = 1, reserved: int = 0) -> str:
    return (struct.pack("<BBHI", version, slot, reserved, first) + pcm(samples)).hex()


def sha(samples: list[int]) -> str:
    return hashlib.sha256(pcm(samples)).hexdigest()


def binary() -> dict[str, object]:
    full = [(index * 2_731) % 65_536 - 32_768 for index in range(1_600)]
    valid = [
        ("binary_two_samples_le", 3, 0x00010203, [0x0102, -2]),
        ("binary_extremes_at_zero", 0, 0, [0, 1, -1, 32_767, -32_768]),
        ("binary_full_100ms_at_35s", 255, 35 * 16_000, full),
        ("binary_last_offset", 7, U32_MAX - 1, [0x1234]),
    ]
    header = struct.pack("<BBHI", 1, 0, 0, 0)
    invalid = [
        ("short_header", header[:7].hex(), "header"),
        ("version_2", frame(0, 0, [1], version=2), "version"),
        ("version_0", frame(0, 0, [1], version=0), "version"),
        ("reserved_set", frame(0, 0, [1], reserved=1), "reserved"),
        ("reserved_high_byte", frame(0, 0, [1], reserved=0x0100), "reserved"),
        ("pcm_odd", (header + b"\x01\x02\x03").hex(), "pcm_odd"),
        ("pcm_empty", header.hex(), "pcm_empty"),
        ("pcm_1601_samples", frame(0, 0, [0] * 1_601), "pcm_too_long"),
        ("offset_overflow", frame(0, U32_MAX, [1]), "offset_range"),
    ]
    return {
        "valid": [
            {"name": n, "slot": s, "first_sample": f, "samples": x, "hex": frame(s, f, x)}
            for n, s, f, x in valid
        ],
        "invalid": [{"name": n, "hex": h, "code": c} for n, h, c in invalid],
    }


CAPTURE_MSTP = (
    '{"kind":"mstp","settings":{"echoCancellation":true,"noiseSuppression":true,'
    '"autoGainControl":null,"sampleRate":48000,"channelCount":1},'
    '"browser":{"family":"chrome-android","version":"131.0.6778.135"},'
    '"resampler":{"id":"capture-v61-sinc16","version":"1"},"build":"therapy-shell-v82"}'
)
CAPTURE_WORKLET = (
    '{"kind":"worklet","settings":{"echoCancellation":true,"noiseSuppression":false,'
    '"autoGainControl":false,"sampleRate":null,"channelCount":null,"latency_us":10000},'
    '"browser":{"family":"firefox","version":"133.0"},'
    '"resampler":{"id":"capture-v61-sinc16","version":"1","kernel":{"zeros":16}},'
    '"build":"therapy-shell-v82","context":{"rate":44100,"tags":["a","b"]}}'
)


def begin_text(extras: str) -> str:
    return (
        f'{{"type":"turn_begin","turn_id":"x","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,'
        f'"capture":{CAPTURE_MSTP[:-1]},{extras}}}}}'
    )


def sized(target: int, unit: str) -> str:
    """A turn_begin whose UTF-8 length is exactly `target`, padded with `unit` in an extra."""
    base = begin_text('"pad":""')
    pad, rest = divmod(target - len(base.encode()), len(unit.encode()))
    return begin_text('"pad":"' + unit * pad + "a" * rest + '"')


def text() -> dict[str, object]:
    valid = {
        "hello_client": '{"type":"hello","version":1,"capabilities":["durable_voice_acceptance_v1","ordered_reply_receipts_v1"]}',
        "hello_server": '{"type":"hello","version":1,"capabilities":["voice_stream_v2"]}',
        "hello_server_meta": '{"type":"hello","version":1,"capabilities":["voice_stream_v2","voice_stream_v2_meta"]}',
        "hello_server_pause_check": '{"type":"hello","version":1,"capabilities":["voice_stream_v2","voice_stream_v2_meta","voice_stream_v2_pause_check"]}',
        "turn_pause_check": '{"type":"turn_pause_check","turn_id":"x","check_id":1,"first_sample":0,"end_sample":128000}',
        "turn_pause_result_ok": '{"type":"turn_pause_result","turn_id":"x","check_id":1,"status":"ok","decision":"commit","probability":0.875}',
        "turn_pause_result_ok_zero": '{"type":"turn_pause_result","turn_id":"x","check_id":1,"status":"ok","decision":"extend","probability":0}',
        "turn_pause_result_incomplete": '{"type":"turn_pause_result","turn_id":"x","check_id":1,"status":"incomplete"}',
        "turn_pause_result_unavailable": '{"type":"turn_pause_result","turn_id":"x","check_id":4294967295,"status":"unavailable"}',
        "hello_no_capabilities": '{"type":"hello","version":2,"capabilities":[]}',
        "turn_begin_mstp": f'{{"type":"turn_begin","turn_id":"{TURN}","session_id":"{SESSION}","slot":0,"rate":16000,"live":true,"capture":{CAPTURE_MSTP}}}',
        "turn_begin_worklet_extensions": f'{{"type":"turn_begin","turn_id":"t-2","session_id":"{SESSION}","slot":255,"rate":16000,"live":false,"capture":{CAPTURE_WORKLET}}}',
        "turn_begin_meta": f'{{"type":"turn_begin","turn_id":"{TURN}","session_id":"{SESSION}","slot":0,"rate":16000,"live":true,"capture":{CAPTURE_MSTP},"capture_mode":"hands_free","account_id":"{ACCOUNT}","owner_generation":"original","existing":true}}',
        "turn_begin_meta_manual_local": f'{{"type":"turn_begin","turn_id":"{TURN}","session_id":"{SESSION}","slot":0,"rate":16000,"live":false,"capture":{CAPTURE_MSTP},"capture_mode":"manual","account_id":"local","existing":false}}',
        "turn_begin_onset_then_meta": f'{{"type":"turn_begin","turn_id":"{TURN}","session_id":"{SESSION}","slot":0,"rate":16000,"live":true,"capture":{CAPTURE_MSTP},"client_session_epoch_id":"epoch-1","onset_mono_ms":1234.5,"capture_mode":"hands_free","owner_generation":"g 2"}}',
        "turn_mark_gap": f'{{"type":"turn_mark","turn_id":"{TURN}","kind":"gap","first_sample":16000,"end_sample":16160}}',
        "turn_mark_reply_playing": f'{{"type":"turn_mark","turn_id":"{TURN}","kind":"reply_playing","first_sample":0,"end_sample":48000}}',
        "turn_mark_cancelled": f'{{"type":"turn_mark","turn_id":"{TURN}","kind":"cancelled","first_sample":32000,"end_sample":64000}}',
        "turn_capture_aec_off": f'{{"type":"turn_capture","turn_id":"{TURN}","first_sample":17600,"cause":"server_setting","capture":{CAPTURE_MSTP.replace('"echoCancellation":true', '"echoCancellation":false')}}}',
        "turn_capture_without_cause": f'{{"type":"turn_capture","turn_id":"{TURN}","first_sample":0,"capture":{CAPTURE_WORKLET}}}',
        "turn_end": f'{{"type":"turn_end","turn_id":"{TURN}","first_sample":1600,"end_sample":161600,"sha256":"{sha([1, 2])}"}}',
        "turn_end_empty": f'{{"type":"turn_end","turn_id":"{TURN}","first_sample":0,"end_sample":0,"sha256":"{EMPTY}"}}',
        "turn_end_max_offset": f'{{"type":"turn_end","turn_id":"x","first_sample":{U32_MAX},"end_sample":{U32_MAX},"sha256":"{EMPTY}"}}',
        "extra_unicode_strings": begin_text('"note":"caf\u00e9 \U0001f3a4","max":9007199254740991,"flag":false,"none":null,"list":[1,"a",[true]]'),
        "size_8192_two_byte_chars": sized(8_192, "\u00e9"),
        "size_8192_four_byte_chars": sized(8_192, "\U0001f3a4"),
        "turn_resume": f'{{"type":"turn_resume","turn_id":"{TURN}","session_id":"{SESSION}","slot":9}}',
        "depth_8_accepted": f'{{"type":"turn_begin","turn_id":"x","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,"capture":{CAPTURE_MSTP[:-1]},"x":{{"a":{{"b":{{"c":{{"d":{{"e":{{}}}}}}}}}}}}}}}}',
        "brackets_inside_strings_are_not_depth": f'{{"type":"turn_begin","turn_id":"[[[[[[[[[[","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,"capture":{CAPTURE_MSTP.replace('"therapy-shell-v82"', '"a\\\\\\"{{{{{{{{{{[[[[[[[[[["')}}}',
        "turn_progress": f'{{"type":"turn_progress","turn_id":"{TURN}","acked_samples":48000}}',
        "turn_progress_refused": f'{{"type":"turn_progress","turn_id":"{TURN}","acked_samples":0,"refused":"unknown_turn"}}',
        "audio_turn_ack_durable": f'{{"type":"audio_turn_ack","turn_id":"{TURN}","status":"accepted","session_id":"{SESSION}","acceptance":"durable_audio"}}',
        "audio_turn_ack_empty": f'{{"type":"audio_turn_ack","turn_id":"{TURN}","status":"rejected","reason":"empty"}}',
        "audio_turn_ack_quiet": f'{{"type":"audio_turn_ack","turn_id":"{TURN}","status":"rejected","reason":"unheard","quiet":true}}',
        "audio_turn_ack_retryable": f'{{"type":"audio_turn_ack","turn_id":"{TURN}","status":"retryable","reason":"digest_mismatch"}}',
        "audio_turn_outcome_unheard": f'{{"type":"audio_turn_outcome","turn_id":"{TURN}","session_id":"{SESSION}","status":"unheard","revision":2,"quiet":true}}',
        "audio_turn_outcome_retryable": f'{{"type":"audio_turn_outcome","turn_id":"{TURN}","session_id":"{SESSION}","status":"failed","revision":3,"retryable":true}}',
    }
    normalized = [
        (
            "integral_floats_are_integers",
            f'{{"type":"turn_end","turn_id":"x","first_sample":16.0,"end_sample":3.2e4,"sha256":"{EMPTY}"}}',
            f'{{"type":"turn_end","turn_id":"x","first_sample":16,"end_sample":32000,"sha256":"{EMPTY}"}}',
        ),
        (
            "key_order_whitespace_and_unknown_keys",
            f'{{ "sha256" : "{EMPTY}", "end_sample": 5, "later": {{"x": 1}}, "first_sample": 5, "turn_id": "x", "type": "turn_end" }}',
            f'{{"type":"turn_end","turn_id":"x","first_sample":5,"end_sample":5,"sha256":"{EMPTY}"}}',
        ),
        (
            "mark_fields_in_order",
            '{"end_sample":9,"first_sample":8,"kind":"gap","turn_id":"x","type":"turn_mark"}',
            '{"type":"turn_mark","turn_id":"x","kind":"gap","first_sample":8,"end_sample":9}',
        ),
        (
            "capture_change_fields_in_order",
            '{"capture":' + CAPTURE_MSTP + ',"cause":"server_setting","first_sample":3,"turn_id":"x","type":"turn_capture"}',
            '{"type":"turn_capture","turn_id":"x","first_sample":3,"cause":"server_setting","capture":' + CAPTURE_MSTP + '}',
        ),
        (
            "progress_fields_in_order",
            '{"refused":"gap","acked_samples":7,"turn_id":"x","type":"turn_progress"}',
            '{"type":"turn_progress","turn_id":"x","acked_samples":7,"refused":"gap"}',
        ),
        (
            "outcome_fields_in_order",
            f'{{"quiet":true,"retryable":true,"revision":2,"status":"unheard","session_id":"{SESSION}","turn_id":"x","type":"audio_turn_outcome"}}',
            f'{{"type":"audio_turn_outcome","turn_id":"x","session_id":"{SESSION}","status":"unheard","revision":2,"retryable":true,"quiet":true}}',
        ),
        (
            "hello_fields_in_order",
            '{"capabilities":["voice_stream_v2"],"version":1,"type":"hello"}',
            '{"type":"hello","version":1,"capabilities":["voice_stream_v2"]}',
        ),
        (
            "begin_meta_fields_in_order",
            f'{{"existing":true,"owner_generation":"original","account_id":"{ACCOUNT}","capture_mode":"manual","type":"turn_begin","turn_id":"x","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,"capture":{CAPTURE_MSTP}}}',
            f'{{"type":"turn_begin","turn_id":"x","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,"capture":{CAPTURE_MSTP},"capture_mode":"manual","account_id":"{ACCOUNT}","owner_generation":"original","existing":true}}',
        ),
        (
            "integral_float_extra_is_an_integer",
            begin_text('"rate_hint":2.0,"big":-9007199254740991.0'),
            begin_text('"rate_hint":2,"big":-9007199254740991'),
        ),
        (
            "ack_fields_in_server_order",
            f'{{"acceptance":"durable_audio","session_id":"{SESSION}","status":"accepted","turn_id":"x","type":"audio_turn_ack"}}',
            f'{{"type":"audio_turn_ack","turn_id":"x","status":"accepted","session_id":"{SESSION}","acceptance":"durable_audio"}}',
        ),
        (
            "capture_known_keys_first",
            f'{{"type":"turn_begin","capture":{{"zeta":1,"build":"b","resampler":{{"version":"1","id":"r"}},"browser":{{"version":"1","family":"f"}},"settings":{{"channelCount":1,"sampleRate":16000,"autoGainControl":false,"noiseSuppression":false,"echoCancellation":false}},"kind":"worklet"}},"live":true,"rate":16000,"slot":1,"session_id":"{SESSION}","turn_id":"x"}}',
            f'{{"type":"turn_begin","turn_id":"x","session_id":"{SESSION}","slot":1,"rate":16000,"live":true,"capture":{{"kind":"worklet","settings":{{"echoCancellation":false,"noiseSuppression":false,"autoGainControl":false,"sampleRate":16000,"channelCount":1}},"browser":{{"family":"f","version":"1"}},"resampler":{{"id":"r","version":"1"}},"build":"b","zeta":1}}}}',
        ),
    ]

    def begin(**override: object) -> str:
        message = json.loads(valid["turn_begin_mstp"])
        for path, value in override.items():
            *parents, leaf = path.split("__")
            target = message
            for parent in parents:
                target = target[parent]
            if value is _DROP:
                del target[leaf]
            else:
                target[leaf] = value
        return json.dumps(message, separators=(",", ":"))

    def end(**override: object) -> str:
        message = json.loads(valid["turn_end"]) | override
        return json.dumps(message, separators=(",", ":"))

    check = valid["turn_pause_check"]
    result = valid["turn_pause_result_ok"]
    unavailable = valid["turn_pause_result_unavailable"]
    invalid = [
        ("pause_check_zero_id", check.replace('"check_id":1', '"check_id":0'), "field", "check_id"),
        ("pause_check_bool_id", check.replace('"check_id":1', '"check_id":true'), "field", "check_id"),
        ("pause_check_id_overflow", check.replace('"check_id":1', '"check_id":4294967296'), "field", "check_id"),
        ("pause_check_empty", check.replace("128000", "0"), "field", "end_sample"),
        ("pause_check_too_long", check.replace("128000", "128001"), "field", "end_sample"),
        ("pause_check_bad_turn_id", check.replace('"x"', '""'), "field", "turn_id"),
        ("pause_result_bad_status", result.replace('"ok"', '"ready"'), "field", "status"),
        ("pause_result_missing_decision", result.replace('"decision":"commit",', ""), "field", "decision"),
        ("pause_result_bad_decision", result.replace('"commit"', '"cut"'), "field", "decision"),
        ("pause_result_missing_probability", result.replace(',"probability":0.875', ""), "field", "probability"),
        ("pause_result_bool", result.replace("0.875", "true"), "field", "probability"),
        ("pause_result_infinite", result.replace("0.875", "1e400"), "field", "probability"),
        ("pause_result_nan", result.replace("0.875", "NaN"), "json", None),
        ("pause_result_negative", result.replace("0.875", "-0.1"), "field", "probability"),
        ("pause_result_above_one", result.replace("0.875", "1.1"), "field", "probability"),
        ("pause_result_unavailable_decision", unavailable[:-1] + ',"decision":"commit"}', "field", "decision"),
        ("pause_result_unavailable_probability", unavailable[:-1] + ',"probability":null}', "field", "probability"),
        ("not_json", "{", "json", None),
        ("nan", '{"type":"turn_end","turn_id":"x","first_sample":NaN,"end_sample":1,"sha256":"' + EMPTY + '"}', "json", None),
        ("array", "[]", "not_object", None),
        ("string", '"hello"', "not_object", None),
        ("no_type", "{}", "type", None),
        ("numeric_type", '{"type":1}', "type", None),
        ("too_large", '{"type":"hello","version":1,"capabilities":["' + "x" * 8_200 + '"]}', "too_large", None),
        ("hello_version_0", '{"type":"hello","version":0,"capabilities":[]}', "field", "version"),
        ("hello_capabilities_string", '{"type":"hello","version":1,"capabilities":"voice_stream_v2"}', "field", "capabilities"),
        ("hello_capability_empty", '{"type":"hello","version":1,"capabilities":[""]}', "field", "capabilities"),
        ("begin_rate_48000", begin(rate=48_000), "field", "rate"),
        ("begin_slot_256", begin(slot=256), "field", "slot"),
        ("begin_slot_negative", begin(slot=-1), "field", "slot"),
        ("begin_session_uppercase", begin(session_id=SESSION.upper()), "field", "session_id"),
        ("begin_session_dashed", begin(session_id="01234567-89ab-cdef-0123-456789abcdef"), "field", "session_id"),
        ("begin_live_string", begin(live="yes"), "field", "live"),
        ("begin_live_missing", begin(live=_DROP), "field", "live"),
        ("begin_capture_missing", begin(capture=_DROP), "field", "capture"),
        ("begin_device_id", begin(capture__settings__deviceId="abc"), "field", "capture.settings.deviceId"),
        ("begin_group_id_nested", begin(capture__extra={"inner": [{"groupId": "g"}]}), "field", "capture.extra.inner.0.groupId"),
        ("begin_agc_missing", begin(capture__settings__autoGainControl=_DROP), "field", "capture.settings.autoGainControl"),
        ("begin_agc_number", begin(capture__settings__autoGainControl=1), "field", "capture.settings.autoGainControl"),
        ("begin_rate_fractional", begin(capture__settings__sampleRate=48_000.5), "field", "capture.settings.sampleRate"),
        ("begin_kind_unknown", begin(capture__kind="audioworklet"), "field", "capture.kind"),
        ("begin_kind_list", begin(capture__kind=["mstp"]), "field", "capture.kind"),
        ("begin_extra_key_dash", begin(**{"capture__x-y": 1}), "field", "capture.x-y"),
        ("begin_extra_key_proto", begin().replace('"family"', '"__proto__":1,"family"'), "field", "capture.browser.__proto__"),
        ("begin_build_empty", begin(capture__build=""), "field", "capture.build"),
        ("begin_browser_version_non_ascii", begin(capture__browser__version="13·1"), "field", "capture.browser.version"),
        ("begin_resampler_missing", begin(capture__resampler=_DROP), "field", "capture.resampler"),
        ("begin_capture_mode_unknown", begin(capture_mode="auto"), "field", "capture_mode"),
        ("begin_capture_mode_capital", begin(capture_mode="Hands_Free"), "field", "capture_mode"),
        ("begin_capture_mode_list", begin(capture_mode=["manual"]), "field", "capture_mode"),
        ("begin_capture_mode_null", begin(capture_mode=None), "field", "capture_mode"),
        ("begin_account_id_empty", begin(account_id=""), "field", "account_id"),
        ("begin_account_id_non_ascii", begin(account_id="acct_\u00e9"), "field", "account_id"),
        ("begin_account_id_129", begin(account_id="a" * 129), "field", "account_id"),
        ("begin_account_id_number", begin(account_id=7), "field", "account_id"),
        ("begin_owner_generation_empty", begin(owner_generation=""), "field", "owner_generation"),
        ("begin_owner_generation_129", begin(owner_generation="g" * 129), "field", "owner_generation"),
        ("begin_owner_generation_null", begin(owner_generation=None), "field", "owner_generation"),
        ("begin_existing_string", begin(existing="true"), "field", "existing"),
        ("begin_existing_number", begin(existing=1), "field", "existing"),
        ("end_before_first", end(first_sample=10, end_sample=9), "field", "end_sample"),
        ("end_first_bool", end(first_sample=True), "field", "first_sample"),
        ("end_first_string", end(first_sample="0"), "field", "first_sample"),
        ("end_first_negative", end(first_sample=-1), "field", "first_sample"),
        ("end_first_2_32", end(first_sample=2**32, end_sample=2**32), "field", "first_sample"),
        ("end_sha_uppercase", end(sha256=EMPTY.upper()), "field", "sha256"),
        ("end_sha_short", end(sha256=EMPTY[:-1]), "field", "sha256"),
        ("end_turn_id_empty", end(turn_id=""), "field", "turn_id"),
        ("end_turn_id_non_ascii", end(turn_id="tür"), "field", "turn_id"),
        ("end_turn_id_257", end(turn_id="x" * 257), "field", "turn_id"),
        ("mark_kind_trimmed", '{"type":"turn_mark","turn_id":"x","kind":"trimmed","first_sample":0,"end_sample":1}', "field", "kind"),
        ("mark_empty_range", '{"type":"turn_mark","turn_id":"x","kind":"gap","first_sample":5,"end_sample":5}', "field", "end_sample"),
        ("mark_at_u32_max", '{"type":"turn_mark","turn_id":"x","kind":"gap","first_sample":4294967295,"end_sample":4294967295}', "field", "end_sample"),
        ("capture_change_no_offset", '{"type":"turn_capture","turn_id":"x","capture":' + CAPTURE_MSTP + '}', "field", "first_sample"),
        ("capture_change_cause_capital", '{"type":"turn_capture","turn_id":"x","first_sample":0,"cause":"AEC","capture":' + CAPTURE_MSTP + '}', "field", "cause"),
        ("capture_change_device_id", '{"type":"turn_capture","turn_id":"x","first_sample":0,"capture":' + CAPTURE_MSTP.replace('"build"', '"deviceId":"d","build"') + '}', "field", "capture.deviceId"),
        ("resume_slot_float", '{"type":"turn_resume","turn_id":"x","session_id":"' + SESSION + '","slot":1.5}', "field", "slot"),
        ("size_8193_two_byte_chars", sized(8_193, "\u00e9"), "too_large", None),
        ("size_8193_four_byte_chars", sized(8_193, "\U0001f3a4"), "too_large", None),
        ("extra_fraction", begin_text('"ratio":1.5'), "field", "capture.ratio"),
        ("extra_unsafe_integer", begin_text('"big":9007199254740992'), "field", "capture.big"),
        ("extra_lone_surrogate", begin_text('"s":"\\ud800"'), "field", "capture.s"),
        ("extra_nested_bad_key", begin_text('"o":{"1":true}'), "field", "capture.o.1"),
        ("extra_device_id_in_list", begin_text('"o":[{"ok":1},{"deviceId":"d"}]'), "field", "capture.o.1.deviceId"),
        ("integer_5000_digits", '{"type":"turn_progress","turn_id":"x","acked_samples":' + "9" * 5_000 + "}", "field", "acked_samples"),
        ("extra_integer_5000_digits", begin_text('"big":' + "9" * 5_000), "field", "capture.big"),
        ("resume_without_session", '{"type":"turn_resume","turn_id":"x","slot":1}', "field", "session_id"),
        ("depth_9", '{"type":"turn_begin","turn_id":"x","session_id":"' + SESSION + '","slot":1,"rate":16000,"live":true,"capture":' + CAPTURE_MSTP[:-1] + ',"x":{"a":{"b":{"c":{"d":{"e":{"f":{}}}}}}}}}', "depth", None),
        ("depth_3900_unknown_type", '{"type":"ping","x":' + "[" * 3_900 + "]" * 3_900 + "}", "depth", None),
        ("depth_counts_arrays", '{"type":"hello","version":1,"capabilities":[],"x":[[[[[[[[1]]]]]]]]}', "depth", None),
        ("progress_refused_capital", '{"type":"turn_progress","turn_id":"x","acked_samples":0,"refused":"Gap"}', "field", "refused"),
        ("progress_acked_null", '{"type":"turn_progress","turn_id":"x","acked_samples":null}', "field", "acked_samples"),
        ("ack_quiet_string", '{"type":"audio_turn_ack","turn_id":"x","status":"rejected","quiet":"true"}', "field", "quiet"),
        ("ack_turn_id_null", '{"type":"audio_turn_ack","turn_id":null,"status":"rejected"}', "field", "turn_id"),
        ("outcome_status_unknown", f'{{"type":"audio_turn_outcome","turn_id":"x","session_id":"{SESSION}","status":"ok","revision":2}}', "field", "status"),
        ("outcome_status_list", f'{{"type":"audio_turn_outcome","turn_id":"x","session_id":"{SESSION}","status":[],"revision":2}}', "field", "status"),
    ]
    deep: object = {}
    for _ in range(7):
        deep = {"n": deep}
    encode_invalid = [
        ("encode_depth_9", {"type": "turn_progress", "turn_id": "x", "acked_samples": 0, "x": deep}, "depth"),
    ]
    unknown = ['{"type":"ping"}', '{"type":"constructor"}', '{"type":"toString","x":1}', '{"type":"__proto__"}', '{"type":"audio_turn"}']
    return {
        "valid": [{"name": n, "text": t, "message": json.loads(t)} for n, t in valid.items()],
        "normalized": [
            {"name": n, "input": i, "text": t, "message": json.loads(t)} for n, i, t in normalized
        ],
        "invalid": [{"name": n, "input": i, "code": c, "field": f} for n, i, c, f in invalid],
        "encode_invalid": [{"name": n, "message": m, "code": c} for n, m, c in encode_invalid],
        "unknown": unknown,
    }


class _Drop:
    pass


_DROP = _Drop()


def spool() -> list[dict[str, object]]:
    a = [0x0102, -2, 0x7F00, -32_768, 32_767, 0x0001, 0x0A0B, -0x0A0B]
    cap1 = json.loads(CAPTURE_MSTP)
    cap2 = json.loads(CAPTURE_MSTP.replace('"echoCancellation":true', '"echoCancellation":false'))

    def ap(first: int, samples: list[int], result: str, acked: int) -> dict[str, object]:
        return {"op": "append", "first_sample": first, "pcm_hex": pcm(samples).hex(),
                "result": result, "acked_samples": acked}

    def mk(kind: str, first: int, end: int, result: str, acked: int) -> dict[str, object]:
        return {"op": "mark", "kind": kind, "first_sample": first, "end_sample": end,
                "result": result, "acked_samples": acked}

    def cp(first: int, capture: object, cause: str | None, result: str, acked: int) -> dict[str, object]:
        return {"op": "capture", "first_sample": first, "capture": capture, "cause": cause,
                "result": result, "acked_samples": acked}

    def en(first: int, end: int, digest: str, outcome: str, reason: str | None,
           stored: list[int] | None = None, marks: list[list[object]] | None = None,
           captures: list[list[object]] | None = None) -> dict[str, object]:
        return {"op": "end", "first_sample": first, "end_sample": end, "sha256": digest,
                "outcome": outcome, "reason": reason,
                "pcm_hex": pcm(stored).hex() if stored else "",
                "samples": len(stored or []), "marks": marks or [], "captures": captures or []}

    def ok(first: int, end: int, stored: list[int], marks: list[list[object]] | None = None,
           captures: list[list[object]] | None = None) -> dict[str, object]:
        return en(first, end, sha(stored), "accepted", None, stored, marks,
                  captures if captures is not None else [[0, None, cap1]])

    def one(name: str, steps: list[dict[str, object]], **extra: object) -> dict[str, object]:
        return {"name": name, "frame_samples": 1, "capture": cap1, "steps": steps} | extra

    f1 = [(index * 7_919) % 65_536 - 32_768 for index in range(1_600)]
    f2 = [(index * 104_729 + 3) % 65_536 - 32_768 for index in range(1_600)]

    def full(name: str, steps: list[dict[str, object]], **extra: object) -> dict[str, object]:
        return {"name": name, "capture": cap1, "steps": steps} | extra

    def two(name: str, steps: list[dict[str, object]], **extra: object) -> dict[str, object]:
        return {"name": name, "frame_samples": 2, "capture": cap1, "steps": steps} | extra

    return [
        one("contiguous_frames_trimmed_to_span", [
            ap(0, a[:3], "appended", 3), ap(3, a[3:6], "appended", 6),
            ok(1, 4, a[1:4], [["trimmed", 0, 1], ["trimmed", 4, 6]])]),
        one("identical_duplicate_ignored", [
            ap(0, a[:3], "appended", 3), ap(0, a[:3], "duplicate", 3),
            ap(1, a[1:3], "duplicate", 3), ap(3, a[3:4], "appended", 4),
            ok(0, 4, a[:4])]),
        one("overlap_refused", [
            ap(0, a[:3], "appended", 3), ap(2, a[2:5], "overlap", 3),
            ap(0, [a[0], a[1], 0], "overlap", 3), ap(3, a[3:6], "appended", 6),
            ok(0, 6, a[:6])]),
        one("gap_refused_then_resent", [
            ap(0, a[:2], "appended", 2), ap(3, a[3:4], "gap", 2),
            ap(2, a[2:4], "appended", 4), ok(0, 4, a[:4])]),
        one("incomplete_end_keeps_turn_open", [
            ap(0, a[:2], "appended", 2), en(0, 4, sha(a[:4]), "incomplete", "incomplete"),
            ap(2, a[2:4], "appended", 4), ok(0, 4, a[:4])]),
        one("empty_end_without_frames", [en(0, 0, EMPTY, "rejected", "empty")]),
        one("empty_span_after_frames", [
            ap(0, a[:6], "appended", 6), en(3, 3, EMPTY, "rejected", "empty")]),
        one("digest_mismatch", [
            ap(0, a[:2], "appended", 2),
            en(0, 2, sha([a[0], a[1] ^ 1]), "retryable", "digest_mismatch")]),
        one("byte_swapped_digest_mismatch", [
            ap(0, a[:2], "appended", 2),
            en(0, 2, hashlib.sha256(struct.pack(">2h", *a[:2])).hexdigest(),
               "retryable", "digest_mismatch")]),
        one("too_long_refuses_turn", [
            ap(0, a[:3], "appended", 3), ap(3, a[3:5], "refused", 3),
            ap(3, a[3:4], "refused", 3), en(0, 3, sha(a[:3]), "rejected", "too_long")],
            max_samples=4),
        one("refused_at_begin", [
            ap(0, a[:1], "refused", 0), en(0, 1, sha(a[:1]), "rejected", "locked")],
            refuse="locked"),
        two("short_frame_must_precede_a_boundary", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:3], "appended", 3),
            ap(3, a[3:5], "refused", 3), en(0, 3, sha(a[:3]), "rejected", "frame_size")]),
        two("short_frame_then_capture_change", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:3], "appended", 3),
            cp(3, cap2, "server_setting", "recorded", 3), cp(3, cap2, "server_setting", "duplicate", 3),
            ap(3, a[3:5], "appended", 5), cp(4, cap1, None, "overlap", 5), cp(6, cap1, None, "gap", 5),
            ok(0, 5, a[:5], captures=[[0, None, cap1], [3, "server_setting", cap2]])]),
        two("gap_mark_advances_the_timeline_without_samples", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:3], "appended", 3),
            mk("gap", 3, 6, "recorded", 6), mk("gap", 3, 6, "duplicate", 6),
            ap(3, a[3:5], "overlap", 6), ap(6, a[3:5], "appended", 8),
            ok(0, 8, a[:5], [["gap", 3, 6]])]),
        two("gap_mark_off_the_frontier_is_refused", [
            ap(0, a[:2], "appended", 2), mk("gap", 3, 4, "gap", 2), mk("gap", 1, 3, "overlap", 2),
            ok(0, 2, a[:2])]),
        two("cancelled_erases_streamed_samples", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:4], "appended", 4),
            mk("cancelled", 2, 6, "recorded", 6), ap(2, a[2:4], "overlap", 6),
            ap(6, a[4:6], "appended", 8),
            ok(0, 8, a[:2] + a[4:6], [["cancelled", 2, 6]])]),
        two("cancelled_inside_the_timeline_keeps_the_frontier", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:4], "appended", 4), ap(4, a[4:6], "appended", 6),
            mk("cancelled", 1, 3, "recorded", 6), ap(6, a[6:8], "appended", 8),
            ok(0, 8, a[:1] + a[3:8], [["cancelled", 1, 3]])]),
        two("silence_resent_into_absent_ranges_is_overlap", [
            ap(0, [0, 0], "appended", 2), mk("cancelled", 0, 2, "recorded", 2),
            ap(0, [0, 0], "overlap", 2), mk("gap", 2, 4, "recorded", 4),
            ap(2, [0, 0], "overlap", 4), ap(4, a[:2], "appended", 6),
            ok(0, 6, a[:2], [["cancelled", 0, 2], ["gap", 2, 4]])]),
        two("reply_playing_is_an_annotation_behind_the_frontier", [
            ap(0, a[:2], "appended", 2), mk("reply_playing", 1, 3, "gap", 2),
            mk("reply_playing", 1, 2, "recorded", 2), mk("reply_playing", 1, 2, "duplicate", 2),
            ap(2, a[2:4], "appended", 4), ok(0, 4, a[:4], [["reply_playing", 1, 2]])]),
        two("marks_are_clipped_to_the_span", [
            ap(0, a[:2], "appended", 2), ap(2, a[2:4], "appended", 4),
            mk("reply_playing", 0, 4, "recorded", 4), ap(4, a[4:6], "appended", 6),
            mk("gap", 6, 8, "recorded", 8), ap(8, a[6:8], "appended", 10),
            ok(1, 9, a[1:7], [["trimmed", 0, 1], ["reply_playing", 1, 4], ["gap", 6, 8], ["trimmed", 9, 10]])]),
        full("cancel_past_the_frontier", [
            ap(0, f1, "appended", 1600), mk("cancelled", 800, 4000, "recorded", 4000),
            ap(4000, f2, "appended", 5600),
            ok(0, 5600, f1[:800] + f2, [["cancelled", 800, 4000]])]),
        full("cancel_ending_at_the_frontier_is_a_boundary", [
            ap(0, f1, "appended", 1600), ap(1600, f2[:400], "appended", 2000),
            mk("cancelled", 1800, 2000, "recorded", 2000), ap(2000, f1, "appended", 3600),
            ok(0, 3600, f1 + f2[:200] + f1, [["cancelled", 1800, 2000]])]),
        full("interior_cancel_is_not_a_boundary", [
            ap(0, f1, "appended", 1600), ap(1600, f2[:400], "appended", 2000),
            mk("cancelled", 100, 200, "recorded", 2000), ap(2000, f1, "refused", 2000),
            en(0, 2000, sha(f1[:100] + f1[200:] + f2[:400]), "rejected", "frame_size")]),
        full("the_600_s_limit", [
            mk("gap", 0, 9_598_400, "recorded", 9_598_400), ap(9_598_400, f1, "appended", 9_600_000),
            ap(9_600_000, f2[:1], "refused", 9_600_000),
            en(9_598_400, 9_600_000, sha(f1), "rejected", "too_long")]),
        two("span_of_only_absent_samples_is_empty", [
            ap(0, a[:2], "appended", 2), mk("gap", 2, 4, "recorded", 4),
            en(2, 4, EMPTY, "rejected", "empty")]),
        two("reply_playing_past_the_limit_refuses_turn", [
            ap(0, a[:2], "appended", 2), mk("reply_playing", 0, 5, "refused", 2),
            en(0, 2, sha(a[:2]), "rejected", "too_long")], max_samples=4),
        two("marks_are_capped", [
            ap(0, a[:2], "appended", 2), mk("reply_playing", 0, 1, "recorded", 2),
            mk("reply_playing", 0, 2, "recorded", 2), mk("reply_playing", 0, 1, "duplicate", 2),
            mk("reply_playing", 1, 2, "refused", 2), en(0, 2, sha(a[:2]), "rejected", "too_many_records")],
            max_marks=2),
        two("capture_records_are_capped", [
            ap(0, a[:2], "appended", 2), cp(2, cap2, None, "recorded", 2),
            ap(2, a[2:4], "appended", 4), cp(4, cap1, None, "refused", 4),
            en(0, 4, sha(a[:4]), "rejected", "too_many_records")], max_captures=2),
        two("consecutive_gaps_coalesce", [
            ap(0, a[:2], "appended", 2), mk("gap", 2, 3, "recorded", 3), mk("gap", 3, 5, "recorded", 5),
            mk("gap", 3, 5, "duplicate", 5), mk("gap", 2, 3, "duplicate", 5),
            ap(5, a[2:4], "appended", 7), ok(0, 7, a[:4], [["gap", 2, 5]])], max_marks=1),
        two("gap_mark_past_the_limit_refuses_turn", [
            mk("gap", 0, 5, "refused", 0), en(0, 0, EMPTY, "rejected", "too_long")],
            max_samples=4),
    ]


def main() -> None:
    for name, value in (("binary", binary()), ("text", text()), ("spool", spool())):
        (HERE / f"{name}.json").write_text(json.dumps(value, indent=1, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
