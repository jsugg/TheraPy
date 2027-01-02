# Voice stream v2: upstream audio over WebSocket

Wire contract, version 1. One spec, one set of golden vectors
(`tests/fixtures/voice_stream_v2/`, written by `generate.py` there), two reference codecs
that agree byte for byte: `src/therapy/voice/stream_wire.py` and
`src/therapy/server/static/capture-v62/stream-wire.js`. The Python module also holds
`TurnSpool` (the pure receiver model of the timeline rules below), `TurnTable` (turn
keys, slot bindings and the caps) and the `TurnAudioStream` types. Server ingest wraps
them rather than re-deriving them.

Upstream audio (client to server) and its acknowledgements move to a WebSocket. Reply
audio stays on the WebRTC track, and the other UI events (transcript, presence,
answer_landed, answer_shown) stay on the data channel. The audio is lossless PCM16LE
mono at 16 kHz from capture to storage. There is no codec on this path, and the stored
WAV holds exactly the bytes that were streamed.

## Endpoint and advertisement

- URL: `wss://<host>/api/voice/stream` (`ws://` on plain HTTP). One socket per page.
- The server advertises the transport in the data channel's `session` message, the reply
  to `client_ready`: `"capabilities": ["voice_stream_v2", "voice_stream_v2_meta"]`. Absent
  key or absent `voice_stream_v2` means the server does not offer it. Turning it off
  (`THERAPY_VOICE_STREAM_V2=0`) removes both entries and is the rollback.
- On the socket the client sends `hello` first and waits for the server's `hello`. Until
  then it sends nothing else. The server's `hello` must list `voice_stream_v2` and carry
  `version: 1`.
- `voice_stream_v2_meta` in the server's `hello` says it reads and enforces the
  `turn_begin` fields under "turn_begin meta" below. A server without it ignores them as
  unknown keys and enforces nothing, so a client that depends on them sends the turn
  another way when the entry is absent.
- A server with a Smart Turn checker also lists `voice_stream_v2_pause_check` in its socket
  `hello`. The data channel's capability list is the same on both servers.

### Client fallback

| Condition | Client uses |
|---|---|
| `session` message does not advertise `voice_stream_v2` | the v62 data-channel `audio_turn` path, unchanged |
| advertised, but the socket does not open, the server `hello` does not arrive within 5 s, lacks `voice_stream_v2`, or names another `version`; or close code 4426 | `POST /api/sessions/{session_id}/voice-turns/{turn_id}` with the stored bytes after release |
| socket drops mid-turn | reconnect and `turn_resume` (below); if no socket is back by the time the turn is released, POST |

POST and WS store the same bytes under the same `turn_id`, and the store dedupes on
`turn_id` plus sha256, so a turn half-sent over WS and then POSTed is stored once. A
fallback loses live streaming and the marks for that turn, never audio.

## The turn timeline

Every offset in this protocol is a sample index on one timeline per turn, at 16 kHz.
Sample 0 is the turn's first captured sample: the client picks it early enough that every
sample the turn may keep, look-back included, has an offset of 0 or more. Offsets are
`u32`.

The timeline is covered from 0 without holes by three things, in order:

- frames: captured samples, sent as binary PCM frames;
- `gap` marks: ranges the capture lost (a dropout, a stalled worklet). No samples exist
  and none are sent or invented: no silence is inserted;
- `cancelled` marks: ranges the user cancelled. Their samples are never stored. Samples
  already streamed are erased by the server when the mark arrives.

Two more span kinds annotate ranges whose samples are present:

- `reply_playing`: a reply was audible while these samples were captured (echo risk).
  Sent by the client once the samples it covers are on the wire: `end_sample` must not
  pass the frontier, or the mark is refused `gap`. A reply still playing is sent as a
  mark up to the frontier when the turn ends, or in pieces as it goes; pieces may abut
  or overlap and are kept as sent.
- `trimmed`: samples outside the final span. Derived by the server at `turn_end`; never
  sent.

Capture provenance is also on the timeline: `turn_begin.capture` applies from sample 0,
and each `turn_capture` applies from its `first_sample` on.

The stored turn is the final span `[first_sample, end_sample)` from `turn_end`, minus its
`gap` and `cancelled` ranges. Its bytes are the streamed frames' bytes, in order. Its
sha256 is over exactly those bytes, and its sample count is their number.

TheraPy adds no hop, window or lookahead. Consumers such as SER choose their own windows
over the frames.

## Frames

Text frames are UTF-8 JSON objects of at most 8192 bytes with a string `type`. Binary
frames carry PCM and travel client to server only.

### Binary PCM frame

```
offset  size  field
0       1     version       u8, 1
1       1     slot          u8, the turn's slot from turn_begin or turn_resume
2       2     reserved      u16, 0
4       4     first_sample  u32 little-endian, offset of the frame's first sample
8       2n    pcm           n PCM16LE mono samples at 16 kHz, 1 <= n <= 1600
```

`first_sample + n` must not exceed 2^32 - 1. The header is 8 bytes so the PCM and the
offset are aligned. Example (`binary_two_samples_le` in `binary.json`): slot 3,
`first_sample` 0x00010203, samples 0x0102 and -2 encode as
`01 03 00 00 03 02 01 00 02 01 fe ff`.

Frames are 100 ms: exactly 1600 samples. A shorter frame is allowed only as the last one
before a boundary. The boundaries are a `gap` mark, a `cancelled` mark whose
`end_sample` reaches the frontier or passes it, a `turn_capture`, and `turn_end`. A
`cancelled` mark that ends before the frontier is not a boundary, and neither is
`reply_playing`. A frame after a short frame with no boundary between them refuses the
turn (`frame_size`). Frames do not have to sit on a 1600-sample grid; after a boundary the
next frame starts at the frontier.

A malformed binary frame (short header, other version, non-zero reserved, odd or empty
PCM, over 1600 samples, offset overflow) or one for a slot no open turn holds is a
protocol error: the server closes with 4400.

### Client to server

| type | fields |
|---|---|
| `hello` | `version` (int, 1), `capabilities` (array of strings) |
| `turn_begin` | `turn_id`, `session_id`, `slot` (0-255), `rate` (16000), `live` (bool), `capture` (object), optional pair `client_session_epoch_id` and `onset_mono_ms`, optional `capture_mode`, `account_id`, `owner_generation`, `existing` |
| `turn_mark` | `turn_id`, `kind` (`gap`, `reply_playing`, `cancelled`), `first_sample`, `end_sample` (> `first_sample`) |
| `turn_capture` | `turn_id`, `first_sample`, optional `cause`, `capture` (object) |
| `turn_end` | `turn_id`, `first_sample`, `end_sample`, `sha256` |
| `turn_resume` | `turn_id`, `session_id`, `slot` |
| `turn_pause_check` | `turn_id`, `check_id`, `first_sample`, `end_sample` |

`live` has the data channel's meaning (ordered-dispatch.js `frame`): `true` when the
recording is still going on as the begin goes out, `false` for a finished recording
(released, replayed or recovered). A `live: false` turn's frames arrive as fast as the
socket carries them, not in real time, so consumers must not read speaking pace from
arrival times. The server must not interrupt a reply it is speaking for a
`live: false` begin.

### Server to client

| type | fields |
|---|---|
| `hello` | `version`, `capabilities` (includes `voice_stream_v2` and `voice_stream_v2_meta`, optionally `voice_stream_v2_pause_check`) |
| `turn_progress` | `turn_id`, `acked_samples`, optional `refused` |
| `audio_turn_ack` | unchanged from the data channel: `turn_id`, `status`, optional `reason`, `quiet`, `session_id`, `acceptance` |
| `audio_turn_outcome` | unchanged: `turn_id`, `session_id`, `status` (`unheard`, `failed`, `audio_failed`), `revision`, optional `retryable`, `quiet` |
| `turn_pause_result` | `turn_id`, `check_id`, `status` (`ok`, `incomplete`, `unavailable`), then `decision` and `probability` only on `ok` |

Every `turn_end` is answered on the socket that carried it: with `turn_progress`
refused `incomplete` or `unknown_turn`, which leaves the turn open for the client to
complete, or with a terminal `audio_turn_ack`. Stored turns are acknowledged as `status: "accepted", acceptance: "durable_audio"` with
`session_id`, because the store commits before the ack, as on the POST route.
`audio_turn_outcome` is sent where it is sent today; the server may also send it on the
socket. Clients handle both messages on either channel, idempotently by `turn_id`.

### Field rules

- `turn_id`: 1 to 256 printable ASCII characters (0x20-0x7e). A held turn whose id falls
  outside this goes by POST.
- `session_id`: 32 lowercase hex characters, the canonical form the server already uses.
- Sample counts and offsets: integers 0 to 2^32 - 1. `16.0` is read as 16, since JavaScript
  cannot tell them apart; `true`, `16.5` and strings are refused. An integer of more than
  17 digits is read as a JavaScript number would be, so a huge one is a field error in
  both codecs.
- `sha256`: 64 lowercase hex characters.
- `turn_end`: `end_sample >= first_sample`. `turn_mark`: `end_sample > first_sample`.
  `trimmed` is not a client mark kind.
- `capabilities`: strings of 1 to 64 printable ASCII characters. `cause`, `refused`,
  `status`, `reason`, `acceptance`: 1 to 64 of `[a-z_]`.
- `capture_mode`: `"manual"` or `"hands_free"`. `account_id`, `owner_generation`: 1 to 128
  printable ASCII characters. `existing`: a boolean. Each is optional and independent of
  the others; a present one that is malformed is a field error like any other.
- Nesting: at most 8 levels of arrays and objects, the message itself counting as 1.
  Receivers check this on the raw text before parsing (code `depth`, a protocol error);
  brackets inside strings do not count.
- Unknown keys at the top level of a message are ignored. Unknown message types are
  ignored by both sides. A known type with a missing or malformed field is a protocol
  error (close 4400).
- Receivers compare text frames by value. The reference encoders write fields in the
  order of the tables above, without whitespace, and produce the vector bytes exactly.

### Pause checks (`voice_stream_v2_pause_check`)

A hands-free client can ask Smart Turn about a pause using audio it already sent on
the socket. A check names the bound turn and a `check_id` (integer 1 to 2^32 - 1)
that its result echoes. The span is `[first_sample, end_sample)` with 1 to 128,000
samples on the turn timeline. The client waits for admission and sends the request
only once frames through `end_sample` have been sent.

The server reads the span from the open spool with the same gap and cancellation
rules as `turn_end`. It returns `incomplete` if the spool has yet to reach the
requested end, or `unavailable` if the audio or prediction is unavailable. An
`ok` result carries a decision (`commit` or `extend`) and a finite probability in
[0, 1]. A newer check can cancel inference for the same turn. Inference runs
alongside ingest and applies the same G.711 µ-law round trip as HTTP `audio/pcmu`.

If the socket cannot send a check or it returns no model result because the socket
closed or the server reported `incomplete` or `unavailable`, the client uses
`POST /api/voice/turn-complete` within the same deadline. The optional
`earlyCommitThreshold` is disabled by default. When configured, it can advance
the Normal hands-free endpoint to 700 ms of quiet or later, using a confident
model commit. Field calibration of Smart Turn v3.2 found 10.0%–33.3% new false
cutoffs on 700–1199 ms thinking pauses at thresholds 0.85–0.98 and no true
positives at 0.99.

### turn_begin meta (`voice_stream_v2_meta`)

Four optional `turn_begin` fields say what the POST route is told in its query and
headers. An `existing=1` POST requires a stored conversation and returns 404 before
it exists. A negotiated stream can also use the account's committed first-turn owner.
While another worker is committing a lease for that session, the stream cannot create
the first row under the previous lease.

| field | POST equivalent | server check |
|---|---|---|
| `capture_mode` | `?capture_mode=` | none; stored with the recording, which makes a `hands_free` turn a possible part of a longer message |
| `account_id` | `X-Therapy-Account` | at `turn_begin`: must be the signed-in account's id, or `local` without sign-in. Otherwise the turn is refused `account_mismatch` |
| `owner_generation` | `X-Therapy-Owner-Generation` | at `turn_end`: must be the archive's generation then. Otherwise `rejected`/`stale` |
| `existing` | `?existing=true` | at `turn_end`, when `true`: the conversation must be stored or have a committed first-turn owner on this account. Otherwise `rejected`/`session_not_stored` and no session is created |

An absent field is not checked, and an absent `existing` is `false`, so a `turn_begin`
without them behaves as before. `account_id` is checked on every `turn_begin`; for a
begin that acts as a resume the other three stand as the first begin gave them.

### capture{}: provenance

`turn_begin` says how the turn's audio was produced, so STT, SER and the archive can tell
processed audio from raw and one capture path from another. `turn_capture` carries the
same object when anything in it changes mid-turn.

```json
{
  "kind": "mstp",
  "settings": {"echoCancellation": true, "noiseSuppression": true,
               "autoGainControl": null, "sampleRate": 48000, "channelCount": 1},
  "browser": {"family": "chrome-android", "version": "131.0.6778.135"},
  "resampler": {"id": "capture-v61-sinc16", "version": "1"},
  "build": "therapy-shell-v82"
}
```

- `kind`: `"mstp"` (MediaStreamTrackProcessor) or `"worklet"`.
- `settings`: the five keys from `track.getSettings()`, each required; `null` where the
  browser does not report one. The booleans are bool or null, the rates and counts
  integers or null. `deviceId` and `groupId` are refused anywhere in `capture`: they
  identify the device and the archive does not need them.
- `browser.family`, `browser.version`, `resampler.id`, `resampler.version`, `build`:
  printable ASCII strings of 1 to 128 characters. The client names its own values; the
  server stores them as sent.
- Extensible: any object in `capture` may carry more keys matching
  `[A-Za-z][A-Za-z0-9_]{0,63}`, at any depth. Their values are limited to strings
  without lone surrogates, booleans, null, safe integers (magnitude at most 2^53 - 1;
  `2.0` is read as 2) and arrays and objects of those. No fractions, so both encoders
  write the same bytes. The server keeps them. Encoders write the known keys first in
  the order above, then extras in their given order.

`turn_capture` is a full record, not a diff: it replaces the capture in force from
`first_sample` on. It must sit at the frontier (`first_sample == acked_samples`), so the
client ends the frame before the change and sends the change before the next frame. This
is how a server-controlled setting (AEC, NS, AGC) can switch mid-session: the client
applies the new constraints, reads `track.getSettings()` again, and sends `turn_capture`
with `cause` naming why (`server_setting`, `track_restart`, `device_change`, or another
word). An identical record already accepted is a duplicate and ignored.

## Turns, slots and limits

A turn is identified by `(session_id, turn_id)`, as on the POST route. Two sessions may
use the same `turn_id`; they are different turns, and the store decides at `turn_end`
(a `turn_id` already stored under another session is `rejected`/`conflict`). Text frames
after `turn_begin` name only `turn_id`: the server resolves it among the turns bound to
this socket. A socket may hold at most one open turn per `turn_id`; a `turn_begin` or
`turn_resume` that would bind a second one is a protocol error (4400).

Slots belong to a socket. A slot is bound by `turn_begin` or `turn_resume` and freed when
its turn's terminal `audio_turn_ack` is sent, when the turn is rebound to another slot or
socket, or when the socket closes. A `turn_begin` refused `warming` binds nothing. A `turn_begin` or `turn_resume` naming a slot bound to
a different turn is a protocol error (4400); it never rebinds. A binary frame for a slot
no turn holds is a protocol error, except on a superseded socket (below).

A turn rebound to another socket leaves the old socket superseded for that turn. Binary
frames on the slot it held there and text frames naming it there are dropped silently,
since they were in flight when the turn moved. This lasts until the old socket closes
or reuses the slot, even after the turn itself has ended; a socket remembers its 256
most recent superseded turn ids. On any other socket, a mark, capture
record or `turn_end` naming a turn not bound to it is answered
`turn_progress{refused: "unknown_turn"}` (an empty `turn_end` is still rejected/empty),
and the client resumes the turn.

| limit | value | over it |
|---|---|---|
| open turns per socket, counted on begin and on every rebind | 4 | `turn_begin` or `turn_resume` refused `busy` |
| open turns per session, bound or not | 8 | `turn_begin` refused `busy` |
| a `turn_begin` whose capture record alone passes the byte cap | | refused `capacity` at once |
| spooled bytes on the server, all turns: samples, 32 per mark, each capture record's JSON size | 64 MiB | the frame, mark or record that would pass it refuses its turn: `capacity` |
| timeline per turn (marks included) | 600 s, 9,600,000 samples | `too_long` |
| marks per turn, consecutive gap marks counted as one | 16,384 | `too_many_records` |
| capture records per turn, the begin's included | 16 | `too_many_records` |
| JSON nesting | 8 | protocol error |
| text frame | 8192 bytes | protocol error |
| silence on a bound open turn: no frame, mark, record or end | 60 s | the server refuses it `idle` |

Refused turns, whatever the reason, do not count toward the open-turn caps. Gap and cancelled ranges cost the
server only their mark: it holds them as intervals, and only received samples as bytes.
A refused turn's samples are released at once.

The mark cap is sized for the Android field defect, a 10 ms dropout in the middle of
speech. One dropout in every 100 ms frame for a whole 600 s turn is 5,454 gap marks; the
cap allows three times that (a dropout every 37 ms on average). A gap mark that starts
where the previous gap mark ended extends it instead of adding one. A gap mark lying
inside a recorded gap range is a duplicate, so the merged marks still answer as
duplicates when resent, at no cost.

A `turn_resume`, or a `turn_begin` acting as one, that would put a fifth open turn on the
socket is answered `turn_progress{refused: "busy"}` and leaves the turn where it was:
still bound to its old socket if that one is open, otherwise unbound.

## Turn lifecycle

1. `turn_begin` opens the turn on the server and binds `slot` to it on this socket. The
   server answers `turn_progress` with the turn's `acked_samples` (0 for a new turn).
2. The client sends frames, marks and capture changes in timeline order. It may stream
   while the user speaks; everything is provisional until `turn_end`.
3. `turn_end{first_sample, end_sample, sha256}` names the final span. The server keeps the
   span's present samples, checks their sha256, stores them with the turn's marks and
   capture records, and answers `audio_turn_ack`. The slot is free again only after that
   ack arrives. Between `turn_end` and that ack, frames, marks and capture records for
   the turn are dropped silently, and a repeated `turn_end` gets the same answer.

There is no cancel message for a whole turn. Every `turn_begin` gets a `turn_end`. A turn
with nothing to keep ends with an empty span (`first_sample == end_sample`, sha256 of no
bytes, `e3b0c442…b855`), answered `status: "rejected", reason: "empty"`. A span holding
only gap and cancelled ranges is empty too.

### The server's frontier

`acked_samples` is the frontier: the timeline is covered from 0 up to it. For a frame or
mark `[f, e)`:

| arrival | result |
|---|---|
| frame, `f == acked_samples` | appended; frontier moves to `e` |
| frame inside `[0, acked_samples)`, bytes equal to what is there, touching no gap or cancelled range | duplicate, ignored |
| frame, `gap` or `cancelled` mark with `f > acked_samples` | gap: dropped, `turn_progress{refused: "gap"}` at once |
| any other frame before the frontier | overlap: dropped, `turn_progress{refused: "overlap"}` at once |
| `gap` mark, `f == acked_samples` | recorded; frontier moves to `e` |
| `gap` mark, `f < acked_samples` | overlap |
| `cancelled` mark, `f <= acked_samples` | recorded; samples in `[f, min(e, acked_samples))` are erased; frontier moves to `e` if beyond |
| `reply_playing` mark, `e <= acked_samples` | recorded; frontier unchanged |
| `reply_playing` mark, `e > acked_samples` | gap |
| `turn_capture`, `f == acked_samples` | recorded |
| `turn_capture`, `f != acked_samples` | gap or overlap |
| a mark or capture record identical to one recorded | duplicate, ignored |
| frontier would pass 600 s | `turn_progress{refused: "too_long"}`; the turn is refused |
| frame right after a short frame | `turn_progress{refused: "frame_size"}`; the turn is refused |

Samples cannot be resent into an erased or gap range; that is an overlap even if the bytes
are silence.

`turn_progress.acked_samples` is cumulative and never goes down for an open turn. The
server sends it on `turn_begin` and `turn_resume`, at once on every refusal, and at least
once a second while the turn is open on this socket, changed or not. That last one is the
liveness signal: the client declares a turn stuck only when progress stops, never by
time since queueing. `acked_samples` is a resume point, not durability. Only
`audio_turn_ack` with `acceptance: "durable_audio"` is durable, so the client holds the
turn's audio until then.

### turn_end and the final span

- Empty span: rejected/empty.
- `end_sample > acked_samples`: `turn_progress{refused: "incomplete"}`. The turn stays
  open; the client sends the missing frames and marks, then `turn_end` again.
- sha256 of the span's present samples differs: `status: "retryable", reason:
  "digest_mismatch"`; the spool is discarded and the client may begin the turn again or
  POST it.
- Otherwise the server stores the span as the POST route does (`accept_voice_intake`,
  then wakes the intake owner). The same `turn_id` with the same bytes already stored is
  a duplicate and is acknowledged again; different bytes are `rejected`/`conflict`.
  A turn whose conversation has been deleted is answered
  `audio_turn_ack{status: "rejected", reason: "conversation_deleted"}`. That is terminal:
  the client drops the audio and does not POST, as the POST route's 410 means. The data
  channel answers `retryable` here; on the socket that would mean retrying forever. Full
  storage is `status: "retryable", reason: "storage_full"`, as on the data channel.
  A data write freeze (a restore or delete-all in progress) is `status: "retryable",
  reason: "warming"`.
- `owner_generation` given and not the archive's generation: `rejected`/`stale`. Terminal,
  as the POST route's 412: the recording belongs to an earlier archive.
- For a new conversation the worker advertises `voice_stream_v2_first_turn` in its
  data channel session message when V2 is enabled. The browser can then stream with
  `existing: true` before the first release. At `turn_end` the server checks for a
  committed live owner on this account and stores the session with that owner's
  persona and lease in the same transaction as the recording. With neither a stored
  session nor a live binding it returns `rejected`/`session_not_stored` without creating
  a session. Clients without this negotiation keep the first-turn POST and data
  channel fallback.
- No turn by that id bound to this socket: see "Turns, slots and limits" (dropped on a
  superseded socket, otherwise `unknown_turn` or rejected/empty).
- Samples outside the span become `trimmed` ranges, `[0, first_sample)` and
  `[end_sample, acked_samples)` when non-empty. They are never stored or archived.
  The marks stored with the turn are its client marks clipped to the span (those wholly
  outside it are dropped), plus the `trimmed` ranges, in timeline order.

### Refusals

`turn_progress.refused` tells the client what to do next:

| refused | client action |
|---|---|
| `gap`, `overlap` | resend from `acked_samples` |
| `incomplete` | send what is missing, then `turn_end` again |
| `unknown_turn` | the server has no open turn by that id (spool lost or never begun): `turn_begin` again and send from 0 |
| `warming` | not terminal: the turn was not opened and its slot is not bound. Send nothing more for it; `turn_begin` again later, or deliver it by POST after release |
| anything else (`busy`, `capacity`, `too_long`, `too_many_records`, `frame_size`, `locked`, `invalid_session`, `conflict`, `account_mismatch`, …) | terminal: the turn is refused. Send no more frames, send `turn_end` (any span), which is answered `rejected` with that reason |

After `busy`, `capacity`, `too_long`, `too_many_records`, `frame_size` or `idle` the
client sends `turn_end` and, whatever answers it (`rejected` with that reason, or
`unknown_turn` for a turn not bound to this socket), delivers the turn by POST and never resumes it
over the socket. These are limits of the socket transport, not of the audio. POST checks its own limit, 600 s of stored samples; the
socket's 600 s counts the whole timeline, gap and cancelled ranges included, so a turn
with a long capture stall can be refused here and accepted there. After `locked`,
`invalid_session`, `conflict`, `empty`, `conversation_deleted`, `account_mismatch` or `stale` it does not POST, since POST would refuse the
turn too. After `session_not_stored` it uses the data channel or POST.

`warming` answers a `turn_begin` the server is not taking now: it is draining for a
restart, or a data write freeze held when the begin's capture onset was to be recorded.
Either way no turn is open and the slot is free for another `turn_begin` at once; the
same turn may be begun again later, on any slot. The client sends no frames and no
`turn_end` for it. What it already sent is not treated alike in the two cases: under a
write freeze, frames and text for the refused turn are dropped silently, as on a
superseded socket; under a restart drain a frame for the slot is a frame for an unbound
slot (4400) and a `turn_end` is answered `unknown_turn`.

A `turn_begin` the server cannot take (locked sign-in, invalid session) is refused this
way at once, so the client stops streaming early; the end is still required. Frames,
marks and capture records for a refused turn are dropped silently.

### Resume after a socket drop

The client reconnects, exchanges `hello`, then sends `turn_resume{turn_id, session_id,
slot}` for each turn it began and has no terminal ack for. The new slot may differ from
the old one. Only the same `(session_id, turn_id)` rebinds a turn; the session id is the
credential, as on the POST route.

- Open spool: the server rebinds the turn to this socket and slot, freeing its old slot,
  and answers `turn_progress{acked_samples}`. The client replays the turn's log, every
  frame, mark and capture record it sent, in the original order, leaving out only the
  frames that end at or before `acked_samples` (`stream-wire.js` `resumeReplay`). The
  server received a prefix of that log, so everything it already holds comes back as a
  duplicate, and whatever was lost, including a `cancelled` or `reply_playing` mark that
  refers back past the frontier, is applied in the order it was first sent. Replaying
  marks ahead of frames is wrong: a lost cancel can move the frontier past a lost
  capture record, which then never fits.
- Turn already stored under that session: the server answers with the stored turn's
  `audio_turn_ack`.
- `turn_end` still being processed: the server answers with that end's ack.
- Unknown, including a stored or open turn under another session:
  `turn_progress{acked_samples: 0, refused: "unknown_turn"}`.

A `turn_begin` for a `(session_id, turn_id)` whose spool is still open acts as
`turn_resume`; the first begin's `capture`, `live`, `capture_mode`, `owner_generation`
and `existing` stand. One naming another account is answered
`turn_progress{acked_samples: 0, refused: "account_mismatch"}` and leaves the turn where
it was. A `turn_begin` with the same
`turn_id` under another session opens a different turn.

## Retention

- An open spool with no socket bound is kept at least 60 s and at most 120 s, then
  discarded; its live stream ends with `TurnEnded(status="abandoned")`. The client must
  not depend on the exact time: `unknown_turn` covers it.
- A POST of the same `(session_id, turn_id)` discards any open spool for that turn at
  once, and its live stream ends `abandoned` with reason `posted`.
- Refused and rejected turns are discarded at their terminal ack; a refused turn's
  samples are released when it is refused.
- A bound open turn that receives nothing for 60 s is refused `idle` in place: it keeps
  its slot, its samples are released, and its end is answered rejected/`idle`. Its live
  stream ends `abandoned` with reason `idle`.
- A turn the server discards while a socket still holds it (the unbound timeout cannot
  apply, so in practice a POST taking it over) leaves that socket superseded for it:
  late frames and text for it are dropped, never a 4400.
- Cancelled samples are erased from the spool when the `cancelled` mark arrives.
- What consumers derive follows the audio. Transcripts, partial transcripts, features,
  embeddings, readings and cached segment results are derived data. Anything derived
  from samples later marked `cancelled` is deleted when the mark arrives. Anything
  derived from a turn that ends other than `accepted` is deleted when it ends. Only data
  derived from the stored turn may outlive it, in caches, logs, the inference service
  and the archive alike.

## Close codes

| code | meaning |
|---|---|
| 4400 | protocol error: malformed known frame, nesting over 8, bad binary frame, unbound slot, busy slot, a second open turn with one `turn_id` on a socket |
| 4426 | unsupported `version` |
| 1001, 1012 | server going away or restarting: reconnect and resume |

On 4400 from its current socket the client stops using the socket transport for the
rest of the page's life. A close of a socket it has already replaced is ignored. On that
4400 the client
does not reconnect, and it delivers every turn without a terminal ack by POST. A
client bug then costs live streaming, not a reconnect loop or the turn.

## Live consumers: TurnAudioStream

Server ingest feeds a `TurnAudioStream` per turn (`stream_wire.TurnAudioStream`):

- `__aiter__()` yields `PcmFrame(first_sample, pcm)` only, for consumers that want audio
  alone (streaming STT).
- `events()` yields every item in the order the server accepted it: `PcmFrame`,
  `SpanMark(kind, first_sample, end_sample)`, `CaptureChange(first_sample, capture, cause)`
  (the first one, at sample 0, is the `turn_begin` capture), and last a single
  `TurnEnded(status, reason, first_sample, end_sample, samples, sha256)`.
- `final_span()` returns `(first_sample, end_sample)` from the accepted `turn_end`, or
  `None` if the turn is refused, rejected or abandoned.

Order: frames, `gap` marks and capture changes arrive in timeline order, each starting at
the frontier. `cancelled` and `reply_playing` marks may refer back to samples already
yielded; they never precede the samples they cover. `trimmed` marks come at the end,
just before `TurnEnded`. `TurnEnded.status` is `accepted`, `rejected`, `retryable` or
`abandoned`; `samples` is the stored sample count and `sha256` the stored digest (both
for `accepted` only; 0 and `None` otherwise).

Consumers must give results that depend only on the stored turn: samples later
`cancelled` or `trimmed` must not change them, and cancelled samples must not be kept
anywhere, including consumer buffers and logs.

## Changes from the first draft (SER ML Lead decisions, 2026-12-09)

- Frames were "at most 100 ms"; now exactly 100 ms, shorter only before a boundary.
- Sample 0 is defined as the turn's first captured sample.
- The spool was contiguous PCM from 0. It is now a timeline: `gap` and `cancelled`
  ranges carry no samples, and `turn_mark` and `turn_capture` were added. The stored
  turn and its sha256 are the span's present samples, which equal the streamed bytes.
- Samples outside the span were silently dropped; they are now `trimmed` marks.
- `TurnAudioStream` keeps the plan's `__aiter__` (frames only) and `final_span()`, so a
  frames-only consumer is unaffected, and adds `events()` with marks, capture changes
  and the end event in order. The end event lives on the stream; the wire's
  `audio_turn_ack` shape stays unchanged.

## Changes from review 1 (2026-12-09)

- Turns are keyed by `(session_id, turn_id)`; `turn_resume` carries `session_id`.
- Slot rules: a busy slot is a protocol error, and rebinding frees the old slot.
- Caps on open turns, spooled bytes, marks and capture records; JSON nesting limited to
  8; gap and cancelled ranges cost no memory.
- After a resume the client resends every mark and capture record.
- `reply_playing` may not pass the frontier; stored marks are clipped to the span.
- Capture extras are limited to values both encoders write identically.
- Defined: `live`, the short-frame boundaries, the client action on 4400, which refusals
  fall back to POST, and retention, including derived data.

## Changes from review 2 (2026-12-09)

- Resume replays the turn's log in its original order (`resumeReplay`).
- Late frames and text on a superseded socket are dropped, and only the current socket's
  4400 ends streaming.
- The per-socket cap applies to rebinds.
- Marks and capture records for a turn not bound to the socket are defined.
- The mark cap is 16,384, consecutive gap marks coalesce, and marks and capture records
  count toward the 64 MiB.
- A bound turn idle for 60 s is refused `idle`.
- Long integers are read the same way by both codecs.

## Changes for `voice_stream_v2_meta` (2026-12-27)

- `turn_begin` may carry `capture_mode`, `account_id`, `owner_generation` and `existing`,
  and the server enforces them as the POST route enforces its own. The server's `hello`
  and the `session` message list `voice_stream_v2_meta`.
- New refusals: `account_mismatch` (terminal, no POST), `stale` (terminal, no POST) and
  `session_not_stored` (data channel or POST).
- `warming` is defined, and never binds a slot: a begin refused by a write freeze used
  to keep its slot until a `turn_end`, so the next `turn_begin` on it was a 4400.

## Not verified

- WebKit (iOS Safari, and Safari on macOS) has not run the JS codec or its vectors:
  Playwright's WebKit is not installed on the test host. The codec needs
  `Object.hasOwn`, `TextEncoder`, `DataView` and Unicode property escapes, so Safari
  15.4 or later.
