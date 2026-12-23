# Real-device smoke pass

The automated suite is thorough but **headless** — it runs in a Chromium with no
real permission prompt, no vibration gate, no backgrounding, and a fake network.
The bugs the owner keeps hitting live exactly in that blind spot: the first-hold
haptic drop, the "microphone not allowed" shown while it *is* allowed, the
return-from-background mic error. A green suite cannot see any of them.

This is the gate that can. Run it **on a real Android phone in Chrome** (the
owner's actual target) after any change to `app.js`, `companion.js`, `cues.js`,
`transport.js`, or `reconnect.js`, and before shipping. Each check names the
guard it protects and the bug it would have caught; if a check fails, the
headless suite will **not** flag it.

Legend: ✅ = expected, ❌ = the regression this catches.

---

## 1. Haptics — the first press-and-hold must buzz (Bug 6)

Guard: `cues.js` `primeVibration()` — Chrome-for-Android drops `navigator.vibrate()`
until a completed gesture has activated the page; the turn cue fires from a hold
timer that no longer counts as one, so the very first hold buzzes nothing.

1. Force-quit the PWA and relaunch (or hard-reload). Ensure OS reduced-motion is **off**.
2. Press-and-hold the mic halo for the first turn.
   - ✅ A short buzz at the moment recording starts — on the **first** hold.
   - ❌ No buzz on the first hold, only on the second. (Headless can't see the gate.)

## 2. Return-from-background shows the transcript, not a mic error (Bug 7)

Guard: `app.js` `waitForPageVisible()` + permission-aware cause classification.
Backgrounding drops the peer; the retry timer fires a mic request while the tab
is hidden, which the browser refuses with `NotAllowedError` **even though the
permission is granted** — and that was being shown as a mic error.

1. Start a conversation; send a message and get a reply.
2. Switch to another app for ~15–30 s, then return to the PWA.
   - ✅ The transcript is there and the conversation resumes.
   - ❌ "I can't hear you until the microphone is allowed." instead of the transcript.

## 3. Real microphone permission states

The browser throws the **same** `NotAllowedError` for a genuine refusal and for a
transient/backgrounded block. The cause must be read from the permission state,
not the error name (`micPermissionState()`).

1. **First grant.** Fresh install / cleared site data → start a conversation →
   the real permission prompt appears → **Allow**.
   - ✅ Conversation connects; recording cue shows while capturing.
2. **Deny.** Repeat with site data cleared → **Block** at the prompt.
   - ✅ Banner: **"I can't hear you until the microphone is allowed."** with a
     *Where to allow it* affordance (`transport-permission-help`).
   - ❌ A generic "something went wrong", or a retry button that just fails again.
3. **Revoke mid-use.** In Chrome site settings, set Microphone → Block while a
   conversation is live; start the next turn.
   - ✅ The denied banner above — not a generic error.
4. **Device busy.** Start a phone call (or another app holding the mic), then try a turn.
   - ✅ Banner: **"Something else is using the microphone right now."** with a retry
     (`transport-retry`) — the *unavailable* copy, distinct from *denied*.

## 4. Real network: keep trying, say nothing while that is likely to work

Guard: `reconnect.js` (pauses `[500,1000,2000,4000,5000]`, for as long as the app
is visible) + `transport.js`. An outage of ours, or a voice message nobody answers
for, is told only when the app gives up: a try that began once the server had the
time for one whole repair of itself (205 s, `Reconnect.SERVER_REPAIR_MS`) has failed
too, and nothing is left to try. Until then the small "reconnecting" sign and the
message's dots are all there is to see.

1. **Airplane mode ON** mid-conversation.
   - ✅ The offline banner, without a button.
   - ✅ The transcript stays readable; a message typed while offline shows as
     *queued* and is delivered — in order, none lost — on reconnect.
2. **Airplane mode OFF.**
   - ✅ Reconnects at once and **silently**, with no "we're back" apology banner.
3. **Wi-Fi → cellular roam** (walk out of Wi-Fi range) mid-conversation.
   - ✅ The brief drop is not announced; it recovers on its own.
4. **Server restart** (one to two minutes). Speak twice while it is away.
   - ✅ Both messages show dots, no text and no button. Within seconds of the
     server being back both go out, in the order they were spoken, and are
     answered once each.
   - ✅ The phone's microphone indicator does not blink while it retries.
   - ❌ "I couldn't answer it", "That's on my side" or a "Try again" before the
     server had time to come back.
5. **Server down for good** (stop the backend) and wait four minutes.
   - ✅ A *server*-cause banner (our fault, plainly), not "check your network",
     with the only "Try again" on the screen. Messages keep their dots.
   - ✅ Start the backend again: the banner leaves by itself.

## 5. Real WebRTC audio

1. Speak a full held turn.
   - ✅ Assistant audio plays back; the recording cue is visible only while capturing.
2. Hands-free mode.
   - ✅ A turn opens on heard voice and closes on held silence; the cue tracks it,
     and it does **not** light up merely on arming the mode.
   - ✅ **A long answer with a thinking pause stays one turn.** Speak three or four
     sentences with a real pause in the middle ("…I keep coming back to it. *(pause)*
     Anyway, what I mean is…"). The reply must answer the *whole* thing, not the
     opening or the tail alone. ❌ The companion answers half-way and talks over the
     rest, or the transcript shows only the last few words. The wiring for this is
     pinned (`test_turn_endpointing.py`, `test_stt_segments.py`), but the real
     smart-turn ONNX model's end-of-turn judgment runs only on real audio — those
     tests script the verdict on purpose, so this is the check that exercises it.
     If it regresses here with the suite green, suspect a stale server build first.
3. Speaker toggle off → assistant replies.
   - ✅ Reply renders as text; no audio. Toggle on → audio returns.

## 6. PWA lifecycle

1. Install to home screen; force-quit; relaunch.
   - ✅ Fresh JS is served (service worker is network-first), and an unfinalized
     session resumes within its window.
2. OS reduced-motion **on**, then start a turn.
   - ✅ The recording cue is still shown, but with no pulse animation and no buzz —
     taking motion away must not take the whole cue away.

## 7. Layout fits the phone — at every width, in the real font (Bug 8)

Guard: the transcript's `overflow-wrap` / `max-width: 100%` discipline, the
`.session-heading` ellipsis, and `#chat`'s scroll containment. The headless guard
`test_viewport_overflow.py` proves no element's **box** reaches past the right
edge at 320/360/390/414 — but box geometry is not paint, and the headless browser
loads a metric-narrow fallback for `--font-display`, never the real serif. A
heading or bubble that fits in the fallback can still overflow in the shipped
font, and the owner hit exactly that: a sideways scroll on opening, the proactive
greeting standing as a serif heading over the same words as a bubble.

1. Open the app to a proactive conversation (a check-in whose title is its one
   line), on the **narrowest** phone available, portrait.
   - ✅ Nothing scrolls sideways; the greeting heading ellipsizes if long, the
     bubbles wrap, the waveform card fits.
   - ❌ A horizontal scrollbar, a bubble or heading cut off at the right edge, or
     the card's bar run pushing past the screen. (The fallback font hides it.)
2. Rotate to landscape and back; toggle the OS font-size up two steps.
   - ✅ Still no sideways scroll; the dock and mic stay reachable.
3. Repeat on a large phone.
   - ✅ Content is centred/bounded, not stretched edge to edge past readability.

## 8. Time fields stay in their own columns on iPhone

`test_channel_fields_fit_their_grid_cells` checks both channels in
Chromium and WebKit, including when a time field asks for more than its column.

1. In Safari and the installed PWA on a narrow iPhone, switch to Portuguese and
   open Check-ins. Set Resumo to daily and Saudação to weekly.
2. Check that both quiet-hour fields stay inside their card and clear of each
   other. Check the same for delivery time and day.
3. Tap each time, change it, then reopen Check-ins and confirm it was saved.

## 9. Crisis contacts follow the app language

`test_open_crisis_dialog_follows_the_ui_language` checks the rendered
copy and dialog bounds. `test_crisis_snapshot_translates_every_vetted_contact`
and `test_crisis_snapshot_translates_nunavut_emergency_guidance` check the API.

1. On a narrow iPhone, set the app to Portuguese and choose Brazil in Ajuda em
   crise. Check that the CVV and SAMU names are in Portuguese and that the links
   show 188 and 192 inside the dialog.
2. Reopen after switching to Spanish and then English. Check both labels and
   the numbers each time.
3. With Nunavut detected, check that the dialog shows 988 and local emergency
   instructions in the chosen language.

---

## Why these can't be automated here

| Behavior | Why headless can't see it |
|---|---|
| Vibration gesture-gate (Bug 6) | Headless Chromium does not enforce the activation gate; `vibrate()` always fires. Pinned instead by the *primer mechanism* test. |
| Backgrounded gUM refusal (Bug 7) | Headless does not enforce the foreground requirement for `getUserMedia`. Pinned by the *`waitForPageVisible` guard* test (which fakes the refusal). |
| Real permission prompt/deny/revoke | The suite grants permission at launch or stubs `getUserMedia`. Probed and ruled out in-container: `grant_permissions`/`clear_permissions` *do* drive the real `navigator.permissions.query` state (grant→`granted`, clear→`prompt`), but the fake mic returns `NotSupportedError` from `getUserMedia` in *every* permission state without `--use-fake-ui`, and `--use-fake-ui` auto-grants — so the real `NotAllowedError` Bug 7 classifies cannot be produced here, in either direction. The getUserMedia refusal stays stubbed; the whole real grant/deny/revoke flow is manual (§3). |
| Real ICE / TURN / carrier NAT | The e2e server negotiates on loopback; real cellular NAT and TURN relays are not exercised. |
| Real-font layout overflow (Bug 8) | Headless Chromium loads a metric-narrow fallback for `--font-display`, not the shipped serif, so a heading/bubble that overflows in the real font still fits here. Box geometry *is* pinned across phone widths by `test_viewport_overflow.py`; the paint residue in the real font is manual (§7). |

Keep this list honest: when a new guard is added for a browser polysemy that the
headless suite cannot reproduce, add its manual check here rather than faking it
in a test that would pass regardless.
