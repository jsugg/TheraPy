# QA ledger

Defects that reached the owner, the test added for each one, and the review check that was missing (see AGENTS.md).

## 2026-12-27: Opening the keyboard composer trapped mobile users with no visible return to the 3-button voice dock

Tapping `#text-toggle` added `.typing` to `#composer` and hid both `#text-toggle` and `#hands-free` (`display: none`), leaving only the text field, `#send`, and `#mic`. Closing `.typing` relied on `#text` `blur` while empty — which does not fire on Android when dismissing the soft keyboard or tapping the transcript — so there was no obvious or reliable way back to hands-free (`∞`). `#text-toggle` now stays visible on the left during `.typing`, flipping to `×` (*"Back to voice"*, localized in EN/ES/PT) with `pointerdown` blur-race protection so one tap always exits typing (even with a draft, preserving it on reopen); `Escape` and tapping outside `#composer` while empty also exit cleanly across all three dock modules (`capture-v62/voice-dock.js`, `capture-v62/worklet-dock.js`, `ui/voice-dock.js`). `test_typing_dock_return_to_voice.py` (Chromium + WebKit, 320–414 px) and `test_dock_symbols_and_microphone_notice.py` cover the toggle, draft preservation, outside-tap exit, and 44+ px target containment. In review, open typing on a phone, dismiss the keyboard or leave a draft, and verify one tap returns to the 3-button voice dock without horizontal overflow.

## 2026-12-27: Fullscreen hands-free view popped the red recording dot (shifting the layout), showed jargon subtitle copy, and hid live reflection controls

Hoisting `#recording-cue` into `#focus-mode` inserted a grid row between `#focus-avatar-frame` and `#focus-presence` whenever speech began, visibly jumping the portrait and `"Ready to listen"` label on phones. The `#focus-hint` subtitle (`"Just speak to talk; use the close button to leave focus"`) repeated `"Ready to listen"` and used `"leave focus"` jargon, and live reflections arriving on `turn.reflection` rendered `.chat-reflection-strip` only inside `#chat` behind the fullscreen overlay. `test_hands_free_fullscreen_portrait.py` (Chromium + WebKit, 320–414 px + desktop, dark + light) now checks that `#recording-cue` stays out of `#focus-mode` with `< 1 px` vertical shift on `#focus-avatar-frame` and `#focus-presence` during speech (`mstp` + `worklet`), that `#focus-hint` is absent and ARIA labels contain no `focus`/`enfoque`/`foco` jargon across EN/ES/PT, and that live reflections surface `#focus-reflection` with all 4 buttons (`snooze`, `confirm`, `discuss`, `never-raise`), Tab trap, Escape-only sheet cancel, and no duplicate re-pop on turn refresh. In review, inspect both resting and mid-speech screenshots of fullscreen hands-free for layout stability, plain user-facing wording, and live reflection reachability.

## 2026-12-26: Tapping hands-free on a fresh conversation collapsed the screen to blank black instead of opening the fullscreen portrait listening view

Tapping `#hands-free` (`∞`) on a fresh home screen connected WebRTC and set `html.conversation-active`, which unconditionally collapsed `.companion-portrait` and `#talk-hint` even though `#chat` was empty — leaving a 100% blank black center screen — while `#focus-mode` was only wired to clicking `#avatar-frame` (which had already collapsed). Every portrait-view test clicked `#avatar-frame` (even stalling `/api/offer` so `#avatar-frame` would not disappear first), `test_read_only_open.py` asserted empty live calls collapsed `.companion-portrait`, and hands-free tests checked `aria-pressed` or PCM frames without checking what the user saw on screen. `test_hands_free_fullscreen_portrait.py` (Chromium + WebKit, 320–414 px) verifies that only `#hands-free` opens `#focus-mode` (clicking `#avatar-frame` or `#avatar-pick` does not), tapping `#hands-free` on an empty screen or mid-conversation opens `#focus-mode` with live `#recording-cue` and zero overlaps, exiting (`×`/`Escape`) turns hands-free off and shows exchanged bubbles in `#chat`, and exiting an empty conversation keeps `.companion-portrait` visible instead of blanking the screen. In review, walk the actual user entry point (`fresh app -> tap ∞ -> speak -> exit`) visually at phone widths rather than testing only a secondary element click or DOM attributes.

## 2026-12-24: Session title stored provider thinking markup (`antml`)

A background title completion returned `antml:thinking_mode>\n\n</thinking_mode>Café da manhã e memória de conversas`. `responder.py` and the voice pipeline passed provider text through `answer_body()`, but `memory/summarizer.py` (`complete` and `clean_title`) did not, so `clean_title` took the first line and split on `:` to save `"antml"`. `test_clean_title_strips_provider_thinking_and_answer_framing` and `test_summarizer_complete_strips_provider_framing` pass framed `thinking_mode` and `answer` outputs through `clean_title` and `summarizer.complete` and verify only the visible text survives. In review, check every LLM completion boundary — background titles, summaries, and recaps, not only chat replies — for provider framing stripping.

## 2026-12-24: Hands-free deactivation and direct worker settlement left stale detector state or recording cue

Programmatic `VoiceDock.setHandsFree(false)` only cancelled an unpromoted press (`!gesture.mode`), leaving an active hands-free turn's `.armed` halo and `#recording-cue` red dot on after hands-free turned off. Turning hands-free off or cancelling a hands-free turn also left `meterSource` in `capture-core.js` with stale `lastVoiceUs` / Smart Turn hold / stall timers, so a delayed `endpoint` aborted a subsequent mic tap (`not-recorded: no_sound`) and sound while off could deafen re-enabled hands-free; worker-initiated turn settlement (`discarded` / `not-recorded` `no_sound` / `capture-abandoned`) also cleared `nativeGesture` without resetting `Turn.STATES.CAPTURING`. `test_hands_free_deactivation_clears_capture_and_cue.py` (both `mstp` and `worklet`) and `capture_handsfree_onset_gating.mjs` exercise programmatic deactivation mid-turn, click deactivation followed by a quiet tap, re-enabling hands-free after sound while off, and direct worker settlement while `CAPTURING`, while preserving manual tap silence endpointing. In review, test turning hands-free off mid-utterance via both the button and `setHandsFree(false)`, followed immediately by a manual tap and by re-enabling hands-free.

## 2026-12-24: More sheet chevrons sat near the top on wrapped and two-line rows

`.sheet .opt-group .opt::after` pinned the `>` chevron to a fixed `top: .875rem` (`.8125rem` on desktop), so rows whose title wrapped to two lines (`Comemoração de aniversário`) or carried a subtitle (`Convites e contas`, `Recursos de crise`) showed the chevron floating near the upper-right corner instead of vertically centered in the row. No layout test checked chevron vertical centering. `test_more_sheet_chevrons_are_vertically_centered_on_every_row` opens the Portuguese More sheet across 320, 360, 390, 414, and 1280 px and asserts every visible `::after` chevron sits within 1.5 px of its row's vertical midpoint. In review, check wrapped Portuguese/Spanish rows and rows with descriptions for icon alignment across phone and desktop widths.

## 2026-12-24: Birthday day and year fields accepted keypad punctuation

On Android's numeric keypad (`inputmode="numeric"`), the `.`, `-`, and `,` keys typed straight into Day (`.1`) and Year (`.9,5`) because `ui/profile.js` used plain `type="text"` without stripping non-digits. Every profile test filled pure digit strings. `test_birthday_day_and_year_reject_non_digit_punctuation` types `.1`, `.9,5`, and mixed pasted text into both shells and asserts only digits survive. In review, test numeric fields with every key Android and iOS numeric keypads actually show (`.`, `,`, `-`), plus pasted text.

## 2026-12-24: A queued reply drew an unplayable flat placeholder below the reply being heard

When a second reply's `reply_speaking` (`phase="start"`) arrived while an earlier reply was still being heard, `handleReplySpeaking` drew a transient live-speaking bubble (`play`, flat uniform bars, `--:--`, no audio URL) while `attachLiveSpeaking(..., { announced: true })` declined to mark it live. Worse, an unarchived earlier live-speaking bubble was cleared on that queued `start`. The tests only queued a second reply after its canonical transcript had already landed or after `presence: listening`. `test_queued_reply_speaking_does_not_draw_dead_placeholder_while_earlier_reply_plays` sends a queued `start` ahead of `sounding` and canonical `transcript` while an earlier reply (both canonical and unarchived) is playing, in Chromium and WebKit, and checks both shells defer rendering until `sounding` or canonical `transcript` arrives. In review, test back-to-back replies where the second starts synthesizing before the first finishes playing.

## 2026-12-24: A manual recording held longer than five seconds lost the floor and split replies

With HTTP voice upload (`voice_turn_upload_v1`), a manual push-to-talk or tap recording sends `audio_turn(begin)` on press and no intermediate data-channel chunks until release. Because only hands-free sent `user_speaking` heartbeats, `UserFloorLease` lapsed after `USER_FLOOR_TTL_S` (5 s), releasing the earlier reply mid-recording and interleaving two separate replies; `audio_turn(end, posted=True)` also skipped `floor_hold.go_on()` because `raw_pcm` was empty. The floor tests sent either hands-free `user_speaking` heartbeats or data-channel PCM chunks. `test_manual_ptt_hold_renews_user_speaking_floor_with_manual_capture_mode` holds the mic past one heartbeat interval and verifies `user_speaking` onset, heartbeat, and endpoint with `capture_mode: "manual"`; `test_a_manual_http_posted_second_turn_keeps_the_floor_past_ttl_and_coalesces` holds past `USER_FLOOR_TTL_S`, uploads via `accept_voice_intake` + `posted: True`, and verifies one coalesced reply and preserved `capture_mode: "manual"`. In review, exercise every floor-hold path on manual push-to-talk with HTTP upload enabled, not only hands-free or data-channel chunks.

## 2026-12-23: A tapped message went on recording for eleven seconds

A message started with one tap ends by itself after a pause. The button went back to idle, but the recorder took no end for it and stopped only at its safety limit: 3.4 s of speech became a 15 s message, the sound after the end was sent too, and the reply waited for it. The tests ended every tapped message with a second tap. `test_a_tapped_message_ends_when_the_person_stops_talking.py` lets it end by itself on both recorders and compares its length and content with what the button showed. In review, let each way of ending a message run to its end, and compare the length of the recording with the time the button showed it.

## 2026-12-23: Most replies started two seconds late

A message sent as an upload is often taken up before its closing note arrives. The server then waited 2.5 s for that same recording. Every test sent the close first or did not time the reply. `test_a_posted_message_that_is_in_before_its_close_is_answered_at_once` sends it last and times the reply. In review, measure from letting go to the first sound of the reply over many messages, not only the first one, which goes over the channel.
## 2026-12-22: Screens changed in ways nobody asked for

Three requested changes brought others with them. The PIN became a text field and took the composer's look, the bigger dock symbols got a thicker line and stopped growing with large text, the microphone warning got new words and colours, and every lock faded in. The tests checked that the request was met, not that the rest stayed. `test_the_lock_screen_looks_as_it_did.py` and `test_the_dock_symbols_are_only_bigger.py` measure the former look in three browsers and at large text, and the warning is compared with the banner it came from. In review, put before and after side by side at every width and text size, and name the request behind each difference.
## 2026-12-22: Two replies were marked as playing at the same time

Two messages waited out a lost connection and each was answered. Both replies showed the pause sign and moved, and later one stood at its end with the sign still on. The page took every reply it drew for the one the call was saying, whenever the call's sound element was open; an open call plays silence, so an old reply also "played" on every reopening. With two replies said one after the other, the mark jumped to the second while the first was heard, and playing a stored message as a new reply began let two voices sound together. The tests marked a reply by hand and never listened. The server now names the reply its output has reached, and only that one is marked. `test_one_reply_at_a_time_is_heard_after_an_outage.py` compares the marks with the sound itself every 100 ms, on a real call. In review, for every sign that says something is happening, ask what proves it; an element that is "playing" proves nothing about sound.

## 2026-12-23: A new voice message stood above the older ones while it waited

With every conversation place taken, somebody who came back and spoke saw their message jump to the top for 14 s. Once the server had it, the page read the whole conversation again and drew the older messages after the waiting one. Leaving a conversation and returning while a message waits did the same, and older typed messages pushed it up a second time, because they have no place in the server's list of recordings and were taken for later ones. The order tests began with an empty conversation. `test_a_person_who_gave_the_place_back_returns_to_a_full_house_in_the_same_conversation` and `test_my_waiting_message_stays_below_the_older_ones_when_i_come_back_to_it` begin with older ones, spoken and typed. In review, look at each state that waits in a conversation that already has messages, and after leaving it and coming back.

## 2026-12-23: The outage banner came up before the first new attempt

A replaced voice process closes the data channel. The handler for that close ended the recovery on purpose, so that the banner showed at once: a decision of 25 July, with a test that required it. The quiet recovery of 9 and 10 December covered only a hidden or locked page, and the exception stayed for everybody else. Opening another conversation, starting a new one or pressing connect during a repair also showed the failure for a moment, because each ends the old repair before it starts the next. The transport now has one gate: it fails when `Reconnect` has given up or only the person can put it right, whatever a handler reports. `test_a_failure_is_told_only_from_these_places_and_the_banner_only_at_the_end` walks every combination of facts and lists every place in both clients that shows an error text, with the reason it may; a new place fails it. In review, when a rule replaces an older one, search the code and the tests for the exceptions to the old one and remove them.

The list also found the conversation list, which showed "Request failed (503)", the memory page, which read an error aloud and stayed empty, and "That memory was not forgotten" for a memory that was: only the list after it could not be read. `test_no_failure_is_told_on_the_way.py` holds each.

## 2026-12-23: Error texts for faults the app can repair

A failed model request, a recording the server gave up on, a page that did not load, a busy server and a full house each put an error text or "Try again" on screen at the first failure, and some asked the person to say it again although the recording was stored. The tests checked that the text appeared. The owner's rule: no error text while the app can recover. `test_a_fault_the_app_can_repair_is_not_told.py` breaks each request and checks that nothing is said, that the app does by itself what the button does, and that somebody who waits for minutes is told. `test_a_full_house_is_not_an_outage.py` holds every place. The outage test also lets the model, the recogniser and the voice fail for 5 and 45 s. Reading every frame of it found two faults nobody had reported: a message heard at the second try stood there twice, and a reply written after its words never reached a page without a channel. In review, for every error text, ask what the app could have done instead; count the requests as well as the texts, because a page that waits in silence can still ask without a pause.

The first version told after 8 failed tries and 150 s. That is a number, not giving up: a message on a silent connection was told of although a new connection had never been tried, and nothing was tried after the text. `test_the_app_speaks_only_once_it_gives_up.py` counts what was tried before the text, and lets each fault end after it. In review, for every text that says something failed, list the ways that are left at that moment; there must be none.
## 2026-12-22: The Push option decided which check-ins arrived

Whoever has check-ins on gets each one on every device that allows notifications. The Push option only sets when a reflection is announced. A guard shared by both applied its topic and quiet hours to check-ins, and `test_check_in_delivery.py` asserted that as intended. It now runs every state of the option with two devices and counts what each one received, also when one of them fails first. A retry that ran into quiet hours forgot who already had the check-in, so it sent it to the phone twice; every way a retry can end is now tried after one device has it. A check-in also went out at the priority of a digest and was kept for an hour, so a sleeping phone could get it late and one in flight mode not at all; the same file reads both values.

One check-in a day was counted by calendar date, and a new time zone looked like a new choice of time. A flight could bring a second one or none. The same file now lives through days of travel, the date line, both daylight saving nights and random routes, and reads the times at which the phone got something: never less than 12 hours apart, never a day left out. `test_push_registration.py` covers a device the server no longer knows, which still read "On".

In review, ask of every guard whose option it is, and move the person as well as the clock.
## 2026-12-23: A whisper after normal speech was thrown away

The repair of "A sound in the room became the person's words" refused every hands-free recording 24 dB below the person's own latest ones. Somebody who spoke normally and then whispered or turned away lost those words, and nothing told them. The tests of that repair only had whispers from the first word and voices that faded step by step. In `test_sound_from_the_room_is_not_a_message.py` say two normal messages and then whisper: the words appear and are answered. When the recogniser is unsure of a faint recording nothing is answered and the microphone says so. The first version of this refused a whole message for one doubtful part, and eight of twelve quiet messages of 31 to 54 seconds were lost, because every recording measured before was shorter than 15 seconds. It is refused only if every part is doubtful, and the tests now include messages of 40 seconds. In review, for every recording a rule refuses, ask who else could have made it and what they see.

## 2026-12-22: Fingerprint and face were kept per account, not per device

With Face ID set up on the phone, a computer showed "Unlock with fingerprint or face" although nothing was registered there. Whoever chose a PIN was never offered the reader again, and no menu entry could turn it on or off. In the installed app, signing in again led straight back to the lock, so an account without a PIN never got in on a second device. Every test used one browser as the whole account. In `test_device_unlock.py` a phone and a computer are two browser contexts on one account against the real server: each registers, asks, turns off and changes its mind alone. Repeat with no reader, a refused request, a registration deleted on the device or lost from the page, a second window, an unfocused page, and the keyboard alone. In review, open the account on a device that has never seen it, and count what still works there after every "off", "not now" and deletion.

Synced passkeys reach the other devices of the same person, and an authenticator keeps one per user handle. Registering an existing one fails with the same error as a cancelled request in an installed iPhone app. Each device therefore registers under a handle of its own, and no error is read as "already set up".
## Coming back after the server closed the conversation

| Defect | Regression check | Review check |
| --- | --- | --- |
| Coming back within the resume window showed an empty start screen, and what the person said started a new conversation. The server closes a conversation 5 s after the page left, and a closed one was taken for one the person had ended. | Leave a conversation, let the server close it, and return by a second reload and by a new page, on phone and laptop widths. Require the conversation on screen, the next offer naming it, and a model request holding the earlier turns. Wait the real 5 s once. End it, or start a new one, and require that it stays closed. | When a change gives a stored state a new meaning, list everyone who writes that state. Reload twice with more than 5 s between, not once. |

## 2026-12-22: "Thanks" changed the language of the conversation
## 2026-12-23: An installed app opened with no styles after a deploy

An installed app opens the page it stored and asked the server for that page's files by release. The server keeps ten past releases, and ten went out in four days. An app last opened before them got "not found" for every file: a bare page with a broken portrait, on the owner's phone and three times earlier that week in the request counts. Every deploy check loaded a fresh page, and every update test moved one release ahead with both releases held by the server. `test_installed_app_outlives_its_release.py` installs from one release, drops it from the server and opens the app in a real browser: styles applied, portrait shown, nothing answered "not found", once with the worker as shipped and once with the worker phones already hold. `test_a_release_the_server_dropped_gets_the_current_file` pins the server's answer.

In review, open the change from an app installed several releases ago, not only from a fresh page, and ask of anything kept by count how long that count lasts at the pace we ship.

## 2026-12-22: The Push option decided which check-ins arrived

A short message switched an ongoing conversation at once when its language label agreed with its words, and a typed message's label is read from the same words. The old test for short fragments left the label out, so it passed. `test_language_choice.py` now gives it, right and wrong, as the app does. In review, call the function under test with the arguments the app gives it.

## 2026-12-22: The second of two replies repeated the first

Two recordings waited out a lost connection and were answered one after the other. A reply joins the model's context only as it is spoken, so the second request did not contain the first reply. In `test_the_next_message_knows_the_reply_before_it.py` hold the first voice back and read the whole second and third request. In review, for every reply, ask what the request made before it is heard will contain.

## 2026-12-22: An outage was told after one failed try, and an answered message was called unanswered

The voice process froze while it imported the reply provider's package on its event loop, and was replaced. The app's next attempt was being answered when the app's own twelve-second clock threw it away and showed the outage banner with "Try again"; nothing was tried after that. The message, held by the server and about to be answered, was called unanswered by a thirty-second clock on the page, with a second "Try again". The tests pinned both clocks, so they passed. They measured when the app speaks and never whether it was right to. `test_an_outage_is_repaired_quietly_and_loses_nothing.py` kills and freezes the voice process and takes the real server away for 10, 30 and 90 s while a person speaks, and reads every text of every frame. `test_a_waiting_voice_message_keeps_its_dots_until_the_app_gives_up.py` and `test_offline_recovery.py` hold the rule in `Reconnect`: tell when the app gives up, keep trying, one button. `test_a_new_conversation_builds_no_tls_context_on_the_loop.py` checks that a warm worker imports nothing of the provider that will answer. In review, for every text that says something failed, ask who said so: a clock on the page does not know. Speak twice during the outage as well as once; two kept messages used to be sent at the same time and arrive in either order.

## 2026-12-22: A long hands-free message never appeared

It was said while the message before it still waited for its reply. The page took it for one more part of that message: it stayed hidden, then its words went into the earlier bubble, above a reply that had not heard them. The one-bubble tests only had parts that one reply answered. In `test_a_hands_free_utterance_is_one_bubble.py` let the first reply answer only the first message, before and after the second one's words, live and across a reconnect, and check that each message has its own bubble, words and length. In review, for every element the page hides, name what shows it again.

## 2026-12-22: The first opening after an update asked for the PIN twice

An idle home reloaded itself to apply a waiting update, and every installed page locks as it opens. Each had its own tests and both passed. In `test_one_unlock_per_launch.py` publish a release while the app is closed, with a real worker and both shells. Open, unlock and wait 10 s: one page, one lock, one PIN. Repeat with the worker ready before and after the PIN, and on a return within the grace period. Refresh keeps the unlock in its own window, while a new window, a later reload, a lapsed grace period and a lock from another window still ask. In review, open the installed app after every deploy and stay in the chat for 15 s. A launch check that ends at the PIN cannot see this.

The opening glow was three animations. It snapped back to dark when the page was ready, and the PIN cut it off. Earlier checks measured brightness at chosen moments and missed the frames between them. `test_launch_breath.py` films a launch on a slowed CPU and requires one rise and one fall from the first frame. In review, watch the film in order and confirm the glow stays on the compositor: a second animation of the same properties, or a change to `body` layout when the styles arrive, makes it stall or restart. On an Android phone record the change from the system icon to the page, which no desktop run shows. The first fix also held the PIN until a breath had finished; nothing may wait for the glow, and a breath takes four seconds so that it calms.
## 2026-12-22 — Dock buttons too small and a dead microphone told in small grey text

The keyboard symbol was 20 by 14 px in a button whose edge had 1.2:1 contrast with the bar. A microphone that did not start was one 13 px grey line under the header, far from the button being held, with nothing to tap. In `test_dock_symbols_and_microphone_notice.py` measure the painted symbols, the contrast of each state and every rectangle from 320 to 414 px, at double text size and with the keyboard open. Raise each microphone problem and check it sits above the mic, leaves the last message visible, is announced once and goes away when the microphone is heard. Review the dock at arm's length on a phone, and every failure message from the place where the person is looking. "Double the size" was then built as twice the width and twice the height, which is four times as big, with heavier drawings and a larger microphone nobody had asked for. Twice as big is 100% more area. `test_the_side_symbols_are_exactly_twice_as_big_and_nothing_else_grew` measures it. The buttons were also filled when only a brighter outline was asked for; `test_the_side_buttons_only_got_a_brighter_outline` rejects a fill. In review, compare each size with the request and reject what was not requested.
## 2026-12-22: Check-ins listed as sent that never left the server

A scheduled check-in only wrote an English sentence for the page and counted as delivered. Nothing reached a device, each day added the same card, and the history said "Sent". The old tests asserted the job state and never asked what a push service had received. In `test_check_in_delivery.py` count the accepted notifications for a due check-in with a device, without one, after a 404, 410 and 500, two days in a row, after moving the time on the same day and with rows from the previous version. In `test_check_ins.py` read the card, the note and the history in three languages at 320 to 414 px, and check that a card behind another tab or the lock is not counted as seen. In `ui-offline-shell.test.cjs` check the notification text in the app language and that the topic never appears.

Review check: for every "sent" label, name the outside party that accepted it.
## 2026-12-22: A sound in the room became the person's words

In hands-free, a sound 26 dB below the person's own messages was transcribed, shown as theirs and answered. Since 2510a7e2 the browser's speech model opens a turn on any speech, however faint, where the detector before it needed a minimum level, and the server only refused near silence. `test_sound_from_the_room_is_not_a_message.py` plays the field levels through the whole conversation, before and after the reply, and checks what is stored, shown and answered. It also checks soft, whispered and fading voices, and push-to-talk at any level. Review every detector change with somebody else talking across the room, and with a person who whispers from the first word.
## 2026-12-22: The conversation list opened away from the active conversation

The browser keeps the list's scroll position while the drawer is closed. After someone had read down the older conversations, the next opening started there and left the active card above the visible rows. Tapping that card and opening the list again showed it, because finding it had scrolled the list back up. A conversation begun since the last opening was also missing after a return from the background, until the server answered. Earlier tests asked whether the row, Active and End were in the page, used lists too short to scroll, or tapped End through a tool that scrolls it into view first. In `test_the_list_opens_at_the_current_conversation.py` drag the list to its end, close it, start a conversation and read every painted frame of the next two openings at 320 to 414 px. Repeat with the answer held, with the reader scrolling before it lands, with the current conversation 40 rows down, and in the docked list. Review any list after an earlier visit left it scrolled, by where the row sits inside the visible area and not by whether it exists. Before calling it fixed, repeat the reported steps against a running server in one browser profile, first on the unfixed code.

## 2026-12-22 — A chosen reply language was lost in the update

Choices moved from the device to the account, and the new version deleted the old ones on its first load without copying them. In `test_transcript_cache.py` and `test_language_ui.py` start with the storage of the previous version, load before and after the account is known, and check the choice, the dismissed note and the archived conversations. Repeat with accounts off, a newer choice, and a second account after sign-out. Review every renamed or moved storage key against a device that holds the old one.

## 2026-12-22 — The first message was answered in English

The recogniser tagged a short Portuguese greeting as Italian. A message tagged as a language the app does not speak was left out of the choice, so the English default stood and the model was told to reply in English. In `test_first_message_language.py` read the instruction the model gets for short greetings in three languages, spoken with a right and a wrong tag, typed, and answered after a dropped connection, with earlier conversations in other languages in view. In `test_scribe_stt.py` check the stored tag, including speech that really is in another language. Review the first turn of a conversation with wrong recogniser tags, not only the text.
## 2026-12-22: One hands-free message drawn as several bubbles

Hands-free sends speech in parts while the owner goes on. The page drew a bubble for each part and joined them only once their reply arrived, and the test for that join expected three bubbles before the reply. In `test_a_hands_free_utterance_is_one_bubble.py` play real speech into the worklet recorder and count the visible user bubbles on every frame, from the first sound to the settled reply. Repeat across a reload with a slow device store, a reconnect and opening from the list. Compare the length, the words and the played samples with what was recorded. Draw a reply late and check that it separates the two utterances. At review, watch the page while the owner is still speaking: a test of the settled page cannot see this.
## 2026-12-22 — On an iPhone the first press after returning was thrown away, and replies stayed silent

A press made before the microphone was open again waited for it and was discarded when the finger lifted, with "The microphone didn't start." The rule came with the fix for sound recorded after a release and was then applied to Safari, where opening the microphone takes longer and the ledger already refuses that sound. The same evening spoken replies did not start by themselves on an iPhone: the live player was asked to start once, as the call connected, and never again after a refusal. In `test_a_microphone_that_delivers_nothing_is_opened_again.py` delay the microphone, press before it is back and expect no refusal; in `test_a_refused_live_reply_plays_at_the_next_touch.py` refuse the first start and expect the next touch to play. In review, try every change to pressing and playing on a real iPhone after leaving the app, before it is called fixed.

## 2026-12-22 — The browser offered saved passwords for the PIN

The PIN was typed into a password field. Chrome on Android covered the lock screen with "Use saved password?" and asked to save the PIN after every unlock; `autocomplete="off"` does not stop it. `test_the_pin_is_not_offered_to_password_managers.py` allows no password field on the lock screen and checks that the digits stay hidden. In review, unlock on an Android phone that has saved passwords. An exception for iPhones then let iOS fill in a saved PIN after Face ID, which was taken for the app's own Face ID while the app had none. No device has a password field now, and the test reads the lock and the first offer in three browsers.

## 2026-12-22 — The microphone stayed dead after leaving the app on an iPhone

iOS stops the audio engine while the app is away and starts it again only when a touch ends. Coming back opened the microphone again while the engine was still stopped. The engine then started with a new clock, the microphone stayed on the old one, its sound was ignored, and every press failed until the app was closed. In `test_a_microphone_that_delivers_nothing_is_opened_again.py` stop the engine while the app is covered, touch the screen, talk, and find every sample of the next press; do the same with an engine that never starts. Review anything opened on returning to the app against an audio engine that starts later than it.
## 2026-12-22 — The browser tests ran in no CI job

183 of 3,754 browser tests had been failing on main without anybody seeing it, and the pre-push hook that ran them took hours, so everybody bypassed it. Most had fallen behind the client. Five described real defects: a hold released before the microphone came back kept recording, a hold kept through its return was lost, a turn stayed on "sending", a reload restarted the deadline of a waiting message, and the desktop menu scrolled. CI now runs every browser test and requires them. In review, run a changed screen's browser tests and read `known_failures.py`: a new entry needs a reason that is not "flaky".

## 2026-12-22 — Recording after the button was let go

Unlocking the app reopens the microphone. A press and release that finished before it was back had no place on the clock, so on Safari and Firefox the next 8 to 11 seconds were recorded and sent as that message. On Chrome a button still held lost its message. In `test_a_hold_released_before_the_microphone_returns_records_nothing.py` delay the microphone after an unlock and compare the sent samples with what was said before and after the release, on both capture paths. Review every press against a microphone that arrives later than the release.

## 2026-12-22 — Past conversations depended on the wording of the question

Fixed phrases decided whether an earlier conversation reached the model. Of 42 natural questions in three languages, 17 matched no phrase and 6 naming a day received the latest conversation as if it were that day's. A voice reconnect also dropped everything before the last 40 turns. In `test_recent_conversations.py` ask in many ways and check the summaries, local dates and order in the model input. Repeat with a protected topic, a corrected fact, a cancelled plan, a deleted conversation, one not summarised yet and an embedder that times out. In `test_accounts_voice_pipeline.py` reconnect to a long conversation and find its first words. Review with questions the author did not write, and ask a real model.

## 2026-12-22 — Recall of the last two conversations

A spoken introduction and an elongated verb turned a request for the last two chats into a topic search. In `test_accounts_voice_pipeline.py` inspect the model input on the first Portuguese transcription, before the session is saved, including both recent summaries and excluding a third. In `test_recall_scope.py` check the same request across languages, with an empty connection, a withheld or missing summary and a follow-up. Review which conversations reached the model even when history shows both titles.

## 2026-12-21 — Returning to a conversation on a full or shared phone

The old receiver saved an entire plaintext transcript before drawing a reply. A refused write hid the reply. In `test_reply_playback_during_talk.py` refuse storage before the first receipt and deliver text and audio in both orders. Verify a single visible reply, silence on reconnect and one deliberate playback. In `test_transcript_cache.py` reload, lock, switch accounts and interrupt prefetch during deletion. Inspect the stored bytes and require a fresh server match for the current conversation and the two previous ones. In `test_landing_tail.py` check the visible scroll anchor and cancel a read while changing accounts. In `test_voice_storage_retention.py` fill the queue and verify older unsent recordings survive. Check the shared-device toggle in both browser engines and measure the text itself inside the Back label.

## 2026-12-21 — Provider markup and private drafts in voice replies

Only one HTTP responder removed an answer marker. Native voice deltas could reach speech, saved audio and the transcript before filtering. In `test_reply_framing.py` split each marker at every character, including the end of a private block and an unfinished draft. In `test_voice_reply_framing.py` check the speech request, played PCM, archived WAV, displayed transcript, stored words and first-word deadline. Repeat with streaming on and off. In `test_assistant_reply_history.py` reopen a contaminated turn and search for it. The original recording must be unavailable and ordinary mentions must survive.

## 2026-12-21 — Consecutive recordings and abandoned reconnects

In `capture_native_source_marker.mjs`, stall the reader across a release and a second press. Compare both published recordings sample for sample with the input. In `test_a_re_press_while_a_turn_is_stopping_keeps_both_whole.py`, check the transmitted audio and the retained draft across cancellation and hang-up. Abandon a reconnect on both capture paths. Watch the original track, its clones and the worker through the pending stop. Repeat with a held button and with hands-free listening enabled to verify that deliberate input survives.

## 2026-12-21 — English memories in a translated workspace

The translation prompt counted every statement, including those already in the app language. In a mixed graph, compare the prompt count and provider payload with the current node and edge wording after edits and locale changes. Check both manual and automatic translation, including an all-English graph in English. Same-language statements and uncertain names must stay out of the request. Verify original text and evidence after switching back in `test_memory_translations.py` and `test_memory_translation.py`.

The interface could localize labels while each new visit restored English statements. `test_memory_translations.py` and `test_review_queue.py` exercise both shells, recurring consent, quote language, errors, account changes and delayed actions. Check the actual card, graph, relationship, counts and evidence in all three languages at phone widths and on desktop. Reopen through each tab. Verify no requests without consent and no translated wording written to the graph. Change the statement and its timestamp independently before saving or forgetting it in `test_graph_api.py`.

`test_memory_translation_cache.py` checks provider calls across visits, concurrent devices, changed wording and account switches. Toggle between translations and originals, reopen with automatic translation on, then opt out. Compare provider usage with the original graph and quotes. Cancel during reservation, add a storage restriction during a mixed batch, restore an archive and forget the claim. Each should leave no stale translation.

## 2026-12-21 — Restoring an open conversation

In `test_a_delta_read_sees_what_changed_under_it.py`, restore while a history request is in flight. Reuse an ID with changed text and remove a reply. Release the old response last and compare the rendered transcript with a fresh load. In `test_a_turn_costs_the_page_only_what_changed.py`, check out-of-order voice arrivals for both visible order and repeated scans of the whole conversation.

## 2026-12-21 — Ended conversation marked Active again

The first refresh hid Active, but reopening the drawer read a null end time while the server finished saving. In `test_sessions.py`, tap End on both live and idle rows, reopen twice before the write, and check the badge, End button and next send. Verify that another active row stays usable and an explicit resume wins even if history stalls. Check the stored end time separately on staging.

## 2026-12-21 — Cold launch, app lock and unavailable notifications

An installed launch still requested scripts and fonts over the network, and the first artwork followed the button symbols. In `test_launch_first_paint.py`, truncate the response before those symbols and verify a decoded image and moving halo. Compare a closed-process launch before and after an upgrade with network latency. Count actual transfers before PIN and check both time to artwork and time to unlock. `ui-offline-shell.test.cjs` verifies unchanged-file reuse, changed or corrupted files, failed-install cleanup, query variants, private requests and older windows.

Immediate authentication let the opaque PIN dialog cover the first pulse. `test_launch_pending.py` checks visible time, protected controls and halo pixels, including a background start. Run `tests/scripts/verify_installed_launch.py` with Chrome fully closed, once already locked and once within the grace period. On Android, record an installed staging launch from the home screen. Count only the mark and wordmark together before PIN. Verify a visible rise and fall, no chat flash or private reads, and a still reduced-motion path. A desktop recording cannot verify Android’s handoff.

Earlier launch checks registered the worker by hand. Start with an empty profile, stall the stylesheets and measure the halo before releasing them (`test_launch_first_paint.py`). Reopen the installed app within the unlock grace period. Verify a PIN or passkey challenge, a failed lock request and a slow return with private controls covered (`test_launch_pending.py`). Record the transition from the system icon on Android. Verify private requests wait for unlock and both preferences and history load afterward (`test_installed_private_reads_wait_for_account_and_lock`). Check keyboard focus when a second window locks an open support dialog.

At 512 kbit/s the shell installation timed out while Check-ins still offered to enable push. Exercise the full install, a missing worker, a failed asset and late activation before enabling notifications (`ui-offline-shell.test.cjs`, `test_manual_update_activation.py`, `test_push_registration.py`). Verify one delivery and removal on a disposable device. Tap a notification during a delayed resume and confirm the intended conversation opens without ending the previous one in both shells (`test_a_notification_tap_reads_its_conversation.py`).

## 2026-12-21 — A remembered assertion lost its scope

`test_distill_evidence.py`, `test_memory_chronology.py` and `test_memory_translation.py` cover attributed speech, fiction, unsupported aliases and changes to qualifiers. Compare original statements, owner quotes, translations and rendered context. Use past, negative and uncertain statements and a real preference in the same session. A rejected claim must not return as an alias or summary.

`test_recall_scope.py` checks session ordering, missing summaries, date scopes, corrections, muted proposals, evidence selection and clipping. Review the provider request and the delivered answer independently. Include same-day sessions, quoted questions and a request for another detail. Check the stored and spoken reply for provider markup. Compare retrieval policies with `evaluate_selection.py` and score synthetic replies blind before changing limits.

The second pass caught Spanish “No pinto” becoming a positive statement and a relative’s goal becoming the owner’s. Include an omitted negative in the quote, Portuguese “no” as a preposition, and a genuine family goal. In both shells read the translated and stored wording together in the final confirmation dialog. Inspect the actual prompt for a protected topic inside a request for translation or reported speech, then ask directly. Reopen after retiring a preference and check that unrelated history survives.

## 2026-12-21 — A pending action outlived its permission

`test_outreach.py` changes the chosen topic after a job is claimed. Check the local message, digest and push admission on each device. `test_memory_recovery.py` verifies that a reviewed historical turn cannot leak into the normal retry queue. Interrupt processing, withdraw authorization and verify that undo preserves later owner decisions and unrelated vectors. Never treat a matching transcript as consent.

## 2026-12-21 — The installed app stayed on Android’s static icon until chat opened

On staging the splash could also disappear after sign-in while Care was still checking the account. `test_launch_pending.py` delays onboarding after successful authentication and starts a tab in the background. In review, compare rendered frames from a normal relaunch and one with a slow ward check. The halo should change while chat stays covered. Check the first visible frames after returning to the foreground, the lock screen, reduced motion and the final handoff to chat.

The worker waited for the network and then cached the entire document before returning it. `ui-offline-shell.test.cjs` checks that `/?launch=installed` can paint the verified public shell from the active release, recover after eviction and keep the account check live. On an installed Android app, stall the response headers, then stall the body on the older `/` launch. Look for the TheraPy wordmark and moving halo before chat opens. Repeat with reduced motion and a signed-out account.

## 2026-12-21 — Allowing notifications left a dead button

The app requested permission before checking whether the server supported push. A gateway refusal left the button unchanged. `test_push_registration.py` exercises both shells with a refused public key, a granted permission without a subscription, failed registration, retry and reopen. Review the actual staging gateway response, the message in each language and the separate check-in schedule.

## 2026-12-21 — A silent connection made hands-free miss quiet speech

After mute and unmute, a silent incoming track raised the microphone threshold used for interruptions. `test_handsfree_reply_ducking.py` checks the volume and capture policy on silence and actual speaking presence. Review a quiet first utterance, interrupt a playing reply, then compare the live recording with one deliberate replay.

## 2026-12-21 — Opening history before the first connection showed an empty list

The previous check started with a session ID already assigned. `test_sessions.py` now opens the drawer in the same frame as Send on a fresh connection. Review the title and connecting status before assignment, then one active row with End after acceptance, even when the history request stalls. Check a refused message and a change of account too.

## 2026-12-21 — A remembered fact disappeared in Portuguese

The owner said “violino” but the stored observation said “violin”. The topic filter discarded it even with a strong embedding score. `test_recall_source_language.py` checks what reaches the model after reopening, including unrelated claims, privacy boundaries, edits and time limits. Review a specific question, an overview and a follow-up in the original language. Verify the answer against the supplied facts without sending source quotes to the model.

## 2026-12-21 — Replies kept opening with the same reassurance

Two instructions required validation before answering even a direct request. `test_reply_framing.py` checks the assembled guidance for repeated openings, brevity and supportive replies. Review several consecutive turns in Portuguese and Spanish, including a request for one line, a correction and a new expression of distress.

## 2026-12-21 — A follow-up repeated the same memories

Asking for another detail could repeat the same two observations. Asking about events before the last conversation could retrieve that conversation itself. `test_recall_followup.py` inspects the model input in English, Portuguese and Spanish. Review first and later requests, paraphrases, partially mentioned summaries, topic changes and exhausted results. Compare the supplied evidence with the spoken answer separately. Ranking can estimate what was offered, but cannot establish what was said.

## 2026-12-21 — Queued extraction sent a revoked source in rehearsal

A privacy change during the background wait prevented a write but the request still reached a mocked transport. `test_distill_dispatch.py` counts outbound requests and inspects their content after source, owner, lease, consent and privacy changes. Review the first send and retry separately on direct, routed and protected paths. An unchanged session should process the new turn once.

## 2026-12-21 — The first turn disappeared from an open conversation list

The first message could appear before the server listed its conversation. The open drawer kept that earlier response even after the assistant replied. `test_sessions.py` checks the current row by ID at 320–414 px, delayed text and voice, a stalled read and a refused send. Review both shells immediately after sending, after the reply and after returning from another app. Check that only the live peer can supply the new row and the stored title replaces it without a duplicate.

## 2026-12-21 — Fiction became a remembered preference

The extractor accepted a substring of a fictional example as evidence of a real preference. `test_distill_evidence.py` checks who spoke, negation, ambiguous quotes, privacy requests and relationships in English, Portuguese and Spanish. Review the stored turn and date, the next prompt, and inbox consumption. A valid response with no supported facts must finish once. A malformed response must still retry.

## 2026-12-21 — Memory mixed app languages

The graph and cards displayed internal English category names. The status buttons kept their startup language after the owner changed it. In a full graph, longer labels covered nearby counts. `test_memories.py` checks the selected category, status chips, evidence, original quotes, edit draft and graph geometry across language changes. Review both app shells in Portuguese, Spanish and English at 320–414 px and desktop. Change languages with a filter selected, a detail open and an edit in progress. Verify that the counts stay legible, the quoted words stay intact, and the editor keeps the draft.

The extractor writes English statements even for Portuguese or Spanish speech. `test_memory_translations.py` checks the translated card, original and edit behavior. `test_memory_translation.py` and `test_accounts_api.py` check the provider input, account separation, stale claims, deletion while queued and permission changes during translation. Review real wording with a fluent reader, including negation, uncertainty, speaker and tense. Switch language during a request, then verify the stored statement and supporting quotes after reopening.

## 2026-12-21 — A spoken request for personal memories returned old greetings

A greeting before the question prevented a whole-turn match. The assistant’s name then retrieved summaries of earlier greetings. `test_context_relevance.py` checks the rendered note with spoken introductions in Portuguese, Spanish and English, including missing punctuation, quoted speech and limits on the request. Review a fresh voice and text chat with a named greeting followed by a personal question. Compare it with the question alone, then a greeting alone. Check the selected evidence and listen for the assistant repeating its own earlier questions as personal history.

## 2026-12-21 — Active and End appeared late on resume

A list read started before the worker reopened the conversation. The previous fix relied on another read, which could stall or return the old end time. `test_sessions.py` checks Active and End as soon as the live peer confirms the session, while refresh is stalled and after an outdated response. Review both orders of opening the drawer and reconnecting at phone widths. Tap End, then repeat with a failed resume, another device and a desktop rename in progress.

## 2026-12-21 — A long voice reply played twice

The reply was saved while its audio was still arriving. The frame linking the audio to that reply waited behind the speech. Recovery counted 20 seconds of silence and queued a second reading. `test_streaming_reply_pipeline.py` keeps audio flowing past the deadline and checks the played bytes, archive and transcript. Review a reply over 35 seconds on mobile and desktop, then interrupt another and simulate a genuinely silent provider. Only the stalled attempt should retry.

## 2026-12-21 — Luna guessed what was saved across chats

The recorded requests contained different memories on different turns. A question about access selected no personal details, and a direct request for a personal overview could select just the last summary. `test_context_relevance.py` checks explicit invitations in all three languages, private exclusions, snoozed and dismissed proposals and unrelated follow-ups. `test_policy.py` checks the instruction about limited visibility. Review the model request and spoken response for a direct personal question, a question about access, a greeting using the assistant’s name, a named topic and a subject change. Check that tentative observations stay tentative and missing details do not imply lost history.

## 2026-12-21 — Portuguese voice notes switched to Spanish and Luna’s sighs returned

A long Scribe transcript started in Spanish and ended in Portuguese. The majority vote changed the reply language. The earlier test covered short clips. `test_scribe_stt.py` now checks a 30-second note through live recall and full transcription, the audio submitted for a second pass, the corrected words and the reply language. Review a long Portuguese note followed by an intentional switch to Spanish. Check the transcript, language divider and spoken answer.

Streaming bypassed the whole-reply speech test. Luna sent an eight-character opening to ElevenLabs alone, followed by three more requests for a single short reply. `test_streaming_reply_pipeline.py` checks provider requests, played and saved audio and early playback. `test_egress_gate.py` checks both release modes before speculative speech. Listen to short and long replies on Android and desktop, with push-to-talk and hands-free, streaming on and off, and local fallback. Check for breaths at joins, repeated words and clipped endings in live playback and replay.

## 2026-12-20 — Old events and stock reactions kept returning

Greetings and unrelated questions retrieved prior events through both graph observations and summaries. A retry presented an old plan without its source date. A failed live lookup could reuse the last turn's note. Distinct answers also kept opening with the same reaction.

`test_context_relevance.py` and `test_memory_chronology.py` check the rendered note, dated user evidence, corrections and explicit recall in English, Portuguese and Spanish. `test_memory_recall_stays_off_the_event_loop.py` changes subjects during an outage and checks the next successful lookup. `test_reply_variety.py` checks the hosted request, speech and saved history. Review a fresh chat, a reconnect and a language correction, then explicitly revisit the event. Listen through several short exchanges on both streaming and fallback routes. Check the actual words, the active speech provider and whether each turn plays once.

## 2026-12-20 — Conversations showed a resumed chat as ended

The drawer fetched the closed conversation before the worker reopened it. The title, Active label and End button stayed stale until the next open. The card also captured taps on End. `test_sessions.py` checks both response orders, a first exchange, a pending rename and the actual finalize and disconnect requests. Review a return from another app with the drawer open, keep a search scrolled during reconnect, then tap End on this conversation and on one live elsewhere. Only the matching peer should disconnect.

## 2026-12-20 — Android appeared to jump from a still icon straight to chat

Android draws the icon-only frame before the web page paints. The installed worker fetched both render-blocking stylesheets again despite having verified copies. On the web splash, luminance above the mark changed by only about 1/255 in 450 ms. A fast account check ended the glow and cleared the splash within 240 ms.

`test_launch_pending.py` now samples rendered pixels during slow and immediate sign-in and checks that the glow continues across the handoff. `ui-offline-shell.test.cjs` checks that release-pinned styles use the installed cache and reject a different release. Review an installed Android cold launch from the home screen through chat, with fast and slow connections and reduced motion. Distinguish the system icon from the frame with the TheraPy name.

## 2026-12-20 — Memory consent, coverage and deletion

Snoozed suggestions reached stored greetings and digests. Undo sent a second edit and left an inference confirmed. `test_outreach.py` checks persisted content and per-device admission after permission changes. `test_review_queue.py` and `test_graph_api.py` exercise the pending edit, cancellation, expiry and stale decisions. Review the claim source and evidence after Undo, switch accounts with a queued action and inspect both local destinations after snoozing.

A successful run skipped later turns under the same session ID. Malformed responses could leave an entire batch pending. `test_distill.py` checks which source IDs and evidence survive resume, split batches, retries and lease loss. Review both the live finalizer and the ended-session retry path with mixed text and voice turns.

Session deletion could leave node vectors behind. `test_user_model.py` and `test_data_cli.py` check retained claims, multiple model revisions, reopening and archive restoration. Inspect the database and the next export after deleting the final source. `test_context.py` also checks the actual prompt when the token budget is tight. Verify that it retains the precedence instruction and that an unconfirmed goal cannot become a standing fact.

## 2026-12-19 — Refresh reported an active message or call on an idle phone

An update that took longer than three seconds to activate produced the call warning and left the old page open even after activation succeeded. A silent WebRTC track could also block refresh because the audio element fires play on connection. The screenshot alone cannot identify which condition occurred on the phone.

`test_manual_update_activation.py` checks delayed activation, a missing acknowledgement, a replaced worker followed by a retry, a draft started during activation, and a connected silent track before and after a reply. Review both Refresh buttons with a waiting service worker and an actual media stream. Verify the loaded version after activation and confirm that a real draft, reply or hands-free call survives.

## 2026-12-19 — Blank screen during the initial account check

The account cover hid the installed launch artwork and its exit timer ran while authentication was pending. `test_launch_pending.py` holds the account response and checks the glow, reduced motion, hidden private controls and handoff to the app or lock screen. Review a slow launch with the account gate enabled and a fast launch with no minimum wait.

## 2026-12-19 — Installed app showed the standard Luna during the holiday window

The Android screenshot showed the standard portrait and header chip. Both holiday images were live. We reproduced two ways a resumed app could stay stale. The season was evaluated only at render time, and a worker that finished installing after the foreground check could miss automatic refresh.

`test_holiday_portraits.py` checks the portrait, chip and focus view across both date boundaries without a reload. `test_pwa_hybrid_auto_refresh.py` checks a late installation on an idle home, behind the lock and during a new turn. Review installed-app changes by resuming a previous release on a phone and checking the rendered images after unlock. Confirm an active recording survives the update.

## 2026-12-19: short Portuguese voice clips falsely flipped to Spanish under ElevenLabs Scribe

- **Seen:** in an all-Portuguese conversation (`current_language = "pt"`), three short 2.5 to 4.6 s Portuguese voice turns were transcribed as Spanish (`es`) by Scribe auto-detect (`"Eh, mm, se carrega."`, `"Y cuando estoy cansado, eh, estoy cansado, tipo."` at 4.59 s, and `"Vos para otro lugar."` at 2.50 s), producing garbled Spanish transcripts and a spurious `"switched to Spanish"` language divider mid-conversation.
- **Cause:** (1) `ScribeSession` in `src/therapy/speech/scribe.py` ignored any `language_probability` reported in Scribe's `committed_transcript_with_timestamps` payload, and `_heard_by_scribe` in `src/therapy/integrations/pipecat/pipeline.py` unconditionally hardcoded `language_probability = 1.0` whenever a language code was returned. (2) `MultilingualWhisperSTTService.run_stt` accepted every supported language code from auto-detect unconditionally, even for short clips (`<= 6.0 s` active speech) flipping between close languages (`pt` <-> `es`) inside an established conversation, without re-decoding anchored to `current_language`. Because Scribe had already decoded Portuguese speech with a Spanish decoder, relabeling alone would have preserved garbled Spanish words.
- **Why the tests missed it:** `test_scribe_stt.py` only tested single cold-start turns with ~20 s fixtures where auto-detect already returned the intended language; no test simulated an established Portuguese session receiving 2.5 to 4.6 s clips mis-detected as Spanish (including back-to-back tails and `LiveScribe` recalled transcripts), nor verified `language_probability` propagation from Scribe payloads.
- **Tests added:** `tests/suites/unit/test_scribe_stt.py` reproduces all three field turns (including replay-silence-padded 4.59 s audio, consecutive 4.59 s + 2.50 s tails, `LiveScribe` recall with routed admission checks, empty anchored re-decode fallback, and full `TurnRelay` + `UserTurnAssembler` + `ReplyLanguage` persistence and live transcript frames), verifies real `language_probability` parsing and low-probability anchored re-decoding across Scribe and `StreamedTurns`, and verifies intentional switches still land immediately for longer Spanish utterances (`> 6 s`), explicit switch requests (`"Hablemos en español"`, `"Let's switch to English"`, `"Podemos falar em português"`), short English utterances in a Portuguese session, two consecutive clear short Spanish turns, and cold-start greetings. `tests/suites/unit/test_language.py` pins `active_speech_seconds`, `explicit_language_switch`, `evaluate_language_flip`, and `should_keep_anchored_redecode`.
- **Missing review check:** for every auto-detect STT backend, test established-session short clips (`2-5 s`, with and without replay silence padding) across close language pairs (`pt` <-> `es`) alongside intentional switch controls (longer clip, explicit switch phrase, distant language, consecutive short turns, cold-start greeting), and verify the live transcript frame `language` and `ReplyLanguage` state rather than only single-turn happy-path decoding.
## 2026-12-19: scrolled filter chips peeked out above the sticky Memory explorer

- **Seen:** while scrolling down in the Memory workspace on Android, scrolled-past status filter chips (`Any status`, `Noticed`, `Proposed`) showed through a horizontal strip above the sticky constellation card (`.constellation-card`) and date-group header (`THIS WEEK`).
- **Cause:** (1) `.memory-open .workspace` carried `padding-top: calc(0.75rem + env(safe-area-inset-top, 0px))` directly on the scrolling container (`overflow-y: auto`), which pushed `position: sticky; top: 0` on `.constellation-card` down by `0.75rem + safe-area-inset-top` while allowing scrolled content underneath to paint all the way up through that exposed top padding band. (2) At phone widths (`<= 520px`), `.workspace .filter-row .filter-chips` used negative inline margins to run full-bleed across `.workspace`'s horizontal gutters while `.constellation-card` and `.claim-group` stayed inset, letting scrolled filter chips peek through both side gutters beside the sticky explorer. (3) `.claim-group` pinned at `top: var(--constellation-h, 0px)` using a `Math.round()` height from `ResizeObserver` on `.constellation-card` (default `content-box`), leaving up to a sub-pixel seam when rounding up and going stale on WebKit when `--safe-t` changed only `.constellation-card`'s `padding-top` without altering its content box.
- **Why the tests missed it:** existing Memory DOM tests (`test_memories.py`, `test_memory_surface_overlay.py`, `test_review_queue.py`) inspected the tab only at `scrollTop = 0` and never scrolled the workspace past `#graph-status-chips` or `#model-nodes .claim-group`, never probed `document.elementFromPoint` across the top band, side gutters, and sticky seam, and never varied `--safe-t` or light-theme surfaces across phone and desktop widths in both Chromium and WebKit.
- **Tests added:** `tests/suites/dom/test_memory_explorer_sticky_top_gap.py` runs in both Chromium and WebKit across widths `320, 360, 390, 414, 1280` px, zero and `44px` top safe-area insets, and dark/light themes, scrolling `.workspace` so `#graph-status-chips` and memory cards pass behind `.constellation-card` and `.claim-group`. It sweeps `document.elementFromPoint` across the full sticky region (including phone side gutters and the constellation/claim-group seam), verifies zero top gap, safe-area clearance for `.workspace-header` and `#model-graph`, opaque theme-matched sticky backgrounds, zero horizontal overflow and container containment, and dynamic `0 -> 44 -> 0` px safe-area transitions.
- **Missing review check:** whenever a scroll container holds `position: sticky` headers, verify the scrolling element itself has zero `padding-top` (placing top spacing and `--safe-t` inside the initial header and sticky header), match horizontal bleed against any full-bleed scrolling children on phones (`<= 520px`), decouple dynamic safe-area padding from `ResizeObserver`-measured offsets, and probe `document.elementFromPoint` while scrolled across phone widths, dark/light themes, and non-zero safe-area insets in both Chromium and WebKit.
## 2026-12-19: user three-dot processing cue lingered and assistant voice bubble popped in mid-reply

- **Seen:** on Android during multi-chunk paced replies, the user's voice bubble kept animating its three-dot processing cue after the companion had already begun speaking, coalesced user voice bubbles stayed separate until mid-reply before abruptly collapsing, and the companion's voice bubble suddenly appeared halfway through playback (`~62-70%` across the waveform with `||`).
- **Cause:** `AssistantVoiceArchiver` in `src/therapy/integrations/pipecat/pipeline.py` held the assistant's `transcript` for up to 20 seconds waiting for `TTSStoppedFrame` (after paced synthesis chunks finished) before emitting any data-channel event for the reply. Because the client only cleared `.voice-processing-notice`, coalesced covered user turns, and created the assistant bubble when the canonical `transcript` arrived, no assistant bubble existed when live audio began and the user's processing dots stayed animated throughout the hold.
- **Why the tests missed it:** live pipeline and DOM tests either used instant single-chunk synthetic TTS (finishing before the user noticed) or delivered canonical `transcript` frames immediately without holding them behind multi-chunk synthesis, and no test asserted that live speech onset clears user processing dots and opens a live assistant bubble before archive completion.
- **Tests added:** `tests/suites/integration/test_live_reply_speaking_events.py` verifies `AssistantVoiceArchiver` emits `reply_speaking` (`phase: "start"`) at first PCM while `transcript` is still held (for both buffered paced replies with committed `id` and streamed replies with `stream_id`), carries `reply_to_voice_turn_ids` and `presentation_seq`, and emits `phase: "cancel"` when an uncommitted reply is discarded. `tests/suites/dom/test_live_speaking_assistant_bubble.py` drives `reply_speaking` start -> canonical `transcript` (inline and two-step `transcript_audio`) and discard flows in both `capture-v62/app.js` and legacy `app.js` across Chromium and WebKit at `320, 360, 390, 414` and `1280` px, verifying immediate dot clearance, immediate user-bubble coalescing, immediate live-speaking assistant bubble (`||`, no `0:00`, strictly contained), seamless in-place upgrade to real `peaks` and duration without duplicating the bubble or resetting progress, and clean orphan removal on cancel/disconnect/reload.
- **Missing review check:** whenever reply publication or TTS chunking introduces a hold between first spoken audio and archived transcript release, verify the user-visible chat timeline at `t = 0` of live speech onset (processing indicators, coalesced user bubbles, and assistant bubble presence/upgrade) in both client shells on phone widths.
## 2026-12-19: push-to-talk reply streaming never activated for capture-v62 turns under `THERAPY_REPLY_STREAMING=ptt`

- **Seen:** in live logs with `THERAPY_REPLY_STREAMING=ptt`, every push-to-talk voice turn sent from the `capture-v62` client stayed whole-reply instead of streaming from the first sentence, because the server recorded `capture_mode=None` on the turn.
- **Cause:** `frame(row, "begin", ...)` in `src/therapy/server/static/capture-v62/ordered-dispatch.js` constructed `{type: "audio_turn", phase: "begin", turn_id, rate, seq, ...}` without `capture_mode` (`"manual"` vs `"hands_free"`), unlike legacy `src/therapy/server/static/app.js` and `capture-v62/app.js`'s legacy fallback path. Neither `capture-runtime.js` nor `ordered-dispatch.js` nor `recovery-store.js` carried `captureMode` from the `arm`/`late-input`/`admit` gesture through live dispatch, peer replacement, IndexedDB publication staging, or draft recovery. In addition, `src/therapy/integrations/pipecat/pipeline.py` only called `_remember_capture_mode` when `a_new_turn` was true, so if `POST /api/sessions/{id}/voice-turns/{turn_id}` landed in `voice_intake` before the data-channel `begin` arrived, `_turn_already_delivered` returned true and dropped `capture_mode` even when `begin` carried it.
- **Why the tests missed it:** server streaming tests (`test_streaming_reply_pipeline.py`, `test_streamed_reply_barge_in_matrix.py`, `test_guarded_streaming_pipeline.py`) hand-built `audio_turn` `begin` dicts with `capture_mode="manual"` directly instead of feeding real `capture-v62` wire output into the pipeline, and `capture-v62` DOM tests (`test_capture_v62_ordered_dispatch.py`, `test_capture_v62_a_slow_channel_carries_one_copy.py`, `test_capture_v62_a_turn_the_server_accepted_is_never_not_delivered.py`) checked `phase`/`seq`/`pcm` but never asserted `capture_mode`.
- **Tests added:** `tests/suites/dom/test_capture_v62_capture_mode.py` runs real `CaptureRuntime`, `CaptureGraph`, `OrderedDispatch`, `RecoveryStore` (IndexedDB), and `mountVoiceDock` in Chromium and WebKit (plus full `capture-v62/app.js` page shell tests across `mstp` and `worklet` producers), verifying `capture_mode: "manual"` on PTT hold, PTT tap, reconnect replay, cross-reload replay, and draft recovery, `capture_mode: "hands_free"` on hands-free live/reconnected/reloaded turns, fail-closed omission for pre-fix stored rows without `captureMode`, and server `reply_streams_for("ptt", ...)` / `reply_streams_for("on", ...)` gating on the actual browser-emitted `begin` frames. `tests/suites/integration/test_streaming_reply_pipeline.py` adds `test_capture_v62_wire_begin_drives_ptt_reply_streaming_in_running_pipeline` and `test_capture_v62_http_upload_race_still_records_capture_mode_from_begin`, executing real `capture-v62` JS to generate `begin` frames and feeding them into the running `run_bot` pipeline under `THERAPY_REPLY_STREAMING=ptt` (including the HTTP-POST-before-DC-`begin` race and duplicate-`begin` non-overwrite guard).
- **Missing review check:** whenever a server feature gates on a client wire field (such as `capture_mode`), check every shipped client shell and dispatcher (`capture-v62/ordered-dispatch.js` as well as legacy `app.js`), verify reconnect, IndexedDB reload, and HTTP-upload race paths, and include at least one integration test that feeds actual client-produced wire JSON into the server instead of hand-crafted dicts.

## 2026-12-19: live voice message bubbles rendered flat uniform waveform bars

- **Seen:** on Android after sending a push-to-talk voice message, the owner's own `0:02` voice bubble rendered all 40 waveform bars completely flat and uniform, while the `0:08` companion voice bubble right below it showed real varying amplitude bars. The stored WAV and `turns.peaks` column in SQLite already held real varying amplitudes (`0..245`).
- **Cause:** `_OrderedAnswerDisplay` in `src/therapy/integrations/pipecat/pipeline.py` enriched every live data-channel `transcript` and `transcript_audio` frame with `audio_duration_ms` via `MemoryStore.turn_audio_duration_ms`, but never attached `peaks` from SQLite `turns.peaks`. Without `peaks`, `VoiceWave.normalizePeaks(null)` in `src/therapy/server/static/ui/voice-wave.js` fell back to 40 uniform bars at `72/255` (`28.2%` height). In `src/therapy/server/static/ui/answer-ownership.js`, `transcriptEventInSnapshot` also checked `peaks` only for `transcript_audio` and not for `transcript`, and `persistTranscriptEvent` could clobber cached `peaks` when a replay lacked them. Companion replies could pick up real stored peaks on a follow-up session read or landing reconciliation, leaving the live user bubble flat.
- **Why the tests missed it:** live pipeline tests (`test_archived_voice_is_the_captured_audio.py`, `test_voice_turn_pipeline.py`) checked `audio_duration_ms` on live frames but never `peaks`. `test_coalesced_user_voice_turns_merge_into_one_bubble.py` verified varying `.wave-bar` heights only on reload while its live test hand-built wire frames without `peaks` and never checked bar heights. `tests/scripts/check_gates.py` gate 10 only grepped static source strings (`_peaks_from_pcm`, `"peaks"`, `dataset.peaks`) and never exercised live data-channel frames or rendered bar heights.
- **Tests added:** `tests/suites/unit/test_ordered_answer_display.py` verifies live user `transcript`, inline assistant `transcript`, two-step `transcript_audio`, and `_relay_interrupted_head` frames all carry stored `peaks` and `audio_duration_ms` while text-only turns omit them. `tests/suites/integration/test_archived_voice_is_the_captured_audio.py` and `tests/suites/integration/test_voice_turn_pipeline.py` assert real `peaks` on live user and assistant pipeline outputs. `tests/suites/dom/test_live_voice_waveform_peaks.py` drives real `MemoryStore` + `_OrderedAnswerDisplay` outputs into both client shells (`capture-v62/app.js` and legacy `app.js`), verifies non-flat `.wave-bar` percentages and rendered pixel heights for live user and assistant bubbles (inline and two-step), confirms bar-for-bar parity across real page reload (`GET /api/sessions/{id}`), checks container containment at `320, 360, 390, 414` and `1280` px, and verifies in-place snapshot and landing enrichment. `tests/suites/dom/test_coalesced_user_voice_turns_merge_into_one_bubble.py` now routes live turns through `_OrderedAnswerDisplay` and checks merged waveform bars on live arrival.
- **Missing review check:** whenever a voice-turn presentation field (duration, waveform peaks, labels) is added or audited, verify the actual live data-channel wire output emitted from `_OrderedAnswerDisplay` alongside reload API output, inspect rendered DOM geometry and bar heights on both user and assistant roles in both client shells, and never hand-craft mock wire dicts in DOM tests that hide omitted server fields.

## 2026-12-16: every Claude Opus 5.5 reply was "I lost my words", and logs called it a success

- **Seen:** on netcup2 with `claude-opus-5-5`, replies were the canned empty-reply line. With thinking off, every turn failed. With adaptive thinking, the first turn answered and every later turn failed. `llm.attempt` logged `outcome="success"` in about 14 ms, and no alert fired.
- **Cause:** (1) `make_llm_service` sent `thinking={"type": "disabled"}` for thinking modes `default` and `off`, and Opus 5.5 rejects that with HTTP 400. (2) Opus 5.5 streams thinking blocks with empty text and a signature. Pipecat 1.5.0's `AnthropicLLMAdapter` converts a stored thought only when its text is truthy, so turn 2 sent a message without a role and failed locally with `KeyError('role')`. (3) Pipecat reports both failures as an `ErrorFrame` followed by an empty `LLMFullResponseEndFrame`, and `InteractionCaptureObserver` journaled that as a success.
- **Why the tests missed it:** no test sent a request for a model that cannot disable thinking, no test replayed a thought that the model itself streamed, and every capture test ended a reply without an `ErrorFrame`.
- **Tests added:** `tests/suites/integration/test_anthropic_thinking_replies.py` runs multi-turn conversations through the routed service: turn 1's signed empty thought goes through the real assistant aggregator, the production `LLMUserAggregator` memory refresh (`_replace_pipecat_context`), and `DialogueContext.reposition_before`, checking exact wire requests against a prefix-checking mock server (proactively dropping invalidated thoughts after history edits while preserving required `thinking` and `redacted_thinking` blocks for tool continuations even after a late middle-turn memory refresh, and recovering once on untracked prefix-mismatch HTTP 400s). It also covers thinking-only/empty-text/malformed provider-specific messages, anchored always-thinking model matching, thinking/effort settings per model and mode, unsigned thoughts, and background completions. `tests/suites/integration/test_pipecat_capture.py` covers HTTP 400, local `KeyError`, 401/402/403/429 denials handled by `on_provider_denied` with spoken fallback, and raw stream `httpx.ReadTimeout` (`on_completion_timeout`) through Pipecat's real queued `WorkerObserver` with a delayed journal open: every failure journals as `failed`, emits `llm.attempt` `outcome="error"`, increments `therapy_llm_requests_total` with `outcome="error"` (never `success`), and leaks no content into the broad log.
- **Missing review check:** when a provider model changes, run a real multi-turn conversation with live memory refresh and tool continuations per thinking mode, inspect the wire request each turn sends, and trigger both raw provider errors and `on_provider_denied` fallbacks to confirm `llm.attempt` and request counters report errors.

## 2026-12-15: voice progress bubble disappeared before upload and during transcription on Android

- **Seen:** right after releasing a voice message in an open conversation, no three-dot progress bubble appeared; it then appeared briefly during upload, vanished completely while the server transcribed the recording, and finally the settled voice bubble appeared.
- **Cause:** `applyNativeInput` in `src/therapy/server/static/capture-v62/app.js` only created the release `voiceMessageSending` bubble when `openSessionId === null`, leaving open conversations blank until capture staging completed. Then `keptRecordingSettled` deleted `waitingAudioTurnBubbles.get(id)` immediately upon HTTP `202` upload acceptance instead of transitioning it to `pendingDurableAudioTurns` (`voiceMessageTranscribing`), leaving a multi-second blank gap until Scribe transcription returned. History rebuilds (`chat.replaceChildren()`) also did not re-attach active `pendingDurableAudioTurns` or `waitingAudioTurnBubbles` placeholders.
- **Why the tests missed it:** `test_a_waiting_turn_draws_the_pending_bubble_until_the_server_takes_it` started from an unnamed conversation (`openSessionId === null`) and asserted `[data-voice-pending]` disappeared right on HTTP `202`, encoding the gap instead of testing continuous feedback through transcription.
- **Tests added** (`tests/suites/dom/test_capture_v62_a_released_turn_shows_sending_while_it_waits.py`): `test_an_open_conversation_keeps_the_pending_bubble_from_release_through_transcription` verifies continuous `[data-voice-pending]` from immediate release (`voiceMessageSending`), through HTTP `202` acceptance (`voiceMessageTranscribing`), across a history rebuild, until the transcribed voice bubble lands. Updated `test_a_waiting_turn_draws_the_pending_bubble_until_the_server_takes_it` to verify the same `sending -> transcribing -> transcript` handoff.
- **Missing review check:** trace every user-visible pending indicator continuously from gesture release through upload acceptance, history redraw, and transcript arrival on both fresh and already-open conversations.

## 2026-12-15: "Update ready | Refresh" failed under legacy service workers and blocked idle open conversations

- **Seen:** after deploying a manifest-hashed shell over a legacy `v106` service worker, tapping `Refresh` showed `"That action did not finish. Try again."`; after unlocking an idle open conversation (no call or message in flight), tapping `Refresh` in the toast or More menu refused with `"Finish your current message or call before refreshing."`
- **Cause:** (1) A pre-manifest `therapy-shell-vN` service worker fetched the newer manifest-hashed `/` HTML network-first, so `queryController()` saw `therapy-shell-v106 !== therapy-shell-<64-hex>` and offered a false-positive update whose `/api/version` preflight matched `pageShellVersion`. (2) `isSafeToRefresh()` in `capture-v62/app.js` and `app.js` required `!peerConnectionId && !connectionAttempt`, blocking manual refresh whenever an idle push-to-talk standby peer was connected for an open conversation.
- **Why the tests missed it:** `test_pwa_hybrid_auto_refresh.py` only tested auto-refresh with a live peer (not manual refresh with an idle standby PTT peer), and never simulated a legacy `therapy-shell-vN` controller behind a 64-hex manifest-hashed HTML page.
- **Tests added** (`tests/suites/dom/test_pwa_hybrid_auto_refresh.py`): `test_legacy_controller_behind_manifest_hashed_page_does_not_offer_false_update` and `test_manual_refresh_succeeds_with_idle_standby_peer_in_open_conversation` (also verifying hands-free calls still block manual refresh).
- **Missing review check:** test manual `Refresh` from both the toast and More menu inside an idle open conversation with a connected standby peer, and test upgrading a pre-manifest `therapy-shell-vN` controller to a manifest-hashed HTML shell.

## 2026-12-14: a companion reply pulled an owner reading back through the conversation to its end

- **Seen:** while the owner scrolled back through a conversation looking for something, the companion's reply arrived and the transcript jumped to the newest message, losing their place.
- **Cause:** `addMessage` in both clients (`capture-v62/app.js`, `app.js`) went to the end, and started following it again, for every message with the user role. That included the server's copy of the owner's own turn, which arrives together with the reply: the live channel's words for a spoken turn, the read a landing makes (`reconcileCanonicalVoiceTurns`), a `session` frame, and page-drawn error notices. Drawing the transcript again on a reconnect (`renderHistoryOnce`, `replaceAuthoritativeTranscript`) or a re-read of the open conversation (`readConversation`) always went to the end. A scroll up that stayed within 32 px of the end still counted as being at the end.
- **Why the tests missed it:** the one guard (`test_chat_autoscroll_clears_dock.py::test_a_reply_does_not_pull_an_owner_reading_earlier_lines`) sent only an assistant message, after setting `scrollTop = 0` from script. No test sent the owner's own turn or page-drawn error notices while they read, scrolled with a finger or the wheel, scrolled up only a little, or reconnected while they read.
- **Tests added** (`tests/suites/dom/test_a_reply_never_pulls_an_owner_reading_history.py`): the owner scrolls back with a direct CDP touch drag at 320, 360, 390 and 414 px and with the wheel at 1280 px. Every update of a spoken turn's answer (presence, turn state, the owner's words and recording, the reply's words, growth and voice, a toast), a landing read, and page-drawn error notices must leave the message being read within 1 px, and every bubble must stay inside its container. A reconnect that draws the transcript again, from the offer or from the stored transcript, keeps the place. A 24 px scroll up lets go of the end. An owner back at the end still sees every new message, and the owner's own typed message still brings them to the end.
- **Missing review check:** for any change to the transcript, send every message and notice the page or server can deliver while the owner reads history (both roles, live channel, landing read, reconnect redraw, page-drawn error notices), scroll with real touch and wheel input at phone and desktop widths, and check that the message being read stays where it was.

## 2026-12-14: a long push-to-talk message was transcribed only up to about 35 s (ElevenLabs Scribe)

- **Seen:** a 49.25 s voice message (stored turn 292) was stored and archived in full, but its transcript ended mid-sentence after 31 words.
- **Cause:** `scribe_v3_live` commits on its own once about 35 s of audio is uncommitted, even with `commit_strategy=manual`, and a single session can then hold several committed segments. `ScribeSession` returned on the first committed transcript and closed the socket, so everything after it was lost. This happened on both paths: the whole-recording `transcribe` and the live `LiveScribe` tee.
- **Why the tests missed it:** the stand-in server (`tests/utils/scribe_server.py`) committed only when told to, which encoded our own assumption. Every streaming fixture was about 20 s long, below the server's limit.
- **Tests added** (`tests/suites/unit/test_scribe_stt.py`): 49, 70 and 120 s recordings and a 49 s live turn, run against a stand-in that commits on its own at 35 s, sends the two messages of a segment in either order, and throttles a commit that has nothing left to commit. The tests check that every segment's text reaches the transcript once and in order, that no commit carries more than 25 s, and that each window ends at its quietest 100 ms. Two more tests cover Scribe committing on its own inside a window and a release right after it does.
- **Missing review check:** for a streaming third-party API, test inputs longer than every server-side limit (segment, buffer, session). The stand-in must reproduce what the live service was seen to do at those limits, not only the documented happy path.

## 2026-12-14: erasure kept matching HTML originals and deleted unrelated ones (Companion Memory R22 to R24)

- **Seen:** for ten one-word HTML worksheets checked in Chromium, Firefox and WebKit at 320 to 1024 px, a `never_store` rule kept three originals that showed the word and deleted seven that hid it (R24 P1 #2). R22 and R23 failed the same way on other worksheets.
- **Cause:** erasure decided from a Python emulation of browser CSS (cascade layers, `@supports`, media queries, selectors, custom properties). Each round fixed the examples found and the next review found new ones.
- **Contract change (owner-approved 1A):** an HTML original matches a rule when the rule's words appear in any unit of its source text: every text node whatever its styles or `hidden` state, including `template`, `noscript`, closed `details`, `title` and `textarea`; readable attributes (`alt`, `title`, `placeholder`, `value`, `label`, `aria-*` text, `abbr`, description and social `meta`); CSS `content:` strings; JSON-LD string values. Script code, style rules, comments, tag and attribute names, `class`, `id`, links and `data-*` never match. Units never join, so `<p>Car</p><p>pet</p>` does not match "Carpet". Paragraphs come from document structure only. `ERASURE_TEXT_VERSION` and `HTML_BLOCK_PRODUCER_VERSION` are separate, the preview approval binds the erasure version, and the confirmation sheet says HTML files are checked against all of their text, including hidden text.
- **Tests added:** `test_r25_source_text_erasure_version_split_and_preview_binding` (the R24 worksheets, match and survival controls checked on disk and in the export, paragraphs as erasure units, version split, preview count and binding) and `test_never_store_preview_says_html_files_are_checked_against_all_their_text` (EN/ES/PT at 320 px). Earlier rounds' CSS-visibility expectations now state the source-text contract.
- **Missing review check:** when fixes to a heuristic keep producing new counterexamples, stop and question the approach before certifying another revision.

## 2026-12-14: a deferred Delete from an older tab removed a different restored file (R24 P1 #1)

- **Cause:** HTTP Delete treated the document token as optional, so an R23 tab's tokenless Delete removed whatever a restore had put at that ID. A same-byte re-upload under the same clock also kept its token.
- **Contract change:** `DELETE /api/research/{id}` requires `expected_document_token`. A missing or stale token returns 409 and changes nothing; an unknown ID returns 404. Every upload and re-upload records a new `document_incarnation`, which the token includes. The CLI delete is unchanged.
- **Tests added:** frozen-clock re-upload, stale and tokenless Delete, absent ID and a successful Delete in `test_r25_document_tokens_provenance_ambiguity_and_linear_placement`; a successful Delete in the browser, checked in the list, on disk and in the export (`test_research_editor_and_delete_refuse_a_document_replaced_by_restore`).
- **Missing review check:** run a frozen older client against the new server for every destructive action, not only for Save.

## 2026-12-14: a newly shown paragraph displaced an earlier correction (R24 P1 #3)

- **Cause:** corrections saved before `generated_text` existed were placed proportionally inside unequal runs of changed paragraphs, overwriting an unrelated paragraph, and the placement rescanned the run for every correction.
- **Fix:** a correction replaces a paragraph only when the text it replaced is known (recorded, or rebuilt by the frozen release-base extractor when it reproduces every other stored paragraph) or when both runs have the same length. Otherwise every new paragraph is kept and the correction follows as its own paragraph under a new anchor. Placement is a single pass.
- **Tests added:** two real edits before export, then upgrade and restore with a paragraph revealed before and after the correction; release-base recovery and its rejection; R23-style corrections beside an inserted paragraph; 600 against 1,200 corrections within 2.5 times the traced work.
- **Missing review check:** make a real correction through the API before export in every migration test, so provenance is not seeded by hand.

## 2026-12-14: reversed names that differ only by accents confirmed the wrong person (R24 P1 #4)

- **Cause:** the role check only recognized capitalized names and split `A. Peña` at the initial's period.
- **Fix:** any word spelled two ways that fold to the same letters, outside a closed list of Spanish and Portuguese function words, must appear in the same order in the claim and the reply, for delivery and for receipts recorded by earlier builds. Sentences no longer split after titles or initials.
- **Tests added:** `test_r25_accent_distinguished_people_never_confirm_each_other` (lower-case, initialed and titled names, NFC and NFD, EN/ES/PT, aligned, reversed, earlier receipts, single-name accent drift).
- **Missing review check:** vary case, initials and normalization form for every name-matching fixture.

## 2026-12-14: a long filename ran past its recovery button on phones (R24 P2 #5)

- **Fix:** draft buttons, document titles and detail lines wrap unbroken names.
- **Tests added:** `test_a_draft_named_for_a_long_filename_stays_inside_its_button` (320, 414 and 1024 px; every text fragment inside the button, the button inside its row, no page overflow, the draft opens and selects).
- **Missing review check:** measure the text's own rectangles, not only the control's box.

## 2026-12-14: an erased or deleted original stayed on disk after a restore (R25 P1 #4)

- **Cause:** each restore writes its files to a new `research/sources/.restore-*` directory and never removed the files the replaced database referenced, so after restoring a backup the original upload survived a confirmed `never_store` rule or a Delete. Exports and the library did not show it. Present since the release base.
- **Fix:** the restore transaction records every original the replaced database referenced and the new one does not, queues it in `pending_research_unlinks`, and removes it once the restore commits, along with an emptied `.restore-*` directory.
- **Tests added:** `test_r26_restored_originals_leave_no_copy_after_erasure_or_delete` (upload, export, one or two restores of the same backup, then erasure or Delete, with no file under the data root and neither export holding the bytes; a restore that puts another original under the same ID).
- **Missing review check:** after every destructive action, search the whole data root for the original bytes, not only the path the database names.

## 2026-12-14: a release-base correction replaced an unrelated new paragraph (R25 P1 #1)

- **Cause:** when as many paragraphs left a gap as entered it, a correction took the new paragraph at its position even when the text it replaced was known and different.
- **Fix:** a correction takes a paragraph's place in such a gap only when the text it replaced is unknown or is that paragraph. Otherwise both stay, and the correction moves to a new anchor.
- **Tests added:** the `release-base-substitution` case of `test_r25_document_tokens_provenance_ambiguity_and_linear_placement` (a hidden paragraph drops out and a new one enters the same gap, for upgrade and restore).
- **Missing review check:** for every alignment change, pair a removal and an insertion in the same gap.

## 2026-12-14: link metadata decided erasure and readable ARIA text did not (R25 P1 #2 and #3)

- **Cause:** every social `meta` property counted as text, JSON-LD dropped only `http(s)` values and ignored the key, and `aria-roledescription`, `aria-braillelabel` and `aria-brailleroledescription` were not read.
- **Fix:** social `meta` link properties (`og:url`, `og:image`, `twitter:image`, any `url`, `secure_url`, `src` or `stream` part) are links. JSON-LD skips link keys (`url`, `*Url`, `sameAs`, `image`, `email`, and others) and URI values (schemes, `//`, and relative paths except under prose keys). The three ARIA text attributes and `aria-placeholder` are read. `ERASURE_TEXT_VERSION` is 14; paragraphs are unchanged.
- **Tests added:** `test_r26_link_metadata_is_never_text_and_readable_aria_text_always_is` (each case in the body and in `<head>`, with preview, removal, disk and both exports).
- **Missing review check:** for each readable-text rule, test the attribute or property family as a whole, links and ID references included.

## 2026-12-14: a long PDF name ran past the detail heading (R25 P2 #5)

- **Fix:** the detail heading and the detail's anchor labels wrap unbroken names.
- **Tests added:** `test_a_draft_named_for_a_long_filename_stays_inside_its_button` now titles the source with the 64-character stem, as a real upload does, and checks the heading's text rectangles inside the heading and the dialog at 320, 375, 414 and 1024 px.
- **Missing review check:** fixtures use the title a real upload produces, not a short stand-in.

## 2026-12-14: the permanent tests accepted a BOM-only paragraph (R25 P2 #7)

- **Fix:** none needed in the product; the tests now catch it.
- **Tests added:** the BOM erasure case and a one-paragraph BOM file check their paragraphs and anchors exactly; `test_a_utf8_bom_html_upload_shows_one_editable_paragraph` checks the rendered card. `test_research_delete_sends_a_token_only_when_the_list_row_has_one` covers the related edge where a list row without a token sent an empty one, which the server refused as invalid.
- **Missing review check:** run every historical mutation against the full manifest, not only the tests written for it.

## 2026-12-15: a link erased an unrelated worksheet and a sentence that began with a link was kept (R26 P1 #1 and #2)

- **Cause:** link detection depended on how a property was spelled and how its value began. An expanded or compact property IRI (`https://schema.org/image`), a numbered gallery property (`twitter:image0`), and a citation path, DOI or IRC URI counted as text. A value beginning with `http` counted as a link before its spaces were checked, and a value wrapped in `@value` lost the property that held it.
- **Fix:** JSON-LD properties are compared by their last IRI segment, and `@value`, `@list` and `@set` keep the enclosing property. A value with whitespace is never a link. Any `scheme://` token is a URI; without `//`, only known schemes such as `mailto`, `urn` and `doi` are, so `Cobalt:1` stays text. A `citation` token is a link when it is a URI or a path. A numbered social property reads as its unnumbered name. `ERASURE_TEXT_VERSION` is 15; paragraphs are unchanged.
- **Tests added:** `test_r27_a_whole_link_is_never_text_and_a_sentence_that_starts_with_one_always_is` (each link beside a readable control on the same property family, with preview, removal, disk and both exports; erasure text cached at version 14 is read again).
- **Missing review check:** for each link rule, vary the property's spelling (expanded, compact, numbered, wrapped in `@value`) and where the link sits in a sentence.

## 2026-12-15: copies of an original survived Delete and erasure after interrupted or earlier restores (R26 P1 #3, #4, #5 and P3 #9)

- **Cause:** a restore removed only the files its own transaction listed, after it committed. A restore that ended before its commit left its staged copies in a `.restore-*` directory; one that ended right after left the replaced original queued, and Delete never read the queue. Restores made by the release base and R25 kept originals no row references, so nothing found them. The last emptied `.restore-*` directory stayed.
- **Fix:** restore, Delete and confirmed erasure each end by removing, inside one SQLite write transaction, every queued path and every file under `research/sources` that no row references, then every empty `.restore-*` directory. A restore holds an exclusive lock on `research/sources` from staging until that sweep. Delete and erasure sweep `.restore-*` directories only when they get the shared lock, so they never touch a restore in progress. An upload whose file is swept before its transaction writes it again under the same SQLite lock, and upload temporaries are skipped.
- **Tests added:** `test_r27_no_original_survives_delete_or_erasure_after_an_interrupted_or_earlier_restore` (a child process ends the restore just before or just after its commit, or release-base and R25 copies are on disk; after a restart, with and without another restore, Delete and erasure leave no file holding the bytes, no `.restore-*` directory and an empty queue), `test_r27_an_upload_in_flight_keeps_its_original_through_a_delete`, and the directory check in `test_r26_restored_originals_leave_no_copy_after_erasure_or_delete`.
- **Missing review check:** end each destructive operation with a real process exit at every commit boundary, then run the owner's next Delete and erasure on that data root.

## 2026-12-15: the permanent tests accepted losing `aria-placeholder` (R26 P2 #6)

- **Fix:** none needed in the product; the tests now catch it.
- **Tests added:** an `aria-placeholder` case in `test_r26_link_metadata_is_never_text_and_readable_aria_text_always_is`.
- **Missing review check:** mutate one attribute at a time, not a whole family.

## 2026-12-15: an empty Delete token was refused as invalid (R26 supplemental)

- **Cause:** the query parameter required one character, so `?expected_document_token=` returned 422 instead of the stale-token answer.
- **Fix:** an empty token matches no document: 409 when the document exists, 404 when it does not.
- **Tests added:** `test_r27_an_empty_delete_token_is_stale_not_invalid`.
- **Missing review check:** send an empty value for every token a destructive endpoint takes.

## 2026-12-15: an interrupted upload left a full copy after Delete and erasure (R27 P1 #1)

- **Cause:** an upload writes its original to a hidden `.tmp` file and then renames it. A process that ended between the two left the file, and every sweep skipped upload temporaries, live or not.
- **Fix:** an upload holds an exclusive lock on its temporary from creation through the rename, and its process also tracks it. A sweep removes a temporary that neither protects, so Delete, confirmed erasure and restore remove abandoned copies while an upload in progress keeps its file.
- **Tests added:** `test_r28_an_upload_whose_process_ended_leaves_no_copy_and_a_live_one_keeps_its_own` (a child process ends after writing and syncing the temporary; after a retry, Delete, erasure and restore leave no copy and no `.tmp`; an upload paused in another process keeps its temporary through a Delete and then commits) and a case without file locks in `test_r27_an_upload_in_flight_keeps_its_original_through_a_delete`.
- **Missing review check:** end the process at each step between writing a file and recording it, then run every owner action that should remove it.

## 2026-12-15: JSON-LD aliases and keywords, and link-like `meta` values, decided erasure (R27 P1 #2 to #4 and P2 #5)

- **Cause:** a property was judged by its spelling, so an embedded `@context` naming `cover` as `image` or `legend` as `caption` had no effect. Keywords other than `@context`, `@type` and `@id` counted as text, so `@language: en-US` and `@direction: rtl` matched. Social `meta` content was judged by property name alone, and JSON-LD values were trimmed before the whitespace check.
- **Fix:** an object's `@context`, with those of the objects around it, resolves terms, terms naming other terms, keyword aliases, `"@type": "@id"` and language or index maps. Only `@value`, `@list`, `@set`, `@none`, `@graph`, `@included`, `@nest` and `@reverse` are read; every other keyword is skipped. One-token `inLanguage` and `encodingFormat` values are codes, not text. `meta` content follows the JSON-LD rule: any whitespace, even at its ends, makes it prose; otherwise a link property, a code property (`og:locale`, `og:type`, `og:determiner`, `twitter:card`, any `type`, `width` or `height` part) or a URI is not text. `ERASURE_TEXT_VERSION` is 16; paragraphs are unchanged (13).
- **Tests added:** `test_r28_local_terms_keywords_and_whitespace_decide_erasure_by_meaning` (48 cases; each kept worksheet has an erased control; preview, removal, disk and both exports; erasure text cached at version 15 is read again).
- **Missing review check:** for each JSON-LD keyword and `@context` feature, check whether the value it governs is text by what it means, and repeat each `meta` and JSON-LD link case with whitespace at the ends of the value.

## 2026-12-15: scoped metadata gave the wrong erasure decision (R28 P1 #1 to #3)

- **Cause:** JSON-LD term definitions dropped their scoped contexts. Unhashable `@container` entries could abort extraction. The parser skipped Microdata descriptions and read Twitter app IDs as prose.
- **Fix:** apply property and type scopes with their respective `@propagate` defaults and apply type scopes in lexical order. Check container entries before comparing them. Read Schema.org `itemprop`, keep app names, and skip one-token app identifiers. Version 17 re-reads v16 HTML erasure text.
- **Tests added:** `test_r29_metadata_erasure_follows_scoped_and_schema_properties` and `test_r29_v16_cache_is_reextracted_before_erasure` check preview, confirmation, disk and both exports. The cache test pairs a stale match with a stale miss.
- **Missing review check:** exercise non-propagating scopes, aliased and multiple types, malformed containers and whitespace-delimited Microdata properties through the owner endpoints.

## 2026-12-15: upload cleanup and metadata faults passed the permanent tests (R28 P2 #5)

- **Tests strengthened:** Delete sweeps an abandoned full temporary while a second process holds an empty temporary before locking it. The live upload must keep its file and return HTTP 200. The R27 in-process test checks the temporary immediately after Delete. The R28 metadata test covers leading-only and trailing-only padding separately in both formats, plus an isolated Schema.org `fileFormat` value.
- **Missing review check:** run each boundary mutation separately and require the failure at the owner-output assertion.

## 2026-12-15 Scoped context arrays and type maps swapped erased originals (R29 P1 #1 and #2)

- **Cause.** Array entries lost their `@propagate` override, and type-map keys took property scope.
- **Fix.** Process context entries in order with their own propagation settings. Apply type-map scopes with explicit types in lexical order. Version 18 refreshes v17 erasure text on upgrade and restore.
- **Tests.** The R30 cases check the named preview, exact document IDs, and original bytes on disk and in both exports after erasure.
- **Missing review check.** Compare equivalent object and array contexts and equivalent explicit types and type maps, including nested values and restored backups.

## 2026-12-15 JSON-LD expansion erased the wrong originals (R30 P1 #1 to #3)

- **Cause.** Type-map scopes overrode entry contexts and explicit types. A scoped `@nest` alias lost its scope. An empty property-valued index created a caption with no item.
- **Fix.** PyLD 3.3.0 expands bounded JSON-LD with local context replacements. Prose in malformed blocks remains searchable through a fallback. Erasure text version 19 refreshes v18 caches on upgrade and restore.
- **Tests.** R31 compares four compact and expanded pairs and checks the preview filenames, removed IDs, and surviving bytes on disk and in both exports. It also checks offline context resolution, malformed blocks, expansion limits, and rejection of stale v18 approvals. The R30 type-map and scope-array expectations follow the expanded graphs.
- **Missing review check.** Use independently expanded controls and replay saved approvals across cache versions. Include empty maps, nested scopes, and malformed input.

## 2026-12-15 JSON-LD limits, aliases and syntax hid matches or erased the wrong file (R31 findings 1–5)

- **Cause.** The value and depth limits handed raw fields to the text walker. The size limit and JSON syntax errors silently dropped the block. The offline Schema.org context had no keyword aliases, and the text walker skipped structured JSON literals.
- **R32 change.** Raise structural bounds, remove the per-block character limit, repair common syntax errors before offline expansion, and read structured JSON literals. Version 20 refreshes the original-text cache from the preserved bytes. Preview names files with matching unreadable metadata separately. They require fresh approval to save the rule and stay available for manual review. Upload and restore reject those files under an active matching rule.
- **Tests.** Metadata-only pairs cover upload, upgrade, backup restore and stale approval. Hard-limit cases check expansion is bypassed and compare filenames, document IDs and original bytes on disk and in both exports. The confirmation test measures the filename text inside the dialog at 320 and 1024 px.
- **Missing review check.** Keep the HTML body neutral in metadata fixtures. Exercise equivalent JSON-LD just below and above each prior limit, pair a matching caption with a link containing the same term, and verify that unreadable text cannot authorize erasure. Mutate each path before signing off on netcup2.

## 2026-12-15 Supported upgrade source contract and unknown remote JSON-LD contexts (Design Panel Decision)

- **Supported upgrade source.** Supported upgrade and restore histories start from shipped `main` and its backups (plus landed Wave 0 once merged). Unreleased intermediate review-branch commits add no upgrade or downgrade lanes.
- **Unknown remote JSON-LD contexts.** Non-Schema.org remote `@context`, `@import`, and scoped context URLs cannot be resolved offline without guessing publisher aliases. `_json_ld_offline_loader` now rejects unknown remote URLs cleanly with zero network access so they route to the owner-visible unreadable-metadata manual-review / HTTP 422 contract (`ERASURE_TEXT_VERSION = 21`). Bundled Schema.org contexts remain offline and automatic.
- **Tests.** `test_r31_remote_contexts_keep_erasure_offline` checks bundled Schema.org erasure and independently verifies top-level, `@import`, and scoped unknown remote URLs across v20 upgrade and restore with zero socket calls, manual-review preview naming, byte preservation, and HTTP 422 rejection under an active matching rule.
## Wave 0 supported upgrade sources

Wave 0 supports upgrades from shipped `main` and restores of its backups. Unreleased intermediate branch commits are outside this contract.

| Defect | Regression check | Review and mutation check |
| --- | --- | --- |
| A missing key let graph writes bypass shipped deletion digests and create a replacement key. Restore could activate an archive with digests and no key. | `test_shipped_graph_tombstones_block_writes_until_original_key_returns` and `test_restore_shipped_graph_tombstones_requires_archived_key` cover schema v7 from `3924bb9e`. The graph remains readable, a deleted node and endpoint-stable edge stay suppressed after recovery, and invalid backup uploads preserve the destination. | Remove the missing-key guard from admission, then separately from key creation. Each mutation must fail the write or unchanged-state assertion. Bypass key validation for archives with tombstones and require the restore rejection assertion to fail. |
| Restore could pair current deletion digests with a different 32-byte key. | `test_restore_rejects_same_length_wrong_key_before_opening_destination` flips one key byte and expects HTTP 422 before the destination is opened. `test_restore_keyless_fresh_graph_stays_lazy_until_first_keyed_write` covers fresh archives. | Skip the archive fingerprint comparison and require the same-length substitution test to fail. Older backups have no fingerprint, so their included 32-byte key is the available evidence. |

## Wave 0 R25

| R24 defect and root cause | Regression check | Review check |
| --- | --- | --- |
| An older writer accepted text under an active rule and removed the rule without changing the purge watermark. The seal tracked no user-turn watermark. | `test_r25_older_writer_invalidates_current_turn_watermark` checks CLI export, HTTP export and HTTP retry as independent first entries. | Let the current build seal first, then let the older executable accept and withdraw on the same volume. Verify the first response and another retry. |
| Live repair and restore trusted observations an older writer had already materialized. | `test_r25_rechecks_previously_materialized_observations` checks inbox-first repair, linked and unlinked rows, missing archive key rejection, the warning, transcript, WAV bytes, and the unrelated source link. | Upgrade a native database after the old exporter has written its inbox. Restore that export into a fresh volume and retry the protected turn. |
| Model construction replaced a missing key before historical repair. A same-length replacement could also pass key validation. | `test_r25_missing_key_stays_missing_during_repair`, `test_r25_replacement_key_is_created_after_repair` and `test_r25_same_length_key_change_reconciles_or_refuses` exercise read-first paths, a boundary write rollback after key creation, and both established and legacy keys. | Delete the key before the first graph read, direct retry and startup. Repeat the graph read with test mode disabled. Flip one bit before and after identity was established, then restore the original bytes. |
| A seal watermark larger than the data let repair skip current history. | `test_r25_impossible_seal_watermark_rechecks_all_events` injects ahead and negative values in both watermark columns. | Change one watermark in a current-version seal. Require reconciliation of the affected observation and preservation of the unrelated link and audio. |
| Full repair after a legitimate current write could misread an old unknown withdrawal. | `test_r25_current_writer_keeps_post_withdrawal_observation_through_restore` checks text, voice, session deletion and a backup round trip. | Accept a matching turn after an old rule was removed and after sealing. Confirm its source link persists through export and restore. |

## Wave 0 R24

| Defect | Regression check | Review check |
| --- | --- | --- |
| A matching version-2 seal let pending turns bypass historical purges with unknown withdrawal times. | Seed a seal that covers the purge. Check the withheld turn, archive warning, and empty inbox after retries. Require the unrelated observation and its source link. | Replay native R18 to R20 volumes on first export and first HTTP retry, including with startup recovery bypassed. |
| A key read error marked pending turns recorded and advanced the seal. | Remove read permission from an existing tombstone key. Require CLI exit 1 and HTTP 500 with the turn pending and seal unadvanced. Restore permissions and verify recovery on export and HTTP retry. | Compare the turn and seal after each failed request. Check the recovered observation's source link. |

## Wave 0 R23

| Defect | Regression check | Review check |
| --- | --- | --- |
| Repair published turns accepted during an older privacy rule. R20 backup restore lost the withheld state. | Recover only turns after a known withdrawal. Withhold exact and whitespace matches when the withdrawal time is unknown. Restore an R20 backup and check the warning, transcript, audio and empty inbox after retry. Reject an unsealed R19 backup with a missing observation. | Interrupt acceptance before, during and after a rule. Check the inbox on first export and first retry in separate histories. |
| First upgrade marked unrelated pending turns recorded without writing an observation. | Remove the seal and withdrawal column from a knowledge schema 7 volume. Check the recovered observation and its source link on first export and first HTTP retry. | Start from a native R14 database with its own pending marker. |
| The memory CLI parsed arguments before checking the control format and hid the error. | Invoke export and `--help` on a format-1 volume. Check exit 1, the full diagnostic and the untouched volume. | Put a tripwire on parser construction. |
| Cold export reported unreadable storage as SQLite contention. | Remove database read permission. Check HTTP 500 and CLI exit 1. Restore permission and compare exported observations. | Repeat with an exclusive SQLite lock and require the separate retry response. |

## Wave 0 R22

| Defect | Regression check | Review check |
| --- | --- | --- |
| R20 export dropped the state of an observation withheld under a legacy rule. | Restore the R20 archive into a fresh root and retry the source turn. Check the transcript, whitespace warning, and empty inbox. | Export an R21 volume through R20 before restoring it. Inspect the inbox after retry. |
| A withdrawn rule suppressed a later pending observation. | Interrupt acceptance with pending turns on both sides of a purge. Direct export and HTTP retry each recover only the later turn. | Compare timestamps with offsets and microseconds. Verify that each recovery path runs first in its own history. |
| A cold export waited 30 seconds on an exclusive rollback-journal lock. | Require a CLI retry and HTTP 503 within 5 seconds, then export the original observation after unlock. A corrupt database still reports its own error. | Use a DELETE-journal database and its first export. The WAL path leaves the format reader unblocked. |

## Wave 0 R21

| Defect | Regression check | Review check |
| --- | --- | --- |
| A linked observation satisfied a second identical recording during restore. | Restore unsealed archives with linked and unlinked row shortages. Require HTTP 422, the same generation, and all live observations and links. | Count archive rows once and reserve source links before matching. |
| A purge predating a recording excused a missing observation. | Restore an unsealed archive after two purges straddling the missing recording. Require HTTP 422 with the live export intact. | Establish that the matching purge happened at or after the turn. |
| Retention lost evidence that an older retry could have written an unowned row. | Prune the keyed retry in both AC and BD writer histories, round-trip the backup, and confirm the original rows stay unassigned. | Discard the retry row via ordinary retention before replaying the remaining turns. |
| Cold export reported SQLite contention as a migration failure. | Hold a writer before CLI and first HTTP export. Check retry output, HTTP 503, recovery after unlock, and a distinct SQLite error. | Start with cold service construction in both HTTP configurations. |
| Legacy purge digests erased an obligation when whitespace differed. | Replay literal and historical digests with spaces and tabs. Check the historical warning, durable pending evidence, and withheld observation through restore and retries. | Test both a possible exact match and a whitespace collision. |
| Long purge matching blocked new sessions. | Pause the matcher on an 8,000-character recording, create a session, then change the purge watermark. Also replay a restored generation that reuses the same event ID. Check late CJK and threefold case-folded matches. | Prove a writer can commit during matching and a changed generation or watermark forces a fresh decision. |
