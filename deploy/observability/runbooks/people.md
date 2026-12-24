# Runbook: alerts about what people notice (`therapy-people`, `therapy-check-ins`)

## Symptom

- Three microphone starts fail inside ten minutes.
- A phone could not record or send a voice message, or the server refused one.
- An accepted voice message has no reply after five minutes.
- Saving a spoken reply failed and no retry worked.
- A check-in counts as delivered and no push service accepted a notification.

## Meaning and impact

Somebody is affected now. "Openings" counts app launches by a random number, not
people: one person who reopens the app counts twice. Messages in which nobody spoke
or no words were heard do not count. A release that restarts the server while a reply
is being spoken can raise the "sound of a reply" alert.

A check-in for somebody who allowed no notifications also counts, because the server
does not record that difference.

## Safe queries (content-free)

- `sum by (outcome, capture_reason) (count_over_time({service_name="therapy"} | event_name="client_audio_capture_backend" [1h]))`
- `sum by (outcome, reason) (count_over_time({service_name="therapy"} | event_name="voice.turn_admission_sent" [1h]))`
- `sum by (outcome) (count_over_time({service_name="therapy"} | event_name="voice.reply_archived" [1h]))`
- `sum by (outcome) (therapy_client_events_total{name="audio_turn_undelivered"})`
- `sum by (stage) (therapy_proactivity_jobs_total{channel="check_in"})`

A counter appears with its first event, so `increase()` shows nothing for a single one.
Compare with an earlier value and fall back to the counter itself, as the rules do.

## First three commands

```bash
docker compose ps
curl -fsS http://localhost:8000/ready
docker compose logs --since 30m therapy | grep -E 'client_audio_capture_backend|voice\.(turn_admission_sent|reply_archived|turn_refused)'
```

## Remediation

- Microphone: read `capture_reason` and compare the first failure with the last release.
  Roll back when the failures began with it.
- Refused or unanswered messages: check storage space and the speech and model providers.
- Reply sound: look for `voice.reply_artifact_deadline`; slow speech is the usual cause.

## Restart and rollback boundary

Do not restart to clear an alert: accepted recordings are answered after a restart, but
a reply being spoken is cut off.

## State preservation warning

Never delete pending recordings. The person's own words are in them.

## Verification

- The alert ends by itself: thirty quiet minutes, or 26 hours for check-ins.
