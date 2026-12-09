# G-14 mutation catalog

`apply_mutation.py` is the executable catalog. Anchors were audited on candidate
`7e93b19a`, using temporary byte copies, syntax checks, apply, verify, and restore.
These checks prove tool behavior, not that a carrier fails for the AC's reason.
`ready` means eligible for a carrier run, not certified.
AC-1, AC-4, AC-5 and AC-11 target the v62 client (`capture-v62/app.js`), not
the legacy `static/app.js`. Run those mutations only on a candidate serving v62.

```sh
python3 -I tests/scripts/apply_mutation.py check
python3 -I tests/scripts/apply_mutation.py show AC-16-inference
python3 -I tests/scripts/apply_mutation.py diff AC-16-inference
```

The default repository is the checkout containing the script. State goes under
`.e2e-tmp/g14-state/`. Use `--repo PATH --state-dir PATH` before the subcommand to
target a separate candidate and evidence directory. Never run `apply` on the live
checkout. Run one mutation at a time, capture the carrier's full output with `-s`
and `-rA`, then `verify`, `red-check KEY LOG`, and `restore KEY`. Restore must return
0 and leave the source bytes unchanged. Conflicting bytes or permission modes
already present cause refusal, exit 2, preserving the target and recovery state.
`restore --any` uses the same checkout and conflict checks. An interrupted apply
whose source still equals the original can be restored to clear its recovery state.

Source writes are staged and fsynced under ignored `.e2e-tmp/g14-control/`, on the
target filesystem, then exchanged atomically with the target using Linux
`renameat2(RENAME_EXCHANGE)`. The displaced inode stays at the printed `RETAINED`
path, including after success, so an editor's open descriptor can still save to a
recoverable file. If that inode's identity, timestamp, mode, or content differs
from the expected source, the command refuses and keeps all recovery state.
The target may already contain the attempted replacement in this case; the edit
is in the retained file. There is no destructive automatic rollback. Unsupported
platforms or filesystems fail closed.

A candidate lock and active reservation prevent overlapping applies, including
callers using
different state directories. Verify and restore require the recorded repository
root and catalog target. Git targets must equal HEAD and the index in both
bytes and executable mode before apply. Source copies must match the SHA-256
blobs pinned to `7e93b19a` in the tool.
AC-7 and the eight newly registered ACs require their exact failed pytest carrier
and evaluated failed claim marker. The eight new entries require their subject
and witnesses in one emitted marker, never pooled across markers or read from
traceback source. Verbose progress prefixes and captured-output sections bind subsequent bare
markers and assertion fragments to the exact emitting node. Bare markers with
multiple possible owners are refused.
AC-5 requires `[stranded]` and rejects `[race]` and the bare node. AC-9 requires
`[chromium]`. The other six carriers use bare node IDs and reject added
parameter IDs.
New entries also require evidence of their specific mutation consequence. AC-1
and AC-5 read exceptions from their exact traceback section when pytest omits
the exception text from the short summary. AC-8 refuses reply-stop events
between departure wait entry and return. Carrier runs for the eight new
entries are owed; the unit checks exercise synthetic log matching only.

`check` returns 1 for broken anchors or applied state, 3 for unresolved sites or
unregistered ACs, and 0 only when no pending sites remain. Every AC but AC-6
has an applicable registration; the deliberate AC-13-inference no-site and the
unregistered AC-6 keep `check` at exit 3 with two pending entries. Non-ready entries require
`apply KEY --force-status`; this does not establish a valid carrier.

| AC | Registered keys | Remaining scope |
| --- | --- | --- |
| AC-1 | AC-1 | Forbidden waiting label at release or after confirmed delivery, with the corresponding assertion text and witnesses. Capture-loss and segment-budget proofs remain separate. |
| AC-2 | AC-2-lifecycle-commit | Lifecycle auto-commit. Historical silence-half mutation is unregistered. |
| AC-3 | AC-3 | Loaded order-clause proof, counts must remain 2. |
| AC-4 | AC-4 | Missing live playback metadata. Restart/audio.load mutation remains separate. |
| AC-5 | AC-5 | Resolution timer disabled. Requires the stranded pending branch after reload; delivered branch is VOID. |
| AC-6 | — | Unregistered: the spoken unheard reply its mutation doubled was removed on 2026-12-08, and no site reintroduces one. |
| AC-7 | AC-7 | Duplicate publication; also scripted in the freeze runner. |
| AC-8 | AC-8 | Worker-side answer-detach wait removed. T1/T2 push transport remains separate. |
| AC-9 | AC-9 | Full-text language label removed at publication. Context and inference re-voice remain separate. |
| AC-10 | AC-2-lifecycle | Orphan upload, with preservation/resource-release controls. The key is historical. |
| AC-11 | AC-11 | Unavailable push paint bypassed. Foreground voice, denied permission and T3 matrix remain separate. |
| AC-12 | AC-12 | Cross-worker floor-hold broadcast disabled; admission waiting remains intact. Control-segment budget proofs remain separate. |
| AC-13 | AC-13 | Launch-seam loop hold. AC-13-inference has no site by design. |
| AC-14 | AC-14-m1, AC-14-m2-inference | Unallowlisted build and slow voice bind. AC-14-m2 is superseded and refused by default. |
| AC-15 | AC-15-bs1 | Queue-wait instrumentation only; BS2/BS4 mutations remain unregistered. |
| AC-16 | AC-16-midimport, AC-16-inference | Partial import and inference-outage readiness. Worker-readiness proof remains separate. |
| AC-17 | AC-17 | Separate audio and SCTP transports before BUNDLE, with audio first. |

Do not infer that historical proofs survive from this table. Reconcile them with
the frozen source and certification ledger. Carrier definitions and expected red
fragments/conjuncts are available through `show KEY`. AC-13-inference has no
own-reason expectations, so `red-check` refuses it, including an empty log.

Focused verification, with sufficient available memory:

```sh
uv run --locked python -m pytest tests/suites/unit/test_apply_mutation.py tests/suites/unit/test_apply_mutation_safety.py -p no:randomly -p no:cacheprovider
```

The tests read candidate blobs through `git show 7e93b19a:PATH`, mutate only
pytest temporary copies, parse Python with `ast` and JavaScript with
`node --check`, and require byte-exact restoration. Git history and Node are
required. They run no application, browser, container, or model.
