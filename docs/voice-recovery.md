# Durable voice recovery

Acceptance and processing have separate bounds. The page keeps its original acceptance promise. A missed promise does not imply the recording was discarded. Main can resume unfinished work from an earlier boot, even if the page never returns.

For an automatic recovery cycle, the server-side bound is the sum of:

- Initial placement: the configured inference warm-up allowance plus one unrenewed voice claim lease.
- Each counted recording or recognition claim, up to the existing three-attempt cap: worker handoff, the applicable decode passes, recognition and reply generation, and the bounded writes. A delegated decode allows one configured request window each for admission and execution, plus the existing verdict-notice allowance. The in-process decode keeps its configured request deadline.
- Each eligible voice attempt, up to the existing three-attempt cap: pre-start or its explicit decode dependency, synthesis between progress checkpoints, archival and publication. Progress belongs to that reply, not to the session as a whole.
- The original outage horizon, which also limits verified nondispatch refunds. Replacements cannot rebase it. A retry placement is bounded by the same placement allowance; each failed handoff consumes an attempt unless that refund is verified.
- Fencing and reconciliation: the bounded phase write and retirement allowances, at most one unrenewed lease per handoff, and one main sweep of the eligible pages. Each page uses the existing recovery sweep cadence and page size.

This is a phase formula, not another answer-age timer. Existing publication wins over recovery. A terminal processing failure retains PCM under the existing storage quota and leaves recognized text intact. If only the audio is missing, Retry revoices the existing answer; it does not generate another answer. Retry uses the failed revision to open a new bounded cycle against the same retained recording. Completed and unheard recordings still release their input PCM.

A processing claim has a semantic cutoff and a separate deadline for settling a receipt. The settlement deadline is the semantic cutoff plus the existing commit allowance, capped by the raw lease. Only continuous progress that began before the semantic cutoff can move it. A heartbeat cannot extend the raw lease once the semantic cutoff passes. SQLite checks receipt authority after obtaining the write lock and again immediately before commit. Retirement records the exact expired generation before a new claimant can take the work.

The bounds require the database and process scheduler to run. A database that cannot commit, or a VM that does not execute, is an availability failure, not a successful recovery or evidence that the recording was processed.
