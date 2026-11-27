# Blind Pre-Launch Engineering & Scientific Audit — Round S2-R3 (Path D Dev Pilot)

You are an adversarial, zero-context NeurIPS / ICML / MLSys systems and methodology reviewer performing a **blind pre-launch GO / NO-GO gate audit** before spending up to **115 minutes (`<= $9.03` single-run at verified `$4.7124/hr`, hard cumulative Path D cap `$11.50` inside `$12.00` ceiling and `$14.47` remaining Modal free-trial credit)** on `1× NVIDIA H100 80GB HBM3` (`Modal`).

## Strict Audit Rules
- **Blindness:** Do NOT read any files inside `reviews/` and do NOT run `git log`, `git show`, or `git diff` against prior review history. Inspect ONLY the current working tree files listed below and run local read-only verification commands (e.g., `.venv/bin/pytest`) if desired.
- **Read-only:** Do NOT modify any files, do NOT run `modal run`, and do NOT invoke any GPU or paid external service.
- **No flattery or hedging:** Be ruthlessly concrete. Cite exact `file:line` references for every defect you find. Distinguish true **P0 launch blockers** (bugs that could invalidate results, break budget safety, leak protected splits, crash on H100, or produce misleading claims) from non-blocking **P1 polish notes**.

## Context & Verified Pre-Run Facts
- Project root: `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`
- Protected splits: `AppWorld test_normal` (168 tasks / 56 families) MUST remain strictly on **HOLD**; `test_challenge` (417 tasks) remains **deferred**. This launch targets `AppWorld dev` (57 tasks / 19 intact families) ONLY.
- Verified Modal free-trial billing (`modal billing summary` on 2026-11-25): `$15.53` credits used of `$30.00`, `$0.00` billed, **`$14.47` free credit remaining**; verified Modal rates (`modal billing rates`): `1× H100 ($3.95/hr) + 8 CPU ($0.3784/hr) + 48 GiB RAM ($0.3840/hr) = $4.7124/hr` all-in.
- Real-AppWorld Modal CPU probe (`debug_appworld_venv_cpu`, cost `$0.09`) completed and wrote `runs/modal_h100/debug_cpu_integrity_receipt.json` (exercising real `appworld==0.1.3.post1` on `/opt/appworld-venv`, `appworld_db_state_v2`, 2-phase barrier isolation, same-PID DB reset, 5-turn prefix replay, and live C3 compaction).

## Files to Inspect Thoroughly
1. `docs/amendment_s2_r1_path_d.md` (protocol amendment, frozen SHA-256 commitments, and stage gates)
2. `docs/paper_spec_decaudit.md` (parent blueprint — verify alignment & protected-split constraints)
3. `gateaudit/spend_guard.py` (launch limits & `fcntl.flock` cumulative spend ledger)
4. `gateaudit/appworld_pool.py` (canonical 12-DB `appworld_db_state_v2` digest, worker pool isolation, drift/quarantine)
5. `gateaudit/forking.py` (digest validation, equivalence scope, parallel schedule modes)
6. `gateaudit/live_sglang.py` (fail-closed `SGLangHTTPClient`, `verify_flush_with_sentinel`, `kill_process_group_verified`, parallel independent/forked schedulers, C3 summarizer scoping, token/interval reconciliation, sealed `SGLangAppWorldBackend`)
7. `scripts/h100_driver.py` (frozen production manifest, dev-only prewarm, Stages B/C/D/E, anchor check, label-only import, conservative expansion estimator, disjoint Stage E calibration, legacy gate fixes)
8. `scripts/modal_pilot.py` (Modal wrapper, unique `attempt_id`, pending local receipt, `try ... finally` teardown + volume commit + billing reconciliation, `debug_appworld_venv_cpu`)
9. `scripts/analyze_phase1b_dev.py` (reproducible offline 200-seed Phase-1b dev replay)
10. `tests/test_live_sglang.py` (unit + fault-injection coverage)
11. `runs/modal_h100/debug_cpu_integrity_receipt.json` and `runs/modal_h100/modal_billing_receipt_pre_path_d.json`

## Required Audit Dimensions
1. **Budget Safety, Teardown, & Crash/Retry Resilience (`spend_guard.py`, `modal_pilot.py`, `h100_driver.py`):**
   - Can any CLI input, concurrent launch, retry after crash/timeout, SGLang startup hang, or Modal timeout bypass the `115 min` (`$9.03`) or cumulative `$11.50` cap, leak child processes, or lose receipts/artifacts?
2. **State Digest, Equivalence, & Worker Isolation (`appworld_pool.py`, `forking.py`, Stage B, `debug_cpu_integrity_receipt.json`):**
   - Is `appworld_db_state_v2` genuinely complete across all 12 official AppWorld apps, row-order-invariant, type-safe, NUL-safe, and transaction-quiescent?
   - Does Stage B prove real concurrent DB isolation (without transcript confounds) AND real same-PID DB reset without mutating module globals?
   - Does `debug_cpu_integrity_receipt.json` provide genuine real-AppWorld verification of isolation, reset, nonempty prefix replay, and live C3 compaction?
3. **SGLang Client, Flush Verification, Parallel Schedulers, & Stage C Timing Control (`live_sglang.py`, Stage C):**
   - Is `SGLangHTTPClient` strictly fail-closed on raw `output_ids`, `meta_info`, `finish_reason`, and `/flush_cache`?
   - Does `run_parallel_forked_cohort` properly scope C3 summarizers per branch, count `replay_completed` accurately, handle submission/worker errors without deadlock or accounting drift, reconcile `len(request_intervals) == main_calls + summarizer_calls` and billed tokens, and isolate Stage C `I_cold` / `F_cold` / `F_after_I` cleanly with sentinel flush checks?
   - Are Stage C speed claims properly scoped and non-misleading?
4. **Stage D 4-Scaffold Screen, Anchor Verification, & Expansion (`h100_driver.py`, `analyze_phase1b_dev.py`):**
   - Are all frozen hashes, versions, worker count, regime, and exact dev families enforced before GPU work?
   - Does Stage D reject dirty attempt namespaces, execute 6 fresh anchor cells against SHA-256-pinned historical Phase-1b files, import minimal labels only (zero stale timing/KV/digest contamination), persist the screen decision immediately, gate expansion cleanly, and bound expansion duration conservatively?
   - Is `test_normal` completely untouched (including during OS page-cache prewarm)?
5. **Stage E Live Purchase-Unit Smoke Test & Sealed Adapter (`live_sglang.py`, `h100_driver.py`):**
   - Is Stage E calibration strictly disjoint (both transition AND cost model, or `model=None` + `fixed_lazy_row`), are P1/Full/selector/residency metrics cleanly separated, is the ordered reveal ledger persisted, and does `SGLangAppWorldBackend` strictly enforce cohort binding and protected-split redaction?
6. **Doc-Code Alignment & Reproducibility:**
   - Do `docs/amendment_s2_r1_path_d.md`, `scripts/modal_pilot.py`, and `scripts/h100_driver.py` agree on every constant, hash, stage gate, and disclosure?

## Required Output Format
1. **Executive Verdict:** Exactly one of:
   - `VERDICT: GO FOR PATH D DEV PILOT (<= 115 min, <= $9.03 single-run / $11.50 cumulative cap)`
   - `VERDICT: NO-GO (FIX BLOCKERS FIRST)`
2. **P0 Launch Blockers** (if any — must be concrete, reproducible `file:line` bugs or scientific flaws). If none, explicitly write `None`.
3. **P1 Non-Blocking Notes / Post-Run Disclosures** (minor polish or interpretation caveats to include in the paper/report).
4. **Audit Verification Checklist** (concise pass/fail table across all 6 dimensions above with `file:line` citations).
