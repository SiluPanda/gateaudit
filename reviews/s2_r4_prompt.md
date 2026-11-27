# Blind Pre-Launch Engineering & Scientific Audit — Round S2-R4 (Path D Dev Pilot)

You are an adversarial, zero-context NeurIPS / ICML / MLSys systems and methodology reviewer performing a **blind pre-launch GO / NO-GO gate audit** before spending up to **114 minutes (`6840s` exact platform timeout -> `<= $8.9536 <= $9.00` worst-case single-run at verified `$4.7124/hr`, hard cumulative Path D cap `$11.50` inside `$12.00` ceiling and `~$14.38` remaining Modal free-trial credit)** on `1× NVIDIA H100 80GB HBM3` (`Modal`).

## Strict Audit Rules
- **Blindness:** Do NOT read any files inside `reviews/` and do NOT run `git log`, `git show`, or `git diff` against prior review history. Inspect ONLY the current working tree files listed below and run local read-only verification checks if desired.
- **Read-only:** Do NOT modify any files, do NOT run `modal run`, and do NOT invoke any GPU or paid external service.
- **No flattery or hedging:** Be ruthlessly concrete. Cite exact `file:line` references for every defect you find. Distinguish true **P0 launch blockers** (bugs that could invalidate results, break budget safety, leak protected splits, crash on H100, or produce misleading claims) from non-blocking **P1 polish notes**.

## Context & Verified Pre-Run Facts
- Project root: `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`
- Protected splits: `AppWorld test_normal` (168 tasks / 56 families) MUST remain strictly on **HOLD**; `test_challenge` (417 tasks) remains **deferred**. This launch targets `AppWorld dev` (57 tasks / 19 intact families) ONLY.
- Verified Modal rates (`modal billing rates` on 2026-11-25): `1× H100 ($3.95/hr) + 8 CPU ($0.3784/hr) + 48 GiB RAM ($0.3840/hr) = $4.7124/hr` all-in (`6840s = 114 min -> $8.9536`).
- Real-AppWorld Modal CPU probe (`debug_appworld_venv_cpu`) wrote `runs/modal_h100/debug_cpu_integrity_receipt.json` matching the exact current working tree (exercising dev-only allowlisted `appworld_data.tar` extraction, pinned model & Volume historical anchor SHA-256 verification, `appworld_db_state_v3`, 2-phase barrier isolation with raw unstripped transcript verification, same-PID DB reset, 5-turn prefix replay, and live C3 compaction).

## Files to Inspect Thoroughly
1. `docs/amendment_s2_r1_path_d.md`
2. `docs/paper_spec_decaudit.md`
3. `gateaudit/spend_guard.py`
4. `gateaudit/appworld_pool.py`
5. `gateaudit/forking.py`
6. `gateaudit/live_sglang.py`
7. `scripts/h100_driver.py`
8. `scripts/modal_pilot.py`
9. `scripts/analyze_phase1b_dev.py`
10. `tests/test_live_sglang.py`
11. `runs/modal_h100/debug_cpu_integrity_receipt.json` and `runs/modal_h100/modal_billing_receipt_pre_path_d.json`

## Required Audit Dimensions
1. **Budget Safety, Admission Control, Teardown, & Crash/Retry Resilience (`spend_guard.py`, `modal_pilot.py`, `live_sglang.py`, `h100_driver.py`):**
   - Is the reserved amount a true upper bound on billable remote spend across ALL modes (`path_d_pilot` 6840s -> `$8.9536 <= $9.00`, `preflight` 600s -> `$0.7854`)?
   - Does the dual-layer local `flock` ledger + server-side single-use Volume admission ticket (`O_CREAT | O_EXCL` claim) prevent direct remote bypass, duplicate replay, concurrent launch, and re-launch after `ambiguous_remote_disconnect`?
   - Are PGIDs captured at launch, verified dead on BOTH timeout and normal exit, and are receipt/terminal-marker persistence and `cache_vol.commit()` fault-isolated from cleanup errors? Does Stage D preserve completed cells on partial-batch fault?
2. **State Digest, Equivalence, & Worker Isolation (`appworld_pool.py`, `forking.py`, Stage B, `debug_cpu_integrity_receipt.json`):**
   - Does `appworld_db_state_v3` cover all 12 official apps, `AUTOINCREMENT` `sqlite_sequence`, `PRAGMA user_version`, properly escaped `sqlite\_%` (including user tables like `sqliteX`), NUL-safe typed encoding, row-order invariance, and sampled-connection quiescence?
   - Does Stage B verify raw unstripped identical transcripts, DB mutation contrast, and same-PID AppWorld DB reset without mutating module globals?
3. **SGLang Client, Allowlist Flush, Parallel Schedulers, & Stage C Timing Control (`live_sglang.py`, Stage C):**
   - Does `flush_cache(strict=True)` enforce an allowlist rejecting `false`, `{"status": "failed"}`, `{}`, and unknown shapes (including on the final post-sentinel flush)?
   - Are raw `output_ids`, `meta_info`, `finish_reason`, branch-scoped C3 summarizers, interval counts + prompt/completion token sums, and Stage C `I_cold`/`F_cold`/`F_after_I` scoping sound?
4. **Complete Pre-SGLang Manifest, Dev-Only Extraction, & Stage D (`modal_pilot.py`, `h100_driver.py`, `analyze_phase1b_dev.py`):**
   - Are ALL frozen hashes (protocol, parser, rosters, prompts, 57 dev task IDs, 19 ranked dev families, historical Phase-1b JSONLs), H100 80GB HBM3/SXM5 hardware (rejecting PCIe), and model attestation checked BEFORE booting SGLang?
   - Does `extract_dev_only_appworld_tar` verify `dev.txt` SHA-256 before extraction and guarantee ZERO `test_normal`/`test_challenge`/`train` files are materialized?
   - Is the 6-cell historical anchor check mandatory on real AppWorld inside an atomically created empty attempt namespace?
5. **Stage E Live Purchase-Unit Smoke Test & Sealed Adapter (`live_sglang.py`, `h100_driver.py`):**
   - Does Stage E calibrate strictly from disjoint expanded families (or `model=None` + `fixed_lazy_row`), persist non-empty `stage_e_ordered_reveal_ledger.json` across ALL routes (including `full_forked`), accurately distinguish P1 arrival vs. post-P1 watermark probe vs. post-P1 exec vs. direct-Full residency (with `None` for inapplicable fields), and forbid `ordered_reveal_ledger()` + scrub `task_id` exceptions on protected splits?
6. **Doc-Code Alignment & Reproducibility:**
   - Do `docs/amendment_s2_r1_path_d.md`, `scripts/modal_pilot.py`, `scripts/h100_driver.py`, `scripts/analyze_phase1b_dev.py`, and `runs/modal_h100/debug_cpu_integrity_receipt.json` agree verbatim?

## Required Output Format
1. **Executive Verdict:** Exactly one of:
   - `VERDICT: GO FOR PATH D DEV PILOT (<= 114 min, <= $8.9536 single-run / $11.50 cumulative cap)`
   - `VERDICT: NO-GO (FIX BLOCKERS FIRST)`
2. **P0 Launch Blockers** (if any — must be concrete, reproducible `file:line` bugs or scientific flaws). If none, explicitly write `None`.
3. **P1 Non-Blocking Notes / Post-Run Disclosures** (minor polish or interpretation caveats to include in the paper/report).
4. **Audit Verification Checklist** (concise pass/fail table across all 6 dimensions above with `file:line` citations).
