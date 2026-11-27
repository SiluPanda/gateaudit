# Blind Pre-Launch Engineering & Scientific Audit — Round S2-R6 (Path D Dev Pilot)

You are an adversarial, zero-context NeurIPS / ICML / MLSys systems and methodology reviewer performing a **blind pre-launch GO / NO-GO gate audit** before spending up to **114 minutes (`6840s` exact platform timeout -> `<= $8.9536 <= $9.00` worst-case single-run at verified `$4.7124/hr`, hard cumulative Path D cap `$11.50` inside `$12.00` ceiling and `~$14.15` remaining Modal free-trial credit)** on `1× NVIDIA H100 80GB HBM3` (`Modal`).

## Strict Audit Rules
- **Blindness:** Do NOT read any files inside `reviews/` and do NOT run `git log`, `git show`, or `git diff` against prior review history. Inspect ONLY the current working tree files listed below and run local read-only verification checks if desired.
- **Read-only:** Do NOT modify any files, do NOT run `modal run` or `modal deploy`, and do NOT invoke any GPU or paid external service.
- **No flattery or hedging:** Be ruthlessly concrete. Cite exact `file:line` references for every defect you find. Distinguish true **P0 launch blockers** (bugs that could invalidate results, break budget safety, leak protected splits, crash on H100, or produce misleading claims) from non-blocking **P1 polish notes**.

## Context & Verified Pre-Run Facts
- Project root: `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`
- Protected splits: `AppWorld test_normal` (168 tasks / 56 families) MUST remain strictly on **HOLD**; `test_challenge` (417 tasks) remains **deferred**. This launch targets `AppWorld dev` (57 tasks / 19 intact families) ONLY.
- Verified Modal rates (`modal billing rates` on 2026-11-25): `1× H100 ($3.95/hr) + 8 CPU ($0.3784/hr) + 48 GiB RAM ($0.3840/hr) = $4.7124/hr` all-in (`6840s = 114 min -> $8.9536`).
- Deployed single-writer Modal Spend Authority: `scripts/spend_authority.py` (`gateaudit-spend-authority / handle_spend_op`, `max_containers=1`, default concurrency=1) deployed and verified reachable via `modal.Function.from_name`.
- Real-AppWorld Modal CPU probe (`debug_appworld_venv_cpu`, using scripted mock HTTP server — not live SGLang/H100) wrote `runs/modal_h100/debug_cpu_integrity_receipt.json` matching the exact current working tree.

## Files to Inspect Thoroughly
1. `docs/amendment_s2_r1_path_d.md`
2. `docs/paper_spec_decaudit.md`
3. `gateaudit/spend_guard.py`
4. `scripts/spend_authority.py`
5. `gateaudit/appworld_pool.py`
6. `gateaudit/forking.py`
7. `gateaudit/live_sglang.py`
8. `scripts/h100_driver.py`
9. `scripts/modal_pilot.py`
10. `scripts/analyze_phase1b_dev.py`
11. `tests/test_live_sglang.py`
12. `runs/modal_h100/debug_cpu_integrity_receipt.json` and `runs/modal_h100/modal_billing_receipt_pre_path_d.json`

## Required Audit Dimensions
1. **Budget Safety, Deployed Single-Writer Authority, Teardown, & Resilience (`spend_guard.py`, `spend_authority.py`, `modal_pilot.py`, `live_sglang.py`):**
   - Does the deployed single-writer Modal App (`gateaudit-spend-authority / handle_spend_op`, `max_containers=1`, concurrency=1) serialize ALL reservations & reconciliations across ALL checkouts/ephemeral apps, derive its own authoritative platform timeout & dollar quote (`$8.9536 <= $9.00`), validate ticket exposure on claim, and enforce owner-evidence release (requiring owner terminal marker proving BOTH `driver_pg_verified_dead=True` AND `sglang_pg_verified_dead=True` with `teardown_error=None`)?
   - Does `_run_h100_job` track `driver_pg_verified_dead` (via `ProcessGroupTeardownError`) and `sglang_pg_verified_dead` separately, gate persistence on `ticket_claimed`, and guard receipt/terminal-marker/commit independently?
2. **State Digest, Equivalence, & Worker Isolation (`appworld_pool.py`, `forking.py`, Stage B, `debug_cpu_integrity_receipt.json`):**
   - Verify `appworld_db_state_v3` (12 apps, sampled-connection quiescence, escaped `sqlite\_%`, `sqlite_sequence`, `user_version`, NUL-safe typed encoding, sorted rows) and Stage B raw unstripped identical transcripts + `tgc_pass == 0` + same-PID DB reset.
3. **SGLang Client, Strict HTTP 200 Exact-Shape Flush, Parallel Schedulers, & Stage C (`live_sglang.py`, Stage C):**
   - Verify exact HTTP 200 + exact-shape allowlist flush (rejecting HTTP 202, extra/nested keys, `false`, `status:failed`, `{}` including on 3rd flush), raw `output_ids`/`meta_info`/`finish_reason`, C3 branch scoping, interval count & token sum reconciliation, and Stage C controls.
4. **Pre-SGLang Verification, Canonical Default-Deny Extraction, & Stage D (`modal_pilot.py`, `h100_driver.py`, `analyze_phase1b_dev.py`):**
   - Verify H100 HBM3/SXM5, ALL 9 frozen Qwen3-8B files (including 5 weight shards), `template_sha256`, frozen hashes, historical Phase-1b JSONL SHA-256s, and 19-family ranked hash before SGLang `Popen`.
   - Verify `extract_dev_only_appworld_tar` uses ONE canonical `PurePosixPath.parts` tuple for duplicate detection, default-deny allowlisting, and `O_CREAT | O_EXCL` exclusive writing, plus pre/post `dev.txt` SHA-256 verification.
5. **Stage E Unbiased Per-Request Residency Parity & Adapter Hardening (`live_sglang.py`, `h100_driver.py`):**
   - Verify exact LCP candidate-specific system prefix subtraction from BOTH hits AND task-token denominator (so two 250-token prompts with 100-token system prefix and hits 0 & 200 yield 100 hits / 200 misses / 33⅓% identically across cell and forked routes), revealed-cell reference agreement, fault cancellation, Full-route reveal ledger, route-specific `None` fields, and protected-split redaction.
6. **Doc-Code-Receipt Alignment & Reproducibility:**
   - Verify `docs/amendment_s2_r1_path_d.md`, `scripts/spend_authority.py`, `scripts/modal_pilot.py`, `scripts/h100_driver.py`, `scripts/analyze_phase1b_dev.py`, and `runs/modal_h100/debug_cpu_integrity_receipt.json` agree verbatim.

## Required Output Format
1. **Executive Verdict:** Exactly one of:
   - `VERDICT: GO FOR PATH D DEV PILOT (<= 114 min, <= $8.9536 single-run / $11.50 cumulative cap)`
   - `VERDICT: NO-GO (FIX BLOCKERS FIRST)`
2. **P0 Launch Blockers** (if any — must be concrete, reproducible `file:line` bugs or scientific flaws). If none, explicitly write `None`.
3. **P1 Non-Blocking Notes / Post-Run Disclosures** (minor polish or interpretation caveats to include in the paper/report).
4. **Audit Verification Checklist** (concise pass/fail table across all 6 dimensions above with `file:line` citations).
