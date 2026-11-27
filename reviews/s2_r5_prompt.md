# Blind Pre-Launch Engineering & Scientific Audit — Round S2-R5 (Path D Dev Pilot)

You are an adversarial, zero-context NeurIPS / ICML / MLSys systems and methodology reviewer performing a **blind pre-launch GO / NO-GO gate audit** before spending up to **114 minutes (`6840s` exact platform timeout -> `<= $8.9536 <= $9.00` worst-case single-run at verified `$4.7124/hr`, hard cumulative Path D cap `$11.50` inside `$12.00` ceiling and `~$14.25` remaining Modal free-trial credit)** on `1× NVIDIA H100 80GB HBM3` (`Modal`).

## Strict Audit Rules
- **Blindness:** Do NOT read any files inside `reviews/` and do NOT run `git log`, `git show`, or `git diff` against prior review history. Inspect ONLY the current working tree files listed below and run local read-only verification checks if desired.
- **Read-only:** Do NOT modify any files, do NOT run `modal run`, and do NOT invoke any GPU or paid external service.
- **No flattery or hedging:** Be ruthlessly concrete. Cite exact `file:line` references for every defect you find. Distinguish true **P0 launch blockers** (bugs that could invalidate results, break budget safety, leak protected splits, crash on H100, or produce misleading claims) from non-blocking **P1 polish notes**.

## Context & Verified Pre-Run Facts
- Project root: `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`
- Protected splits: `AppWorld test_normal` (168 tasks / 56 families) MUST remain strictly on **HOLD**; `test_challenge` (417 tasks) remains **deferred**. This launch targets `AppWorld dev` (57 tasks / 19 intact families) ONLY.
- Verified Modal rates (`modal billing rates` on 2026-11-25): `1× H100 ($3.95/hr) + 8 CPU ($0.3784/hr) + 48 GiB RAM ($0.3840/hr) = $4.7124/hr` all-in (`6840s = 114 min -> $8.9536`).
- Real-AppWorld Modal CPU probe (`debug_appworld_venv_cpu`, using scripted mock HTTP server — not live SGLang/H100) wrote `runs/modal_h100/debug_cpu_integrity_receipt.json` matching the exact current working tree.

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
1. **Budget Safety, Account-Wide Admission, Teardown, & Resilience (`spend_guard.py`, `modal_pilot.py`, `live_sglang.py`, `h100_driver.py`):**
   - Does the zero-GPU single-writer account-wide coordinator (`spend_guard_reserve_cpu` / `spend_guard_reconcile_cpu`, `max_containers=1`) enforce the `$9.00` single-run cap, `$11.50` cumulative cap, remaining credit, and blocking on `pending`, `ambiguous_remote_disconnect`, AND `unverified_stop` BEFORE allocating any GPU?
   - Does `_run_h100_job` enforce owner-only finalization (`ticket_claimed`), independent fault-isolated persistence (`receipt`, `terminal_marker`, `cache_vol.commit()`), and bounded `proc.wait` in `WallClockWatchdog`?
2. **State Digest, Equivalence, & Worker Isolation (`appworld_pool.py`, `forking.py`, Stage B, `debug_cpu_integrity_receipt.json`):**
   - Verify `appworld_db_state_v3` (12 apps, sampled-connection quiescence, escaped `sqlite\_%`, `sqlite_sequence`, `user_version`, NUL-safe typed encoding, sorted rows) and Stage B raw unstripped identical transcripts + `tgc_pass == 0` + same-PID DB reset.
3. **SGLang Client, Exact-Shape Allowlist Flush, Parallel Schedulers, & Stage C (`live_sglang.py`, Stage C):**
   - Does `flush_cache(strict=True)` reject any unrecognized/extra keys (e.g. `{"ok": true, "result": {"flushed": false}}`), `false`, `{"status": "failed"}`, and `{}` including on the 3rd/final post-sentinel flush?
   - Are raw `output_ids`, `meta_info`, `finish_reason`, C3 branch scoping, interval counts + prompt/completion sums, abort-on-registration, and Stage C controls sound?
4. **Pre-SGLang Cryptographic Model/Manifest Verification, Default-Deny Extraction, & Stage D (`modal_pilot.py`, `h100_driver.py`, `analyze_phase1b_dev.py`):**
   - Are ALL 9 frozen Qwen3-8B files (including all 5 `.safetensors` weight shards), `template_sha256`, frozen protocol/parser/roster/prompt/historical-Phase-1b hashes, H100 HBM3/SXM5 hardware, AND 19-family ranked hash verified BEFORE booting SGLang?
   - Does `extract_dev_only_appworld_tar` enforce true default-deny, reject duplicate normalized destinations, and re-verify on-disk `dev.txt` SHA-256?
   - Are Stage D's empty attempt namespace, mandatory 6-cell anchor check, label-only reuse, and checkpoint-error cancellation sound?
5. **Stage E Per-Request Per-Candidate Residency Parity & Sealed Adapter (`live_sglang.py`, `h100_driver.py`):**
   - Do cell and forked routes record first-touch residency per individual physical request subtracting each candidate's own system prefix length identically?
   - Are Stage E calibration, Full-route reveal ledger, route-specific `None` fields, and protected-split redaction across BOTH cell and forked routes sound?
6. **Doc-Code Alignment & Reproducibility:**
   - Do `docs/amendment_s2_r1_path_d.md`, `scripts/modal_pilot.py`, `scripts/h100_driver.py`, `scripts/analyze_phase1b_dev.py`, and `runs/modal_h100/debug_cpu_integrity_receipt.json` agree verbatim?

## Required Output Format
1. **Executive Verdict:** Exactly one of:
   - `VERDICT: GO FOR PATH D DEV PILOT (<= 114 min, <= $8.9536 single-run / $11.50 cumulative cap)`
   - `VERDICT: NO-GO (FIX BLOCKERS FIRST)`
2. **P0 Launch Blockers** (if any — must be concrete, reproducible `file:line` bugs or scientific flaws). If none, explicitly write `None`.
3. **P1 Non-Blocking Notes / Post-Run Disclosures** (minor polish or interpretation caveats to include in the paper/report).
4. **Audit Verification Checklist** (concise pass/fail table across all 6 dimensions above with `file:line` citations).
