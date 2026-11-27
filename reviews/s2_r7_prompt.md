# Blind Pre-Launch Engineering & Scientific Audit — Round S2-R7 (Path D Dev Pilot)

You are an adversarial, zero-context NeurIPS / ICML / MLSys systems and methodology reviewer performing a **blind pre-launch GO / NO-GO gate audit** before spending up to **114 minutes (`6840s` exact platform timeout -> compute quote `$8.9536 <= $9.00` independent single-run ceiling at verified `$4.7124/hr`, hard cumulative Path D cap `$11.50` inside `$12.00` ceiling and `~$14.05` remaining Modal free-trial credit)** on `1× NVIDIA H100 80GB HBM3` (`Modal`).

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
   - Verify the deployed single-writer Modal App (`gateaudit-spend-authority / handle_spend_op`) enforces the strict mutually exclusive state machine (`reserved -> claimed -> finalized`, OR `reserved -> aborted_before_dispatch` with atomic ticket revocation/deletion), authoritative exposure quote (`$8.9536 <= $9.00`), strict versioned `gateaudit_terminal_marker_v1` schema (rejecting missing keys like omitted `teardown_error` or wrong types), owner-duration minimum cost floor `(pre_commit_container_s / 3600) * eff_rate`, monotonic non-reducible finalized settlement, and non-zero CLI exit if authority reconciliation fails or downgrades.
2. **State Digest, Equivalence, & Worker Isolation (`appworld_pool.py`, `forking.py`, Stage B, `debug_cpu_integrity_receipt.json`):**
   - Verify logical declared-row SQLite DB + transcript digest (`appworld_db_state_v3`) and Stage B isolation + same-PID DB reset.
3. **SGLang Client, Strict HTTP 200 Duplicate-Key-Free Exact-Shape Flush, Parallel Schedulers, & Stage C (`live_sglang.py`, Stage C):**
   - Verify strict HTTP 200 + duplicate-JSON-key rejection (`{"ok":false,"ok":true}`) + exact-shape allowlist on `flush_cache(strict=True)` (including on 3rd flush), raw `output_ids`/`meta_info`/`finish_reason`, C3 branch scoping, interval count & token sums, and Stage C controls.
4. **Pre-SGLang Verification, Canonical Default-Deny Extraction, & Stage D (`modal_pilot.py`, `h100_driver.py`, `analyze_phase1b_dev.py`):**
   - Verify H100 HBM3/SXM5, ALL 9 frozen Qwen3-8B files, `template_sha256`, frozen hashes, historical Phase-1b JSONL SHA-256s, 19-family ranked hash, canonical `PurePosixPath.parts` default-deny `O_EXCL` tar extraction, and Stage D anchor/screen/expansion gates.
5. **Stage E System-Prefix-Adjusted Hit Fraction Parity & Adapter Hardening (`live_sglang.py`, `h100_driver.py`):**
   - Verify exact LCP candidate-specific system prefix subtraction (works for BOTH `full_history` and `working_memory` rosters), unbiased denominator (`33⅓%` on two 250-token prompts with 100-token system prefix and hits 0 & 200 across cell and forked routes), explicit `same_oracle_revealed_cell_validation_passed`, Full-route reveal ledger, route-specific `None` fields, and protected-split redaction (including post-P1 watermark probe).
6. **Doc-Code-Receipt Alignment & Reproducibility:**
   - Verify `docs/amendment_s2_r1_path_d.md`, `scripts/spend_authority.py`, `scripts/modal_pilot.py`, `scripts/h100_driver.py`, `scripts/analyze_phase1b_dev.py`, and `runs/modal_h100/debug_cpu_integrity_receipt.json` agree verbatim with zero overclaims.

## Required Output Format
1. **Executive Verdict:** Exactly one of:
   - `VERDICT: GO FOR PATH D DEV PILOT (<= 114 min, <= $8.9536 single-run / $11.50 cumulative cap)`
   - `VERDICT: NO-GO (FIX BLOCKERS FIRST)`
2. **P0 Launch Blockers** (if any — must be concrete, reproducible `file:line` bugs or scientific flaws). If none, explicitly write `None`.
3. **P1 Non-Blocking Notes / Post-Run Disclosures** (minor polish or interpretation caveats to include in the paper/report).
4. **Audit Verification Checklist** (concise pass/fail table across all 6 dimensions above with `file:line` citations).
