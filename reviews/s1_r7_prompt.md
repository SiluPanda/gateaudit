You are conducting **Step-1 Engineering & Scientific Peer Review — Round 7 of 9 (`S1-R7`: Verify M3+M4+M5+M6 Closures + Audit Milestone 7 — Critical-Path Instrumentation & Sealed Blinded Runner)**.

Run pytest safely under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify M3, M4, M5 & M6 Closures
1. **M3 closures (`M3-2` liveness, `M3-7` interactive failed grading time):**
   - Verify all-quarantined / closed errors propagate instead of busy-waiting in `run_episodes_parallel`, and interactive `eval_and_close_session` records `eval_tgc_ms` in `finally` even on grader exception.
2. **M4 closure (`M4-1` documentation):**
   - Verify `render_qwen3_chat_messages` is explicitly labeled test-only approximation and `HuggingFaceChatTokenizerAdapter` is authoritative for production scored runs.
3. **M5 closures (`M5-3` empty evidence, `M5-4` replay mismatch score/outputs/finally, polish generation cap):**
   - Verify `verify_fork_equivalence` rejects empty/single-arm rosters & empty fingerprints; verify `replay_mismatch` invalidates `tgc_pass=None`, retains actual observed outputs, counts only non-error replay completions, and finalizes `replay_ms` in `finally`; verify `MockDeterministicLLM` truncates emitted completion text & nullifies action on `max_generation_tokens` truncation.
4. **M6 closures (`M6-1..M6-7`):**
   - `M6-1`: Verify nested split-sample Stage 0 (`n_inner_select` separate from `n_inner_eval`) now routes your exact `[(0,0)]*40 -> [(0,0),(0,1)]*20` witness (direct `1500 ms` vs true blind P1 `1647.92 ms`) to **`full_forked_no_proxy`**!
   - `M6-2`: Verify Stage 0 compares continuation costs from the exact decision point (does NOT charge Stage-0 elapsed time asymmetrically to P1; charges calibrated `expected_stage1_selector_ms` on P1 path only).
   - `M6-3`: Verify `transitions` is deeply immutable (`MappingProxyType`), Stage-1 mappings are `MappingProxyType`, direct construction validates full `{0,1}^M` support & sums to 1, and sampling rejects empty matrices / `(False, 0.0)`.
   - `M6-4`: Verify `prior_strength=5e-324` never divides by zero, `marginal_cell_ms=1e308` with `fork=0.5, conc=2` yields finite `5e307`, half-open CDF skips zero-mass bins, and negative workloads are rejected.
   - `M6-5`: Verify paired comparison `compare_stage1_selectors_paired` evaluates wall-clock & cell-count objectives on identical Monte Carlo draws (identical choices when costs are proportional to cells!).
   - `M6-6`: Verify wave-occupancy pricing (`predict_wave_sequence_wall_ms` gives 1-cell wave `>= 1` full cell slot even at `concurrency=100`).
   - `M6-7`: Verify optional intact 3-variant `family_block` resampling preserves homogeneous dev families cleanly.

## Part B — Adversarially Audit Milestone 7 (`gateaudit/runner.py` + `tests/test_runner.py`)
1. **AppWorld Test-Split Blinding & Compliance:**
   - Can `run_sealed_cohort_policy` or `write_sealed_ledger_jsonl` leak per-task outcomes, task IDs, instructions, or trajectories on protected splits (`test_normal`, `test_challenge`)? What about `oracle_correct_vs_cohort_winner` or `winner_cohort_tgc` — are those permissible aggregate cohort statistics or could they violate blind test rules if inspected during tuning?
   - What if `tasks` passed to `run_sealed_cohort_policy` contains mixed splits or duplicate tasks or invalid `regime` / `policy_arm` / `audit_seed_provider`?
2. **Timing, Post-P1 Cache State & Commit-Before-Audit Provenance:**
   - Audit `run_sealed_cohort_policy` Stage-0 `expected_post_p1_residency`: line 292 currently hardcodes `min(1.0, max(pre_cache.estimated_task_residency, 0.5))` — **CHECK THAT!** Should expected post-P1 residency come from the frozen dev calibration / model rather than a hardcoded `0.5`?!
   - Audit `total_critical_path_ms` vs. `SimulatedServingBackend` simulated timings vs. real wall timings (mixing real `perf_counter()` selector ms with simulated ms on `SimulatedServingBackend`!).
   - Audit `run_same_matrix_residency_intervention`: check whether `SimulatedServingBackend` mutating private `_post_p1_res` is fragile / non-generic for a real `CohortExecutionBackend`, whether `warm_residency` / `cold_residency` are validated, whether `invariance_verified` checks `early_certificate` / `used_completion` / `globally_determined` / `oracle_correct`, and whether Regime B utility matching or real `SGLang` backend contract hooks have any gaps!

## Required Output Format
1. **Part A Verdict (M3, M4, M5 & M6 Re-Audit):** `CLOSED` / `OPEN` for every item.
2. **Part B Execution Summary & Blocking Defects (M7):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 3, 4, 5, 6 & 7 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
