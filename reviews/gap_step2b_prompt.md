You are Claude Opus 5.5 conducting **Re-Review #2b** of GateAudit Step 2 (Theorem 2 causal envelopes in `ProspectiveSelectorModel` and the disjoint held-out prospective benchmarks) after every P0 and P1 finding from Review #2 (`BLOCKED`) has been addressed.

Summary of fixes applied since Review #2:
- **P0-1 (P1 container setup consistency):** P1 now explicitly pays `cold_task_setup_ms + p1_compute_ms_per_task` on ALL $N$ tasks (`cold_task_setup_ms = 0.5 * p_ms`, `private_reset_ms = 0.5 * p_ms`), warming task cache residency to `expected_post_p1_residency = 1.0`. Post-P1 audits pay `private_reset_ms` per opened task; proxy-free arms (`full_forked_no_proxy`, `row_poll`) start cold (`initial_residency = 0.0`) and pay `cold + reset = p_ms` per opened task.
- **P0-2 (Real measured P1 compute):**
  - `MBPP+` derives `m_ms` and `p1_compute_ms_per_task` directly from each calibration fold's measured `plus_ms_matrix` and `base_ms_matrix` (zero hard-coded latency constants!).
  - `SWE-bench` aligns to `K = 40` (matching Table 2!) and derives `fresh_p1_step40` compute directly from each calibration fold's measured `K=40` linear cost share (`cal_p1_usd / cal_full_usd`), alongside a separate `prelogged_p1_step40` (`p1_compute = 0`, paying cold container setup once) scenario.
- **P0-3 (Post-P1 `complete_full` bills ONLY unknown cells):** Added `post_p1_complete_full_cost_exact(...)` in `gateaudit/selector.py` used identically by `_simulate_stage1_draws`, `select_stage0_pre_proxy`, and `_run_and_price_exact` — billing ONLY `H == 0` cells under `under_halting` and ONLY `S_hat == 1` cells under `over_necessary`.
- **P0-4 (Cache keys bumped):** All 7 section cache keys bumped to `_v2`.
- **P0-5 (Explicit causal violation checks in both splits):** `_eval_theorem2_prospective_multisplit` explicitly checks and enforces zero envelope violations on BOTH `cal` and `eval` splits before fitting/evaluating.
- **P1-1..P1-10 + P2:**
  - `expected_post_p1_residency = 1.0` aligned identically across `cm`, Stage 0, Stage 1, and evaluation (P1-1).
  - `expected_stage1_selector_ms = 0.0` in modeled serving time, while raw host CPU selector latency `mean_selector_cpu_ms` is reported separately (P1-2).
  - `n_inner_select == n_stage1_mc == 16` aligned identically (P1-3).
  - Explicit post-hoc `over_necessary` envelope assertion in `sample_full_matrix` (P1-4).
  - Exact same `predict_wave_sequence_wall_exact(..., opened_task_indices=...)` pricer in selector and evaluator (P1-6).
  - 5 distinct disjoint repo folds on `SWE-bench` (4/12 repos rotating across the 12 repos) and 5 distinct disjoint 30%/70% task splits on `MBPP+`, reporting paired 95% CIs and regret vs. best fixed arm per regime (P1-7).
  - All 8 missing tests added to `tests/test_selector.py` including pinned golden SHA-256 hex verified byte-for-byte against `HEAD` (P1-9).
  - Exact rational `_draw_exact_bernoulli` & `_draw_weighted_index` used in `under_halting` sampling, runtime args validated upfront, exact `delta = Fr(1, 20)`, stray imports removed (P2).

**CRITICAL INSTRUCTION:** Do NOT call any tools, do NOT read files, do NOT run commands. The exact updated git diff (`git diff -U8`) is provided verbatim below. Please verify whether every P0 and P1 from Review #2 is closed and whether any new P0/P1 remains. Respond concisely with:
- **Verdict**: PASS / PASS WITH MINOR FIXES / BLOCKED
- **P0 / P1 status checklist**
- **Any remaining P0/P1 issues**
