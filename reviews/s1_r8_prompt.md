# Step-1 Adversarial Peer Review — Round S1-R8 (8 of 9)

You are conducting **Round S1-R8 (8 of 9)** of the `GateAudit` codebase audit inside `/Users/silupanda/.gemini/antigravity/scratch/gateaudit` (read-only inspection + test execution; do NOT modify repo files).

Since `S1-R7`, we fixed **ALL** remaining M3/M5 polish items, **ALL 5 remaining M6 findings (`M6-3..M6-7`)**, and **ALL 8 M7 findings (`M7-1..M7-8`)**, AND implemented **Milestone 8 (`gateaudit/analysis.py`, `tests/test_analysis.py`, `scripts/run_dry_e2e_pilot.py`, `scripts/launch_h100_pilot.sh`, `gateaudit/__init__.py`, `README.md`)**.

Please execute `.venv/bin/pytest -v`, `.venv/bin/python scripts/run_dry_e2e_pilot.py`, and `bash scripts/launch_h100_pilot.sh --dry-run` (plus your own adversarial Python probes) and deliver a brutal, evidence-backed audit in two parts:

## Part A — Verify Closure of Every S1-R7 Finding
1. **M3 & M5 polish:** Typed `PoolClosedError` / `PoolUnavailableError` / `PoolBusyError` (no string matching on error text), structured `receive_step_status=True` in `forking.py` (benign `"ERROR: ..."` tool output no longer miscounted as failed), and `ForkExecutionError.partial_receipt` preserving partial replay/LLM cost on escaping session exceptions.
2. **M6 (`M6-3..M6-7`):**
   - `M6-3`: Deeply frozen & validated `dev_family_blocks`, complete `{0,1}^M` target & cheap-pattern support enforced on direct construction.
   - `M6-4`: Scaled overflow-safe `_sample_se` (`1e200` marginal cost never raises `OverflowError`) and single-draw SE returns `None` (not `0.0`).
   - `M6-5`: Exact-`Fraction` pricing & ranking inside `ServingCostModel` & `compare_stage1_selectors_paired` (re-test your exact `marginal=0.1, b_cells=2, n_mc=5, seed=19` witness!).
   - `M6-6`: Unified exact wave-sequence pricer for `predict_full_forked_wall_ms` (re-test `N=3, M=2, b_cells=4, conc=3, marginal=100` -> `233.333... ms`!).
   - `M6-7`: Strict 3-variant intact families in fitting & `sample_cheap_matrix` (rejecting 2-row families and `N=4` truncation), actual family grouping committed into `dev_fingerprint_sha256`, and complete `ProspectiveSelectorModel.model_fingerprint_sha256` including `expected_post_p1_residency`.
3. **M7 (`M7-1..M7-8`):**
   - `M7-1`: Opaque `cohort_id` alias rejecting task/family IDs, `blind_release_mode` withholding protected per-cohort reference eval, exact-type subclass rejection, non-scalar utility rejection, explicit hardcoded allowlist serialization (zero `asdict()`).
   - `M7-2`: Full preflight validation before spending compute + immediate exact `(N, M)` materialization of P1 matrix (re-test your 1-row-of-3 short-P1 false-certificate witness!).
   - `M7-3`: `b_cells` passed to `run_full_forked_cohort` returning authenticated `FullExecutionReceipt` with verified `wave_sizes` (re-test 6-cells-in-1-wave capped at 2!), plus `eta` forwarded to polling arms.
   - `M7-4`: Hardcoded `0.5` floor removed; uses fingerprinted `model.cost_model.expected_post_p1_residency` (re-test your 3-task route-reversal witness!) and defaults `n_stage0_inner_select = n_stage1_mc`.
   - `M7-5`: Outer monotonic `controller_wall_ms`, strictly separated `timing_provenance` (`simulated_model` vs `measured_wall`), single-domain `total_critical_path_ms`, separate `reference_eval_wall_ms`, and per-run `begin_cohort_run` resetting `_opened_tasks` while preserving cache residency.
   - `M7-6`: Complete versioned execution manifest hashed into `route_commit_sha256` with public self-verification `verify_record_route_commit(rec)`, strict `type(seed) is int` without coercion, and `audit_seed_source`.
   - `M7-7`: Public `apply_residency_treatment` / `restore_residency_state` (zero private `_post_p1_res` mutation), meaningful `warm > cold` contrast check, and full-verdict + `outcome_digest_sha256` + batch-value invariance (re-test your `(1,0)->(0,0)` drifting utility witness!).
   - `M7-8`: Fail-closed `supported_regimes` backend capability gate + mandatory `RegimeBConfig` + `cache_counter_scope` telemetry field.

## Part B — Adversarial Deep Audit of Milestone 8 (`analysis.py`, `launch_h100_pilot.sh`, `run_dry_e2e_pilot.py`, `README.md`)
Actively try to construct mathematical, statistical, numerical, or compliance counterexamples against:
1. **`evaluate_policy_vs_best_fixed`:** Exact best-fixed estimand `min_a sum_g omega_g T_{g,a}`, simultaneous log-scale sup-t paired cohort-cluster bootstrap CI `[L_B, U_B]`, weighted bootstrap resampling behavior (including unequal weights, small `G=6`, extreme skew/outliers, tied competing arms, constant arms, and double-counting/overlap guards).
2. **`check_regime_b_utility_noninferiority`:** Paired bootstrap noninferiority test vs. `-Delta_util`, unequal weights, finite-sample behavior, boundary precision (e.g., `0.59 - 0.60`), invalid inputs.
3. **`evaluate_hypothesis_H` & `evaluate_hypothesis_X`:** Regret definition, CI on absolute regret diff vs. relative regret reduction, zero naive regret, prespecified sign enforcement, native vs. same-matrix vs. constructed separation (can a constructed or mispredicted crossover ever leak into Row 2?).
4. **`evaluate_decision_precedence`:** Exact 5-row disjoint & exhaustive precedence (`paper_spec_decaudit.md` §4.5) at `0.80 / 0.90 / 0.95` boundaries and every missing/NaN/inverted/inconsistent input.
5. **`scripts/launch_h100_pilot.sh` & `scripts/run_dry_e2e_pilot.py`:** Pinning, hard wall cap enforcement (check whether `timeout` or anything is missing/broken!), protected-split hold, shell injection/argument edge cases, and honesty of dry-run claims.

End with explicit **PASS / PASS WITH FIXES / FAIL** verdicts and `/10` scores for **M3, M5, M6, M7, and M8**, listing every remaining blocking defect with exact line references and minimal repros so we can close everything cleanly before the final blind zero-history Round `S1-R9`!
