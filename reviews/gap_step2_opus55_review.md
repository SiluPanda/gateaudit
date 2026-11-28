# GateAudit Step 2 review: Theorem 2 causal envelopes in the prospective selector

## Verdict: **BLOCKED**

The causal-envelope plumbing in `selector.py` is mostly correct, and `two_sided` appears to be bit-for-bit preserved. The blockers are elsewhere:

- The held-out evaluation in `_eval_theorem2_prospective_suite` prices P1 in a way that strongly favours the P1 arms.
- The `complete_full` arm is overpriced once P1 is sunk.
- A stale cache key can silently report the old Theorem 1 results as Theorem 2 results.

Line numbers below are new-file lines worked out from the hunk headers. Where I couldn't pin a line, I cite the function and snippet.

---

## P0: critical, must fix

**P0-1. P1 cost ignores container setup and stays fixed while p/m changes.**
- Where: `_eval_theorem2_prospective_suite` (`p1_total_ms = N_eval * p1_ms_per_task`) and `select_stage0_pre_proxy` L1845 (`p1_exact = N * p1_proxy_ms_per_task`).
- The problem: P1 touches **all N tasks**. On SWE-bench that means running 4 agents for 35 steps in Docker. On MBPP it means running base tests in a sandbox. Either way, every task needs a cold setup `p`.
- Yet P1 is billed at a flat 1200 ms (SWE) or 40 ms (MBPP) per task in every regime. At p/m = 8 (p = 80 s), `fixed_row_poll` and `fixed_full_no_proxy` pay 80 s per opened task, while P1 opens all N tasks for 1.2 s each.
- After that, `cache_residency=0.0` makes the certified arms pay `p` again. So setup is billed zero times inside P1, then once afterwards. That is inconsistent, and the high-p/m conclusions cannot be trusted.
- Fix: price P1 as `N·(cold_task_setup_ms + p1_compute_per_task)`, or an explicit forked P1 wave through the same `ServingCostModel`. Set post-P1 residency to match how that P1 was modelled.

**P0-2. The SWE P1 price contradicts the K-sweep in the same diff.**
- Halted cells (`calls ≤ 35`) are **complete trajectories plus a full test-harness evaluation**. That evaluation is needed to read `cheap = resolved`.
- So P1 contains up to `halted_pct` of all N·M full cells, plus 35/L of each unhalted cell. Billing that at 1200 ms per task (about 0.03 of one cell per agent) is not credible when `m_ms = 10000`.
- `run_swebench_k_sweep` itself reports `p1_linear_share_pct`. The wall-clock P1 should be derived the same way, e.g. `Σ_c [hm·m + (1−hm)·min(K,calls)/calls·m]`, divided by concurrency.
- Likewise, continuation cells under HC should be billed `m·(1 − K/calls)` if you assume warm resume, or `m + p` if you don't. Billing a full `m` on top of a nearly free P1 is neither.
- MBPP has the same issue: `mbpp["base_ms_matrix"]` and `mbpp["plus_ms_matrix"]` exist but are ignored in favour of hard-coded 40 ms and 1000 ms.

**P0-3. `complete_full` after P1 bills cells whose values are already known.**
- Where: `_simulate_stage1_draws` L≈1676 (`predict_full_forked_wall_exact(N, M, …)`) and `_run_and_price("complete_full")` (`predict_full_forked_wall_ms(N_eval, M, …)`).
- Under HC, every cell with H=1 is already exact. Under OC, every cell with S_hat=0 is already exactly 0. `lazy_row` and `atomic_cell` never pay for those cells, but `complete_full` pays for all N·M.
- Effects:
  - Stage 1 is systematically biased against `complete_full`.
  - That bias carries into Stage 0's valuation of the P1 branch.
  - The reported advantage of the paper's own arms is inflated.
- Fix: post-P1, `complete_full` should be a single forked wave over the unknown set only (`H=0` for HC, `S_hat=1` for OC), restricted to tasks that have at least one unknown cell. Price it with the same exact pricer.

**P0-4. Stale cache key.**
- `_cached_section(cache_dir, "swe_prospective_selector_m4", …)` keeps the old name, but the semantics changed: it used to be `two_sided` through `run_sealed_cohort_policy`, and is now `under_halting` through a custom harness.
- Any existing cache file will be loaded and reported as Theorem 2a results.
- The same applies to cached sections whose arm sets grew (`wor_cs_lucb`, `pp_lucb`, `pp_lucb_env`).
- Fix: bump the keys (e.g. `swe_prospective_selector_t2hc_m4_v2`), or hash code and parameters into the key. This doesn't apply only if `cache_dir` is guaranteed fresh for each run.

**P0-5. The MBPP calibration will crash if the split contains a causal violation.**
- `mbpp["oc_causal_violations"]` is reported, which means violations exist or are at least possible.
- `fit_transition_model_from_dev(..., "over_necessary")` (L≈1312) fails closed on *any* violation in `base_all[:n_cal]`, so the whole MBPP section aborts.
- Violations in the eval split are worse: `run_*_overapprox` never queries cells with S_hat=0, so it silently gives a wrong certificate.
- Fix: explicitly filter or report violating tasks in **both** splits before fitting. State this in the paper. Also assert that the eval split has zero violations, or report the error rate that results.

---

## P1: important fairness, modelling and edge-case fixes

1. **Residency mismatch between Stage 0 and execution.**
   - Stage 0 values the P1 branch with `cost_model.expected_post_p1_residency`, which is the default because the suite's `ServingCostModel` doesn't set it.
   - Execution and Stage 1 use `0.0`.
   - Fix: pass `expected_post_p1_residency=0.0` to `select_stage0_pre_proxy`, or set the field on `cm`.

2. **Stage 1 overhead is valued one way and billed another.**
   - Stage 0 adds `cost_model.expected_stage1_selector_ms` (L≈1846, default, never calibrated).
   - The prospective arm is then billed the real `d1.selector_elapsed_ms` from `perf_counter`.
   - Fix: calibrate the expected value from a dev-split Stage 1 run, or bill a modelled value consistently. Report raw selector milliseconds separately: host wall-clock is machine-dependent, and on MBPP (m = 1 s) it may be the dominant term.

3. **Stage 0 simulates a different Stage 1 than the one deployed.**
   - The suite uses `n_inner_select=8` but deploys Stage 1 with `n_mc=16`.
   - The inner valuation is therefore unbiased for the wrong policy: a noisier one, which makes the P1 branch look worse.
   - Fix: set `n_inner_select == n_mc` for Stage 1.

4. **Possible fallback to an out-of-envelope target.**
   - OC and HC transition rows now keep zero-mass targets (L≈600–607, `require_all_positive=False`). For OC, the last pattern `(1,…,1)` is out of envelope for every `u ≠ 1^M`.
   - If `_draw_from_dist` falls back to the last bin when float CDF rounding leaves a gap (`u ≥ acc_final`), it returns a violating S*. The "100% compliant" claim then rests on an unverified implementation detail.
   - Fix: drop zero-mass targets from the frozen distributions (v3 hashes are new anyway), or fall back to the last *positive* bin. Add a cheap post-hoc envelope assert to `sample_full_matrix` for OC. **This becomes P0 if that fallback exists.**

5. **The Theorem 2 path bypasses the production pipeline.**
   - `runner.run_sealed_cohort_policy` / `SimulatedServingBackend` are no longer exercised. Neither passes `halted_mask`, so an `under_halting` model would fail closed there.
   - The benchmark now measures an ad-hoc harness, not the sealed-cohort system.
   - Fix: integrate `halted_mask` into the runner, or narrow the paper's claim.

6. **Pricing paths differ between evaluation and selection.**
   - `_run_and_price` uses `predict_wave_sequence_wall_ms(..., paid_tasks=len(opened))`.
   - The selector uses `predict_wave_sequence_wall_exact(..., opened_task_indices=…)`.
   - Fix: use the exact pricer, with indices, in evaluation too, so selector and evaluator are the same function.

7. **Statistics in the prospective suite.**
   - The 50 trials vary only selector and engine seeds over a single fixed, alphabetical repo split.
   - About 4 of 12 repos go to calibration, and Django alone is 231 tasks, so calibration is roughly 58% of *tasks*, not 30%.
   - Fix: report paired CIs, report regret against the best fixed arm per regime, and repeat over several repo splits (and random MBPP splits). Correct the "30% → 70%" wording to say it is a split by repo count.

8. **`use_family_blocks` gating (L≈1838).**
   - The flag raises on the raw value, whereas `two_sided` silently degrades when there are no dev blocks.
   - Fix: gate on effective family mode, or raise only if `dev_family_blocks` is non-empty. Confirm the default is `False`, since the suite and the test call Stage 0 without the flag.

9. **Missing tests.**
   - **Pinned golden hex** for `two_sided` `canonical_law_sha256` and `dev_fingerprint_sha256`. Byte-compatibility is currently asserted, not tested.
   - Constructor rejection of out-of-envelope positive mass and in-envelope zero mass.
   - OC with family blocks and the runtime kernel: compliance of samples.
   - `use_family_blocks=True` with HC raising.
   - `halted_mask` passed in `two_sided` mode raising.
   - `family_ids` with HC in Stage 1 raising.
   - HC Stage 0 *accepting* P1 (only rejection is tested).
   - Permutation invariance of same-seed `sample_full_matrix` output, not just the hash.

10. **Unchecked names in `_run_one_seed_cert_worker` and the summary printer.**
    - The new code uses `directional_mode` and `hm`, which aren't defined anywhere in the diff.
    - The summary print reads `arms_out['pp_lucb']` / `['wor_cs_lucb']`; the aggregator's arm list must include them, or this raises `KeyError`.

---

## P2: optional polish

- **Float Bernoulli (L≈1013).** The fallback uses `rng.random() < unhalted_pass_probs[c]`, and `sample_cheap_and_halted_matrix` uses float thresholds. Elsewhere the module uses `_draw_exact_bernoulli`; this is inconsistent. Also, `p0+p1` can round so that the `p2` bin becomes unreachable for `p2 ≈ 2^-53`.
- **`tri_state_marginals` tolerance (L≈816).** It accepts sums within 1e-6 and silently renormalizes. Require exact or near-unit sums, or document that inputs are renormalized.
- **Runtime arguments ignored in HC.** The HC branch of `sample_full_matrix` ignores `per_task_cold_setup_ms` and `per_task_post_p1_residency` without validating their lengths.
- **Version labels.** `model_version` stays `"cond_bit_v3"` while the fingerprint becomes `cond_bit_v4`. Bump it, or bind the mode in the label.
- **Unused objects in the HC law.** Under HC, `transitions` and `cheap_pattern_probs` are bound into the law hash but never used for sampling (they pool halted-0 with unhalted cells). Document this, or exclude them from v3.
- **Inconsistent K.** The summary key `step40_halting_cpps_hc` uses K=40, while the selector and K-sweep defaults use 35.
- **Exact deltas.** Use `Fr(1,20)` instead of float `0.05` for `delta`, so selector simulations and evaluation engines see the identical rational.
- **Serializers.** Check that any to/from-dict serializers carry `proxy_mode`, `dev_halting_rows`, `unhalted_pass_probs` and `tri_state_marginals`. Round-trips currently fail closed, but only by accident.
- **Stray import.** Remove the now-unused `TaskDescriptor` import.

---

**Confirmed correct (no action needed):**
- Calibration fail-closed checks for both envelopes.
- Halting invariance in both HC samplers.
- Calibration-row sorting, which gives permutation-invariant `canonical_law_sha256` and RNG replay.
- The `two_sided` arithmetic is unchanged: `p_pri` is never 0, and the `require_all_positive` flags are equivalent.
- Hashes are v2/v3 split; `two_sided` keeps the v2 bytes.
- Stage 0's select/eval split has no selection optimism and is linear, so there is no Jensen term.
- Zero held-out labels enter fitting or either selector stage.
- Paired audit seeds across arms.
