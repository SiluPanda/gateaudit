**Verdict: PASS WITH MINOR FIXES**

No P0 is left open in the diff. Two P1 issues are new, introduced by the evaluation rewrite. Both are small, local fixes, but they need to land before the `_v2` caches are regenerated, because those numbers will be quoted. I reviewed the diff only and did not run anything, so the items in the last section still need confirming.

### P0 / P1 status checklist

| ID | Status | Notes |
|---|---|---|
| P0-1 P1 container setup | ✅ Closed in wiring | `p1_proxy_ms_per_task = cold + compute` is charged on all N tasks. Post-P1 arms use `res=1.0`; `row_poll` and `full_forked_no_proxy` use `0.0`, and Stage 0 also starts at `initial_residency=0.0`. One caveat: the pricer's setup semantics aren't in the diff (see V1). |
| P0-2 Measured P1 compute | ⚠️ Closed for P1 itself | MBPP+ and SWE-bench P1 are now derived from each calibration fold. But SWE-bench continuation pricing is now inconsistent with this (new P1-A below). |
| P0-3 `complete_full` bills only unknown cells | ✅ Closed | `post_p1_complete_full_cost_exact` bills only H=0 cells (HC) and only S_hat=1 cells (OC). It is used identically in Stage 0, Stage 1 and the evaluator, and Stage 1's totals use `full_c/full_t/full_w`. |
| P0-4 Cache keys | ✅ Closed | All 7 sections are `_v2`. |
| P0-5 Envelope checks on both splits | ✅ Closed | Fail-closed checks run on cal and eval before fitting, and again in `fit_transition_model_from_dev`. |
| P1-1 Residency alignment | ✅ | Same `post_p1_res` is used in `cm`, Stage 0, Stage 1 and evaluation. |
| P1-2 Selector time | ✅ | Modeled selector time is `0.0`; CPU time is reported separately. |
| P1-3 `n_inner_select == n_stage1_mc` | ✅ | |
| P1-4 OC post-hoc assertion | ✅ | Covers both the i.i.d. and family paths. |
| P1-6 Same pricer | ✅ | Paired `au_seed`, so prospective and fixed arms see the same realizations. |
| P1-7 Multi-split, CIs, regret | ⚠️ Partly closed | Implemented, but the CIs are too narrow and "disjoint folds" is mislabeled (new P1-B). |
| P1-9 Tests | ✅ Present | Golden SHA is pinned; I take the HEAD match on trust. |
| P2 items | ✅ | Exact rational draws, exact `delta`, upfront validation. |
| P1-5, P1-8, P1-10 | ❓ Can't verify | Your fix summary doesn't describe them, and I can't map them to anything in the diff. |

### Remaining P1 issues

**P1-A: SWE-bench prospective cost model double-bills the prefix of continued cells.**
- In `fresh_p1_step40`, P1 is charged `K/L × cost` for every unhalted cell. Each continued cell is then charged a full uniform `m_ms`, so the first 40 steps are billed twice.
- `run_swebench_k_sweep` in the same file bills continuation correctly, as `max(0, full − p1)`. The two analyses disagree.
- A dollar share is also used as a wall-clock share, mixed with a uniform nominal `m_ms`. That is wrong in either direction, because unhalted cells are systematically the long, expensive ones.
- The headline claim that Stage 0 refuses fresh Step-40 P1 could be an artifact of this.
- **Fix:** per calibration fold, set the continuation cost from the measured remaining cost of unhalted cells, `mean((1−K/L)·cost)`. Price the no-proxy arm from the mean full cost, scaled consistently. If `ServingCostModel` can't hold separate continuation and full costs, say so as a stated limitation of the result.

**P1-B: The 95% CIs are too narrow, and the folds aren't disjoint from each other.**
- `paired_regret_vs_best_fixed_s` pools 5 splits × 10 seeds as 50 independent trials. The seeds only vary the selector and audit RNG over the same eval data, so between-split variance is missing.
- The SWE-bench calibration sets `[0:4], [2:6], …` overlap across folds. So do the MBPP+ 30% windows (step ≈ 17.5% of N). Cal and eval are disjoint *within* each split, but the splits are not mutually disjoint.
- **Fix:** compute the CI over the 5 per-split mean differences (t with 4 df) or use a cluster bootstrap, and report regret per split. Relabel the folds as "rotating, within-split-disjoint". Also add `assert len(uniq_repos) == 12`.

### Needs confirming (blocking only if it fails)

- **V1:** Check that `predict_wave_sequence_wall_exact` treats per-opened-task setup with the same concurrency as P1's serial `N × cold_ms`. Pin it with an invariant test: with `m=barrier=p1_compute=0`, P1 plus an all-unknown post-P1 full run should equal `full_forked_no_proxy`. A second test should check that `post_p1_complete_full_cost_exact` on an all-unknown HC matrix matches `predict_full_forked_wall_exact`. Right now the global fork discount applies whenever any task forks, so these may not match.
- **V2:** Check that `Fr` is imported in `run_external_benchmarks.py`. It's evaluated as a default argument when the module loads, so a missing import crashes the script at import. Also check that `hm`, `cheap` and `directional_mode` exist in `_run_one_seed_cert_worker`'s scope for the new `pp_lucb_env` arm.
- **V3:** Check whether MBPP+ `oc_causal_violations` is 0 on the matrices actually passed in. If it isn't, the new fail-closed checks will crash the run. Also check whether `plus_ms` includes base-test time; if it does, continuation double-bills it.
- **V4:** There's no test-run output here. Please provide `pytest tests/test_selector.py` output and one import or smoke run of the script.

### P2 (non-blocking)

- "Zero hard-coded latency constants" overstates it: wave barrier `0.025·m`, fork discount `0.85`/`0.82`, concurrency `8` and SWE-bench `m_ms_nom` are all still fixed.
- Stage 0 can't choose `row_poll`, so any regime where `row_poll` is the best fixed arm has built-in regret.
- The Theorem 2 evaluation now bypasses `run_sealed_cohort_policy`; the paper should say it calls the selector API directly.
- Picking the best fixed arm after the fact makes the regret figure conservative. That's fine, but say so.
