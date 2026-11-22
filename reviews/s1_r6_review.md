**S1-R6: 35 tests passed. The R5 chained-compaction failure is fixed, but M6 is not ready for prospective routing.** Stage 0 does not read the held-out full matrix. It nevertheless prices a policy that can choose an arm *after seeing each simulated full outcome*. In a one-task example, that reverses the decision: the selector buys P1 even though direct full execution is cheaper than the best policy that could actually be used.

## 1. Part A Verdict — M3, M4 & M5 re-audit

| Item | Verdict | Verification |
|---|---|---|
| **M3-2 — quarantine and lease release** | **OPEN, narrowed to liveness** | The original stranded-lease defect is fixed: recovery paths release in `finally`, and failed replacements are quarantined. But `appworld_pool.py:1201–1203, 1300–1302, 1334–1336` treats **all slots permanently quarantined** like temporary contention. With pending work and no in-flight request, the dispatcher keeps polling. Propagate closed/all-quarantined states instead of retrying. This is a source finding; no hang was induced. |
| **M3-4 — real output isolation** | **CLOSED for the reported collision** | Both real constructors now use `f"{work_root.name}__{experiment_name}"` (`appworld_pool.py:742–744, 838–840`). A backend double verified this in batch and interactive mode. The qualifier matters because upstream derives outputs from the shared `APPWORLD_ROOT`. [AppWorld path configuration](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/common/path_store.py) |
| **M3-7 — failed grading time** | **OPEN for interactive runs** | Batch grading now records elapsed time in `finally` for both backends at **732–736, 757–761**. Interactive grading at **920–945** still returns `eval_tgc_ms=None` after an evaluator exception. A controlled grader error confirmed the difference. Measure and retain elapsed time there too. |
| **M4-1 — Qwen rendering and HF adapter** | **OPEN for manual-renderer fidelity; adapter fix closed** | The R5 historical-turn fixture now matches, and the adapter passes `return_dict=False` and accepts a mapping containing `input_ids`. But for `user Q → assistant "<think>r</think>A" → tool O`, the manual renderer at `harnesses.py:100–102` copies the current assistant content rather than applying reference reasoning/newline normalization. I compared both fixtures against the [pinned Qwen template](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer_config.json). Use the HF adapter for scored runs; label the manual renderer as a test approximation. |
| **M4-2 — lost compaction turns** | **CLOSED** | The bounded-input witness now sends `(1,)`, records `(1,)`, and retains turn 2. `harnesses.py:591, 621, 629–637` advances by `actual_compacted`. The separate production assumption that summarizer framing fits its token budget should still be checked at the serving boundary. |
| **M4-3 — C2 compression** | **CLOSED** | Each proposed replacement is accepted only if the complete rendered prompt shrinks (`harnesses.py:539–558`). On the R5 pinned-tokenizer witness, C0 and C2 are now both **73 tokens**; C2 correctly declines the mask that formerly produced 74. |
| **M4-7 — terminal censoring** | **CLOSED** | The max-steps-1 versus max-steps-2 witness now gives `terminal_censoring` at step 2. Terminal state and reason precede token comparison at **730–745**. |
| **M5-1 / M5-2 — builder transfer and double billing** | **CLOSED / CLOSED** | The exact R5 chained-summary witness now gives **TGC 1 independently and TGC 1 forked**, with verdict `equivalent`. Each mode made **3 physical summarizer calls and reported 3**: one for the short arm, two for the long arm. Replay advances the world, not the already-advanced builders (`forking.py:311–345, 480–497`). |
| **Recursive subgroup sharing** | **CLOSED** | The three-arm, eight-step fixture made **12 forked versus 24 independent calls**: four shared by all three, four for the first arm, four shared by the remaining two. It reports eight shared generations and eight shared tool turns. This is correctly labeled **sequential replay**, not a parallel latency measurement. |
| **M5-3 — equivalence verdict** | **OPEN at the public evidence boundary** | For normal runner-produced summaries, mode, roster, final answer, TGC, collateral, step counts, errors, digest scope and logical compaction checks work; matching timeouts give `inconclusive`. But two public summaries with empty rosters, empty fingerprints and no traces return **`equivalent`** because the comparison loop is empty (`forking.py:657–671, 725–730`). Require a valid nonempty commitment and at least two distinct, evidenced arms. Cost savings also need ledger reconciliation independent of semantic equivalence. |
| **M5-4 — replay failure accounting** | **OPEN, narrowed** | Issued/completed/verified are separate and normal replay returns measured time. In a changed-observation probe, the trace correctly said `replay_mismatch` with **1/1/0**, but its embedded evaluation still said **`status="ok", tgc_pass=1`**, and `tool_outputs` contained the *expected* observation. A recoverable errored step also counts as replay-completed even when the world reports zero successful steps. Invalidate the branch score on mismatch, retain expected and actual observations, define completion consistently, and finalize elapsed time in `finally` if the session raises (`forking.py:312–325, 396–431`). |
| **M5-5 — run-plan commitment** | **CLOSED** | Both entry points snapshot the roster and summarizer map before inference and commit the ordered harness configs (`forking.py:218–245, 511–513, 574–576`). |
| **M5 polish** | **Hash and shared counters CLOSED; generation cap OPEN** | The hash supports IDs above `2**32`, and shared generations are distinct from tool turns. At `forking.py:138–150`, the mock clips only the **receipt**: a cap of 1 still returns all 400 characters and an executable action while reporting one completion token. Reject over-limit output or derive text and action from the retained completion. |

## 2. Part B Execution Summary & Blocking Defects — M6

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**35 passed in 2.01 s**, including all three selector tests. The checkout was OS-write-protected; pytest and SQLite had writable system temp space. Additional checks used in-memory enumeration, fitted models, controlled clocks, and local workers. No source files were modified. No live AppWorld or GPU latency measurement is claimed.

### M6-1. Stage 0 uses the wrong expectation and can choose the wrong route

**`gateaudit/selector.py:363–374`.** Let \(C\) be the observed cheap matrix and \(L_a\) the cost of arm \(a\), including randomness in the unknown full matrix and audit order. The implementation estimates **\(E[\min_a L_a]\)**. Even an ideal blind Stage 1 can achieve only **\(E_C[\min_a E[L_a\mid C]]\)**. The former is a lower bound, not a prediction of the latter. Increasing only the outer `n_mc` does not fix it.

**Minimal reproducer using the public fitter:**

```python
tm = fit_transition_model_from_dev(
    [(0, 0)] * 40,
    [(0, 0), (0, 1)] * 20,
)
model = ProspectiveSelectorModel(tm, ServingCostModel(150, 0, 0, 1000, 0, .75))
d = select_stage0_pre_proxy(
    1, 2, (0, 1), model, 0, 0, b_cells=2, n_mc=100, selector_seed=0
)
```

| Cost under this fitted model | Milliseconds |
|---|---:|
| Direct full, no P1 | **1,500.00** |
| P1 + expected minimum *realized* arm cost | **1,402.01** |
| P1 + best *conditional-mean* arm cost | **1,647.92** |
| Public Stage 0 estimate, seed 0, before measured selector overhead | **1,410.00** |

I enumerated all four cheap patterns and four full patterns using the production audit engines. Stage 0 returned **`acquire_p1_proxy`**. Direct full beats even the ideal blind P1 policy, **before** charging future Stage 1 computation. This is simulated perfect-information bias, **not** evidence that held-out outcomes were accessed.

**Fix:** For each outer cheap matrix, use inner simulations to choose an arm using the deployed Stage 1 budget and tie rule. Evaluate **that chosen arm** on independent full-matrix/audit-order draws, then average. Using the same finite inner draws for both selection and valuation retains selection optimism.

### M6-2. Stage 0 charges common work to only one route and omits future selector work

**`selector.py:344, 360–374, 405, 428–437`.** With one task, cold setup `100`, initial residency `0`, post-P1 residency `.5`, P1 cost `25`, and all other costs zero, the continuation costs are **100 direct versus 75 via P1**. Holding simulations fixed and changing only the measured Stage 0 duration from 0 to 30 ms changes the returned action from P1 to direct: the code compares **100 versus 105**. The 30 ms has already been spent on either route. Conversely, the actual future Stage 1 selection cost is absent from the P1 forecast.

**Fix:** Compare future costs from the same decision point. Add Stage 0 elapsed time to **both** end-to-end reports, or cancel it in the choice. Include calibrated future Stage 1 selection latency only on the P1 path. A separate always-full benchmark that never calls a selector is a valid baseline, but not the direct continuation after Stage 0 has run. `perf_counter` measures elapsed time, not CPU time.

**What passed:** direct full uses `initial_residency`; all post-P1 alternatives use the supplied post-P1 residency. Stage 1 adds `sunk_p1_ms` and its own elapsed time equally in its end-to-end report, without letting sunk cost change the arm choice.

### M6-3. The fitted transition law is mutable without changing its fingerprint

**`selector.py:105–139, 207–239`.** After fitting, this succeeds:

```python
fp = tm.dev_fingerprint_sha256
tm.transitions[(0, 0)] = (((2, -1), 1.0),)
tm.sample_full_matrix(((0, 0),), random.Random(0))  # ((2, -1),)
assert tm.dev_fingerprint_sha256 == fp
```

The dataclass is frozen, but its dictionary is not. Direct construction also has no distribution validation. Direct sampling accepts `(False, 0.0)` as a key equal to `(0, 0)` and accepts an empty matrix. In contrast, normal fitted models at **M=2, 4, 8** sampled binary outcomes, **M=9** was rejected, and reused mutable dev-row buffers were copied correctly.

**Fix:** Validate the complete cheap-pattern support, strict bitvector widths/types, finite nonnegative probabilities and positive normalized mass. Copy before wrapping the table in `MappingProxyType`; freeze nested values and decision mappings as well. Validate sampling inputs. Bind the effective model version and calibration manifest to the fingerprint. The selector signatures exclude held-out full outcomes, but a parameter named `dev_full` alone does not verify split provenance or row alignment.

### M6-4. Valid finite inputs can produce division by zero, infinity, and NaN

**`selector.py:79–102, 181–185, 208–224, 371–374`.**

- `fit_transition_model_from_dev([[0,0]], [[1,1]], prior_strength=5e-324)` raises **`ZeroDivisionError`**. For an unseen cheap pattern, `alpha * prior_uv` can underflow for every target.
- `ServingCostModel(0,0,0,1e308,0,.5,2).predict_full_forked_wall_ms(1,2,2,0)` returns **`inf`** although the result is **`5e307`**. The public selector subsequently returned a route with **`predicted_relative_saving=nan`**.
- The public audit-cost helper accepts negative workloads and can return negative latency.

**Fix:** For an unseen pattern, use its normalized prior directly. For a seen pattern, combine normalized empirical and prior distributions using stable mixture weights. Check resulting mass and use a half-open CDF (`u < cumulative`) that skips zero-mass bins. Scale cost factors before overflowing products, validate nonnegative finite workloads and results, and refuse a nonfinite route comparison. Ordinary floating-point normalization was close to one, not literally exact.

### M6-5. Different integer seeds do not enforce selection/audit independence

**`selector.py:295–301, 397–424, 453–482`.** Stage 1 accepts `selector_seed=-7, downstream_audit_seed=7`, yet `random.Random(-7).getstate() == random.Random(7).getstate()`. More generally, even unequal positive seed values do not establish independent generation. The downstream seed is optional.

The cell-count comparator has a separate pairing problem: its default seed is `9003`, versus `9002` for the time selector. With cheap `[(0,0),(0,1)]`, complementary dev full rows, `n_mc=1`, and **only marginal cell cost nonzero**, the time selector chose `lazy_row` and the cell-only selector chose `atomic_cell`. With the same simulations they agreed, as they must for proportional objectives.

**Fix:** Commit the selector decision before independently drawing the actual audit seed; record seed provenance and keep simulation streams separate from execution. For the *comparison between selectors*, do the opposite: compute one paired set of simulated metrics and apply both objectives to it. No violation of the certified engine’s risk bound was demonstrated; the defect is the claimed independence guarantee and the potentially confounded comparison.

### M6-6. The physical cost model needs a feasible wave schedule

**`selector.py:79–102, 309–322`.** The two `complete_full` paths consistently use `ceil(N*M/b_cells)` and apply the fork discount only to rollout work. Row and atomic costs use actual simulated audit wave counts. But full’s wave count is an assumed packed-cell schedule, not an observed fork schedule, and every audit receives the full concurrency factor regardless of wave occupancy. For example, a single 100 ms cell in a one-cell wave is priced at **1 ms** with `batch_concurrency_factor=100`.

**Fix:** Retain simulated wave sizes and price them against available workers and measured batch latency. Price full using the actual full-task scheduling rule, including private-world resets and replay where applicable. If the current affine formula is retained as a fitted heuristic, validate it on held-out schedules and do not present its barrier counts or speedup as measured wall time.

### M6-7. Within-task joint calibration does not preserve three-variant family dependence

**`selector.py:121–155, 165–175, 198–229`.** Candidate bits within a row are sampled jointly, which is appropriate. Rows themselves are independent. Consider two dev families of three variants each, all with cheap `(0,0)`; one family has three full `(0,0)` rows and the other three `(1,1)` rows. Both observed families are internally homogeneous. Under the default fitted conditional law, a synthetic triple has **83.0% probability of containing different outcomes**.

**Fix:** Carry family and variant identifiers through calibration. Use family-block resampling or a shrunk family-level conditional model, and validate routing regret on held-out **families**. Alternatively, explicitly restrict the forecast to an IID-row approximation and report sensitivity to family correlation. This affects cost and regret forecasts; it does not by itself invalidate an audit on a fixed realized matrix.

## 3. Non-blocking improvements / polish

- Report Monte Carlo uncertainty on **arm-cost differences**, especially near the 2% Stage 0 threshold. Distinguish model uncertainty, simulation error, and measured selector overhead.
- Document the flip prior: `(flips + 0.5)/(n + 2)` is asymmetric shrinkage toward **0.25**, not ordinary Laplace smoothing. At `M=8`, the cheap-pattern prior also contributes 64 pseudo-observations—more than the 57-task dev split.
- **Edge controls passed:** `N=1`, all-zero cheap input, and zero-cost models terminate. Exact cost ties choose direct full at Stage 0 and `complete_full` at Stage 1. Invalid `delta`, `eta`, `n_mc`, boolean seeds, and `b_cells<M` were rejected. The last restriction is appropriate while all three arms, including row execution, are mandatory candidates.
- Record the model fingerprint, cost coefficients, both residencies, and simulation configuration in each decision so a reported route can be reconstructed.

## 4. Readiness verdicts

| Milestone | Verdict | Score | Release decision |
|---|---|---:|---|
| **M3 — worker pool** | **FAIL** | **8/10** | Real output namespacing is repaired. Close the all-quarantined no-progress path and preserve failed interactive grading cost before scored deployment. |
| **M4 — harnesses** | **PASS WITH FIXES** | **8/10** | The data-loss, masking, adapter, and censoring regressions are repaired. Use the authoritative pinned adapter for production; the manual renderer is not fully reference-faithful. |
| **M5 — trajectory forking** | **FAIL** | **8/10** | Successful deterministic forks now reproduce TGC and physical summary counts. A failed replay must not expose an apparently usable binary score, and empty evidence must not certify equivalence. |
| **M6 — prospective selector** | **FAIL** | **5/10** | The decisive blocker is the **1,500 ms direct versus 1,647.92 ms best blind P1** case routed to P1. Fix the estimand, accounting, model commitment, and randomness contract before reporting prospective savings. |