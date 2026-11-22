**S1-R7: 38 tests passed, but M7 is not ready for scored runs.** The strongest counterexample is a three-task cohort for which the runner returned **`globally_determined=True` for the wrong cohort winner**. The certifier correctly solved the one-row problem it received; the runner failed to check that P1 had returned all three rows. I also reproduced a route reversal caused by the hardcoded post-P1 residency and a residency intervention that declared invariance despite winner utility changing from **1.0 to 0.0**.

## 1. Part A Verdict — M3, M4, M5 & M6 re-audit

| Item | Verdict | Finding |
|---|---|---|
| **M3-2 — pool liveness** | **CLOSED** | Closed and all-quarantined errors now propagate rather than entering the busy-slot retry loop (`appworld_pool.py:1305–1310`). Verified with inert capacity errors. |
| **M3-7 — failed interactive grading time** | **CLOSED** | Both interactive grading branches measure elapsed time in `finally` and include it in the error reply (`appworld_pool.py:920–950`). A grader-error double confirmed it. This does not substitute for a live backend timing calibration. |
| **M4-1 — renderer documentation** | **CLOSED** | `harnesses.py:71–79, 141–145` explicitly identifies the manual renderer as a test approximation and the pinned HF adapter as authoritative for scored runs. |
| **M5-3 — empty equivalence evidence** | **CLOSED** | Empty and single-arm rosters and empty fingerprints are rejected at `forking.py:684–698`. |
| **M5-4 — replay mismatch** | **OPEN, narrowly** | The important score leak is closed: mismatch now records `tgc_pass=None`, actual replay observations, and elapsed replay time in `finally` (`forking.py:317–333, 404–439`). Completion status is still inferred from `last_out.startswith("ERROR: ")`; a successful tool that prints that prefix is counted as failed. Use structured step status. Also, if the session raises, calculating elapsed time in `finally` does not itself deliver a partial receipt to the caller. |
| **M5 generation cap** | **CLOSED** | At cap 1, a 400-character mock completion now emits `"XXXX"`, one mock token, and `action_code=None` (`forking.py:138–145`). |
| **M6-1 — Stage-0 selection optimism** | **CLOSED for the Jensen defect** | The R6 fixture now chooses **`full_forked_no_proxy`**: direct **1,500 ms**, split-sample P1 estimate **1,643.75 ms**, MC SE **17.78 ms**. Selection and valuation use separate draws (`selector.py:605–629`). One numerical clarification: **1,647.92 ms** was the ideal blind cost under the R6 fit; with the changed smoothing law, enumeration gives **1,650 ms**. The runner should still align `n_inner_select` with its actually deployed Stage-1 simulation budget. |
| **M6-2 — continuation accounting** | **CLOSED** | Stage-0 elapsed time is common overhead and no longer changes the comparison. Future `expected_stage1_selector_ms` is charged only on the P1 path (`selector.py:597–601, 627–636`). |
| **M6-3 — model immutability/support** | **OPEN** | The ordinary transition table and Stage-1 result maps are read-only, and strict row sampling rejects empty and bool/float matrices. But `dev_family_blocks` is neither validated nor deeply frozen: direct construction with a caller-owned list allowed later mutation to produce sampled full row **`(2,-1)`**. Direct construction also accepts incomplete target tables and cheap-pattern support (`selector.py:177–215, 248–273`). Validate and freeze the entire model, not just its row-transition mapping. |
| **M6-4 — numerical stability** | **OPEN for uncertainty calculation** | The requested `5e-324` prior, finite `5e307` full cost, zero-mass CDF, and negative-workload cases pass. A public Stage-1 call with finite marginal cost `1e200`, however, raises `OverflowError` while squaring differences in `_sample_se` (`selector.py:541–547`). Use scaled mean/variance arithmetic; one draw should yield unavailable SE, not zero uncertainty. |
| **M6-5 — paired selectors** | **OPEN only at numerical ties** | Both objectives now use identical draws. But the promised identical choice for proportional costs does not always hold. With cheap `[(0,1),(0,1),(0,0)]`, dev full `[(1,1),(0,0),(1,1)]`, marginal cost `.1` only, `b_cells=2`, `n_mc=5`, seed `19`, both arm means are **5.2 cells**. Time ranks atomic at `.52` ahead of row at `.5200000000000001`; cell count selects row. Apply the same tie rule to exact workload totals when the objectives are proportional. |
| **M6-6 — wave occupancy** | **OPEN for full/audit consistency** | A singleton audit wave now costs at least one cell slot. But at concurrency 3 and 100 ms/cell, with no fork discount, full execution prices six cells in waves `[4,2]` at **200 ms**; the wave-sequence pricer gives **233.33 ms** (`selector.py:101–121, 136–146`). Use the same schedule and pricer for both. |
| **M6-7 — family blocks** | **OPEN for the intact-family guarantee** | The homogeneous three-variant fixture is preserved. Fitting nevertheless accepts two-row “families,” sampling four rows truncates a triple to a singleton, and the fingerprint records only whether families exist—not their membership. Different family laws can therefore share a fingerprint (`selector.py:283–295, 386–405`). Validate complete ordered triples and commit their actual grouping. |

## 2. Part B Execution Summary & Blocking Defects — M7

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**38 passed in 2.04 s**, including the two new runner tests. The checkout was OS-write-protected; system temp was writable for pytest and SQLite. Additional probes used synthetic matrices, synthetic descriptors, and backend doubles. **No real protected tasks, task reports, or trajectories were inspected. No repository files were modified.** No live SGLang latency measurement is claimed.

### M7-1. The export guard works, but the ledger is not a sealed release boundary

**`gateaudit/runner.py:99–133, 321–345, 484–500, 616–630`.**

The normal record has no explicit task-row, instruction, or trajectory field. Mixed splits, duplicate tasks, invalid regime/arm, and protected `export_trajectories=True` were rejected before a backend call. Those are useful safeguards.

**Minimal synthetic repro:** On dev data, using a task ID as the free-form `cohort_id` wrote it verbatim. A record subclass with an extra diagnostic field was accepted and that field appeared in JSONL. A backend returning a three-element list instead of scalar winner utility also produced a nominally sealed record. `isinstance` plus `asdict` is not an export allowlist.

`winner_cohort_tgc` and `oracle_correct_vs_cohort_winner` are **cohort aggregates**, not intrinsically per-task disclosures. Computing them after route selection is not in-call selector lookahead. But immediately returning them for arbitrary cohorts is not the same as releasing a final frozen evaluation. Using even aggregate test feedback to change prompts, thresholds, or policy arms is tuning. Upstream permits aggregate test scoring and prohibits test-task inspection, error analysis, and tuning; it does not grant blanket approval to arbitrary repeated cohort diagnostics. [AppWorld agent-development restrictions](https://github.com/StonyBrookNLP/appworld#no_entry_sign-agent-development-restrictions)

**Fix:** Use approved opaque cohort aliases bound to a pinned split/cohort manifest. Validate exact nested field types and ranges, and serialize an explicit allowlist. Keep backend artifacts, reference outcomes, and per-cohort diagnostics inside a trusted evaluator. Release only the preregistered aggregation after the protocol is frozen; seek maintainer clarification for nonstandard protected-cohort releases. Atomic file replacement protects against partial writes, not inappropriate disclosure.

### M7-2. An incomplete P1 matrix can produce a false global certificate

**`runner.py:397–403, 414–416, 460–485`.**

**Minimal repro:** Use three variants, ranks `[0,1]`, and full rows `[(1,0),(0,1),(0,1)]`. Have a synthetic P1 adapter return only its first cheap row, then run `fixed_lazy_row`, `b_cells=2`. I observed:

```text
n_tasks=3, paid_tasks=1, winner=0, globally_determined=True,
oracle_correct_vs_cohort_winner=False
```

The true cohort winner is **1**. The certifier derived `N=1` from the short proxy and correctly determined *that* winner. The runner attached its certificate to `N=3`. **This is a runner defect, not a failure of the M1 theorem.**

**Fix:** Immediately snapshot and validate every P1 response against the committed `N × M`, ordered task manifest, and candidate roster. Reuse that same immutable matrix for selection and execution. Validate cache phase, backend dimensions, and typed result receipts before issuing a scored record. Preflight policy-specific parameters before spending: invalid `delta`, a noncallable seed provider, and an undersized row batch each consumed P1 in my probes before raising.

### M7-3. Full execution can report impossible wave accounting

**`runner.py:159–164, 249–263, 445–450`.**

**Minimal repro:** Three tasks, two candidates, simulated backend `b_cells=6`, runner `b_cells=2`, `fixed_full_no_proxy`. The record says **6 paid cells, 1 paid wave, maximum batch 2**. These cannot all be true. The backend prices its own batch cap; the runner invents the maximum from another cap.

**Fix:** Pass the committed batch cap in the execution plan. Return actual wave sizes or an authenticated summary; verify their sum, count, maximum, and cap. Do not set `globally_determined=True` on a purported census without validating its extent and winner. Likewise, either forward the configured `eta` to the polling arms at **466–469**, or explicitly commit their distinct fixed betting parameters.

### M7-4. The hardcoded post-P1 residency floor reverses the route

**`runner.py:375–410`; the hardcode is at line `382` in this checkout.**

**Minimal repro:** Three tasks in one homogeneous family, all cheap/full rows `(1,0)`, batch 6, initial and attainable post-P1 residency both zero. Set P1 to **25 ms/task**, cold setup to **100 ms/task**, and other costs to zero.

| Stage-0 input | Direct full | P1 continuation | Choice |
|---|---:|---:|---|
| Calibrated post-P1 residency `0` | 300 ms | 375 ms | Direct full |
| Runner’s assumed `.5` | 300 ms | 225 ms | Acquire P1 |

The runner then observes actual residency **0** and incurs **75 + 300 = 375 ms** before selector overhead. Fixing M6’s estimator does not fix an unsupported forecast supplied by M7.

**Fix:** Put a dev-calibrated post-P1 residency predictor or explicit frozen assumption in the model, fingerprint it, and log its prediction separately from realized residency. Do not assume P1 warms at least half the cohort or cannot evict useful prefixes. Also commit one Stage-1 selection budget: the runner currently forecasts a four-draw chooser but deploys a sixteen-draw chooser by default.

### M7-5. `total_critical_path_ms` mixes clock domains and omits work

**`runner.py:359, 392–412, 445–458, 473–485`.**

There is no outer monotonic bracket. Selector phases use measured host elapsed time; backend phases use returned numbers, which are modeled in `SimulatedServingBackend`. Lazy execution sums only reported oracle-wave times. Controller work, cache observation, seed acquisition, and reference evaluation are not measured by this total.

**Minimal repro:** A synthetic backend spent 20 ms in full execution and 20 ms in aggregate evaluation but returned zero modeled costs. The ledger reported **0 ms** against approximately **55 ms observed wall time**. Conversely, a no-delay simulation reported **600 ms** while the host call took about **0.04 ms**. The test at `tests/test_runner.py:64` checks the sum identity, not critical-path accuracy.

The unconditional exact-match call at line **484** also needs a cost boundary: a real lazy run does not know the exact full winner for free. A separately precomputed, sealed reference is legitimate; an uncharged census performed by the evaluated policy is not.

**Fix:** Record measured controller start/finish and end-to-end elapsed time, with a declared endpoint. Store simulated latency, backend service spans, and reference-evaluation cost in separately labeled fields. Require synchronized completion receipts for asynchronous serving. Separate cache persistence from private-world reset accounting: reusing the same simulator for two identical policy calls priced two opened tasks at **260 ms**, then **0 ms**, because `_opened_tasks` survived the run.

### M7-6. The seed is drawn after routing, but the commitment does not identify the experiment

**`runner.py:273–292, 367–371, 424–442, 487–515`.**

The default OS seed is drawn **after** the route record is constructed. That ordering is correct. But I obtained the **same commitment hash** after changing task order, tie ranks, `delta`, batch cap, and regime on a fixed arm. The hash omits those parameters, harness roster, serving-cost calibration, cheap-matrix commitment, residency assumptions, and simulation budgets. The exported record does not retain the final route or selector seeds needed to reconstruct even the present hash.

Additionally, provider returns `True`, `2.7`, and `"17"` became audit seeds **1, 2, and 17**. Calling a provider after commitment does not establish that its randomness is independent.

**Fix:** Commit a versioned execution manifest to a trusted pre-audit journal, then draw and record the seed with its source. Bind the ordered cohort/roster, full model and cost calibration, regime, audit parameters, selector configuration, route, and approved commitments to inputs. Keep sensitive manifest details private. Require a callable provider and `type(seed) is int` without coercion; distinguish paired replay seeds from fresh production entropy.

### M7-7. The residency intervention can certify changed outcomes

**`runner.py:536–601`.**

**Minimal repro:** A synthetic contract double supplied full rows `(1,0)` when warm and `(0,0)` when cold. Candidate 0 wins both under the tie rule. The intervention returned:

```text
invariance_verified=True, invariance_failures=(),
warm winner utility=1.0, cold winner utility=0.0
```

The guard checks winner, three counts, and requested batch coordinates—not returned outcomes, matrix identity, maximum batch, certificate/completion flags, or oracle correctness. For full execution both batch logs are empty, so that comparison is vacuous. Equal warm/cold treatments also report verified invariance. The function mutates private `_post_p1_res`, rather than using a backend treatment capability.

**Fix:** Validate both treatments before either run; require finite achieved residencies and a meaningful warm–cold contrast. Snapshot the ordered plan once. Require backend receipts for treatment application, matrix/outcome identity, ordered access and full logical verdict—including utility, exact match, `early_certificate`, `used_completion`, and `globally_determined`. Withhold the latency delta when evidence is absent. Replace private mutation with a public treatment/reset interface and counterbalance order across replicated pairs.

### M7-8. Regime B is a label, not a utility-matched deployment experiment

**`runner.py:136–169, 323–324, 484–491`.** Changing the regime changes the ledger label but supplies no new execution contract to the backend. There is no concrete SGLang adapter, verified model/tokenizer/decoding manifest, matched-utility criterion, or distinction between deterministic same-oracle evidence and stochastic deployment utility.

**Fix:** Fail closed when a backend cannot provide the requested regime’s capabilities. For Regime A, require identical committed outcomes and serving configuration. For Regime B, preregister the utility endpoint, matching or noninferiority margin, repetitions, and uncertainty rule before comparing latency. Collect request-level serving receipts and independently measure cohort wall time; the simulator’s fixed hit/miss increments are not live cache telemetry.

## 3. Non-blocking improvements / polish

- Add regression tests for the **short P1 matrix**, **six cells in one wave capped at two**, and **changed utility with verified invariance**. These exercise stronger guarantees than checking that a JSON file omits one known task ID.
- Replace string matching on pool error messages with typed closed, unavailable, and temporarily busy exceptions.
- Record whether cache counters are per-request, per-cohort, or cumulative, along with backend revision and measured-versus-simulated provenance. None of these require releasing task content.

## 4. Readiness verdicts

| Milestone | Verdict | Score | Release decision |
|---|---|---:|---|
| **M3 — worker pool** | **PASS WITH FIXES** | **8/10** | The requested liveness and grading-time repairs pass. Verify the pinned real backend and its clocks before hardware timing claims. |
| **M4 — harnesses** | **PASS** | **9/10** | The outstanding documentation closure is complete; scored runs must use the authoritative adapter. |
| **M5 — forking** | **PASS WITH FIXES** | **8/10** | The false-score replay and empty-roster gates are repaired. Replace text-derived replay status and preserve costs on escaping exceptions. |
| **M6 — selector** | **FAIL** | **7/10** | The principal Jensen error is fixed. Mutable family laws, inconsistent full-tail pricing, and remaining numerical failures prevent a general prospective-cost guarantee. |
| **M7 — sealed runner** | **FAIL** | **4/10** | Do not feed these records into certified or publication ledgers until cohort identity, release control, timing provenance, route commitment, and intervention invariance are enforced. |