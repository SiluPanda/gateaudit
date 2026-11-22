## 1. Part A Verdict — Milestone 1 re-audit

| R1 defect | Status | R2 finding |
|---|---|---|
| **B1 — deterministic precedence** | **OPEN: completion flags only** | All four original impossible-winner reproducers are fixed. The exact `3×3` full-cell case now returns winner **0**, determined among survivors, not globally determined, at **8 cells / 2 waves**. A different completion path still misreports *why* its winner was selected. |
| **B2 — input commitment** | **OPEN: reused row buffers** | `Short(list)` is rejected, dimensions are checked against materialized data, and `exact_winner` rejects strings and NaN while permitting negative integer sentinels. But matrix materialization can still commit different values from those yielded by the caller. |
| **B3 — exact public arithmetic** | **CLOSED** | `cpps_step_exact` rejects floats and invalid wealth/η before the `D <= 0` branches. `prop3_breakeven_exact` returns base `Fraction` values, including `(5/3, 2/3)` for the R1 integer-input case. |
| **B4 — ledger validation** | **CLOSED** | No silent count/flag coercion, missing task count, or conflicting alias in the R1 cases. Reusing one record and yielding counts 1 then 5 now gives mean **3**. |
| **B5 — exact rounding** | **CLOSED** | Integer quotient/remainder rounding passes both the low-precision `decimal.localcontext()` witness and the large default-context witness. |

**B1 residual — `gateaudit/certifier.py:413–425`.** This public reproducer also fails with `run_atomic_cell_alpha_adaptive`:

```python
from fractions import Fraction as F
from gateaudit import make_matrix_oracle, run_atomic_cell_cpps

r = run_atomic_cell_cpps(
    [[0,0,0], [0,0,0]],
    make_matrix_oracle([[0,0,0], [0,0,1]], 2, 3),
    [0,1,2], delta=F(9,10), b_cells=1, seed=0,
)
```

Winner **2** and **5 cells / 5 waves** are correct. The completion wave entered with survivors `{0,2}` and established that 2 beats 0. Previously eliminated candidate 1 could still tie 2 and win the tie-break. Thus `globally_determined=False`, `relies_on_statistical_elimination=True`, `used_completion=True`, and `early_certificate=False` are correct; **`determined_among_survivors=False` is not**. The helper prunes candidate 0 and takes the singleton return before testing the wave-entry pair. **Fix:** retain the completion wave’s entry set; after applying the paid observations, check global determination and then exact determination over that entry set *before* pruning it. Add both row and atomic completion regressions.

The safety veto itself held up: in **40,000 randomized M1 runs**, independently reconstructed score bounds found no impossible winner, incorrect global flag, or cost discrepancy. Actual all-survivors-eliminated paths were reached in both polling methods; they reinstated globally possible candidates, cleared statistical reliance, and completed correctly.

**B2 residual — `gateaudit/certifier.py:99–119`.** `outer = tuple(mat)` retains references; the inner rows are copied only after the producer finishes:

```python
def rows():
    row = [0, 1]
    yield row
    row[:] = [1, 0]
    yield row

o = make_matrix_oracle(rows(), 2, 2)
print(o([(0,0), (0,1)]))  # {(0,0): 1, (0,1): 0}; first row was [0,1]
```

Both committed rows become `[1,0]`. With tie ranks `[1,0]`, that changes the **census winner** from 1 to 0. I reproduced it with a `list` subclass exposing the same row-buffer iteration, too. **Fix:** copy and validate each row before requesting the next outer item; compare the final materialized count with the declared and expected lengths. This helper is also used by the M2 proxy and historical-matrix paths.

**R1 polish:** plain response-tuple keys, strict boolean switches, canonical probability inputs, `allow_nan=False`, same-directory temporary-file replacement, incremental `_ScoreBounds`, and within-wave decrementing active weights are present. The seed/oracle trust assumptions are now documented. These changes do not eliminate every quadratic scan.

## 2. Part B Execution Summary & Blocking Defects — Milestone 2

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**18 passed in 0.20 s**: 12 certifier tests and 6 baseline tests. I repeated the run with OS-enforced read-only access to the checkout and a writable system temp directory for pytest’s `tmp_path` test: **18 passed**. No source files were modified.

### Adaptive betting: what passed, and the limit of the predictability claim

- **The value of η is prefix-predictable.** At `gateaudit/baselines.py:208–223, 388–402`, only previous active draws’ counts enter the formula. In **2,816 row** and **7,684 atomic** η evaluations, I reconstructed those counters from the draw prefix; every value matched. Computing `ei` earlier in the function does not itself leak it into η.
- **The execution trace is not strictly online draw by draw.** The whole-wave checks at **181–192, 357–368** can skip all bets, and **218, 398** consult wave-end bounds when accepting crossings. For row ALPHA with `cheap=[(1,0)]*3`, `b_cells=4`, `seed=0`, the first wave draws rows 1 then 2. With `full=cheap`, η is never called; changing only row 2 to `(0,1)` causes bets on **both** rows, including the unchanged first draw. This is not a counterexample to the marginal risk bound: it distinguishes a predictable *reference bet* from an outcome-dependent shortcut or veto. **Fix the claim or the trace:** process wealth and crossings from sequential prefixes, then apply paid-wave deterministic precedence to the reporting decision.
- **Exact risk checks passed.** Across **2,048** exhaustive two-row/two-candidate configurations, including unequal row weights, both tie orders, and every binary cheap/full matrix, the maximum exact wrong-winner probability was **1/2 at δ = 2/3** for each adaptive runner. In a three-candidate case with weights `(1,2,3)` and δ = `1/5`, row risk was **0** and atomic risk was **1/36** over **5,040** atomic paths. Accounting and returned-winner feasibility held. These are finite checks, not a general proof.

### M2-1. The published “UCB-E” comparator is a different algorithm

**`gateaudit/baselines.py:595–605, 632–646, 721–745`.** There are three independently observable differences:

| Issue | Minimal witness |
|---|---|
| **Wrong estimator for UCB-E** | `run_ucbe_fixed_budget(4,2,make_matrix_oracle([[1,0],[0,0],[0,0],[0,0]],4,2),[0,1],4,b_cells=4,seed=2)` reports **`(0.625,0)`**. The empirical means of the purchased outcomes are **`(0.5,0)`**. Zero predictions leave a mean of PULSE pseudo-observations, not a sample mean. |
| **Exploration disabled for singleton waves** | With `full=[[0,1],[0,1],[1,0],[1,1]]`, ranks `[0,1]`, budget 4, batch 1, seed 0, `ucb_alpha` values **0, 1, and 1,000,000** all produce arm sequence **0,1,0,0**. Even when the challenger has the larger index, the leader consumes the only slot. This affects all three methods sharing the core. |
| **Unjustified variance shrinkage** | For zero predictions, outcomes `[1,1,0,0]`, and three draws, enumeration of all 24 orders gives `Var(mean(Z)) = E[s²_Z/3] = 5/108`. The current extra finite-population factor gives expected squared radius **`5/432`** at `ucb_alpha=1`. It is not a calibrated variance estimate for this statistic. |

**Fix:** separate UCB-E from the PULSE estimator: use observed means and select the available arm maximizing the specified `mean + sqrt(a/n)` index. For a literature-matched batched comparator, allocate the batch to the selected arm. Keep the existing leader/challenger policy or empirical-variance radius only as separately named heuristics. This distinction is explicit in both the [original UCB-E algorithm](https://www.learningtheory.org/colt2010/conference-website/papers/59Audibert.pdf) and [PULSE’s comparator definition](https://arxiv.org/html/2605.10405v1#S4).

### M2-2. Native PULSE can spend money before validation and return NaN scores as a success

**`gateaudit/baselines.py:783–839, 896–913, 935–963`.** Using `ids=("a","b","c")`, `hist=[[0,1,0,1]]*3`, and otherwise valid rank-1 embeddings:

- `fit_native_pulse_item_embeddings(ids,hist,rank=1,steps=4,lr=1e308)` returns **NaN item vectors**. `reg=float("nan")` does likewise. `run_native_pulse(..., budget_cells=2, warmup_per_candidate=1, reg=float("nan"))` returns **winner 0, scores `(nan,nan)`, two paid cells**.
- Invalid ranks `[0,0]` or `ucb_alpha=nan` are rejected **after** warm-up calls. On an all-zero census, a warm-up callback that changes the caller’s tie list from `[0,1]` to `[1,0]` changes the winner from 0 to **1**.
- `FrozenItemEmbeddings(ids,0,((),(),()),(0.,)*3,0)` is accepted as **`Native-PULSE`** despite rank zero and zero historical models. Conversely, histories of width 0 or 1 raise generic `ValueError`, not the documented `NativePulseUnavailableError` for insufficient history.

**Fix:** before the first oracle call, snapshot tie ranks and embeddings; validate all dimensions, qualification metadata, `ucb_alpha`, finite `reg >= 0`, and finite `lr > 0`. Check optimization state and predictions for divergence; never select from nonfinite scores. Use a history-specific validator so rectangular but insufficient history gets the documented unavailability exception. Structural checks establish consistency, not historical provenance; provenance needs a trusted artifact or explicit caller contract.

### M2-3. “Native-PULSE” is not a faithful native comparator

**`gateaudit/baselines.py:453–472, 619–646, 943–970`.** On any run extending beyond warm-up, candidate factors are fit once and never refit; the coefficient is a regression on past pairs; and acquisition is leader/challenger rather than maximum UCB. The paper freezes **item** factors, periodically refits **candidate** factors, specifies a different predictable coefficient, and provides a batch correction. [PULSE Algorithm 1 and §3](https://arxiv.org/html/2605.10405v1#S3).

**Fix:** implement and test a reference mode, or rename this a *frozen-after-warm-up PULSE adaptation* and report its results separately. Also specify what happens below the full initialization budget: today, when `budget_cells < M`, only the first candidate IDs receive warm-up labels. That is not equal per-arm initialization.

**What is sound:** warm-up cells are excluded from the residual pool, their outcomes enter as exact sums, and the coefficient and remaining prediction mean for each sequentially replayed draw use prefix data. **1,237 conditional-prefix checks** confirmed the one-step Lemma-1 identity. This does **not** imply unbiased terminal arm estimates under adaptive allocation: for `full=[[0,1],[1,1]]`, zero predictions, budget 3, batch 1, ranks `[0,1]`, the four equiprobable arm-order pairs give expected final arm-0 estimate **1/4**, against truth **1/2**. That is not a failure of the one-step identity. Budget, unique-cell, wave, and full-census tie accounting passed **3,168 PULSE-ext/UCB** and **324 Native** small-case runs.

### M2-4. The “precommitted paired” curve can change during evaluation

**`gateaudit/baselines.py:983–1002`.** Start with `budgets=[1,2]`, `seeds=[0,1]`; on its first call have `runner_factory` set `budgets[1]=999` and `seeds[1]=99`. The actual calls are **`(1,0), (1,99), (999,0), (999,99)`**. The evaluator also accepts mixed-method or over-budget results and labels the aggregate with the first result’s method.

**Fix:** snapshot both sequences before validation or execution. Validate a consistent method and candidate count, in-range winner, finite estimates, and `paid_cells <= effective_budget <= requested_budget`; distinguish requested from effective budget in the curve.

## 3. Non-Blocking Improvements / Polish

- **Do not claim ALPHA competitiveness from predictability alone.** `_predictable_alpha_eta` counts the sign of the error, not its magnitude or current null slack. With defaults it starts at **0.675** and stays below **0.9** despite `eta_max=0.95`. In paired 168-row probes with 24 seeds, one 10%-proxy-flip case averaged **71.67 vs 66.67** paid row-method cells and **43.33 vs 42.33** atomic cells, adaptive versus fixed CPPS; clean and higher-noise examples tied. That supports *heuristic comparator*, not a general power ranking. Benchmark a prespecified literature-based strategy on held-out regimes before making that claim. [Stark’s ALPHA](https://arxiv.org/abs/2201.02707); [Shekhar et al., UAI 2023](https://proceedings.mlr.press/v216/shekhar23a.html).
- **Fix tolerance-based ties** at `baselines.py:53–60`: scores `[1.5e-12,.75e-12,0]`, ranks `(2,1,0)` select 2, more than ε below the maximum. Find the maximum first, then rank only candidates within ε of it. Full-census integer ties are unaffected.
- **Make tests assert the advertised property.** `tests/test_certifier.py:43–53` and `tests/test_baselines.py:38–46` do not test feasibility of a *nonglobal* returned winner. Reconstruct bounds from logged cells. The “exact risk” test at `tests/test_baselines.py:18–35` samples 100 seeds; retain a small exact draw tree alongside it. Likewise, test the production PULSE update by prefix, not just the copied fixed-count formula at lines 124–154.
- **Remaining performance work:** `_predictable_beta` rescans each arm’s entire history per pull; use running sufficient statistics. Completion also rebuilds its full missing-cell list per chunk. Neither changes the verdict on the incremental score-bound fix.

## 4. Readiness Verdicts

| Milestone | Verdict | Engineering quality | Release gate |
|---|---|---:|---|
| **M1 — certified engine** | **FAIL** | **7/10** | Fix row-buffer commitment and completion provenance. The original impossible-winner defect is repaired. |
| **M2 — statistical comparators** | **FAIL** | **5/10** | The adaptive risk and one-step residual checks are encouraging, but the named comparators do not match their references, Native can return invalid numerical results after paid calls, and the evaluation grid is not immutable. |