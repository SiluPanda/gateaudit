## 1. Execution Summary

**The 10 checked-in tests pass, but the engine can certify a candidate that cannot win under any completion of the cells it has already bought.** I reproduced this with ordinary integer inputs and a committed matrix oracle. No files were modified.

| Command | Result |
|---|---|
| `.venv/bin/pytest -v` | Failed **before collection**: pytest’s default capture requires a writable temporary directory. |
| `PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v` | **10 passed in 0.62s**, Python 3.12.11. |
| In-memory Python checks, run with `.venv/bin/python -B -c` | Found the defects below. The exact command for the decisive counterexample is included in §2. |

**What held up under testing:**

- I enumerated **1,600 configurations and 5,952 terminal draw paths** for \(N=M=2\), covering every binary full matrix, both tie orders, and, for the proxy methods, every binary cheap matrix. At \(\delta=2/3\), the largest exact error probability was \(1/2\). In a separate weighted three-candidate atomic case, the exact error probability was \(1/36\) at \(\delta=1/5\).
- On the enumerated paths, `paid_cells`, `paid_tasks`, `paid_waves`, and `max_executed_batch` matched the oracle-call log. Global-determination flags matched independent lower/upper score bounds. The three valid `D <= 0` transition cases behaved as documented. **No valid-input violation of the marginal Theorem 1 risk bound was found; finite enumeration is not a proof.**
- The runners rejected invalid dimensions, ordinary malformed matrix values and callback outcomes, and integer subclasses in strict integer fields. Huge integer weights worked. `b_cells < M` was correctly rejected by row methods and allowed by cell methods. None of the four public runners exposes a forced-order parameter.

## 2. Blocking Defects

### B1. Statistical elimination can override an already known loss

**`gateaudit/certifier.py:541–545, 568–600`** in full-cell polling. The same failure was reproduced in full-row polling **402–455**, row CPPS **678–733**, and atomic CPPS **812–865**.

```sh
.venv/bin/python -B -c 'from fractions import Fraction as F
from gateaudit import *
x=[[0,0,1],[0,1,0],[1,0,0]]
m=make_matrix_oracle(x,3,3)
def score(q): print(q); return m(q)
print(run_full_cell_polling(3,3,score,[0,1,2],delta=F(1,4),b_cells=4,seed=10))'
```

**Observed:** `winner=1`, `early_certificate=True`, `determined_among_survivors=False`; eight cells paid in two waves. The only unread cell is `(2,2)`. Candidates 0 and 1 have both been **fully counted** at 1, and candidate 0 wins their tie. If the unread bit is 0, candidate 0 wins globally; if it is 1, candidate 2 wins. **Neither completion permits candidate 1.** This is a deterministic-precedence failure, not evidence that the marginal error probability exceeds \(\delta\).

**Fix:** Freeze the survivor set at wave entry. After recording the paid batch, check first for a global winner, then for an exact winner among those **wave-entry survivors**, before applying any new statistical eliminations. Apply deterministic pairwise eliminations before statistical ones; a statistical latch must not eliminate its own deterministically superior rival. At every return, veto a proposed winner if another candidate’s lower bound beats its upper bound under the tie rule. If prior eliminations leave no eligible survivor, fall back to deterministic completion over still-possible candidates. For this reproducer the result should be **winner 0, determined among survivors, not globally determined**, with the same paid costs.

### B2. Validation can commit a matrix of the wrong shape; `exact_winner` trusts unvalidated totals

**`gateaudit/certifier.py:54–68, 170–178, 187–197`**; proxy dimensions are also read from live inputs at **622–628, 753–759**.

```python
class Short(list):
    def __iter__(self): return iter(self[:1])

s = Short([[1, 0], [0, 1]])
o = make_matrix_oracle(s, 2, 2)   # accepted
o([(1, 0)])                       # IndexError on a valid committed coordinate

exact_winner(["2", "10"], [0, 1])       # 0, by lexicographic comparison
exact_winner([float("nan"), 100], [0,1]) # 0
```

`_snapshot_and_validate(..., N=2, cheap=s)` likewise accepts a one-row snapshot. **Fix:** Materialize each matrix once; validate dimensions and values on the materialized tuples, and use only those tuples thereafter. In `exact_winner`, snapshot both inputs first, check their actual lengths, and require `type(v) is int` for every total. Allow negative integers: completion uses a negative sentinel.

### B3. Public “exact” arithmetic helpers return floats, including negative wealth

**`gateaudit/certifier.py:218–238, 919–926`; `gateaudit/__init__.py:6,19`.** With `F = fractions.Fraction`:

```python
cpps_step_exact(1.0, 0, 2, 1, 1, F(3,4), F(20))   # (0.25, False): float
cpps_step_exact(F(1), 0, 2, 1, 1, 1.1, F(20))     # (-0.10000000000000009, False)

s = lambda t,c,w: dict(mean_tasks=t, mean_cells=c, mean_waves=w)
prop3_breakeven_exact(s(1,10,3), s(4,5,1))          # two floats, not F(5,3), F(2,3)
```

**Fix:** Put a checked wrapper around the exported transition: normalize supported exact numbers to base `Fraction`, reject floats/bools and unsupported subclasses, require strict integer transition fields, and validate the wealth, `eta`, threshold, and applicable weight domains **before** branching on `D`. The internal hot loop can use a private validated primitive. In `prop3_breakeven_exact`, normalize all six means from strict integers or fractions **before subtraction and division**. The runners’ normal internal calls and summaries produced by the package did not exhibit this float leak.

### B4. The ledger silently changes observations and can report false rates

**`gateaudit/certifier.py:887–900`.** In an otherwise valid record, `early_certificate="False"` counts as **true**, `paid_cells=3.9` becomes **3**, and omitting both task-count keys invents **0 tasks**. There is a separate failure even with integer observations:

```python
def rows(r):                         # r is an otherwise valid raw record
    r["paid_cells"] = 1; yield r
    r["paid_cells"] = 5; yield r
# summarize_records_direct(rows(r)) reports mean_cells=5, not 3.
```

**Fix:** Validate and accumulate each record **as it is yielded**. Require strict integer IDs/counts, positive `N`, nonnegative counts, actual booleans, and string group labels. Require `paid_tasks` or its explicit legacy alias `paid_docs`; reject conflicting aliases. Do not use `int`, `str`, or truthiness to repair malformed records. Immediate accumulation also removes the need to retain every input dictionary.

### B5. Displayed ledger values are not rounded directly from the exact ratio

**`gateaudit/certifier.py:877–879`.** Decimal division rounds once in the ambient context, then `quantize` rounds again.

```python
with decimal.localcontext() as ctx:
    ctx.prec = 3
    _round_ratio(2174, 500, 1)       # "4.4"; correct: "4.3"

_round_ratio(10**28 + 31, 125, 1)   # default context: ends in .3; correct: .2
```

**Fix:** For positive denominator, compute `q, r = divmod(abs(num) * 10**places, den)`, increment `q` iff `2*r >= den`, then format the scaled integer with the requested precision and sign. This implements half-up without depending on Decimal context. Add both cases to `tests/test_certifier.py`; its current rounding test at **194–216** catches neither.

## 3. Non-Blocking Improvements / Polish

- **Performance:** `certifier.py:205–214` rescans remaining PPS tickets per draw; **701, 706, 837** rescan active weights per rival per draw; **253–265** repeatedly rebuilds score bounds. On an all-zero four-candidate case, `b_cells=16`, seed 5, atomic CPPS took **0.022 s at N=168** and **0.131 s at N=417** in a single local run. Maintain incremental score bounds and active-weight sums first. If optimizing PPS selection, regression-test its ordered draw law, not just the resulting winner.
- **Boundary hardening:** At **99–110**, `_call_oracle_strict` retains caller-defined tuple subclasses as dictionary keys; require plain tuples or reconstruct validated plain keys before membership checks and storage. At **116–131**, canonicalize supported probability inputs rather than retaining `Fraction` subclasses. Require actual booleans for `active_cond` and `unclipped` (**617–618**): `"False"` currently enables a flag.
- **Serialization:** A mocked, in-memory write through **929–945** confirmed that `emit_record_dict` accepts `N=NaN` and `write_jsonl` reports success while emitting non-standard JSON. Validate record metadata and use `json.dumps(..., allow_nan=False)`. If ledger replacement must be all-or-nothing, write to a sibling temporary file and replace only after successful completion.
- **API scope:** No blocking `pyproject.toml` defect found. Document that a seed provides replayability, not independence from the committed data, and that a custom oracle is trusted to answer from a fixed matrix; strict response validation cannot establish either assumption.

## 4. Milestone 1 Readiness Verdict

**FAIL — Engineering Quality Score: 6/10.** The exact-arithmetic core and wave accounting performed well in finite checks. The release blocker is more specific than a possible statistical error: the engine can spend a wave, obtain conclusive evidence against a candidate, and then certify that candidate anyway. Fix B1 and retain its oracle trace as a regression test before using this engine or its ledgers as the basis for Milestone 2.