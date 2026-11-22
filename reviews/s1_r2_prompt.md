You are conducting **Step-1 Engineering & Scientific Peer Review — Round 2 of 9 (`S1-R2`: Verify M1 Fixes + Audit Milestone 2 — Statistical Comparators)**.

Run pytest safely under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify ALL Milestone 1 (`S1-R1`) Fixes
1. Confirm every blocking defect B1–B5 and polish item in `gateaudit/certifier.py` and `tests/test_certifier.py` is resolved:
   - B1: Deterministic precedence (your exact `x=[[0,0,1],[0,1,0],[1,0,0]]` reproducer + all 4 algorithms, incremental `_ScoreBounds`, impossible-winner veto, fallback completion).
   - B2: Materialize-once validation + inconsistent `__len__` detection (`Short(list)`) + strict `exact_winner`.
   - B3: Strict exact `cpps_step_exact` and `prop3_breakeven_exact` (no floats, no negative wealth).
   - B4: Immediate streaming validation & accumulation in `summarize_records_direct` (mutating yield immunity, no silent coercion).
   - B5: Pure exact integer-arithmetic `_round_ratio` (immune to `decimal.localcontext()` precision).
   - Polish: Plain tuple key validation, strict bool flags, `allow_nan=False` + atomic `write_jsonl`, incremental bounds & active weights.
2. Actively try to break the repaired `certifier.py` again (especially edge cases around the new B1 survivor veto / fallback completion and `early_certificate` / `determined_among_survivors` / `relies_on_statistical_elimination` flags!).

## Part B — Adversarially Audit Milestone 2 (`gateaudit/baselines.py` + `tests/test_baselines.py`)
1. **Adaptive-Betting Weighted-WOR (`run_row_alpha_adaptive`, `run_atomic_cell_alpha_adaptive`):**
   - Verify `eta_t` is **100% strictly $\mathcal{F}_{t-1}$-predictable** (never peeking at the current draw's outcome or future batch draws!).
   - Enumerate small exact cases / test adaptive betting risk bounds (`<= delta`) and B1 deterministic precedence!
   - Check whether `run_row_alpha_adaptive` / `run_atomic_cell_alpha_adaptive` are genuinely competitive (or if `_predictable_alpha_eta` is too conservative/fragile vs. literature ALPHA / Stark 2022 / Shekhar et al. UAI 2023).
2. **`PULSE-ext`, `UCB-E`, and `Native PULSE`:**
   - Audit `_run_pulse_core` Lemma-1 finite-population WOR estimator $Z_t$ for unbiasedness, predictability of `beta_{t-1}` and `mean_p_prev`, warm-up vs. post-warmup separation (zero in-sample overfitting leakage!), wave-level vs. draw-level batching predictability, UCB-E variance/radius scaling, zero-denominator fallback, and tie preservation!
   - Audit `fit_native_pulse_item_embeddings` and `run_native_pulse`: input validation, NaN/overflow safety, strict `NativePulseUnavailableError` gating, budget & wave accounting, and whether warm-up draws or candidate selection have subtle bugs or bias.
   - Audit `evaluate_fixed_budget_curve`.

## Required Output Format
1. **Part A Verdict (M1 Re-Audit):** Confirm each of B1–B5 (`CLOSED` / `OPEN`) + any new M1 regression found.
2. **Part B Execution Summary & Blocking Defects (M2):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 1 & Milestone 2 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
