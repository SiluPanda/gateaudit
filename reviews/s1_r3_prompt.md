You are conducting **Step-1 Engineering & Scientific Peer Review — Round 3 of 9 (`S1-R3`: Verify M1+M2 Fixes + Audit Milestone 3 — Isolated AppWorld Worker Pool)**.

Run pytest cleanly under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify M1 & M2 Closures
1. **M1 residuals:** Verify B1 completion `determined_among_survivors` flag (`run_atomic_cell_cpps` & `run_atomic_cell_alpha_adaptive` reproducers) and B2 immediate per-row copy against reused mutable row buffers (`def rows(): buf=[0,1]; yield buf; buf[:]=[1,0]; yield buf`).
2. **M2 closures (M2-1..M2-4 + polish):**
   - `UCB-E`: verify exact empirical means `(0.5, 0.0)`, singleton wave (`b_cells=1`) exploration sensitivity to `ucb_a`, and round-robin equal initialization on wave 1.
   - `Native PULSE`: verify pre-oracle validation (0 spent cells on invalid tie_ranks / `ucb_alpha=nan` / `reg=nan` / rank-0 embeddings / `budget < M`), `NativePulseUnavailableError` on width 0 or 1 history, NaN/divergence guards in optimization, periodic wave-start candidate refitting, and Lemma-1 exact prefix identity!
   - `ALPHA-adaptive`: verify sequential draw-by-draw wealth updates before paid-wave deterministic precedence, null-slack predictable `eta_t`, and exact risk bounds.
   - `evaluate_fixed_budget_curve`: verify immutable snapshotting of `budgets` & `seeds`, mixed-method / over-budget rejection, and max-first `_tie_broken_argmax_float`.

## Part B — Adversarially Audit Milestone 3 (`gateaudit/appworld_pool.py` + `tests/test_appworld_pool.py`)
1. **Split & Family-Blocking Rigor:** Audit `OFFICIAL_SPLIT_COUNTS`, `verify_split_counts`, `group_tasks_by_family`, `partition_families_into_cohorts` for subtle bugs (e.g., mutable inputs, duplicate/missing variants, empty tasks, family leakage across cohorts, non-strict int args, `test_normal`/`test_challenge` protected flags).
2. **Process Isolation, State Digest & Concurrency Hazards:**
   - Audit `LocalSQLiteWorld` (`_PROCESS_ACTIVE_WORLD` semantics, SQLite file cleanup/locking, path traversal checks, `state_digest()` completeness vs. mutable Python objects / hidden state / exceptions inside `execute()`).
   - Audit `IsolatedAppWorldPool` (`spawn` subprocesses, queue deadlocks / stale responses after a timeout or exception, active `(experiment_name, task_id)` collision checks across `run_episodes_parallel` AND `run_interactive_session`, real `AppWorld` backend interface compatibility vs. upstream `AppWorld` API, timeout-vs-TGC-0 separation, timing breakdown accuracy vs. overlapping spans).
3. **Real AppWorld Compatibility Check (via live search if helpful):** Does our `RealAppWorldAdapter` block inside `_worker_main` match upstream `StonyBrookNLP/appworld`'s actual `AppWorld(...)`, `.execute(...)`, `.evaluate(...)` (`eval_res.success` vs dict/object), and `close()` API?

## Required Output Format
1. **Part A Verdict (M1 & M2 Re-Audit):** `CLOSED` / `OPEN` for every M1 & M2 item.
2. **Part B Execution Summary & Blocking Defects (M3):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 1, 2 & 3 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
