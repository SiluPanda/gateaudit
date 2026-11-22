You are conducting **Step-1 Engineering & Scientific Peer Review — Round 1 of 9 (`S1-R1`: Milestone 1 — Exact-Rational Certified Engine)** for the `gateaudit` research codebase targeting COLM 2027 / MLSys 2028.

## Scope of Milestone 1
Inspect and adversarially test:
- `pyproject.toml`
- `gateaudit/__init__.py`
- `gateaudit/certifier.py`
- `tests/test_certifier.py`

Run `.venv/bin/pytest -v` and write additional in-memory Python adversarial checks (do not modify files; sandbox is read-only).

## Audit Checklist
1. **API & Input-Commitment Security:** Can any malformed input (`bool`, `float`, `Decimal`, `str`, `NaN`, `Inf`, non-hashable, custom `int` subclasses, mutating sequences/iterators, huge weights, `M < 2`, `N < 1`, `b_cells < M`) sneak past `make_matrix_oracle`, `_snapshot_and_validate`, `_call_oracle_strict`, `exact_winner`, or `summarize_records_direct`?
2. **Exact-Rational Soundness & Edge Cases:** Try to break Theorem 1 risk bounds, wave accounting (`paid_waves`, `paid_cells`, `paid_tasks`, `max_executed_batch`), deterministic precedence (`globally_determined`, `determined_among_survivors`, `relies_on_statistical_elimination`), `D <= 0` transitions, or `prop3_breakeven_exact` / `summarize_records_direct`.
3. **Public-API Cleanliness & Performance:** Are there any remaining backdoors, subtle quadratic bottlenecks on `N=168/417`, type mismatches, or serialization edge cases in `emit_record_dict` / `write_jsonl`?

## Required Output Format
1. **Execution Summary** (exact commands & pass/fail findings).
2. **Blocking Defects** (must fix before Milestone 2 — give exact file, line number, minimal reproducer, and exact fix).
3. **Non-Blocking Improvements / Polish** (concise).
4. **Milestone 1 Readiness Verdict:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric Engineering Quality Score (`1–10`).
