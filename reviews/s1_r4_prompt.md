You are conducting **Step-1 Engineering & Scientific Peer Review — Round 4 of 9 (`S1-R4`: Verify M2+M3 Closures + Audit Milestone 4 — Context-Engineering Harnesses & P1 Proxy Diagnostics)**.

Run pytest safely under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify M2 & M3 Closures
1. **M2 closures:**
   - `M2-3`: Verify Native PULSE now uses reference `est + sqrt(ucb_alpha / observed_count)` and predictable `beta_{t-1}` (no `beta=1` hardcode), no duplicate warm-up refit, and checks held-out logit finiteness at prediction creation.
   - `M2-4`: Verify `evaluate_fixed_budget_curve` checks `requested_budget_cells == req_b`, rejects negative counts, and enforces consistent `effective_budget_cells` per budget group.
   - Polish: Verify the exact small unequal-weight `[1, 2]` rational draw-tree test in `tests/test_baselines.py`.
2. **M3 closures (`M3-1..M3-7`):**
   - `M3-1`: Read-only `OFFICIAL_SPLIT_COUNTS` / `frozenset` `PROTECTED_SPLITS`, canonical `<family_id>_<variant_index>` cross-check catching swapped `family_id`s, bool/mixed-split rejection at both `verify_split_counts` and `partition_families_into_cohorts`.
   - `M3-2`: Unified cross-call slot + `(experiment_name, task_id)` leasing with verified reply envelopes (`type`, `cmd`, `req_id`, `generation`, `experiment_name`, `task_id`).
   - `M3-3`: Exact status taxonomy (`ok`, `timeout`, `backend_timeout`, `transport_error`, `worker_error`), backend timeout detection NEVER emitting `tgc_pass=0`, `EOFError` -> `transport_error`, strict monotonic deadline rejection of late replies, completion-driven dispatch without chunk barrier.
   - `M3-4`: Honest `collateral_intact=None` on real `AppWorld`, unified `APPWORLD_TRANSCRIPT_DIGEST_VERSION` across batch & interactive modes, `APPWORLD_ROOT` wiring.
   - `M3-5`: Failure-safe `LocalSQLiteWorld` init (validates & checks symlink-free containment BEFORE disturbing `_PROCESS_ACTIVE_WORLD`), atomic create-once fixtures (`os.link`, read-only `0o444`).
   - `M3-6`: Unified Python execution namespace (`a=2; def twice(): return 2*a`) and canonical memory-address-free `state_digest`.
   - `M3-7`: Incremental attempted/completed step & phase timing preservation on errors (`None` for unreached phases), exception-safe startup & callback-abort `finally`, queue cleanup.

## Part B — Adversarially Audit Milestone 4 (`gateaudit/harnesses.py` + `tests/test_harnesses.py`)
1. **Context-Engineering Correctness (`C0–C3`):**
   - Audit `HarnessConfig`, `HarnessContextBuilder`, `render_chat_messages`, `_mask_observation`, and `default_deterministic_summarizer` for edge cases:
     - Can `C0–C3` diverge prematurely before a trigger fires?
     - What if `C3`'s compaction runs on a long history, or `build_next_prompt()` is called twice on the same step (idempotency / double-billing hazard!)?
     - What if `C2` masks an already empty/short tool output so the placeholder is *longer* than the original, or `C1`/`C2`/`C3` STILL exceeds `max_context_tokens` after intervention?
     - Does `render_chat_messages` faithfully reflect real `Qwen3-8B` chat-template token/prefix invariants (e.g., `role="tool"` vs user/assistant framing, empty `<think>\n\n</think>` prefix traps)?
2. **Divergence & P1 Collapse Diagnostics:**
   - Audit `first_prompt_divergence_step`, `longest_common_prefix_tokens`, `ProxyPolicyConfig`, and `diagnose_proxy_separation` (e.g., tie handling on `top_two_margin == 0`, strict `already_used_fallback` bool check, `ProxyPolicyConfig` validation, mutable inputs, or edge cases where all 4 harnesses pass/fail identically vs. tie on top-2 while diverging on others).

## Required Output Format
1. **Part A Verdict (M2 & M3 Re-Audit):** `CLOSED` / `OPEN` for every M2 & M3 item.
2. **Part B Execution Summary & Blocking Defects (M4):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 2, 3 & 4 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
