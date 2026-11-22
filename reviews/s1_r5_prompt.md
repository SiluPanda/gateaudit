You are conducting **Step-1 Engineering & Scientific Peer Review — Round 5 of 9 (`S1-R5`: Verify M2+M3+M4 Closures + Audit Milestone 5 — Common-Prefix Trajectory Forking & Equivalence Harness)**.

Run pytest safely under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify M2, M3 & M4 Closures
1. **M2 closures:**
   - `M2-3`: Verify post-warm-up finite UCB index (`est + sqrt(ucb_alpha / n_tot_c)`) no longer forces `+inf` round-robin on already-warmed arms (your exact `(0.2531, 0.7469)` reproducer selects arm 1!), explicit `Native-PULSE-adapted` label, and end-to-end production `run_row_alpha_adaptive` exact `[1,2]` draw-tree test.
2. **M3 closures (`M3-2..M3-7`):**
   - `M3-2`: Lease registered before `req_q.put` with send-failure cleanup + verified `abort_session` envelope before releasing slot (respawning on unverified abort).
   - `M3-3`: Removed stdout substring timeout guessing; `timeout_seconds=None` on real `AppWorld` so supervisor deadline is sole trusted authority; ready replies drained BEFORE synchronous respawn of timed-out slots; `worker_finished_ts` separated from controller lag.
   - `M3-4`: Explicit verified `appworld_data_root` containing `data/` required for `backend='appworld'`.
   - `M3-5`: Fail-closed read-only fixture verification (`mode & 0o222 == 0`, no swallowed `chmod` error).
   - `M3-6`: Canonical function serialization including `co_names`, `co_freevars`, defaults, kwdefaults, closures & nested code objects + graceful `LOCAL_DB_ONLY_DIGEST_VERSION` fallback for opaque Python objects without discarding valid TGC.
   - `M3-7`: Failed-step duration recorded in `finally`, `tool_exec_ms=None` when `attempted==0`, interactive errored steps NOT incrementing `completed`, and guarded `_WorkerSlot.spawn()`.
3. **M4 closures (`M4-1..M4-7`):**
   - `M4-1`: Qwen3-8B `b968826`-faithful renderer (two trailing newlines after `</think>`, `<tool_response>` inside `user` turn), `HuggingFaceChatTokenizerAdapter` authoritative contract, strict nonnegative int `_validate_token_ids`, byte-exact `MockTestTokenizer`.
   - `M4-2`: Enforced terminal step/context contract (`admissible_prompt_tokens = max_context - max_gen`, `record_turn` refuses terminated episodes, bounded C3 summarizer input budget).
   - `M4-3`: Compression-preserving C2 masking (replaces only when strictly shorter in tokens).
   - `M4-4`: Strict `SummarizerOutput` validation + idempotent cached step `RenderedPrompt` with stable `CompactionEvent.event_id`.
   - `M4-5`: Strict `ProxyPolicyConfig` validation + strict bool `already_used_fallback` + persistent `ProxyFallbackTracker`.
   - `M4-6`: Separate `stop_no_full_disagreement` vs `stop_tied_full_leaders` vs `stop_proxy_collapsed`, `all_candidates_agree_frac`, and `proxy_margin_error_rate_on_full_tie_rows`.
   - `M4-7`: Step-aligned, tokenizer-checked `first_prompt_divergence_step` separating `token_mismatch` from `length_censoring`, plus strict int `longest_common_prefix_tokens`.

## Part B — Adversarially Audit Milestone 5 (`gateaudit/forking.py` + `tests/test_forking.py`)
1. **Forking Correctness & Equivalence Edge Cases:**
   - What if `harnesses[0]` finishes or hits `max_steps` / `context_overflow` while `harnesses[1..]` are STILL running, OR `harnesses[0]` diverges at turn 4 while `harnesses[1]` and `harnesses[2]` stay identical through turn 8 (multi-stage/tree forking vs. single-fork-point)?
   - What if C3 compaction runs during the lockstep check (`rps = {h.name: builders[h.name].build_next_prompt() ...}`) at the exact step of divergence — check whether C3's summarizer is billed TWICE (once inside `builders[C3]` during lockstep and AGAIN inside `_run_single_branch_from_prefix` when C3 builds a fresh `HarnessContextBuilder`!) — **WAIT: audit that carefully!!**
   - What if the shared prefix fails with `world_error` or `timeout`, or has a recoverable step error on turn $k$ — does replay match?
   - What about `MockDeterministicLLM` KV-cache simulation, token-ID hashing (`to_bytes(4, ...)` for large token IDs?), and `verify_fork_equivalence` completeness (e.g., comparing `summarizer_calls`, `collateral_intact`, `attempted_steps` / `completed_steps`, `kv_cached_tokens`)?
   - What about parallel vs. sequential execution of forked child branches (wall-clock timing realism)?

## Required Output Format
1. **Part A Verdict (M2, M3 & M4 Re-Audit):** `CLOSED` / `OPEN` for every item.
2. **Part B Execution Summary & Blocking Defects (M5):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 2, 3, 4 & 5 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
