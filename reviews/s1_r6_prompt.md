You are conducting **Step-1 Engineering & Scientific Peer Review — Round 6 of 9 (`S1-R6`: Verify M3+M4+M5 Closures + Audit Milestone 6 — Two-Stage Blind Prospective Selector)**.

Run pytest safely under read-only sandbox with:
`PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v`

## Part A — Verify M3, M4 & M5 Closures
1. **M3 closures:**
   - `M3-2`: Unconditional `finally` release + `_safe_respawn_slot` quarantining slots whose respawn itself fails so leases can never strand.
   - `M3-4`: Real `AppWorld` experiment names qualified by `work_root.name` (`pool_run_id`) so concurrent pools sharing `APPWORLD_ROOT` never collide on output directories.
   - `M3-7`: `evaluate()` wrapped in `try/finally` so failed grading time is recorded.
2. **M4 closures:**
   - `M4-1`: `render_qwen3_chat_messages` strips historical `<think>...</think>` blocks prior to `last_query_idx`; `HuggingFaceChatTokenizerAdapter` passes `return_dict=False` and safely extracts `input_ids` if a mapping is returned.
   - `M4-2`: C3 advances `_compacted_count` ONLY by `actual_compacted` turns actually summarized (retaining unsummarized turns cleanly!).
   - `M4-3`: C2 masking compares FULL rendered token counts (`len(_render_strict(cand_msgs)[1]) < cur_len`) rather than isolated output strings.
   - `M4-7`: `first_prompt_divergence_step` checks `is_terminal` / `terminal_reason` BEFORE comparing `token_ids`, returning `terminal_censoring` rather than `token_mismatch`.
3. **M5 closures (`M5-1..M5-5` + recursive subgroup tree forking + polish):**
   - `M5-1 & M5-2`: Live `HarnessContextBuilder` state transferred across splits (replaying prefix actions ONLY into fresh isolated worlds without re-recording turns!). Verify your exact M5-1 chained-compaction reproducer now achieves **TGC=1** in both independent & forked modes AND physical summarizer calls == reported calls!
   - Recursive subgroup sharing: verify 3-arm 8-step tree fork achieves optimal **12 calls** (4 shared all-3 + 4 arm-0 + 4 shared arms 1&2) vs. 24 independent!
   - `M5-3`: 3-way `verdict` (`equivalent | mismatch | inconclusive`), validating modes, `roster_sha256`, full-state digest scope, final assistant answer, collateral, step counters, recoverable errors, compaction events, and non-`ok` timeouts -> `inconclusive`!
   - `M5-4`: Separate `fork_replay_issued`, `fork_replay_completed`, `fork_replay_verified`; `fork_replay_ms` finalized on every exit; structured `replay_mismatch` trace.
   - `M5-5`: Immutable `harnesses` tuple + `summarizers` dict snapshot before any callback + `roster_sha256`.
   - Polish: Variable-width `_hash_tokens` supporting `>= 2**32`, enforced `max_generation_tokens` cap in `MockDeterministicLLM`, `shared_llm_generations` vs `shared_tool_turns`.

## Part B — Adversarially Audit Milestone 6 (`gateaudit/selector.py` + `tests/test_selector.py`)
1. **Binary-Compatible Conditional Transition Model (`ConditionalBitTransitionModel`, `fit_transition_model_from_dev`):**
   - Audit Dirichlet smoothing, probability normalization, floating-point edge cases, `M > 8` guard, mutating `dev_cheap`/`dev_full` inputs, family dependence / cluster correlation on `AppWorld`'s 3-variant families, and `sample_full_matrix` / `sample_cheap_matrix` correctness!
2. **Stage 0 & Stage 1 Blindness, Cost Model & Seed Independence:**
   - Audit `ServingCostModel`: does `predict_full_forked_wall_ms` vs. `predict_audit_wall_ms` make consistent assumptions (e.g., what about wave count for `complete_full` vs. `lazy_row` vs. `atomic_cell`? What about post-P1 partial residency when P1 already ran? Does Stage 0 properly compare `full_forked_no_proxy` at `initial_residency` against `p1 + Stage 1` at `expected_post_p1_residency`? Does Stage 0 have a **Jensen's inequality / oracle-peeking bias** by averaging `min(pred_post.values())` over `n_mc=1` single-draw realizations inside the loop instead of estimating the expected Stage-1 choice? **Check that carefully!!**).
   - Audit `select_stage1_post_proxy` & `select_stage1_cell_count_only`: check `selector_seed` independence, mutability of `transitions` dict (`MappingProxyType`?), `sunk_p1_ms` accounting, `selector_cpu_ms` inclusion in Stage-0 vs. Stage-1 decision, and edge cases (`b_cells`, `delta`, `eta`, `N=1`, all-zero `cheap`, zero-cost models).

## Required Output Format
1. **Part A Verdict (M3, M4 & M5 Re-Audit):** `CLOSED` / `OPEN` for every item.
2. **Part B Execution Summary & Blocking Defects (M6):** Exact file, line number, minimal reproducer, and exact fix.
3. **Non-Blocking Improvements / Polish.**
4. **Milestone 3, 4, 5 & 6 Readiness Verdicts:** `PASS` / `PASS WITH FIXES` / `FAIL` + numeric scores (`1–10`).
