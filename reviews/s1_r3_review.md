**M1’s two residual defects are closed. M2 still has a comparator-fidelity issue and a ledger-consistency issue. M3 is not ready for scored runs:** the pool can attribute a reply to the wrong episode, and a timeout reported by AppWorld itself can become an ordinary `TGC=0`.

## 1. Part A Verdict — M1 & M2 re-audit

| Item | Verdict | Evidence |
|---|---|---|
| **M1 B1 — completion provenance** | **CLOSED** | Both R2 atomic reproducers now return winner **2**, `determined_among_survivors=True`, `globally_determined=False`, `relies_on_statistical_elimination=True`, `early_certificate=False`, `used_completion=True`, at **5 cells / 5 waves**. The row completion case is also fixed. `certifier.py:404–438` checks the wave-entry survivors before pruning. Across 12,000 additional runs of the four M1 and two adaptive runners, independent score bounds and oracle logs agreed with the tested flags and costs. |
| **M1 B2 — reused row buffer** | **CLOSED** | The supplied generator now commits `[(0,1),(1,0)]`, not two copies of its last row. `certifier.py:102–139` copies each row before advancing the outer iterator and still detects inconsistent declared lengths. |
| **M1 B3 / B4 / B5** | **CLOSED / CLOSED / CLOSED** | The exact-arithmetic, streaming-ledger, and context-independent rounding regressions pass. No new M1 blocker found. |
| **M2-1 — UCB-E** | **CLOSED** | The R2 witness reports empirical means **`(0.5,0.0)`**. For singleton waves, the arm sequence changes from `0,1,0,0` at `ucb_a=0` to `0,1,0,1` at `100`. With three arms, ranks `[2,0,1]`, and first-wave size 7, initialization is `1,2,0,1,2,0,1`: counts differ by at most one. |
| **M2-2 — Native validation and divergence** | **CLOSED for the reported defects** | Invalid tie ranks, NaN `ucb_alpha`, NaN `reg`, invalid embeddings, and `budget < M` all fail with **zero oracle cells spent**. History widths 0 and 1 raise `NativePulseUnavailableError`. The R2 divergent fit raises rather than returning a NaN model. |
| **M2-3 — Native refit and Lemma 1** | **CLOSED for refitting and the one-step identity; OPEN for “faithful Native-PULSE”** | A production trace verified 15 candidate fits used only already-paid observations. At all 14 post-warm-up draw prefixes checked, averaging over the remaining row choices gave the residual-population mean in exact arithmetic. But `baselines.py:984–990, 1041–1044` uses an empirical-σ index and fixes Native `beta=1`; the reference selects by `estimate + sqrt(a / observed_count)` and computes a predictable coefficient. Implement the reference policy or label this a refitted PULSE adaptation. The identity does not establish reference-policy equivalence. [PULSE Algorithm 1 and §3](https://arxiv.org/html/2605.10405v1#S3) |
| **ALPHA — prefix predictability and risk** | **CLOSED for the R2 trace defect** | The old changed-future-row example now executes the same first two bets. Across 936 row and 1,736 atomic η calls, matching pre-draw histories gave matching null-slack inputs and η. Exact PPS enumeration over 2,048 small configurations at δ = `2/3` gave maximum risks **`1/2` row, `2/5` atomic**. At δ = `1/5`, a weighted three-candidate case gave **0 row, `2/189` atomic** over 6 and 5,040 paths respectively. These are finite checks, not a general proof. |
| **M2-4 — curve integrity** | **OPEN, narrowed** | Grid snapshotting, mixed-method rejection, and the upper-budget checks work. But `baselines.py:1238–1254` ignores the result’s own requested budget, accepts negative costs, and labels a whole budget group with its first effective budget. Two ordinary UCB-E runs with `M=2`, requested budget 4, and `N=1` then `N=2` produce **`effective_budget_cells=2`, `mean_paid_cells=3`**. Fix: require strict nonnegative accounting, `result.requested_budget_cells == req_b`, and a common effective budget per reported point, or group by effective budget. |
| **Max-first tie handling** | **CLOSED** | `[1.5e-12, .75e-12, 0]` with ranks `(2,1,0)` now selects **1**, not 2. |

## 2. Part B Execution Summary & Blocking Defects — M3

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**26 passed in 0.86 s**: 14 certifier, 7 baseline, 5 pool. I ran the command with OS-enforced write protection on the checkout and a writable system temp directory for pytest, SQLite fixtures, and worker outputs. No source files were modified.

The tests establish a useful positive result: four spawned local workers can run the same task under different experiment names without mixing the tested SQLite states; a parent-detected timeout yields `tgc_pass=None`; and the replacement worker completes its next episode. They do **not** establish cross-call reservations or real-backend grading integrity.

### M3-1. A split can pass verification while splitting real scenario families across cohorts

**`gateaudit/appworld_pool.py:37–57, 96–129, 139–153`.** The four task/family counts are correct: **90/30, 57/19, 168/56, 417/139**. The protected flags are correct for valid descriptors. Both `n_cohorts` and `seed` reject bools; an empty split or partition is rejected, while grouping an empty input returns `{}`. [Upstream split-count tests](https://github.com/StonyBrookNLP/appworld/blob/main/tests/package/test_load_task_ids.py)

**Minimal witness:** take the synthetic dev split and swap only the `family_id` fields of the second variants of two families. `verify_split_counts("dev", tasks)` still returns **`(57,19)`**. Partitioning into 19 cohorts then splits **two task-ID-defined families** across cohorts. A duplicate `variant_index`, `variant_index=True`, and an empty task ID also passed in separate checks. Direct partitioning accepts mixed split labels.

**Fix:** use one descriptor validator at both entry points. Check unique nonempty task IDs, strict variant indices, one split, and exactly `{1,2,3}` per complete family. Derive or cross-check family and variant from the canonical task ID; upstream provides `task_id_to_generator_id`. For official runs, compare membership against the pinned split manifest, not just its cardinality. Make the counts read-only and `PROTECTED_SPLITS` a `frozenset`. [Upstream scenario-ID convention](https://github.com/StonyBrookNLP/appworld/blob/main/guides/generating_base_database_and_tasks.md)

### M3-2. Neither worker ownership nor reply identity spans the two public APIs

**`appworld_pool.py:730–740, 751–783, 827–879`.** The duplicate-key set exists only within one batch call. An interactive session has no slot lease or active-key reservation. Replies have no request, session, or worker-generation ID; the batch consumer labels a reply with the *expected* task and experiment without verifying the returned identity.

**Minimal contract test:** with an inert dispatcher, reserve a slot and `(experiment, task)` for a session. A second submission through either entry point must reject or wait without sending. There is no reservation consulted by either method today. This finding is from source inspection, not an induced live race. Fresh queues on ordinary respawn are a positive feature, but do not fix simultaneous consumers.

**Fix:** give a single dispatcher ownership of queues. Atomically reserve slots and keys across both APIs; hold session leases through close or abort. Echo and validate request ID, command type, generation, and episode identity. Release in `finally`, including callback failures. If separate pools may share an output root, use unique per-run directories or an interprocess reservation as well.

### M3-3. Timeout provenance is wrong in both directions

**`appworld_pool.py:426–435, 535–540, 727–728, 762–799, 829–886`.**

- **Backend timeout → ordinary score.** Upstream `execute()` can return a timeout diagnostic as a **string**. Using an in-memory AppWorld contract double that returned that diagnostic and a failed tracker, both episode modes produced **`tgc_pass=0, error=None`**. The adapter never distinguished the backend timeout from ordinary output. [Upstream execution path](https://github.com/StonyBrookNLP/appworld/blob/main/src/appworld/environment.py)
- **Transport failure → timeout.** An inert response queue raising immediate `EOFError` produced **`timed_out=True`** with the message that the episode had timed out after 15 seconds. No deadline had elapsed.
- **Late completion → accepted result.** Responses are collected in slot order. `max(0.05, remaining)` grants time after a deadline, and no completion timestamp is checked before accepting a queued reply. Batch timeout validation also omits finiteness; interactive `step_timeout_s` has no equivalent validation.

**Fix:** use finite positive deadlines and completion-driven collection. Distinguish deadline expiry, dead worker, transport/protocol failure, recoverable agent error, and valid grading. Obtain backend timeout status through a trusted adapter signal, or make the supervisor the sole execution deadline; arbitrary printed text is not a reliable status channel. Infrastructure failure or timeout must produce **no binary observation**.

### M3-4. The real API calls match upstream, but the reported collateral and state do not

**`appworld_pool.py:419–441, 566–575`.** `AppWorld(task_id=..., experiment_name=...)`, `execute(code) -> str`, `evaluate(suppress_errors=True) -> TestTracker`, boolean `tracker.success`, and `close()` match the upstream sources checked. A remote dictionary is converted back into a tracker by `AppWorld.evaluate`; **switching to `eval_res["success"]` would be a regression**. `appworld` is not installed in this venv, so this was a source and contract-double check, not a real dataset run. [Tagged environment implementation](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/environment.py) · [Tagged `TestTracker`](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/evaluator.py)

**Minimal witness:** run the same contract double and action through both modes. The batch digest hashes task, outputs, and TGC; the interactive digest hashes only task and TGC. I observed different digests for equivalent runs. Neither hashes backend state. Also, an unmet goal with intact collateral is reported as `collateral_intact=False` because that field simply copies aggregate success.

**Fix:** keep `.success` for aggregate TGC. Derive collateral from a separate documented check or return `None`/unavailable. Use one versioned state-snapshot contract in both modes; call transcript hashes *transcript hashes*. Configure and verify the real backend’s output root explicitly: the local pool’s `work_root` is not passed to these constructors. Pin a supported AppWorld version and add an opt-in **dev-split** integration test before collecting real scores.

### M3-5. Local-world initialization and filesystem ownership are not failure-safe

**`appworld_pool.py:185–215, 236–258, 340–348`.** The constructor closes the old world and publishes `self` **before** validating identifiers or acquiring a connection. Injecting a validation error left `_PROCESS_ACTIVE_WORLD` non-`None`. A later close can encounter an object without `closed` or `conn`. The lexical identifier check helps on the local path, but it is not a filesystem containment check. The fixture is described as immutable; an existing file is trusted and `replace()` can overwrite an existing fixture rather than enforce create-once publication.

**Fix:** validate identifiers and trusted root containment before disturbing the active world, initialize cleanup-safe fields, and publish the pointer only after successful construction. Close partial resources on failure. Give runs private owned directories; refuse symlinked or unexpected destinations before destructive reset. Publish verified fixtures atomically without clobbering an existing base, and open bases read-only while keeping clones writable. Apply the same parent-side identifier validation to both backends instead of coercing inputs with `str()`.

### M3-6. The local digest is not a reproducible commitment to executable state

**`appworld_pool.py:293–328`.** Two fresh worlds executing only `def identity(x): return x` produced **different digests**: `repr(function)` includes process/object identity. Selected namespace entries are omitted, and `repr` does not specify mutable-object identity or aliasing. There is also a basic execution mismatch: after `a=2; def twice(): return 2*a` entered as two lines, a later `print(twice())` raises `NameError` because `exec` uses different globals and locals.

**Fix:** define what is committed. Canonically serialize the supported database and namespace types, explicitly reject or mark unsupported state, and version the digest. Use a persistent unified namespace if ordinary Python function semantics are intended. A spawned process isolates interpreter state; restricted builtins are **not** an OS security boundary for untrusted actions. Keep this backend trusted-test-only unless execution is separately contained.

### M3-7. Exceptions erase costs; teardown does not guarantee resource release

**`appworld_pool.py:463–489, 548–555, 619–657, 687–694, 854–899`.** A batch episode that completes one step and then raises reports **zero steps and zero component costs**. Interactive step errors are passed transiently to the callback but are absent from the terminal record. A callback exception has no session-abort `finally`. On startup, failure in a later slot has no pool-level cleanup for earlier slots; shutdown can drop a process reference after a timed join without verifying exit.

**Fix:** record attempted/completed steps and elapsed phases incrementally, including failed attempts. Mark unavailable costs unknown rather than zero. Preserve recoverable step errors separately from fatal infrastructure errors. Construct slots under exception-safe ownership, verify shutdown acknowledgments, reap surviving processes, and close queue resources. Report worker service time, controller/callback time, restart time, and batch wall time separately: overlapping episode spans are not additive, and the current interactive and batch `wall_elapsed_ms` have different scopes.

## 3. Non-blocking improvements / polish

- `tests/test_baselines.py:23–35` calls a 200-seed check with weights `[2,2]` an *exact unequal-weight draw tree*. Rename it and check in a small rational enumeration alongside it. The independent enumeration passed; the repository test does not establish that result.
- Native refits the initial warm-up observation set twice (`baselines.py:964, 995–998`). Also check held-out logits for finiteness at prediction creation, rather than waiting for final argmax to reject a nonfinite score.
- Replace the pool’s chunk barrier with dispatch to the next free slot once ownership and deadline handling are correct. Add deterministic fake-clock and fake-transport tests before adding more timing-sensitive subprocess tests.

## 4. Readiness verdicts

| Milestone | Verdict | Score | Release decision |
|---|---|---:|---|
| **M1 — certified engine** | **PASS** | **9/10** | Both R2 residuals closed; no new blocker found. |
| **M2 — statistical comparators** | **FAIL** | **7/10** | UCB-E, adaptive betting, and Native input safety improved. Fix curve consistency and implement or relabel the Native comparator before publishing comparisons. |
| **M3 — isolated AppWorld pool** | **FAIL** | **5/10** | The local happy path works. Split integrity, cross-call ownership, timeout grading, and state/cost provenance must be reliable before worker outputs enter the certified engine. |