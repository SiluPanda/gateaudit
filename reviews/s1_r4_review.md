**S1-R4: 29 tests passed, but M4 is not ready for scored experiments.** The default harnesses agreed before intervention when replaying the same history. The problem is that the prompts they agreed on are not always the prompts Qwen3-8B would receive. I verified that difference with the pinned tokenizer, including a case where the token **count** matches but the token **IDs** do not.

## 1. Part A Verdict — M2 & M3 re-audit

| Item | Verdict | What closed; what remains |
|---|---|---|
| **M2-3 — Native PULSE** | **OPEN** | The duplicate warm-up refit is gone, held-out logits are checked before sigmoid, and β is computed from prior observations rather than hardcoded to 1. The finite index at `baselines.py:989–992` is correct. But lines **981–985, 1013–1022** still assign infinity and round-robin arms with no *post-warm-up* observation, even when all arms already have paid observations. With one warm-up per arm, estimates `(0.2531, 0.7469)`, equal counts, and `ucb_alpha=1`, the implementation buys arm **0**; the reference index selects **1**. The covariance tracker at **607–633, 1044** is predictable but is not the paper’s Step 3 coefficient. Implement both reference choices or label the method an adaptation. [PULSE Algorithm 1 and Step 3](https://arxiv.org/html/2605.10405v1#S3) |
| **M2-4 — fixed-budget curve** | **CLOSED** | `baselines.py:1236–1259` rejects negative or non-integer accounting fields, mismatched requested budgets, over-budget results, and differing effective budgets within a group. The R3 reproducers now raise `ValueError`. |
| **M2 polish — exact `[1,2]` draw tree** | **OPEN as an end-to-end regression** | `tests/test_baselines.py:23–46` now uses exact unequal-weight probabilities. It calculates only the first helper transition: wealth is `59/40` or `21/40`, both below `3/2`. `second` is unused and no production runner is called for this risk assertion. Zero is consistent with this fixture; the test does not verify the claimed production draw tree. Replay both orders to termination and assert mass, result, and error probability. |
| **M3-1 — split integrity** | **CLOSED** | Counts are read-only, protected splits are a `frozenset`, and both entry points use the canonical descriptor validator. I verified all four split totals and protected flags; swapped family, boolean variant, and mixed split were rejected by **both** verification and partitioning. Official-membership verification still requires supplying the pinned manifest. |
| **M3-2 — leases and envelopes** | **OPEN on exceptional paths** | Normal calls share slot/key leases and verify all six identity fields. But `appworld_pool.py:1188–1202` reserves **before** queue submission and records the lease for cleanup **after** submission. A send failure can strand it. At **1477–1485**, abort cleanup ignores both the receive status and acknowledgment contents before releasing the slot. Register ownership before sending; release only after verified abort or worker replacement. |
| **M3-3 — status and deadlines** | **OPEN** | EOF is now a `transport_error`; recognized backend timeouts have no TGC; dispatch no longer has a chunk barrier and rejects replies consumed past deadline. But **57–61, 586–587** still classify ordinary output by substring rather than trusted execution status. Upstream uses the same string channel for stdout and diagnostics. Synchronous respawn during the scan at **1216–1274** can also delay collection of another worker’s already-completed reply. Separate execution status from text and worker completion time from controller collection time. [Upstream execution path](https://github.com/StonyBrookNLP/appworld/blob/main/src/appworld/environment.py) |
| **M3-4 — real-backend metadata and root** | **OPEN on root wiring** | Contract-double tests confirmed `collateral_intact=None` and the same versioned transcript digest for equivalent batch and interactive runs. At **613**, `setdefault("APPWORLD_ROOT", ...)` preserves an inherited shared root; without one, it selects a fresh private directory with no provisioned task data. Upstream uses that root for **both** data and outputs. Verify both resolved locations at startup. AppWorld itself was not installed in the test venv. [Upstream `PathStore`](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/common/path_store.py) |
| **M3-5 — local initialization and fixtures** | **CLOSED for the original initialization defect; OPEN for guaranteed read-only fixtures** | Validation precedes active-pointer replacement, and `os.link` provides create-once publication. However, **306–309, 323–329** accept existing fixtures without checking their mode or integrity and silently publish after a failed `chmod`. Fail closed if immutability is required. The path check also assumes the resolved root itself is trusted. |
| **M3-6 — namespace and digest** | **OPEN for executable-state equivalence** | Unified globals/locals and the original function-address reproducibility case are fixed. Function encoding at **372–376** omits referenced names, defaults, and closure contents. An ordinary function containing a nested definition also raises `TypeError` during canonicalization of its code constants. Either support that state or label the digest as a narrower projection and do not invalidate a successfully graded episode merely because an optional digest is unavailable. |
| **M3-7 — costs and lifecycle** | **OPEN** | Successful prior steps, normal callback abort, prior-slot startup cleanup, and queue cleanup improved. Batch failed-step duration is still added only *after* `execute` returns (**677–695**); unreached tool time is reported as zero (**746**); interactive errored steps increment `completed` (**1426–1431**). Some slot creation/start failures are outside the cleanup guard (**919–935**). Measure attempted phases in `finally`, use consistent counter semantics, and guard the entire acquisition/teardown sequence. |

## 2. Part B Execution Summary & Blocking Defects — M4

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**29 passed in 0.88 s**: 14 certifier, 7 baselines, 4 pool, 4 harnesses. The checkout was OS-write-protected; system temp remained available to pytest and SQLite. Additional probes ran in memory. No repository files were modified.

**What passed:** On identical short histories, both default suites stayed bit-identical across C0–C3 until C2 first masked at **step 6**. C1 first intervened at **step 12**. Successful sequential repeated builds did **not** call the C3 summarizer twice. Matrix diagnostics also correctly snapshot a reused mutable row buffer.

### M4-1. The renderer and default token IDs are not Qwen3-8B faithful

**`gateaudit/harnesses.py:38–49, 167–175, 218–219, 287–288, 322–324`.** I rendered the pinned official Jinja template and encoded both strings with its actual `tokenizer.json`. No model inference was needed.

| Messages | Thinking | Official / local token count | Result |
|---|---:|---:|---|
| system `S`, user `Q` | on | 15 / 15 | Identical IDs |
| same | off | 19 / 19 | Last ID **271 vs 198** |
| append assistant `A`, tool `O` | on | 31 / 27 | First mismatch after 19 shared IDs |
| same | off | 35 / 31 | First mismatch after 19 shared IDs |

**Minimal repro:** `render_chat_messages([("system","S"),("user","Q")], False)` ends with one newline after `</think>`; the reference emits two. The local renderer also emits a literal `tool` role where Qwen groups tool results in a `user` frame with `<tool_response>` wrappers. The default tokenizer hashes whitespace-delimited chunks, so it hides the newline discrepancy entirely. [Pinned Qwen3-8B tokenizer and template, revision `b968826`](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer_config.json)

**Fix:** Make the pinned model tokenizer’s `apply_chat_template(..., tokenize=True, add_generation_prompt=True, enable_thinking=...)` authoritative for production IDs. Verify the serving layer receives those IDs without re-templating. Record revision and template hash; make the mock tokenizer an explicit test-only choice. Add the four fixtures above plus assistant reasoning history. Do not silently coerce tokenizer outputs via `int(x)`: the current adapter accepts `[True, 1.9, "2", -1]` as `(1,1,2,-1)`.

### M4-2. Step and context limits do not form a terminal contract

**`harnesses.py:231–236, 253–255, 289–301, 322–340`.** With `max_steps=1`, the builder accepts turns 1 and 2 and returns a prompt for **step 3**. All four strategies can return `context_overflow=True` and continue accepting turns. The flag is correct; the claimed deterministic stop is not implemented or consumed elsewhere in the checkout.

For C3, seven turns with 1,000-character observations, keep-one, and a 250-token limit sent **6,006 characters** of turn content to the summarizer without a summarizer-input budget check. With a byte tokenizer and a 500-character returned summary, the resulting prompt was **1,672 tokens**, still over limit.

**Fix:** Give prompt preparation an explicit terminal result for step exhaustion or inadmissible context, and ensure terminal results cannot be submitted for generation. Reserve output capacity against the actual serving limit. For C3, check the protected prefix plus required recent suffix first; separately bound summarizer input and output. If the policy still cannot fit, retain incurred costs and stop rather than silently changing arms or dropping protected content.

### M4-3. C2 masking can cause an overflow that C0 avoids

**`harnesses.py:178–182, 273–282`.** With system `"sys"`, task `"task"`, turns `("x","")`, `("y","")`, keep-one, and a byte tokenizer, C0 used **211 tokens**. C2 replaced the first empty observation with a 57-character marker and used **268**. At a limit of 211, only C2 overflowed.

**Fix:** Specify whether masking is meant to remove information unconditionally or reduce context size. For a compression policy, retain the original when the masked **rendered** prompt is no shorter. For unconditional masking, preregister a compact marker and report expansion-induced stops. Do not silently optimize this choice after measuring the arms.

### M4-4. C3 billing admits invalid usage, and a repeated read changes the event record

**`harnesses.py:185–196, 301–318, 328–340`.** A summarizer returning `SummarizerOutput("x", float("nan"), True, True)` was accepted: cumulative prompt tokens became **NaN**. Fractional and infinite token counts also pass. The implicit mock counts with its own whitespace tokenizer regardless of the generation tokenizer.

On a valid compaction, two consecutive builds produced identical IDs and **one** paid call, but returned call deltas **1 then 0**. There is no demonstrated normal double charge; the hazard is that a preview followed by logging only the second result loses the event from the per-step ledger.

**Fix:** Validate strict nonnegative integer token counts and finite, nonnegative, non-boolean duration before committing state. Require explicit mock mode or actual provider usage and a pinned summarizer configuration. Give each compaction a stable episode/step event ID; repeated reads should reference the same prepared prompt and deduplicated billing event.

### M4-5. Invalid policy values can reverse the P1 fallback decision

**`harnesses.py:139–148, 391–405, 431–441`.** For a collapsed proxy `cheap=[[0,0,0,0]]` and `full=[[1,0,0,0]]`:

- Setting both policy thresholds to `NaN` returns **`ok`**, despite disagreement error **1.0**.
- With default thresholds, `already_used_fallback="False"` returns **`stop_collapsed`** instead of `invoke_single_fallback`.

**Fix:** Validate `ProxyPolicyConfig` at construction: nonempty model IDs, actual booleans, positive strict integer step limits, and finite thresholds in `[0,1]`. Require `type(already_used_fallback) is bool`. Persist fallback use at the experiment level; a diagnostic function with a default argument cannot itself enforce a one-use budget.

### M4-6. A tied leaderboard is classified as identical harness behavior

**`harnesses.py:408–439`.** For `cheap=full=[[1,0,0,0],[0,1,0,0]]`, the proxy is perfect: **six** full-disagreement pairs, **zero** margin errors, totals `(1,1,0,0)`. The decision is nevertheless **`stop_collapsed`**. By contrast, genuinely all-pass or all-fail rows correctly produce zero disagreements and an undefined conditional error rate.

**Fix:** Separate `no_full_disagreement` from `tied_full_leaders`. If the preregistration requires a unique full winner, a tie can still stop the experiment—but report it as an eligibility decision, not proxy collapse. Otherwise apply the committed tie rule and report separation independently. Also rename `identical_column_frac`: line 408 measures the fraction of **tasks on which all cheap candidates agree**, not a fraction of duplicate columns.

### M4-7. Divergence can compare different steps without noticing

**`harnesses.py:348–375`.** Give two one-record trajectories identical token IDs but `step_index=1` and `step_index=9`: `first_prompt_divergence_step` returns **`None`**. Give both records `step_index=4` and different tokens: it returns **1**. A shorter trajectory is also reported as a token mismatch even when there were no two prompts to compare at that step.

**Fix:** Snapshot trajectories, validate task/tokenizer identity and sequential step alignment, and distinguish **token mismatch** from **termination/censoring**. Return the actual step. `longest_common_prefix_tokens` is correct on valid integer IDs; validate those IDs at the boundary rather than allowing Python equality to treat `True` as token `1`.

## 3. Non-blocking improvements / polish

- Report cheap margins on **full-tie rows** separately. I obtained `decision="ok"` and conditional error 0 with a proxy that reversed the aggregate winner solely on those rows. The conditional metric is calculated correctly; it is not a winner-agreement metric.
- Add one integration test that renders, admits or stops, and logs the **same** prompt and compaction event. The four current harness tests use mock tokens and cannot establish that property.
- Keep C3’s mock-summary measurements out of production cost tables, and record the task context supplied to the real summarizer. The current callback receives the summarizer instruction and selected turns, not the protected task instruction.

## 4. Readiness verdicts

| Milestone | Verdict | Engineering quality | Release gate |
|---|---|---:|---|
| **M2 — statistical comparators** | **FAIL** | **8/10** | Curve consistency is repaired. Implement or relabel the remaining Native-PULSE policy differences before publishing a reference comparison. |
| **M3 — isolated worker pool** | **FAIL** | **7/10** | Normal isolation is materially improved. Root provisioning, failure-path ownership, timeout provenance, and cost accounting still prevent reliable scored runs. |
| **M4 — context harnesses and P1 diagnostics** | **FAIL** | **5/10** | Use serving-faithful token IDs, enforce terminal limits, validate billing and fallback state, and distinguish ties and censoring before collecting experimental results. |