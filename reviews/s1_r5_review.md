**S1-R5: 31 tests passed, but forked execution is not equivalent to independent execution.** With a deterministic model, deterministic summarizer, and local SQLite workers, I reproduced a branch that scores **TGC 1 independently and TGC 0 when forked**. The child replays the world actions but loses the context builder’s compaction history. I also confirmed the billing concern: a nonleader C3 summary can be **computed twice and reported once**.

## 1. Part A Verdict — M2, M3 & M4 closures

| Item | Verdict | Verification |
|---|---|---|
| **M2-3 — adapted PULSE and exact draw tree** | **CLOSED** | The R4 witness now pulls arms `[0,1,1]`: after equal warm-up, estimates near `(0.2531, 0.7469)` select arm **1**. Only arms with zero *total* observations get forced initialization. The output label is `Native-PULSE-adapted` (`baselines.py:982–997, 1018–1023, 1187`). `tests/test_baselines.py:23–51` now drives the production runner through both `[1,2]` PPS orders, with total mass **1** and wrong-winner mass **0**. |
| **M3-2 — lease/send/abort cleanup** | **OPEN, narrowed** | Registration now precedes `put`, and an abort acknowledgment is verified before ordinary release. But a send failure removes the in-flight entry **before** `respawn()`; if replacement startup also fails, release is skipped. The abort recovery path has the same dependency (`appworld_pool.py:1281–1303, 1404–1408, 1564–1578`). Quarantine the failed slot and release ownership in an unconditional `finally`. |
| **M3-3 — timeout authority and completion order** | **CLOSED for the requested batch repair** | No stdout substring guessing. Both real constructors receive `timeout_seconds=None`; batch processing drains ready replies before restarting timed-out slots and uses `worker_finished_ts` rather than controller receipt alone (`appworld_pool.py:737–739, 780–804, 830–832, 1310–1388`). Interactive RPC deadlines still measure receipt, so do not interpret them as worker-only execution time. The upstream `None` setting disables the local execution timer. [AppWorld execution implementation](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/environment.py) |
| **M3-4 — real AppWorld root** | **OPEN for output isolation** | A resolved root containing `data/` is checked, but it can come from inherited `APPWORLD_ROOT` rather than the explicit argument. Real constructors use the shared root and unqualified experiment name, not the private pool run directory (`appworld_pool.py:651–661, 737–739, 1094–1109`). Two pools can therefore target the same real outputs. Qualify backend experiment names by run/pool or provision private output workspaces. [Upstream data and output paths](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/common/path_store.py) |
| **M3-5 — fixture permissions** | **CLOSED** | Existing writable fixtures are rejected, `chmod(0o444)` errors propagate, and publication uses a no-clobber hard link (`appworld_pool.py:296–332`). This verifies permissions, not dataset provenance. |
| **M3-6 — function state and digest fallback** | **CLOSED for the specified repair** | Names, free variables, defaults, keyword defaults, closures, and nested code objects are encoded. An opaque object preserved valid TGC with explicit `LOCAL_DB_ONLY_DIGEST_VERSION` (`appworld_pool.py:335–405, 568–604`). A DB-only digest is **not** evidence of equivalent Python state. |
| **M3-7 — counters, timing, startup** | **OPEN for full cost provenance; named step fixes pass** | Failed-step time is accumulated in `finally`, zero-attempt tool time is `None`, interactive errors no longer increment completed steps, and `spawn()` is guarded. Failed grading can still lose elapsed grading time (`appworld_pool.py:725–753, 983–1010, 1513–1518`). Real-backend phase clocks were not validated in a live AppWorld run. |
| **M4-1 — rendering and token adapter** | **OPEN** | Tool grouping, the two trailing newlines, strict IDs, and byte-exact mock are repaired. The manual renderer still retains historical reasoning that the pinned template removes. Also, `HuggingFaceChatTokenizerAdapter` assumes `tokenize=True` returns a list; with the documented dictionary-returning default it validates `"input_ids"` as a token and raises `ValueError` (`harnesses.py:88–89, 152–158`). Pass `return_dict=False` or extract and validate `input_ids`; test reasoning history as well as delimiters. [Pinned Qwen template](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/tokenizer_config.json) · [HF tokenizer API](https://huggingface.co/docs/transformers/main_classes/tokenizer#transformers.PreTrainedTokenizerBase.apply_chat_template) |
| **M4-2 — terminal contract and bounded C3 input** | **OPEN** | Step limits, generation reserve, and rejection after termination work. But when only turn 1 fits a compaction request for turns `(1,2)`, the summarizer receives `(1,)`, the event claims `(1,2)`, and turn 2 disappears. Advance by the turns **actually summarized**, retaining the rest or stopping explicitly (`harnesses.py:563–570, 594–615`). |
| **M4-3 — strictly compressive masking** | **OPEN on the actual tokenizer** | The empty-output witness is fixed. For old output `"\n\n" + "X\n"*14 + " "`, the pinned Qwen tokenizer measures **30 → 29** IDs on isolated content, but the complete C0/C2 prompts measure **73 → 74**. Line **530** compares the wrong quantity. Compare the fully rendered alternatives before accepting the mask (`harnesses.py:526–535`). |
| **M4-4 — billing and idempotence** | **CLOSED within one builder** | Strict `SummarizerOutput` validation and same-object prompt/event caching work (`harnesses.py:176–191, 477–484, 594–615`). M5 discards that builder, which is a separate defect. Event IDs also need a run identifier before cross-run deduplication. |
| **M4-5 — fallback policy** | **CLOSED for serial use** | Strict policy and boolean validation work; the same `ProxyFallbackTracker` invokes fallback once, then stops. Its state is per tracker instance, not durable across restarted experiments. |
| **M4-6 — collapse distinctions** | **CLOSED** | No full disagreement, tied leaders under a unique-winner policy, and proxy collapse are distinct. The agreement fraction and full-tie margin-error statistic are present. The latter’s denominator is tied **task–candidate-pair observations** (`harnesses.py:800–845`). |
| **M4-7 — divergence/censoring** | **OPEN** | Alignment, tokenizer/template checks, unequal-length handling, and strict LCP IDs work. With max steps 1 versus 2, however, two records exist at step 2: a terminal sentinel and a real prompt. Lines **708–715** compare their IDs and report `token_mismatch` although only one model request exists. Process terminal flags before comparing tokens. |

## 2. Part B Execution Summary & Blocking Defects — M5

```sh
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='--capture=sys -p no:cacheprovider' .venv/bin/pytest -v
```

**31 passed in 1.25 s**, including both checked-in forking tests. The checkout was OS-write-protected; pytest and SQLite had a writable system temp directory. Additional checks used real local workers, deterministic mock models, and finite failure doubles. No repository files were modified. No live AppWorld dataset or GPU inference run is claimed.

### M5-1. A child loses compaction state; this changes the scientific outcome

**`gateaudit/forking.py:211, 229–255, 420–424, 543–560`.** The leader prepares every harness’s next prompt. After divergence, the child creates a **fresh** builder and records replayed turns without restoring its previous summary, compaction boundary, or already-prepared prompt.

**Minimal deterministic reproducer:** use two `working_memory` harnesses with `max_steps=3` and `4`, `compaction_trigger_tokens=1`, `compaction_keep_recent=1`, and ample context. Use these callbacks with `MockTestTokenizer`:

```python
def summarize(system, task, turns):
    text = "(" + "|".join(t.tool_output for t in turns) + ")"
    return SummarizerOutput(text, 8, 2, 1.0)

def policy(ids, prompt, seed):
    action = "api_set('status','done:'+TASK_ID)" if "((7)|7)" in prompt else "print(7)"
    return "A", action
```

Both share three actions. At step 4 the short leader stops. Independently, the long arm chains its previous summary and sees `((7)|7)`; the fresh child summarizes raw turns and sees `(7|7)`. **Independent long-arm TGC: 1. Forked long-arm TGC: 0.** The current verifier correctly rejected this particular run.

**Fix:** transfer the nonleader’s existing builder and cached split-step prompt to the child. Replay prefix actions **only into the new world**; verify their observations without recording them a second time into the already-advanced builder. If serialization is necessary, checkpoint the summary, compaction boundary, turns, terminal state, prepared prompt, and event ledger together.

### M5-2. C3 actually runs twice but the ledger counts it once

**`gateaudit/forking.py:306–307, 422, 546–560`.** With C0 followed by C3, keep-one, trigger-one, and three actions, a counting summarizer saw the same turn `(1,)` **twice** in forked mode; the C3 trace reported **one** call. Instrumenting the checked-in end-to-end fixture also found **3 actual forked calls versus 2 reported** while `verify_fork_equivalence` passed.

This is **not** a double charge in the returned trace. It is duplicate physical work and an **undercharge**. The leader’s same-builder reread is cached; it is the nonleader reconstruction that pays again.

**Fix:** reuse the prepared builder as above. Separately record each physical summarizer invocation, provider usage, duration, and run-scoped event ID. Keep logical branch attribution separate from physical costs. `BranchExecutionTrace` currently drops summarizer prompt and completion token usage altogether.

### M5-3. “Equivalent” can mean different answers, different collateral, or two failed runs

**`gateaudit/forking.py:135–163, 498–541, 588–626`.** Three short checks exposed the boundary:

- Two clients returned different final assistant answers with `action_code=None`. No later prompt incorporated either answer. The verifier returned **`equivalent=True`**.
- Replacing a trace’s collateral flag, attempted/completed counts, recoverable errors, digest kind, and summarizer accounting still returned **true**. Even `verify_fork_equivalence(independent, independent)` is accepted.
- A scripted timeout on the first shared action produced no binary score, correctly. But the leader’s failed evaluation was copied to every harness under the leader’s experiment name, and comparison with matching independent failures returned **true**. That is not successful trajectory-equivalence evidence.

**Fix:** distinguish `equivalent`, `mismatch`, and `inconclusive`. Validate modes, task, expected roster, backend/digest scope, and successful completion before certifying equivalence. Compare logical generation outputs **including the final answer**, tool observations/errors, termination, collateral, attempted/completed steps, and logical compaction events. Represent shared failure as one physical failed attempt with dependent branches—not as separate successful evidence. An output transcript or DB-only digest cannot establish full interpreter-state equivalence.

Do **not** require raw KV hits, paid LLM calls, or wall times to match between modes: the optimization is supposed to change them. Validate those against physical call records and separately reconcile attribution.

### M5-4. Failed replay reports work that never happened

**`gateaudit/forking.py:222–252, 281–310`.** A child whose session failed to open returned **`attempted_steps=0`, `fork_replay_steps=2`, `fork_replay_ms=0`**: line 309 reports the planned prefix length. The timer is finalized only after the entire prefix is observed. A changed replay observation is detected, but the subsequent exception discards the task summary and its incurred costs.

**Positive control:** ordinary recoverable `1/0` steps replayed consistently on local workers; a changed observation was rejected, not silently accepted.

**Fix:** count replay actions issued, completed, and output-verified separately. Finalize elapsed cost on every exit, retain a structured replay-failure record, and do not continue a child past an unverified prefix.

### M5-5. The run plan is mutable after validation

**`gateaudit/forking.py:173–190, 325–331, 378–383, 422, 523–545`.** Start either public runner with a list `[A,B]`; on its first invocation let the model callback remove `B` from that caller-owned list and return `("Done", None)`. **Both runners returned only trace `A`** despite initially validating two harnesses. Comparing the resulting key sets cannot recover the missing experiment arm.

**Fix:** snapshot the harness tuple and summarizer mapping before validation or callbacks. Persist the committed roster/configuration fingerprint in each task summary and verify against it, not just against the other summary’s returned keys.

### Execution and performance claims: single split, serial children

**`gateaudit/forking.py:329–345, 490–497, 543–562`.** A short leader **does not inherently truncate its followers**: I verified both leader step-limit and leader context-overflow cases where the longer follower continued and matched independent execution.

The implementation nevertheless forks only once and waits for each child session sequentially. With three eight-step arms, the leader diverging at step 4 and the other two identical through step 8, I measured **24 independent calls, 18 current forked calls, and 13 required by recursive sharing**. The 18-call result was semantically correct. `total_wall_ms` measures the actual **serial controller schedule**, not parallel branch critical-path latency.

**Fix or scope the claim:** partition active harnesses at each shared-state node by terminal status and exact generation request; continue sharing within identical subgroups. Schedule independent subgroups on leased slots if measuring parallel performance. Otherwise label the baseline **single-split, sequential replay**.

## 3. Non-blocking improvements / polish

- **Token hashing:** `forking.py:166–170` raises `OverflowError` for `2**32`, although the tokenizer contract accepts that nonnegative integer. Enforce the same vocabulary/range at admission or use a versioned, unambiguous variable-width encoding.
- **Mock KV and generation limits:** `forking.py:108–128` computes the longest matching prefix over previously submitted **prompts**. It is not a radix-trie implementation or measured backend KV reuse. It also reported **20 completion tokens for a cap of 1** on an 80-byte mock answer. Enforce the cap and request/response token invariants; label simulated milliseconds separately from elapsed milliseconds.
- Distinguish **shared generations** from **shared completed tool turns**. A shared immediate `agent_done` saves model calls but reports `shared_prefix_steps=0`. Both counters are useful.

## 4. Readiness verdicts

| Milestone | Verdict | Score | Release decision |
|---|---|---:|---|
| **M2 — statistical comparators** | **PASS** | **9/10** | The finite-index witness, adapted-method label, curve checks, and requested production draw-tree regression are in place. |
| **M3 — isolated worker pool** | **FAIL** | **7/10** | Real output isolation and recovery-failure ownership remain open; live backend cost provenance is not established. |
| **M4 — context harnesses** | **FAIL** | **7/10** | Fix silent loss of unsummarized turns, production tokenizer return handling, rendered-context masking, and terminal/censoring classification. |
| **M5 — trajectory forking** | **FAIL** | **5/10** | The decisive gate is the deterministic **TGC 1 → 0** reproduction. Preserve builder state and reconcile actual work before using forked outcomes or savings in experiments. |