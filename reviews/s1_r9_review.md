# GateAudit S1-R9 blind audit

**Sign-off: NO-GO for starting the bounded real `AppWorld dev` pilot on this checkout. GO for Step-2 adapter development and zero-GPU repairs only. `test_normal` stays on HOLD; `test_challenge` stays deferred.**

Three findings drive that decision: the runner can violate the advertised risk bound at an accepted value of \(\delta\); the fork verifier can certify equivalence without establishing generated-token or Python-state identity; and the confirmatory gate can authorize Row 2 when utility **fails on the deployment mixture used to calculate the cost result**. These are reproducible software defects, not consequences of lacking an H100.

I did not read `reviews/`, modify files, run real AppWorld tasks, or launch a GPU job. All split-labeled probes below used synthetic descriptors and data.

## Execution summary

All Python runs used `PYTHONDONTWRITEBYTECODE=1`.

| Verification | Observed result |
|---|---|
| `.venv/bin/pytest -v -p no:cacheprovider` | **Exit 1 before collection.** Pytest’s default output capture could not create a temporary file. |
| `.venv/bin/pytest -v -s -p no:cacheprovider --tb=line` | **44 collected: 36 passed, 5 failed, 3 setup errors.** All eight non-passes reported `FileNotFoundError: No usable temporary directory`. The failures were two pool and three fork tests; the setup errors were one each in pool, certifier, and runner tests using `tmp_path`. These are environment-blocked tests, not eight demonstrated implementation regressions. Nor is this a green suite. |
| `.venv/bin/python scripts/run_dry_e2e_pilot.py` | **Exit 1.** M1/M2 completed: row **63** cells, atomic **48**, ALPHA **64**, PULSE and UCB-E winners both **0**. The pilot stopped at `scripts/run_dry_e2e_pilot.py:108` creating the pool temporary directory. It did **not** complete end to end. |
| `bash scripts/launch_h100_pilot.sh --dry-run` | **Exit 0.** Printed the pinned model revision, BF16/FA3 deterministic command, 60-minute *requested* cap, eight world workers, and launched nothing. Regime-B dry-run also exited **0**. |
| Launcher negative controls | Bad regime, conflicting modes, zero wall cap, port 65536, context 100, workers 65 and `NaN` memory fraction: **exit 2**. `test_challenge`, `test_normal` without a manifest, and a missing manifest path: **exit 3**. `--execute` on this host: **exit 4**, no `nvidia-smi`. Unknown flag and missing flag value rejected with **exit 1** here because the usage heredoc itself could not create a temp file. |
| Launcher false accepts | Memory fraction `0.0`, workers `2^64+1`, port `2^64+30000`, context `2^64+32768`, and `GATEAUDIT_SGLANG_PIN=not-a-version` each printed **“Preflight checks passed,” exit 0**. |
| Independent in-memory integration | **100/100** runner/direct-certifier comparisons matched winner, accounting and verdict flags. Eight synthetic protected records passed JSON round-trip route verification and contained no plaintext task IDs in the normal path. The pilot’s M6–M8 computations, run separately without filesystem I/O, produced `full_oracle_matrix` on the simulator and **Row 1, authorization false** for the synthetic bundle. This does not substitute for the failed original smoke command. |

**Independent statistical controls.** I enumerated every binary \(2\times2\) cheap/full matrix pair and both rank orders, with row weights `(2,1)`, wave cap 2 and \(\delta=2/3\), branching the production implementations under the **ideal successive-PPS law**. Across 512 cases per method:

| Method | Terminal paths | Maximum exact wrong-winner probability |
|---|---:|---:|
| Row CPPS | 960 | \(1/2\) |
| Atomic CPPS | 2,976 | \(3/5\) |
| Row ALPHA | 960 | \(1/3\) |
| Atomic ALPHA | 3,072 | \(2/5\) |

All four passed that check, including reverse-order callback replies and independent paid-cell/wave accounting. Proposition 3 returned exact coefficients `(31/16, 7/8)` on a separate fractional fixture. A mocked-filesystem probe of M1’s JSONL writer observed one replacement on success and **no replacement** plus temp cleanup on a mid-stream `NaN`; actual filesystem atomicity was not exercised.

## Blocking defects

### 1. The production randomness does not implement Theorem 1’s law for the full accepted risk range

**`gateaudit/runner.py:1026–1037`; `gateaudit/certifier.py:221–237,263–279`.** The default runner draws **four bytes once**, then the certifier uses deterministic `random.Random(seed)` for the entire audit. Each reachable seed therefore has probability \(2^{-32}\), even when the API accepts \(\delta<2^{-32}\).

Reproducer for a fixed 57-task, four-candidate matrix:

```python
rng = random.Random(1)
remaining = list(range(57))
good = {remaining.pop(rng.randrange(2 * len(remaining)) // 2) for _ in range(28)}
cheap = [(1, 0, 0, 0)] * 57
full = [(1, 0, 0, 0) if i in good else (0, 1, 0, 0) for i in range(57)]
```

With ranks `(1,0,2,3)`, `fixed_lazy_row`, `b_cells=16`, and `delta=Fraction(1,10**12)`, the normal seed-generation path on the four-byte outcome `00 00 00 00` selects seed **1**. Observed: **winner 0, early certificate, 112 cells, 7 waves, reference match false**. Actual totals are `(28,29,0,0)`. This one entropy outcome already gives wrong-return probability at least \(2^{-32}>10^{-12}\).

This **does not refute the theorem under fresh PPS tickets** or demonstrate a violation at the default 0.05. It refutes the unrestricted end-to-end implementation claim. **Fix:** separate certified production draws from deterministic simulations; draw fresh unbiased integer tickets and retain a sealed replay transcript. A longer fixed seed alone is not a proof for arbitrary accepted \(\delta\).

### 2. A fork can be labeled `equivalent` without equivalent state, replay status, or generated tokens

- **State:** `gateaudit/appworld_pool.py:335–345,365–385,573–591` canonicalizes each namespace root separately and loses alias relationships. `a=[]; b=a` and `a=[]; b=[]` produced **the same `local_sqlite_state_v2` digest**. The same continuation `a.append(1); print(b)` produced **`[1]` versus `[]`**. This is a serialization collision, not a SHA-256 collision.
- **Replay:** `gateaudit/forking.py:350–369` records expected output but not expected step status. An original failed step and a successful replay returning identical text yielded **`status=ok`, TGC 1, replay issued/completed/verified `2/2/2`** on the child.
- **Tokens:** `gateaudit/forking.py:46–53,159–184,790–820` retains input-token hashes and decoded assistant text, not generated-token sequences. Independent and forked runs with the same decoded answer but reported completion counts **3 versus 4** received **`verdict="equivalent"`**.

**Fix:** preserve reference topology and relevant function metadata, or downgrade unsupported state to `inconclusive`. Compare structured status and output on every replayed step. Retain a per-generation output-token digest in each *logical* branch trace, including followers. The real AppWorld path currently supplies a transcript digest, not a full-state digest (`appworld_pool.py:929–937`); do not disable the verifier’s full-state requirement to obtain a pass.

### 3. A later branch exception destroys the run-level cost receipt

**`gateaudit/forking.py:183,448–478,615–628`.** Complete one branch, then make the next branch’s LLM callback raise. The handler sums `t.fork_replay_wall_ms`, but the trace field is `fork_replay_ms`. Observed in both execution modes: **`AttributeError` and no `partial_receipt`**, masking the original outage.

Renaming the field alone is insufficient. With that typo isolated in memory, a completed independent C3 arm had incurred one summary; after the next arm failed, the receipt reported **zero** total summarizer calls and **0.0 ms**. The independent loop passes only the current arm’s builder to the handler.

**Fix:** use a run-level ledger shared by all arms, account for each physical operation once, and test a failure **after** a sibling has completed. Retain completed traces, original exception, and partial billing together.

### 4. The confirmatory gate can authorize the wrong study mixture

**`gateaudit/analysis.py:1323–1332,1378–1413`; `gateaudit/runner.py:821–835`.** Matching cohort aliases and per-result disjointness booleans do not establish matching weights, families, menus, observations, or the committed Regime-B contract.

A public-API probe used six cohorts, three cold and three warm. Prospective cost was 75 throughout; row cost was 70 cold/250 warm, atomic was the reverse, and full cost was 200. Under equal weights, the best-fixed CI was exactly **`[15/32, 15/32]`**. H and native X were true. Utility differences were −0.05 cold and 0 warm. **Only the utility weights changed:**

| Utility mixture supplied | Utility difference | Actual gate output |
|---|---:|---|
| 3% cold / 97% warm | −0.0015 | **Row 2, authorize=True, no holds** |
| 50% cold / 50% warm — the cost study’s locked mixture | −0.025 | **Row 1, authorize=False** |

No result dataclass or private flag was forged. A separate probe also combined H from an unrelated menu. Regime B has the same problem: a −0.005 loss passes M8’s default 0.01 margin but fails a runner-committed 0.001 margin; M8 never checks the match. The bare precedence helper can also return `authorize_gpu_expansion=True` alongside `is_confirmatory_eligible=False` (`analysis.py:1247–1256`).

**Fix:** derive all confirmatory inputs from one verified study manifest and sealed receipts. Bind exact weights, strata, family/task commitments, regime, roster, arm menu, prospective observations, utility reference, margin and repetition identities. Keep the arithmetic precedence helper descriptive; only the verified gate should set an authorization bit.

### 5. “Receipt-bound” same-matrix X does not check the same matrix across arms

**`gateaudit/analysis.py:1099–1137`; `gateaudit/runner.py:1382–1389,1435–1468`.** The wrapper pairs row and atomic interventions by **alias**. Each arm can be internally invariant across warm/cold while the two arms concern different experiments. Only warm-record timing provenance is inspected.

Using genuine runner-produced receipts, row used synthetic dev task slices `0:3,3:6`; atomic used `12:15,15:18`, with different P1/full matrices but the same two aliases. The wrapper returned **`intervention_receipts_verified=True`, `crossover_verified=True`, `same_oracle_X_holds=True`**. No real tasks were inspected.

**Fix:** retain the independent full-matrix commitment in each result. Verify task order, roster, P1/full matrix, settings, treatment definition, timing domain and route commitments across the appropriate records; verify identical audit draws **within** each arm’s warm/cold pair. Check the claimed sign assignments against the actual precommitted manifest, not just a digest-shaped string.

### 6. The protected-data and full-census boundaries trust fields they describe as verified

**`gateaudit/runner.py:185–200,327–338,846–860,1043–1069,1140–1147,1485–1517`.**

- Normal protected trajectory export and blinded immediate reference evaluation were correctly rejected. But `blind_release_mode=False, evaluate_reference=True` returned protected cohort utility **1.0** without a release authorization. The Python runner also accepted a synthetic `test_challenge` cohort despite the launcher deferral. The shell is not an execution boundary for Python callers.
- The full receipt accepts **any 64-character string** as its outcome digest. A 64-character plaintext marker survived protected allowlist serialization while the **route** hash still verified. A wrong full-census winner was also recorded as `globally_determined=True` even when the optional reference explicitly said it was wrong.
- A backend revision change during execution produced a successfully returned record for which `verify_record_route_commit` was **False**. The commit captures metadata at `runner.py:1018–1019`; record construction rereads it at `1199–1200`.

**Fix:** enforce a dev-only live task allowlist at the backend boundary; keep synthetic fixtures a distinct capability. Require verified release authority for measured protected work. Strictly validate exported values as well as field names, bind census evidence and winner to the actual execution, freeze metadata once, and verify the route before returning or exporting. A route checksum is not authentication of the outcomes.

### 7. C3’s stated input cap and the cross-module roster commitment are not enforced

**`gateaudit/harnesses.py:586–625`; `gateaudit/harnesses.py:320–326` vs. `gateaudit/forking.py:223–225`.** C3 budgets raw content tokens, omitting the summarizer’s actual chat framing. A configured **180-token** cap admitted and billed a **328-token** rendered mock request without a terminal overflow. Also, the identical default roster hashes to **`a917c628…a8f3`** in M4 and **`cb027941…c755`** in M5 because they use different JSON serialization.

**Fix:** prepare the exact summarizer request IDs before dispatch, enforce the cap there, and bill the same request. Use `compute_harness_roster_sha256` everywhere. The HF adapter itself accepts `unrelated/model@main` and reports `is_mock=False` (`harnesses.py:149–156`); the live loader must verify the actual pinned artifact and template, not merely attach the requested labels.

## Other required corrections and controls

| Area | Finding and action |
|---|---|
| **M2 fixed-budget curves** | All **36** custom UCB-E/PULSE-ext/Native-PULSE-adapted runs respected their budgets and wave accounting; all census endpoints matched exact scores. Reordering Native task IDs failed before spending. But `baselines.py:1208–1215,1244–1267` accepted a nominal eight-cell result reporting **zero cells, eight tasks, nine waves**, and counted duplicate seeds as two. Validate physical counter identities, actual fixed-budget spend and seed uniqueness before publishing curves. |
| **M4 fallback** | On three-row fixtures the tracker returned **`invoke_single_fallback → stop_proxy_collapsed → ok`** on three consecutive submissions. `harnesses.py:776–791` remembers fallback use, not terminal stop. Make stop absorbing in the screen controller; bind the attempt to the model, roster and same dev block. |
| **M6 calibration and arithmetic** | Split-sample Stage 0, paired rankings and ordinary occupancy/SE regressions passed. But matched family signatures bypass smoothing; unseen signatures revert to independent rows, and no runtime observations enter the fit (`selector.py:420–464,498–504,741–751`). One matched-family probe generated **3,000/3,000** identical full rows where the smoothed row-table probability was about **0.766**. Implement the specified family/runtime coupling or narrow the claim before freezing. Also, `cold_task_setup_ms=3` at exact residency `Fraction(1,3)` priced as **`36028797018963969/18014398509481984`**, not 2; a discount `1+10⁻⁴⁰` passed validation (`selector.py:45–71,134–145`). Keep fractions exact through validation and pricing. |
| **M8 numerical boundaries** | The raw five-row comparisons returned the expected rows at and immediately above 0.80, 0.90 and 0.95; H passed at exactly 5% and failed just below. A stratified bootstrap fixture gave identical results at scales \(10^{-200},1,10^{200}\). But for six equal-weight cohorts with reference \(1/2\) and prospective \(49/100-(i+1)10^{-32}\), **every** difference is worse than −0.01; M8 reported lower endpoint **−1/100 and passed**. Nonconstant differences are cast to float at `analysis.py:659–666,685`. The analogous zero-SD shortcut can collapse nonconstant cost ratios to a point (`analysis.py:374–375,483–484,508–513`). Use exact or higher-precision fallback near decision boundaries, or hold. This concerns numerical direction at a cutoff, not a claim that bootstrap coverage is exact. |
| **Shell preflight** | `launch_h100_pilot.sh:25–27,77–97,179–187` permits the false accepts above; its hardware parser also accepted two H100 rows and a 94-GB H100 NVL in isolated parser tests. Validate bounded integers without shell overflow, the parsed serving fraction, immutable package pins, and exactly one assigned 80-GB device. The manifest parser (`:110–131`) rejected a bad checksum, export enabled, and a false dev flag, but accepted a self-checksummed three-field declaration with no dev evidence. Verify against an independently trusted approval. **Current `--execute` remains fail-closed**; no bypass launched a job. |

## Final scorecard

Scores reflect evidence from this checkout, not the blueprint’s historical test counts.

| Module | Result | Score | Basis |
|---|---|---:|---|
| M1 Certifier | **PASS WITH FIXES** | **8.5/10** | Exact updates, logical order, completion and break-even arithmetic held under ideal draws. Production randomness does not justify the unrestricted risk claim. |
| M2 Baselines | **PASS WITH FIXES** | **8.5/10** | Adaptive and fixed-budget controls worked; imported curve receipts need stronger validation. |
| M3 AppWorld pool | **FAIL** | **6.5/10** | Synthetic split counts and intact partitions matched all four splits; “full-state” identity has a concrete false positive. Actual spawn/fixture tests were temp-blocked here. |
| M4 Harnesses | **PASS WITH FIXES** | **7/10** | Default roster and ordinary prompt tests work; fix rendered C3 caps, pin verification, and terminal fallback handling. |
| M5 Forking | **FAIL** | **5.5/10** | Recursive sharing and live builders are implemented; false equivalence and lost late-failure receipts block reliance on them. |
| M6 Selector | **PASS WITH FIXES** | **7/10** | Split-sample selection and wave pricing are substantive; family/runtime modeling and exact auxiliary parameters fall short. |
| M7 Runner | **FAIL** | **5.5/10** | Strong normal-path integration and immediate P1 validation; risk, census, protected release and provenance contracts fail independent probes. |
| M8 Analysis and scripts | **FAIL** | **5.5/10** | Correct best-fixed point estimand and ordinary precedence; contradictory evidence can authorize Row 2, and preflight has false accepts. |

## Step-2 bring-up checklist

1. **Before spending GPU time:** fix the sign-off blockers, add the counterexamples as regressions, and rerun the entire suite and unmodified smoke pilot with an authorized writable **temporary** directory. Demonstrate real spawn isolation, cross-call leasing, timeout recovery and atomic file replacement. The blueprint’s external 28,700-record ledger was **not** independently regenerated in this blind review.
2. **Before the first real task:** provision only pinned `AppWorld dev`; verify official task membership, dataset revision, model/tokenizer/template hashes and actual SGLang flags. Install a process-external hard GPU-hour watchdog. Worker receive timeouts are not whole-turn deadlines: `appworld_pool.py:1537–1552` calls the LLM/summarizer callback outside that deadline.
3. **On a preselected intact dev block:** compare independent and forked runs across serial/mixed batches and warm/cold states. Require generated-token, action, structured tool status, state and TGC identity plus a branch-local mutation probe. Stop on mismatch or inconclusive evidence. Record failures and their costs; do not convert infrastructure failures into TGC zeros.
4. **Only after integrity passes:** measure harness activation and divergence, six pairwise disagreements and contributing families, top-two margin, P1 usefulness and any single fallback including model load. Measure post-P1 KV residency separately from DB/OS warmth, fork/replay costs, selector CPU time and non-overlapping critical-path wall time. Do not infer throughput or headroom from synthetic cell counts.
5. **Expansion is a separate decision:** the 228-rollout dev census requires demonstrated headroom within the cap. Freeze the study manifest, evidence joins and Regime-B utility contract before considering held-out authorization. **Nothing in this audit authorizes `test_normal`, a deployment-win claim, or additional GPU spend.**