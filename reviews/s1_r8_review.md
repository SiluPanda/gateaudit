**S1-R8: all three requested commands passed. Keep `test_normal` on HOLD.** The best-fixed **point estimand is correct**, and the five-row precedence table implements the stated inequalities. The blockers are in the evidence fed to that table: changing cost units collapsed a nontrivial CI to a point, ordinary rounding changed decisions at all three preregistered thresholds, and entirely synthetic evidence reached **Row 2 / authorize GPU expansion** through the public analysis API.

## Execution

I ran the commands with the checkout OS-write-protected, bytecode and pytest cache writes disabled, and system temp writable for SQLite and pytest. No repository files were modified. No GPU, live server, or real protected dataset was used.

| Command | Result |
|---|---|
| `.venv/bin/pytest -v` | **44 passed in 2.42 s**, exit 0 |
| `.venv/bin/python scripts/run_dry_e2e_pilot.py` | Exit 0. Synthetic ratio **0.976**, reported CI **[0.874, 1.105]**, `H=False`, `native_X=False`, utility matched, **Row 5**. |
| `bash scripts/launch_h100_pilot.sh --dry-run` | Exit 0. Printed the pinned Qwen revision and AppWorld version. No benchmark or server launched. |

I checked the actual `paper_spec_decaudit.md`, not just the implementation docstring. The copy I found is **outside the checkout**, SHA-256 `5bbda13069dcf16b01a930f359ca8159928cdd5ea1f9e1bd75e46fa2e6d2a91e`; lines **108–127** contain the relevant estimands, evidence requirements, and precedence table. Pin that document in the repo before the zero-history review.

## Part A — S1-R7 closure verification

| Item | Verdict | Evidence and remaining fix |
|---|---|---|
| **M3 typed pool exceptions** | **CLOSED** | Explicit `PoolClosedError`, `PoolUnavailableError`, and `PoolBusyError`; only temporary busy is caught for retry (`appworld_pool.py:963–975, 1321–1324`). |
| **M5 replay status / partial receipt** | **OPEN, narrowed** | Structured step status fixes the benign `"ERROR: ..."` case (`forking.py:335–345, 429–436`). The partial receipt preserves the throwing branch’s completed LLM work, but not all incurred work. With two working-memory arms that both summarize before the next LLM call raises, **two physical summaries ran; the exception reports one**. Lines **442–455** read only the leader’s builder. Attach a run-level receipt containing all charged events and previously completed subgroup receipts. |
| **M6-3 — frozen law and complete support** | **CLOSED** | Missing or duplicate target/cheap patterns are rejected; family triples are validated and deep-copied; mutable construction inputs no longer alter the frozen law (`selector.py:275–349`). |
| **M6-4 — overflow-safe SE** | **CLOSED** | The `1e200` cost witness returned finite SE **`3.1622776601683793e199`**; one draw returns `None` (`selector.py:711–731`). |
| **M6-5 — exact paired ranking** | **CLOSED** | The `.1`, batch 2, five draws, seed 19 witness now gives **`lazy_row` for both objectives**. Both tied arms cost `.52` and average `5.2` cells. Ranking uses the exact quantities before float reporting (`selector.py:901–927`). |
| **M6-6 — common wave pricer** | **CLOSED** | Full execution and waves `[4,2]` both price `N=3, M=2, b=4, concurrency=3, marginal=100` at exactly **`700/3` ms** (`selector.py:185–218`). |
| **M6-7 — families and complete fingerprint** | **OPEN for the fingerprint** | Intact-family checks, rejection of the four-row truncation, and fitted family-group provenance are fixed (`selector.py:326–349, 525–555`). But `replace(tm, transitions=other_valid_complete_table)` changes same-seed samples without changing `model_fingerprint_sha256`: lines **582–593** trust the carried dev fingerprint. Lines **220–231** also cast cost parameters to float, so exact marginal costs `2**53` and `2**53+1` hash alike. Hash the canonical frozen law and lossless numerical parameters; retain the dev-source hash separately. |
| **M7-1 — sealed export** | **CLOSED for the specified export regressions** | Alias checks, default protected reference withholding, scalar utility checks, subclass rejection, and explicit allowlist serialization are present (`runner.py:100–110, 295–368, 795–804, 1365–1429`). Residual: a valid dev record replaced with `is_protected_test=True` still serializes and verifies. Derive the flag from the committed split; do not treat a caller-selected release mode as independent approval. Aggregate test feedback is still not tuning data under [AppWorld’s restrictions](https://github.com/StonyBrookNLP/appworld#no_entry_sign-agent-development-restrictions). |
| **M7-2 — preflight and P1 shape** | **OPEN only for invalid optional models** | The one-row-of-three false certificate is fixed: P1 is immediately materialized against committed `(N,M)` at **871–878**. Invalid audit parameters reject before P1. But `model=object()` on a fixed arm reaches `begin_cohort_run` and `observe_cache` before failing at **869**. Validate every supplied model before **850**, or explicitly disregard it on fixed arms. |
| **M7-3 — full receipt and polling η** | **OPEN for unverified census evidence** | Six cells capped at two now give **three waves, maximum two**; `(6,)` is rejected. Polling receives η (`runner.py:985–1007, 1040–1046`). A receipt with `full_census_verified=False` still yields a usable full-comparator winner and latency. Reject it for a census endpoint or return an explicitly ineligible result. Shape validation is not authentication of census completion. |
| **M7-4 — calibrated residency** | **CLOSED** | The three-task witness selects direct full with calibrated post-P1 residency zero, and inner selection defaults to the deployed Stage-1 budget (`runner.py:824, 880–891`). |
| **M7-5 — timing domains and reset** | **CLOSED for the stated contract** | Measured runs use controller elapsed time; simulations use modeled time; optional reference evaluation is timed separately. Private opens reset each run while residency persists (`runner.py:465–471, 849–854, 1065–1085`). This does not validate an H100 timing model. |
| **M7-6 — verifiable route manifest** | **OPEN** | Strict seeds, seed source, and expanded commit fields are implemented. But a valid cache snapshot with integer residency `0` hashes JSON `0` and serializes as `0.0`: verification passed in memory and **failed after JSON round-trip** (`runner.py:632–634, 705–716, 1354–1358`). A default scored record also verifies with `harness_roster_sha256="unspecified_roster"` (**1155**). Use one canonical representation for commit/export/verify and require a real roster commitment for scored runs. |
| **M7-7 — residency invariance** | **OPEN for “same matrix”; observed-path repair passes** | The R7 `(1,0)→(0,0)` full-census witness is now rejected; treatment/restore hooks and warm > cold checks work. On a three-row lazy audit, changing only the unqueried losing-candidate bit still produced **`invariance_verified=True`**, even with reference evaluation. The digest at **1063** covers observations, not the whole oracle. Also, an ordinary backend that consumes its request list after producing its reply made four paid cells hash as **two empty waves** because **1012–1028** logs the list after the callback. Snapshot requests before dispatch; bind an independent oracle commitment or label the result *observed-path invariance*. Preserve the two omitted survivor/statistical-reliance flags in **1325–1332**. |
| **M7-8 — Regime-B capability gate** | **CLOSED for gate presence; OPEN for the preregistered utility contract** | Unsupported regimes and missing config reject, and counter scope is recorded. But `RegimeBConfig` allows utility margins up to **1.0**, versus the specification’s maximum **0.01**; a nonempty string suffices as the engine manifest (`runner.py:128–141, 753–779`). Lock the actual analysis margin, repetitions, and serving manifest before accepting confirmatory Regime-B evidence. |

## Part B — M8 blocking defects

### 1. The bootstrap can erase uncertainty merely by changing cost units

**`analysis.py:208–238, 252–260`.** Use six cohorts, weights `[.9,.02,.02,.02,.02,.02]`, one fixed arm costing `1` everywhere, prospective costs `[.7,.2,.4,.6,.8,1]`, `n_bootstrap=1000`, seed `0`.

| Multiplier applied to **every** cost | Point ratio | Reported CI | Critical value |
|---:|---:|---:|---:|
| `1` | `.69` | **[.466667, 1.020214]** | `2.704416` |
| `1e308` | `.69` | **[.69, .69]** | `0` |

Every input is finite. Repeated high-weight draws overflow intermediate sums before division by replicate weight. Nonfinite log replicates reach the variance calculation, where `max(0.0, var)` can turn a NaN into apparent zero variance. This can change a deployment decision.

**Fix:** Scale costs before summation, normalize replicate weights before multiplying, calculate log ratios as differences of stable logs, and reject nonfinite intermediates. Distinguish exact constancy from numerical failure; do not suppress genuine variation solely because it is below `1e-12`. Add scale-invariance tests. Also test identical `5e-324` costs: their ratio is one, but the current code divides by zero.

**What is correct:** `min_a sum_g ω_g T[g,a]` is implemented, including tied fixed arms. Taking the maximum of valid simultaneous lower bounds and the maximum of their upper bounds is also correct. The failure is in constructing the bands, not in that projection.

### 2. Six cohorts and a bootstrap order statistic do not guarantee 95% coverage

**`analysis.py:11–13, 172–184, 217–250`.** For an IID six-cohort example, let fixed cost be `1`; let prospective cost be `.7` with probability `.99` and `100` otherwise. The population ratio is **1.693**. With probability **`.99**6 = .94148`**, all six observed costs are `.7` and the function returns **[.7, .7]**. Coverage can therefore be **at most 5.85%** in this bounded example. More bootstrap draws do not recover an unobserved tail.

The code computes a max statistic standardized by one bootstrap SD per arm. That is a possible **approximate** simultaneous procedure; it is not an exact finite-sample theorem or a replicate-studentized bootstrap-t. The latter uses replicate variance estimates. [Bootstrap interval definitions](https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.ci.html)

**Fix:** State what is random: sampling new cohorts, repeated execution on a fixed suite, or both. Preregister assumptions, coverage simulations at the actual group sizes, and an engineering-hold rule where inference is unsupported. Do not label the interval exact or use `G>=6` as its validity certificate.

### 3. The resampling design need not preserve the locked mixture or independent blocks

**`analysis.py:70–118, 217–228, 337–345, 437–445, 517–525`.** Arms are correctly paired within each resampled cohort. The implementation uniformly samples `(cohort, weight)` pairs and then renormalizes their weights. That is not double weighting, but it **randomizes stratum mass**.

For three cold cohorts each weighted `.30`, three warm cohorts each weighted `1/30`, fixed cost 100, and prospective costs 20 cold / 100 warm, the locked ratio is `.28`. Both strata are internally constant. The bootstrap returns **[.1614, .4857]** by changing the cold/warm composition. That can be appropriate for a random-pairs target, not for uncertainty conditional on a fixed 90:10 residency deployment mix.

Unique cohort aliases also do not prove independence. Overlap is checked only when optional family metadata is supplied. Likewise, the function accepts whichever fixed arms the caller supplies: at prospective cost 60, including a fixed arm costing 50 rather than only one costing 100 changes the ratio from **.6 to 1.2**.

**Fix:** Bind the cohort/family partition, residency strata, locked weights, and complete eligible comparator menu to the analysis manifest. For a fixed stratum mixture, resample independent units **within** strata and recombine at the original weights. For a fixed-suite repeated-run target, measure paired run variability. Missing independence or menu evidence should make a result exploratory, not Row-2 eligible.

### 4. Floating arithmetic changes all three decision boundaries, NI, H, and X

These are end-to-end failures that tests passing literal `.80`, `.90`, and `.95` into the last function cannot detect.

| Minimal constant-cohort case | Observed failure |
|---|---|
| Six equal weights, prospective/fixed `20/25` | `U_B=.8000000000000002`; otherwise qualifying evidence gets **Row 4**, not Row 2. Equivalent `4/5` gets Row 2. |
| `45/50` | `L_B=.9000000000000001`; incorrectly triggers strict `L_B>.90`. |
| `95/100` | `U_B=.9500000000000002`; misses the inclusive `.95` condition. |
| Utility `.59` versus `.60`, margin `.01` | Constant lower bound `-.010000000000000009`; **NI fails** at intended equality. |
| H: prospective `96`, naive `101`, oracle `1` | Exact regret reduction `5%`; reported `.049999999999999864`, **H false**. |
| X: faster `95`, slower `100` on both prespecified sides | Exact effect `5%`; **X false**. |

Relevant lines: `analysis.py:208–215, 252–260, 329–355, 426–450, 513–525, 588–590`. Even the advertised containment invariant fails: constant ratio `.1` can return `[.10000000000000002, .10000000000000002]`, excluding its own reported point.

**Fix:** Use integer success counts/denominators for TGC and a declared exact representation for locked weights, recorded time units, margins, and point-effect thresholds. Handle constant ratios without `exp(log(x))`; use stable arithmetic for nonconstant estimates and a documented boundary policy. Do not solve this with a broad tolerance that admits genuinely subthreshold results.

### 5. Row precedence is correct; Row-2 evidence eligibility is not enforced

**`analysis.py:314–318, 399–405, 528–606, 625–698`; `scripts/run_dry_e2e_pilot.py:237–273`.**

I checked **1,296 combinations** around the three cutoffs, including adjacent representable floats, flag combinations, and inverted intervals. The branches matched §4.5’s first-applicable row. Thirty explicit missing/malformed-value probes returned Row 1. Correctly tagged constructed or same-matrix X did **not** reach Row 2; a reversed sign failed X.

The public gate nevertheless accepts an interval, independent booleans, and a caller-supplied cohort count. It cannot tell whether the costs are Regime B, whether X was predicted before observation, whether the interval is 95%, or whether the cohorts were independent. I ran six **synthetic** cohorts with row/atomic costs `70/250` on one side and `250/70` on the other. Using the same `native_regime_a` classification the dry pilot itself uses, synthetic utilities, and the supplied true gates produced **`U_B=.70614`, Row 2, `authorize_gpu_expansion=True`**. Correctly tagging those same costs `constructed_stress` produced Row 4. The actual requested dry run produced Row 5; it did not authorize anything.

There is also a direct specification violation: utilities `.5` versus `.6` pass with margin `.2`, which the API accepts. §4.5 permits at most `.01`. H/X effect thresholds and `alpha` can likewise be relaxed without the decision function knowing. Omitted required keywords raise `TypeError`, and a bound of `10**1000` raises `OverflowError` instead of producing the documented hold.

**Fix:** Keep generic exploratory calculators, but make the **confirmatory** decision consume validated results tied to one frozen protocol: measured regime, cohort manifest, fixed menu, reference utility, repetitions, 95% level, margin ≤.01, predicted sign assignments, and dev-screen receipt. Compute cohort count from that evidence. Simulation, constructed evidence, unavailable evidence, or failed validation must be incapable of authorizing expansion.

### 6. H and X need verified inputs, not just correctly signed arithmetic

**`analysis.py:418–450, 562–606`; `scripts/run_dry_e2e_pilot.py:180–196`.** H correctly uses a **point** relative reduction plus a CI on the **absolute** regret difference, as specified. Zero naive regret correctly gives `None` and `holds=False`. This is not a confidence bound proving a 5% *population* reduction.

But the oracle minimum is caller-supplied and checked only as a lower bound. For constant prospective/naive costs `99/100`, oracle `99` yields **H true, 100% reduction**; oracle `50` yields **H false, 2% reduction**, with the same `−1 ms` difference CI. The pilot itself takes a minimum that includes the evaluated policies. That does not independently verify a locked oracle menu.

For X, `same_matrix_intervention` accepts disjoint cohorts without intervention receipts; the two sides are evaluated separately. `native_regime_a` checks overlap when metadata is provided but has no prediction commitment. The two-sign requirement itself is sound: both sides must pass; a further Bonferroni penalty is not automatically required for that intersection test.

**Fix:** Derive regrets from complete matched menu receipts with identical cost endpoints. Bind native X to pre-outcome predicted signs and measured Regime-A records. Bind same-matrix X to the paired intervention IDs and successful invariance checks. Carry evidence kind through to the decision rather than reconstructing it from booleans.

### 7. The H100 scaffold does not enforce its advertised cap or Phase-2 authorization

**`scripts/launch_h100_pilot.sh:22–33, 43–75, 80–105, 114–134`; `README.md:29, 33–38`.**

- The wall limit is validated as a positive integer and **printed**. There is no deadline, watchdog, scheduler time limit, or cleanup-on-expiry. `--execute` intentionally exits 5 after preflight; **there is no live GPU launch path today**, not a demonstrated runaway job.
- The `test_normal` guard checks the syntax of a digest, not an actual frozen manifest or successful Phase-1 gate. Missing authorization and `test_challenge` both correctly exited **3** in dry-only checks.
- Qwen’s revision and AppWorld’s version are named. SGLang, Transformers, the serving image, and the GPU model/count/memory are not verified as a pinned stack. Presence of `nvidia-smi` is not a hardware check.
- `GATEAUDIT_SGLANG_PORT=not-a-port GATEAUDIT_WORLD_WORKERS=0` still printed “Preflight checks passed” and exited **0**. A missing `--max-wall-minutes` value exits via an unbound argument. The flag array is a positive design choice; I found **no executed shell-injection path** in the current scaffold. Its flattened command display is not a safely escaped argument-vector receipt.

**Fix before enabling execution:** verify the actual approved manifest and gate results; validate numeric arguments and conflicting modes; pin the interpreter/environment and serving image; enforce the cap around the entire job with a tested supervisor or scheduler. Until then say **“requested cap; live enforcement not implemented.”** Keep the protected hold. That is consistent with [AppWorld’s test-use restrictions](https://github.com/StonyBrookNLP/appworld#no_entry_sign-agent-development-restrictions).

The Python pilot is commendably explicit that it is synthetic. Its final “all contracts verified” claim is not supported: it runs `roster[:3]`, omitting C3; labels simulated crossover data native; substitutes equal `.76` utility arrays; and hardcodes the dev-screen gate true (`run_dry_e2e_pilot.py:87–102, 237–278`). Report **“synthetic smoke test passed”** and make every synthetic decision non-authorizing. All **83** `__all__` entries imported successfully and were unique.

## Readiness verdicts

| Milestone | Verdict | Score | R9 release gate |
|---|---|---:|---|
| **M3 — worker pool** | **PASS** | **9/10** | Typed-error regression closed; live hardware timing remains a separate validation exercise. |
| **M5 — trajectory forking** | **PASS WITH FIXES** | **8/10** | Preserve the whole run’s incurred costs on exception, not just the current leader’s. |
| **M6 — prospective selector** | **PASS WITH FIXES** | **8/10** | Original numerical witnesses now pass. Bind the actual frozen probability law and exact cost parameters to the fingerprint. |
| **M7 — sealed runner** | **FAIL for scored release** | **7/10** | Fix commitment round-trips, require actual roster/census evidence, and distinguish observed-path from full-matrix invariance. |
| **M8 — analysis and pilot gate** | **FAIL** | **5/10** | Do not authorize GPU expansion from this API until unit-invariant CIs, exact boundaries, design-appropriate inference, and provenance-bound decisions are in place. |