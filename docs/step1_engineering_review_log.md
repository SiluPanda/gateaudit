# GateAudit Step-1 Engineering & Peer-Review Log (`S1-R1` → `S1-R66` Blind GO)

> [!IMPORTANT]
> **Final Blind Verdict (`S1-R66`, `gpt-6.2-astra` @ `ultra`, exit 0):** **GO for bounded `1× H100 80GB` AppWorld `dev` bring-up and screening only.** `test_normal` remains strictly on **HOLD**; `test_challenge` remains **deferred**. No GPU or protected real AppWorld data was used during Step 1.

## 1. Verified Repository Checkpoint

- **Repository:** `SiluPanda/gateaudit` (Step-1 snapshot at commit `df9d8d41b0d878ea73e354904857b7c32f798d82`, 66 commits on `main`)
- **Pinned Research Blueprint:** [paper_spec_decaudit.md](./paper_spec_decaudit.md)
- **Audited Code Commit (`HEAD~1`):** `33d5d786950767824e20b108a01ba1bd99bb2d9b` (zero code changes after `S1-R66` GO)
- **Review-Archive Commit (`HEAD`):** `df9d8d41b0d878ea73e354904857b7c32f798d82`
- **Final Blind Review Report:** [s1_r66_review.md](../reviews/s1_r66_review.md) (prompt: [s1_r66_prompt.md](../reviews/s1_r66_prompt.md); 66 archived Astra Ultra peer-review rounds `s1_r1_review.md`–`s1_r66_review.md`)
- **Codebase Footprint:** `45,557` total lines across 9 core modules (`gateaudit/`), 2 entry scripts (`scripts/`), 8 test suites (`tests/`), and the pinned spec (`docs/`).

---

## 2. Exact Outputs of the 4 Required Step-1 Verification Commands

Verified independently both before committing `33d5d78` and inside the blind zero-history `S1-R66` audit:

| # | Command | Result | Key Observed Evidence |
|---|---|---|---|
| 1 | `TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -v -o cache_dir=/tmp/pytest_cache_r66` | **Exit 0** | **52 passed** (`180.82s` local pre-commit; `181.53s` in blind `S1-R66`) across all 8 test modules (`test_certifier`, `test_baselines`, `test_appworld_pool`, `test_harnesses`, `test_forking`, `test_selector`, `test_runner`, `test_analysis`). |
| 2 | `TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_dry_e2e_pilot.py` | **Exit 0** | `[M1/M2] dev 57x4: row_cells=63, atom_cells=48, alpha_cells=64, pulse_winner=0, ucbe_winner=0`; `[M3/M4/M5] verdict=equivalent, llm_calls_saved=21, verified_replays=21, c3_summarizer_calls=4`; `[M6/M7] 8 blinded test_normal cohorts written & round-trip verified (0 task IDs leaked); same-matrix invariance=True (delta=319200.0 ms simulated)`; `[M8] Synthetic Stratified Ratio vs Best-Fixed (fixed_lazy_row): 0.976 (approx 95% simultaneous CI [0.917, 1.096]); Confirmatory Gate -> Row 1 (engineering_hold); authorize_gpu_expansion=False`. |
| 3 | `TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=1 .venv/bin/python scripts/run_dry_e2e_pilot.py` | **Exit 0** | **Byte-identical** (`diff -u` empty) to normal mode, confirming zero reliance on strippable `assert` statements for acceptance gates or Row-1 HOLD. |
| 4 | `scripts/launch_h100_pilot.sh` (default `--dry-run`) | **Exit 0** | Emits pinned `Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218`, immutable pins (`appworld==0.1.3.post1`, `sglang==0.4.6.post5`, `transformers==4.51.3`, `torch==2.6.0`), `dev`, Regime A (`--enable-deterministic-inference`), FA3, 8 world workers, requested 60-min cap; **launches no server or job**. |

Additional pre-commit verification sweeps on `33d5d78`:
- **1,000 random genuine same-matrix curves** (`UCB-E`, `PULSE-ext`, `Native-PULSE` across `ucb_a in {0, 1, 2^1023, 5e-324}`): **1,000/1,000 passed (0 errors)**.
- **683 genuine multi-shape M2 runs (`12,904` checks)** including `57×4`, `168×4`, `M=513`, `M=1025`, and `N=2^53+1`: **0 errors**.

---

## 3. Final Blind `S1-R66` Astra Ultra Scorecard

In [s1_r66_review.md](../reviews/s1_r66_review.md), `gpt-6.2-astra` (`ultra`) executed all 4 required commands plus a full suite of independent positive/negative controls under `/tmp/gateaudit-r66.VHkIZp/` with zero access to `reviews/` or git history:

| Area | Primary File(s) | Score | `S1-R66` Status | Key Independent Verification Evidence |
|---|---|---:|---|---|
| **M1 — Certifier** | [certifier.py](../gateaudit/certifier.py) | **10/10** | **PASS** | 729 exact null-expectation checks, 288 paired audits with reversed callback order & counterfactual future labels, 10,576 prefix updates, 184 completions, all 24 four-arm tie orders, Proposition 3 arithmetic, and exact small-tree wrong-winner mass bounds (`2/7` row, `23/110` atomic `< δ=2/5`). |
| **M2 — Baselines** | [baselines.py](../gateaudit/baselines.py) | **9/10** | **FAIL** *(non-blocking symbolic extreme-count overflow)* | 4,176 ALPHA paths, predictability, callback-order invariance, exact-rational UCB-E winners, census pre-images at `2^53`/`2^54`, near-census forced full-column totals, tie-rank constraints, shared cells, early/later acquisition rules, `57×4`, `7×1025` (`b_cells=16`), 1,800 genuine results, 500 random curves, and 16 sparse `N=2^2000` curves all passed. Remaining non-blocking edge: symbolic `N=2^1023+1, m=N-1` paid-pull float conversion `(2*m+8) * tol` raises `OverflowError`. |
| **M3 — World Pool** | [appworld_pool.py](../gateaudit/appworld_pool.py) | **9.5/10** | **PASS WITH MINOR NITS** | Separate PIDs, clean batch/interactive PID reuse, dirty respawn, concurrent close/timeout, cancellation thread-start faults, owner-thread close retry, cleanup, special `#?%` paths, own/peer `IMMEDIATE`/`EXCLUSIVE` locks, checkpointed/empty/active WAL, peer DELETE→WAL with/without inert `PERSIST` journals, rotated inodes, external `rw`/`ro` connections, and stream mutability passed with **zero observed sidecar/byte mutations**. Minor doc nit: docstring line 123 still mentions plain `mode=ro` while lines 142–146 correctly use `&immutable=1`. |
| **M4 — Harnesses** | [harnesses.py](../gateaudit/harnesses.py) | **10/10** | **PASS** | Frozen full/P1 rosters, UTF-8 byte/line masks, C3 billing/latency floor, 151-bit token hash, 3 distinguishable overflow paths, 5 malformed C3 previews rejected **before** overflow classification, 9 receipt/failure accounting paths, and HF template drift controls passed. |
| **M5 — Forking** | [forking.py](../gateaudit/forking.py) | **10/10** | **PASS** | Recursive branch-local mutation control (`18 -> 9` calls), chained multi-C3 compaction, default-roster and multi-C3 overflow, deadline exclusion, cancellation partial receipts (`2 issued / 1 completed / 1 failed`), bad-header raises, valid `mismatch`, and malformed / over-cap / corrupt-leader / huge-terminal-integer (`10**6000`) `inconclusive` verdicts all passed. |
| **M6 — Selector** | [selector.py](../gateaudit/selector.py) | **9.5/10** | **PASS** | Split-sample Stage 0 & exact `2%` boundary, paired Stage-1 rankings/SEs, full elapsed-time attribution, exact pricing through `N=2^2000`, family-block permutation/reconstruction & `2^600` runtime-scaling invariance, and exact integer-ticket Bernoulli/weighted-index draws beyond `2^1200` passed. |
| **M7 — Sealed Runner** | [runner.py](../gateaudit/runner.py) | **9.5/10** | **PASS** | 360 genuine audits reconciled support/weight/union geometry & physical counters; 756 distinct small legal geometries replayed; protected HOLD preceded backend execution; raw labels withheld; census/reference contradictions, trace/commitment mutations, and 670 closed-schema negatives rejected; independent Merkle-v3 matched. |
| **M8 — Analysis** | [analysis.py](../gateaudit/analysis.py) | **9.5/10** | **PASS** | Binary64/subnormal & `2^±2000` rational scaling, best-fixed/utility/H/X reconciliation, joint pre-images, degenerate CIs, implied locked-menu oracle cost, independent 180- and 1,200-digit sup-t bootstrap replays (empirical quantile calibration), and **1,135/1,135** malformed/missing/non-bundle cases returning non-throwing Row 1 in normal and `-O` modes passed. |
| **Preflight** | [launch_h100_pilot.sh](../scripts/launch_h100_pilot.sh) | **10/10** | **PASS** | 30 CLI controls, 10/10 shell/Python manifest parity cases, mock hardware/package checks, and simulated matching H100/packages reaching intentional **exit 5** without launching. |
| **Smoke** | [run_dry_e2e_pilot.py](../scripts/run_dry_e2e_pilot.py) | **10/10** | **PASS** | **34/34** injected drift controls rejected in both normal and `-O` modes (defaults, roster hash, pinned C3 instruction, outgoing/post-render/consumer-arrival text & strict-`int` token IDs for C3 and main policy). |

---

## 4. Local Polish & Hardening Closures Completed (`S1-R60` → `S1-R66`)

All 6 non-blocking `S1-R60` polish items plus every substantive edge defect surfaced during blind rounds `S1-R61` through `S1-R65` were closed and regression-tested before the final `S1-R66` blind GO:

- **M2 ([baselines.py](../gateaudit/baselines.py)):**
  - Raised exact bit-for-bit IEEE-754 zero-beta support from `m_c <= 8` to `m_c <= 16` (`maxsize=512`, monotone bisect windowing for `w_cand > 8`) with honest necessary-condition documentation above 16 (`29c895d`).
  - Added optional `tie_ranks` enforcement & tie-precedence DAG acyclicity, unified UCB-E producer & validator exact-rational argmax (`Fr(obs_sum, obs_cnt)`), and generalized census tie checking to exact binary64 count pre-images across all `N` including `2^53`/`2^54` (`ff7f338`, `3bcedb9`, `33d5d78`).
  - Added same-seed & cross-seed UCB-E / PULSE-ext wave-boundary acquisition-rule validation (handling extreme `ucb_a = 0, 5e-324, 1, 2^1023`), fixed wide-arm round-1 spillover accounting (`M=1025, N=7, b_cells=16`), and added unified global near-census forced full-column total reconciliation across UCB-E, PULSE-ext, and Native-PULSE plus compact-`N` (`N <= 10`) exact shared-matrix bitvector verification (`5f0fd49`, `0df4a37`, `33d5d78`).
- **M3 ([appworld_pool.py](../gateaudit/appworld_pool.py)):**
  - Eliminated raw `os.open`/`read_bytes` on `world.sqlite3` during digesting (preserving POSIX `fcntl` `BEGIN IMMEDIATE`/`EXCLUSIVE` locks for own & same-process peer connections) and removed all `sqlite3.Connection.backup()` calls across both external module-global SQLite connections and rotated inodes (`ff7f338`, `5f0fd49`, `0df4a37`).
  - Unified lock-safe RO observation on `?mode=ro&immutable=1` + disposable `.serialize()[:20]` live header inspection whenever no active `-wal`/`-shm` exists, failing closed to `local_sqlite_db_only_v2` with zero sidecar creation, zero byte mutation, and bounded return across checkpointed WAL, post-open peer DELETE→WAL transitions (with or without staged inert `PERSIST` rollback journals), empty `-wal`, active WAL, rotated inodes, and peer `BEGIN EXCLUSIVE` locks (`3bcedb9`, `5f0fd49`, `0df4a37`, `33d5d78`).
  - Wrapped `close()` cancellation hooks in `try/finally` so worker processes are always reaped even on injected thread-start faults (`29c895d`).
- **M4 ([harnesses.py](../gateaudit/harnesses.py)):** Enforced strict canonical Qwen3 chat text & `encode_text` token-ID validation on C3 compaction previews **before** overflow classification (`29c895d`, `ff7f338`).
- **M5 ([forking.py](../gateaudit/forking.py)):** Routed corrupted `shared_worker_leader` provenance to `inconclusive` (`29c895d`) and guarded all `verify_fork_equivalence` terminal-count diagnostic strings via `_safe_val_repr` so huge corrupted integers (`10**6000`) never raise `int_max_str_digits` `ValueError` (`0df4a37`).
- **M6 ([selector.py](../gateaudit/selector.py)):** Added scale- and permutation-invariant exact-rational joint family-block runtime/outcome coupling wired through Stage 0 and Stage 1 (`29c895d`), upgraded to exact arbitrary-precision integer-ticket sampling (`rng.randrange`) in `_draw_exact_bernoulli` and `_draw_weighted_index` with zero 53-bit float-lattice bias even at `den = 2 + 2^1206` (`ff7f338`, `3bcedb9`).
- **M8 ([analysis.py](../gateaudit/analysis.py)):** Clarified internal bootstrap comment to state empirical simultaneous bootstrap-quantile calibration rather than finite-sample population coverage (`5f0fd49`).
- **Smoke ([run_dry_e2e_pilot.py](../scripts/run_dry_e2e_pilot.py)):** Added strict-`int` token-ID type checks (`_is_strict_int_tuple`) across C3 and main-policy boundaries (`29c895d`).

---

## 5. Two Minor Non-Blocking Notes Recorded in `S1-R66`

Neither blocks the bounded `1× H100 80GB` AppWorld `dev` bring-up & screening (both can be cleaned up in 5 lines alongside Step-2 adapter work before any Phase-2 freeze):

1. **M2 (`baselines.py:1324,1395`):** In the necessary-condition zero-beta parity band above 16 pulls, `(2 * m_c + 8)` is multiplied as float for symbolic astronomical paid pull counts (`N = 2^1023 + 1, m = 2^1023`), raising `OverflowError`; switch to an exact/bounded tolerance calculation.
2. **M3 (`appworld_pool.py:123`):** Update docstring line 123 of `_classify_sqlite_ro_observation` (which still says plain `?mode=ro` for non-empty rollback journals) to match lines 142–146 (which unconditionally use `&immutable=1`).

---

## 6. Strict Scientific Honesty Boundary

> [!WARNING]
> **Verified in Step 1 (Zero-GPU / Local Synthetic Only):** Mathematical/statistical invariants, exact-rational CPPS arithmetic, comparator predictability/validation, local SQLite process isolation and zero-mutation observation, synthetic C0–C3 fork-equivalence mechanics, selector math, sealed runner contracts, bootstrap/sup-t analysis math, Row-1 fail-closed HOLD, and dry-run H100 preflight checks.
>
> **Unmeasured Pending Live Step 2 (`1× H100 80GB` + Real AppWorld):** Real AppWorld TGC/collateral behavior, live SGLang FA3 + RadixCache prefix sharing, real Regime A deterministic fork equivalence under `Qwen/Qwen3-8B`, live C0–C3 harness separation, P1 predictive usefulness, post-P1 residency, actual GPU throughput / wall-clock speedup, matched-utility Regime B deployment behavior, and total GPU-hour budget feasibility. The real adapter's transcript/TGC digest is explicitly transcript-only, not internal-state proof.
>
> **Split Governance:** `test_normal` (168 tasks / 56 families) remains **strictly on HOLD** until all Phase-1 `dev` gates pass and an approved Phase-2 manifest is frozen. `test_challenge` remains **deferred**.

---

## 7. Step-2 `1× H100 80GB` AppWorld `dev` Bring-Up & Screening Checklist

1. **Provision & Pin Environment (`1× H100 80GB`):**
   - Verify exact hardware (`1× NVIDIA H100 80GB`), pinned `Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218`, and immutable pins (`appworld==0.1.3.post1`, `sglang==0.4.6.post5`, `transformers==4.51.3`, `torch==2.6.0`).
   - Run [launch_h100_pilot.sh](../scripts/launch_h100_pilot.sh) preflight checks on the real H100 host.
2. **Wire Live Adapter & Enforced External Watchdog Before Any Paid Rollout:**
   - Implement the live SGLang + real AppWorld `CohortExecutionBackend` adapter (strictly validating token types and overflow provenance at the live boundary).
   - Wrap the SGLang server and worker pool under an OS-level external watchdog enforcing `--max-wall-minutes` (terminating the process group cleanly even if Python cleanup faults), and test teardown before scored rollouts.
3. **Run Only the Bounded Preselected Intact `dev`-Family Integrity Screen First:**
   - Start strictly on the watchdog-capped preselected intact `dev`-family block (`dev` only; zero `test_normal` access).
   - Verify branch-local world isolation and exact token / action / state / TGC identity across independent vs. forked, serial vs. mixed-batch, and warm vs. cold SGLang RadixCache runs.
   - **Stop immediately** on any unexplained `mismatch` or `inconclusive` verdict.
4. **Gate Expansion Within `dev` Strictly on Empirical Evidence:**
   - Only after the live integrity screen passes, measure real C0–C3 harness separation, P1 predictive usefulness, post-P1 residency, wall-clock throughput, and physical headroom before deciding whether to expand to the full 228-rollout `dev` calibration (`57 × 4`).
