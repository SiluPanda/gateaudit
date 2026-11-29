# ICML 2027 Area Chair re-review: GateAudit (revision 2)

I checked this revision against the previous review (`reviews/icml2027_final_opus55_review.md`). I re-derived every theorem and proof. I recomputed every number in the abstract, the tables and the captions from the shipped JSON files: `tier1_summary`, `tier1_patch_summary`, `external_benchmarks_summary`, all five live E0/E2 summaries, the H100 trace audit and calibration, and the Blackwell row-poll and trace audit. I also inspected the compiled PDF and the figures.

---

## 1. Overall score

| | |
|---|---|
| **Score** | **6.5 / 10, Weak Accept** (solid, not yet a clear 7) |
| **Confidence** | 4 / 5 |
| **Decision** | Weak Accept |
| **Change from previous review** | **+0.5** (6.0 → 6.5) |

**Why it went up.** Five of the six P0s are fixed. All 15 N-items are fixed, and every number I recomputed matches the JSON. The theory is now clean:
- Theorem 2's interval formula, its D<0 scope and its Lazy-Row restriction are corrected.
- Algorithm 1 and its proof now agree (line 242).
- Remark 2 is corrected.
- Proposition 1 uses the admissible class.
- Corollary 1(ii) is correctly limited to a test on the violation count V.

Honesty about the method's weak spots has improved a lot.

**Why it is not 7.0.**
1. **P0-4 is only partially fixed.** The live runs are still a single run each, in a fixed E0→E2 order, with no repeats.
2. **Two new cheap P0s.** I found a cross-hardware/determinism claim that the paper's own JSON contradicts, and a false provenance claim in the supplement.
3. **The statistical layer still does not beat the authors' own `WOR-CS+Env` on any unbiased SWE-bench roster.** On the flagship SWE M=12 comparison, the paired difference (Unified minus WOR-CS+Env) is +54.6 cells, 95% CI [4.0, 105.1]. Unified's value is now honestly framed as a hedge, but a hedge with modest headroom.

---

## 2. Previous P0s and N1–N15: verification

### P0s

| Item | Status | Evidence (line numbers are in `main.tex` unless stated) |
|---|---|---|
| **P0-1** Corollary 1(ii) presented as a winner-risk certificate | **FIXED** | Renamed "Hypergeometric Envelope Spot-Check" (lines 94, 208, 290, 326, 340). The statement is now frequentist: P_V(X=0) ≤ δ_spot for every V > v_max. The off-by-one is fixed ("largest v with ratio > δ_spot"). An explicit *Scope* clause was added (line 208). δ_spot=0.01, δ_aud=0.05 and \|K₀\|=1,043 are stated (lines 290, 326). I verified \|K₀\| = 2000 − 957 (`f0_unknown_all`). I recomputed v_max(150, 0.01) = 29, so "rejects V ≥ 30 (2.88%)" is correct. The Impact Statement is softened (line 340). *Leftover issues: see P1-9 and P1-17.* |
| **P0-2** Numerical errors and overreach in the abstract and contributions | **FIXED** | N1–N7 below. |
| **P0-3** Curated roster not disclosed | **FIXED (minor leftovers)** | Clean is disclosed as "using S*" (line 317). Rand-10 comes first in the bullets (line 316). The "WOR-CS+Env beats Unified on 11/11 configs" statement is made openly. Worst-case regret is reported and verified: Unified 2347.99/2158.33 → **8.8%**; WOR-CS+Env 2563.6/2158.33 → **18.8%**; CPPS-Mix on Rand-10 at M=4, 543.1/414.3 → **31.1%**. The framing is now "hedge, not unconditional winner." *Leftovers:* "Step-40-consistent" is undefined. Rand-10 is not in any main-text table. The "0.9%" lower bound is wrong (new N16). |
| **P0-4** Live wall-clock has no noise model | **PARTIAL** | The disclosure is thorough: the A/A floor is stated (lines 263, 304), 4.5% is dropped from the abstract, the text says statistical elimination was never triggered so the live runs validate Theorem 2 only (line 302), and tie-break winners are disclosed (lines 305, 337). **Missing:** no repeats and no randomized order. Because the order is fixed (E0 always first), the 10.1% A/A gap most plausibly reflects a *systematic* first-run bias (cold start, Triton autotuning), not symmetric noise. Order-adjusted savings would be about 20–24% (A100 Qwen 34.2 − 10.1; Nemotron 30.8 − 10.1), and Blackwell would be net negative. The paper also does not use its own better H100 A/A check: E1 performed the same work as E0 (`final_action: full_forked_no_proxy`, 1264.6 s vs 1302.8 s, a **2.9%** gap), and E2 is **19.8%** faster than E1. The savings survive bias correction, so this is no longer blocking, but the framing should change (P1-1). |
| **P0-5** "Minimax-regret" is unproven | **FIXED** | No occurrence remains. Line 215 says "hedges", and line 317 says "empirically … robust cross-regime hedge". |
| **P0-6** Wrong style file / page limit | **FIXED (conditional)** | `icml2026.sty`, with a swap note at line 2. `end_of_main` falls on **page 8** (`main.aux` line 84). The log shows 0 overfull boxes. The PDF has 15 pages and was built at 21:46. You must swap to `icml2027.sty` once it is released. |

### N1–N15

| # | Status | How I verified |
|---|---|---|
| N1 | FIXED | Line 95: "CPPS-Mix −15.8% (Unified −8.4%)". 405.3/2563.6 and 215.6/2563.6. ✓ |
| N2 | FIXED | 3.60× = 48.27/13.38 (lines 67, 290, 312). ✓ |
| N3 | FIXED | Scoped to M=12; "0.99×–1.66× at M=4" = 45.55/46.06 and 65.85/39.73. ✓ |
| N4 | FIXED | "oracle/continuation cells" (lines 67, 337). ✓ |
| N5 | FIXED | "well-specified deterministic envelopes" (lines 67, 340). ✓ |
| N6 | FIXED | 28.4–89.1% (line 320, Table A2). I verified all 12 rows, including M=40 (59.75 / 66.01 / 73.91 / 89.13). ✓ |
| N7 | FIXED | "1/107 (0.9%) halted, 3/26 (11.5%) continuation" (line 305, line 337, Table 1). Matches the t2c JSON. ✓ |
| N8 | FIXED (disclosed) | Captions state 100 / 20 / 200 seeds. The "<1% MC difference" claim holds: the largest gap is 0.87% (Unified at M=12, 2316.06 vs 2296.17). ✓ |
| N9 | FIXED | The metric is now defined. The denominator of 13 checks out from the calibration `full_tgc_matrix`: 3+3+3+4 discordant pairs. ✓ |
| N10 | FIXED | Upper bound 2.35% → "≤2.4%". ✓ |
| N11 | FIXED | 6.45% matches `cp95_upper` 0.06454. Mix 4.82%, Unified 3.12% and WOR-CS+Env 0.95% also match. ✓ |
| N12 | FIXED | SWE: −6.1% / +3.8% (2155.4 and 2382.8 vs 2296.17). MBPP: −0.4% / +1.7% (921.8 and 941.5 vs 925.5). ✓ |
| N13 | FIXED | Offline-to-offline: 26.64 vs 29.30, and Fix at 26.12. Nemotron: 36.74 vs 36.0. ✓ |
| N14 | FIXED (explained) | Line 457 implementation note. The flag's meaning is odd; renaming it is recommended. |
| N15 | FIXED | Every item is now traceable: 2.32× and 6.20× (88.70/38.27 and 82.94/13.38); 73.02% and 72.93%; E1 at 19.84%; 84–99% two-sided (`atom_cpps` 84.3% at M=12, `atom_alpha` 99.6% at M=4); P1 −52.19%; residency 42.1%; 47/228 cells and 13/57 tasks; "hitting Proposition 1" removed. ✓ |

**Previous P1s (19):** 13 fixed. Partial: P1-5 (no live temperature > 0 run), P1-8 (no Fraction bit-length reported), P1-9 (the router is still not evaluated, though the overclaim is gone), P1-14 (H100 and Blackwell JSONs are now shipped and consistent, but see R-P0-2), P1-18 (citations confirmed; PULSE venue now outdated). **Unfixed:** P1-19 (density).

**Provenance flag from the previous review is resolved.** H100 and Blackwell genuinely both have 58 halted cells, with different masks (by arm: [15,13,16,14] vs [16,13,16,13]). Both purchased 12 of 14 unhalted cells, under the same `route_commit_sha256`. I re-checked the HC envelope cell by cell in both runs: 0/58 violations each.

---

## 3. Remaining P0s (must fix before submission)

There are **two**. Both are cheap (under one hour each).

### R-P0-1. Batch non-determinism is conflated with cross-hardware non-invariance
- **Where:** line 146, line 305, line 337, and the Table 1 caption.
- **What the paper says:** batch-invariance is "satisfied by deterministic FA3 on H100." It also says fixed-matrix certificates bind to a serving stack "unless deterministic kernels (FA3) or two-sided Theorem 1 are used."
- **What the paper's own data show:**
  - Within its own run, Blackwell shows **0/58 halted mismatches and 12/12 continuation matches** (`stage_e_arm_cpps_hc.json`).
  - The 5/18 R0 flips are measured **against H100** (`r0_vs_h100_c0_matched: 13` in `live_blackwell_trace_audit_summary.json`). That is cross-architecture floating-point divergence, not batch variance.
  - Deterministic or batch-invariant kernels do not make outputs identical across GPU generations, and two-sided mode addresses envelope violations, not changes in S*.
  - No provenance file records SGLang deterministic or batch-invariant flags. The `sglang_*_meta.json` files only record `"backend": "triton"`.
- **Fix:**
  - Separate (a) within-stack batch drift (A100 1/107 and 3/26; Blackwell row-poll 1/63) from (b) cross-hardware S* shift (H100 R2 vs Blackwell R0).
  - State that a realized-matrix certificate is always tied to a specific hardware and kernel stack.
  - Replace "satisfied by FA3" with "empirically consistent on H100 (0/58 halted, 12/12 + 72/72 revealed matches)" and log the server flags.

### R-P0-2. Supplement provenance claims are false or untraceable
- **False checksum claim.** Line 457 says the ledgers are "archived with SHA-256 checksums in the supplement README.md." `README.md` has 58 lines and **contains no checksums**.
- **Mislabeled live run.** The Nemotron live summary is shipped as `t2b_nemotron/t2b_deepseek_llama8b_summary.json` with `run_tag: "t2b_deepseek_llama8b"`, while `model_id` is Nemotron. A reviewer opening the supplement will read this as a mislabeled or duplicated run.
- **Untraceable numbers.** "135.1 ms controller wall-time" (line 252) and "28,700 records / 6,984 enumerations / 45,026 paths" (lines 252, 457) appear in no shipped artifact. My searches only hit unrelated hash digits.
- **Fix:** ship the manifest, fix the `run_tag` and filename, and add the timing and enumeration ledgers. For a paper whose pitch is exactness and cryptographic provenance, this is a must-fix.

---

## 4. Remaining P1 / polish items

**High priority (strongly recommended before submission)**

1. **Report order-adjusted live savings.** Present H100 E1 as an A/A check (2.9%) and report −19.8% vs E1 as the bias-robust H100 figure. Note that A100 savings are about 21–24% after subtracting the 10.1% A/A gap. Ideally run 3 interleaved repeats on one GPU.
2. **New N16: the "0.9%–4.2%" range is wrong** (line 316). Frontier M=4 gives 923.31/920.95 = **0.3%** (Table A1 itself shows 923 vs 921). Also, an unreported 40-seed `top_m_near_frontier` block shows WOR-CS+Env beating Unified significantly at M ∈ {12, 20, 30}, by up to **6.4%** (M=20, CI [44.9, 312.7]). Report it or explain it. Worst-case regret of 8.8% still holds.
3. **Table 2 bolds Unified in every row**, but Unified has the lowest cell count only on HE+ at M=12. HE+ at M=4 is a tie with WOR-CS+Env slightly lower (39.70). Bold the best method per row.
4. **New N19: SH+Env under-spends its budget.** The caption says fixed-budget baselines use "1× Unified's budget," but `sh_env_1x` uses 634/926 cells (SWE M=4) and 1282/2321 (SWE M=12). Its 10.5% error is not measured at a matched budget, which is unfair to that baseline.
5. **The fail-closed fallback text does not match the code.** Theorem 2 and its proof say "full deterministic completion (risk 0)" (lines 194, 394). The implementation reports `fail_closed_fallback`: 1922.65 cells and 1.0% error, which is a statistical fallback. Figure 1 says "fail-closed to WOR-CS." Make all three agree.
6. **Figure 1 errors.** Phase B reads "WOR-CS at |S_τ|/δ₂", which is inverted; it should be δ₂/|S_τ|. "Triggered ONLY on proxy inversion" is also wrong: Phase B fires whenever |S_τ| ≥ 2, including paused rivals when ŵ = w*.
7. **Missing scope on headline numbers:**
   - "49–87%" cell savings only holds at K=40; Table A2 shows **6.6%** at K=10.
   - EvalPlus "72.9–73.0% ms" is M=12 only; M=4 gives 47.6% and 53.6%.
   - "Beating WOR-CS+Env" on EvalPlus excludes the HE+ M=4 tie (+0.21, CI [−3.78, 4.21]).
8. **"Two model families" (abstract) overstates the evidence.** Both Llama-3.1 runs score 0/18 on every arm, so they carry no selection signal. Soften the wording.
9. **Remark at line 400 (robust-envelope variant).**
   - The qualifier "whenever V ≤ v_max holds" is wrong. The composed bound δ_aud + δ_spot holds for *all* V.
   - Either promote it to a proved proposition and evaluate it once, or delete it.
10. **57-task trace (line 306).** CPPS-HC's 47.0 cells is exactly the 228 − 181 unhalted cells, so the statistical layer contributes nothing and this is pure envelope evaluation. On H100 and Blackwell, 12 of 14 unhalted cells were bought. Say this explicitly.

**Medium priority**

11. In the 200-seed block, CPPS-Fix and CPPS-Mix are bit-identical at SWE M=4 (934.44 cells, `stat_latch_frac` 0.005 for both). The 100-seed block differs (927.87 vs 935.70). Confirm these really are distinct code paths.
12. Define "Step-40-consistent." Add the Rand-10 row (or the regret table) to a main-text table or figure.
13. The word "flaky" (line 94; Figure 4b axis label) contradicts the fixed-violation hypergeometric model. Use "silent violation rate."
14. Rounding: HE+ M=4 PULSE+Env is 432/656 = 65.85%, which should display as **65.9%**, not 65.8%.
15. PULSE (arXiv 2605.10405) now appears as a NeurIPS paper; cite the venue. Double-check AgentReplay's author order. The other three arXiv entries I verified (2605.10405, 2609.32283, 2611.10611) exist.
16. Rename or redefine `globally_determined`.

**Camera-ready**

17. Remove leftover "certified" naming: the `run_certified_spotcheck_audit` API, the JSON key `certified_v_rate_upper_when_clean`, and Figure 1's "Certified Output" box next to the spot-check.
18. Unfinished items from the previous review:
    - Report the maximum Fraction bit-length at 20,000 cells (P1-8).
    - Report router decision regret over the Table A2 grid (P1-9).
    - Run one live temperature > 0 experiment (P1-5).
    - Cut about 30% of the main-text numbers (P1-19). The abstract still has about 20 numbers, and §5.1 still reads like a raw ledger.

---

## 5. Acceptance probability and final recommendation

| Stage | Score | Acceptance probability |
|---|---|---|
| Previous review (6.0) | 6.0 | 35–40% |
| **This revision, as submitted** | **6.5** | **about 50%** |
| After R-P0-1 and R-P0-2, plus P1-1 to P1-6 | 6.5 → 7.0 | about 55–60% |
| Plus 3 interleaved live repeats and one live temperature > 0 run on a logged batch-invariant stack | 7.0 | about 60–65% |

**Final recommendation: Weak Accept (6.5).** The causal-envelope idea and the continuation systems path are real, simple and well validated. The theory is now airtight within its stated scope, and the empirical reporting is unusually candid. The paper reports where WOR-CS+Env wins, where USD favors proxy-free evaluation, the A/A floor, and the tie-break winners.

What keeps it below a clear accept:
- An incremental statistical layer whose value on unbiased rosters is a modest hedge (worst-case regret 8.8% vs 18.8%), not a win.
- Single-run, fixed-order live evidence.
- Two remaining credibility items (R-P0-1 and R-P0-2). Both are fixable in an afternoon.

Fix those two, apply P1-1 to P1-6, and this becomes a defensible 7.
