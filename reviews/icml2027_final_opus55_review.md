# ICML 2027 Area Chair meta-review: GateAudit

**Submission:** *GateAudit: Exact-Rational Risk-Limiting Audits with Causal Envelopes and Adaptive Re-Anchoring for Executable Agent Evaluation*

---

## 0. Verdict at a glance

| Item | Assessment |
|---|---|
| **Overall score** | **6.0 / 10 (Weak Accept, low end, borderline).** It rises to **7** if P0-1 through P0-4 are fixed convincingly. |
| **Confidence** | **4 / 5.** I checked every proof and every number. I could not check figures or raw ledgers that were not provided. |
| **Theory** | Theorems 1 and 3, Corollary 1(i) and Propositions 1–3 are **sound**. Corollary 1(ii) is a correct statement about the *violation count*, but the paper **presents it as a winner-risk guarantee, which it is not**. Several smaller gaps and notation errors remain. |
| **Numbers** | Most headline numbers reproduce exactly from the macros and JSON. **I found 15 mismatches, misattributions, or overclaims.** Several are in the abstract and contributions. |
| **P0 count** | **Six.** Three affect the paper's credibility; three are cheap but mandatory. **There is not zero P0s.** |

---

## 1. Summary of the submission

GateAudit certifies the exact tie-broken winner of a realized pass/fail matrix S* at risk δ. It combines three pieces:

- **CPPS-Mix (Theorem 1).** A comparison-audit supermartingale with PPEB weights. It averages four fixed betting fractions and uses exact `Fraction` arithmetic.
- **Causal envelopes (Theorem 2).** These are one-sided proxy bounds:
  - HC: halting at step K, where halted cells are exact and unhalted cells are lower bounds.
  - OC: a necessary subset of tests, which gives upper bounds.

  They are paired with a hypergeometric spot-check (Corollary 1(ii)).
- **GateAudit-Unified (Theorem 3).** A δ₁ + δ₂ split between an anchored Phase A and a fresh-permutation WOR-CS LUCB Phase B over survivors.

Experiments cover:
- **SWE-bench Verified:** 40 runs, but with *counterfactual* K-halting over logged trajectories.
- **EvalPlus:** HumanEval+ and MBPP+ with an OC envelope.
- **Five live AppWorld-dev runs:** 18 tasks each, n = 1 per configuration.
- **Synthetic stress tests.**

**What is actually new and valuable:** the causal-envelope idea (Theorem 2). It turns cheap, causally-nested proxies into deterministic one-sided bounds. Together with the systems work on Step-K continuation and Turn-1 forking, it is the part that delivers savings. The statistical layers (Theorems 1 and 3) are careful and correct, but they recombine SHANGRLA, PPEB, ALPHA and WSR betting confidence sequences in an incremental way. The paper's own data (Section 3.4 below) show they add little over the authors' own `WOR-CS+Env` construction on the flagship benchmark.

---

## 2. Theoretical soundness, line by line

### Theorem 1 (CPPS-Mix): **SOUND**

- **Step 1 (tie-aware threshold).** E_a = m_a + (T*_a − T*_ŵ). Because ranks are strict and sums are integers, *a* precedes ŵ iff T*_a − T*_ŵ ≥ 𝟙[r_a > r_ŵ]. So h_a is exact. ✓
- **Step 2 (caps).**
  - Lazy-Row: e_i(a) ≤ w_i(1 + ŝ_iŵ − ŝ_ia). The `max(0,·)` in (3) is redundant because 1 + ŝ_iŵ − ŝ_ia ≥ 0 always (cosmetic).
  - Atomic-Cell: the bounds w_i·ŝ_iŵ and w_i(1 − ŝ_ia) are correct. ✓
- **Step 3 (conditional law).** W_u is frozen at wave start from the active rival set R. Pruning happens only after the wave, so A_{s−1}(a) ⊆ P⁺_{s−1} holds throughout the wave. The conditional law W_u / W_act is correct. ✓
- **Step 4 (null slack).** Σ_A e ≥ E_a − Σ_O e (using Σ_Z e ≤ 0) ≥ r_{s−1}. This gives D ≥ Σ_A B ≥ 0, so E[F | ·] ≤ 1 and F ≥ 1 − η > 0. The D = 0 branch is handled correctly: under the null every B = 0, so the "D = 0 and B > 0 → refute" rule can never fire. The mixture with fixed weights is a supermartingale. ✓
- **Step 5 (multiplicity-free).** An error requires w* itself to be eliminated, and the only way to eliminate w* is statistical latching (deterministic refutation of a true null is impossible). Survivor completion is exact. A single application of Ville's inequality suffices. ✓
- **Hidden assumption (minor).** r_{s−1}(a) needs O_{s−1} to include the pre-seeded K₀ cells. Otherwise the Z-partition argument charges K₀ cells as unobserved. Say this explicitly.
- **Engineering claim, overstated.** "float64 breaks RLA soundness" is true only for naive floats. Outward-rounded interval or log-domain arithmetic with directed rounding is also sound. `Fraction` numerators and denominators grow roughly linearly in bits with the number of steps. Controller overhead at 20,000 cells is not reported.

### Theorem 2 (CPPS-HC / CPPS-OC): **Caps sound; two notation and claim errors**

- **Cap validity.** HC Atomic: e_{iŵ} ≤ 0, and e_{ia} ≤ w_i(1 − H_ia). HC Lazy: correct. OC Atomic and OC Lazy: correct. ✓
- **Gap 2a: interval-alignment formula double-counts.** The proof writes \underline T_ŵ = T̂_ŵ + Σ_rev w_i·s*_iŵ. Take Lazy-Row with a row opened because H_ia = 0, and suppose ŵ's cell in that row is halted with ŝ = s* = 1. Then that pass is already in T̂_ŵ and gets counted twice. The correct increment is Σ_rev w_i(s*_iŵ − ŝ_iŵ), or equivalently "rev" restricted to H = 0 cells.
- **Gap 2b: equivalence covers only one refutation branch.** With the corrected formula I verified that D < 0 ⇔ \underline T_ŵ − \overline T_a ≥ 𝟙[r_ŵ > r_a]. That covers only the D < 0 branch, not the "D = 0 and B > 0" branch, so "preserves exact interval-dominance alignment" is slightly overstated.
- **Gap 2c: "queries zero halted cells" is false for Lazy-Row** as defined in Section 2, because opening a fixture executes all active candidates. Either restrict Lazy-Row under HC to executing only unhalted cells, or limit the claim to Atomic-Cell.
- **Scope of the fail-closed clause.** "Fail-closed → risk 0" applies only to violations *observed on queried cells*. Equation (2)'s "for every (Ŝ, S*)" must be restricted to the envelope-admissible class. The abstract's "certifying … at risk δ" inherits this restriction silently.

### Corollary 1(i) (WOR-CS+Env): **SOUND**

Each arm's confidence sequence is time-uniform in its *own* sample count over a pre-drawn permutation. So LUCB's adaptive choice of which arm to sample does not break coverage, and a δ/M union bound is valid. Two things to specify:
- Scaling to [0, max w_i] when weights are non-unit.
- The tie-aware stopping rule, LCB_lead ≥ UCB_b + 𝟙[r_lead > r_b].

### Corollary 1(ii) (Certified Envelope Spot-Check): **Statement about V is valid; the framing is a P0 gap**

1. **No end-to-end winner guarantee.** Part (b) bounds V, the number of violated skipped cells. It says *nothing* about P(w̃ ≠ w*). Even with V ≤ v_max (~2.9% of K₀ here), a few violated cells can flip a small-margin winner. Calling it "Certified" and saying the envelope is "guarded against silent flakiness" both imply a composed δ-guarantee that is never proved. **Table A3 confirms the gap empirically:** K_spot = 50 at ε = 2% gives **8.0%** error, and K_spot = 100 at ε = 2% gives **5.5%** error. Both exceed δ = 5% *with the spot-check active*.
2. **Probability misstatement.** "If zero violations are observed, then with probability ≥ 1 − δ_spot, V ≤ v_max" reads as a posterior. The correct frequentist statement is: for every fixed V > v_max, P_V(X = 0) ≤ δ_spot.
3. **Off by one (conservative).** v_max is defined as the *smallest* v with ratio(v) ≤ δ_spot, so V = v_max is itself rejected at level δ_spot. The confidence set is {0, …, v_max − 1}. The stated bound is valid but loose by one. Edge case: with K_spot = |K₀| and X = 0, V = 0 exactly, yet the definition gives v_max = 1.
4. **Risk budget not accounted for.** δ_spot and δ_aud never enter the overall δ accounting. I back-solved "≤ 2.88%" with K_spot = 150 and |K₀| ≈ 1,076 (the SWE-bench M = 4 halted set). It matches **δ_spot ≈ 0.01**, not 0.05. That value is stated nowhere.
5. **Conceptual problem: S* is ill-defined under flakiness.** If cells are genuinely flaky, a re-execution reveals one random draw. The hypergeometric model assumes a *fixed* violation set, but under nondeterminism the "realized matrix" S* has no single value.

**Fix (pick one).**
- **(A) Robust envelope.** On X = 0, inflate every arm's bound by (v_max − 1)·w_max (or allocate the inflation per arm), run the audit at δ − δ_spot, and prove P(error) ≤ δ_aud + δ_spot.
- **(B) Rename** to "Envelope Violation-Rate Test" and remove "certified/guarded" from the abstract, contributions and Impact Statement.

### Theorem 3 (GateAudit-Unified): **SOUND; one algorithm/proof mismatch; one unproven claim**

- **Phase A.** Pausing never eliminates an arm, so {w* ∉ S_τ} ⊆ {M^mix(w*) latches at 1/δ₁}. Ville gives P ≤ δ₁. The "freezing" argument is actually unnecessary: validity holds whether or not paused wealth keeps updating.
- **Phase B.** Given F_τ and a fixed S*, the residual target T*_c − C_{τ,c} is F_τ-measurable, and a fresh uniform WOR permutation gives valid conditional confidence sequences even though the residual pool was chosen adaptively. The random |S_τ| is fine because the argument is conditional. Law of total probability gives δ₁ + δ₂. ✓
- **Algorithm/proof mismatch.** In Algorithm 1, lines 7–10 iterate over a ∈ R, and paused arms are pruned only at line 12. So a "paused" arm's wealth keeps updating for the rest of the wave and can latch *after* being paused. The proof says pausing "freezes" wealth. This is harmless for validity but inconsistent; align the two.
- **"Minimax-regret hedge" is unproven.** It appears in the contributions and in Section 3.3, with no regret definition, theorem or bound. Theorem 3 is, honestly, a Bonferroni split with a conditional restart. This wording is a P0 (see P0-5).

### Proposition 1 (pivotal-set lower bound): **SOUND, with a hidden admissibility assumption**

The coupling argument is correct: same Ω, identical transcripts up to the first query of task i, so P(O_i = 0) ≤ 2δ. Two issues:
- Under an envelope, the alternative S̃⁽ⁱ⁾ must also be *envelope-consistent* with the same (Ŝ, H). Otherwise the bound applies to an adversary the algorithm is not required to handle. Define K relative to the admissible class.
- **Unit mismatch in the experiments.** "200-seed CPPS-HC … 47/228 … hitting Proposition 1": Proposition 1 bounds *distinct tasks*, while 47 is *cells*, and |K| is never reported. This claim is unsubstantiated.

### Proposition 2 (occupancy crossover): **Correct but tautological**

It is a rearrangement of a linear inequality. The d, n_c and n_w terms must be stated as expectations, and the claim assumes the engine's query counts do not depend on p/m. Downgrade it to a remark. The value (p/m)* = 29.3 appears only in a figure and cannot be checked.

### Proposition 3 (stochastic δ-faithfulness): **Correct but trivial, and its key assumption fails in the paper's own setting**

The proof is a one-line union bound. The deferred-decision coupling needs each cell's outcome to be a *deterministic function of its pre-assigned seed*, regardless of batch composition or when the query happens. The paper itself documents batch-variant Triton kernels on sm_80 and sm_120, which break exactly this. The only validation (Table A4) is synthetic. "Drop-in δ_audit-faithful accelerator" is overstated without a live temperature > 0 run on a batch-invariant stack. The population target μ_c (over rollout randomness on *fixed* tasks) also needs a precise definition.

### Lemma 1 (PULSE-ext): **Correct**

E[Z_t | F_{t−1}] = (S_{t−1} + Σ_{R_{t−1}} s*)/n₀, which is constant. ✓ It is unused in the main text, and the "census-reconciled estimator" is undefined.

### Remark 1: **Incorrect as written**

If ŝ_iŵ − s*_iŵ = ξ_i, then B_{iŵ}(a) = w_i·ŝ_iŵ − w_i·ξ_i = w_i·s*_iŵ. That is zero only when s*_iŵ = 0, not in general.

---

## 3. Numerical and claim consistency audit

### 3.1 Verified exactly ✓

| Claim | Check |
|---|---|
| −15.8% Mix vs WCE (clean M=30) | (2563.6 − 2158.3)/2563.6 = 15.81% ✓ |
| −8.4% Unified vs WCE | 215.6/2563.6 = 8.41% ✓ |
| −35.1% vs Env-Only; −28.8% vs Fix | 1168.6/3326.9 = 35.13%; 873.1/3031.4 = 28.80% ✓ |
| M=40: −83.4%, −1,031.2, −31.0%, 0.9%, 2.74× | all ✓ from macros; Table A1 rounding ✓ |
| Rand-10: 30.3%; CI midpoint | 1124.9/3707.1 = 30.34%; CI midpoint +34.1 ≈ 2582.2 − 2548 ✓ |
| SWE M=12: 2.4%, 295 cells | 54.6/2241.6 = 2.44%; 2591 − 2296.2 ≈ 295 ✓ |
| 1.33×, 3.04× vs PULSE+Env | 51.0/38.3; 62.1/20.4 ✓ |
| H100 22.2% / 1.29×; 519.5 + 494.0 = 1013.5 | ✓ |
| Blackwell 4.5% / 1.05×; −18.8% vs Row Poll | ✓ |
| A100 M=8: 34.21% / 1.52×; 3136 + 3529 = 6665; 26/144 → 81.94%; 107 + 37 = 144 | ✓ (JSON) |
| Nemotron 30.80% / 1.445×; 37/72 → 48.61% | ✓ (JSON) |
| DeepSeek 10.13% / 1.113× | ✓ (JSON) |
| Turn-1 forking 20.1%; 57-task trace 79.4% | ✓ |
| Stochastic 76.3 / 83.1 / 86.0% | ✓ |
| Spot-check text vs Table A3 | ✓; 94% detection matches the hypergeometric prediction (~95–96% for V ≈ 21) ✓ |
| USD: 16.4, 11.1, 12.2, 46.7, 30.8, 17.6% | ✓ |

### 3.2 Mismatches, misattributions, overclaims ✗

| # | Location | Problem |
|---|---|---|
| **N1** | Contribution 3 | "GateAudit-Unified … beating WOR-CS+Env by **8.4%–15.8%**". The 15.8% belongs to **CPPS-Mix**. Unified's number is 8.4% only. **Misattribution.** |
| **N2** | Abstract, Fig. 4, Conclusion | "3.61×": 48.3/13.4 = **3.604 → 3.60×** from the displayed values. Report the unrounded inputs or write 3.60×. |
| **N3** | Abstract, Conclusion | "1.33×–3.61× fewer cells than PULSE CI-stop+Env" is stated without scope. It holds **only at M = 12**. At SWE-bench M = 4, PULSE+Env uses **45.5% vs Unified 46.1%** (0.99×). |
| **N4** | Abstract, Conclusion | "Cuts **rollouts** by 49–87%". These are *oracle/continuation cells*. P1 executes all NM rollouts up to step K, and halted cells are *complete* rollouts. Table A2 shows proxy-free WOR-CS is cheaper in USD at M ≥ 12. |
| **N5** | Abstract | "Respecting δ = 5% everywhere": Table A3 shows 8.0% and 5.5% with the spot-check active. The stochastic run uses δ_audit = 0.025. Scope the claim to well-specified envelopes. |
| **N6** | §5.2 USD prose | "Whenever trajectories are sunk/cached, GateAudit saves **59.8%–89.1%**." That is the M = 40 rows only. The full table range is **28.4%–89.1%**. |
| **N7** | Limitations (1) | "Triton kernels … perturb **0.9%–1.6%** of long rollouts." The A100 JSON shows `revealed_cell_agreement`: **3/26 = 11.5%** continuation mismatches. **Factually understated.** |
| **N8** | Table 2 vs Table A1 vs Table A2, same configuration | SWE M=4 WCE 45.9% (918) vs 921 (46.05%). WOR-CS 97.0% vs 1945 (97.25%). SWE M=12 Unified 2296.2 vs **2316**, WCE 2241.6 vs **2252**, WOR-CS 75.8% (4548) vs **4582** (76.4%). Table A2's "Cell Saving" at K=40: 54.1/60.6/83.6% vs 53.9/61.4–61.7/83.4%. Probably 200 vs 100 seeds, but the same setup carries three different numbers. |
| **N9** | §1, §5.1 | "84.6% pairwise disagreement" for [4,3,2,2] → [1,3,3,2]. Under the natural 6-pair definition this is 5/6 = **83.3%**. 84.6% = 11/13 implies an undefined metric, which the ProxyFallbackTracker also thresholds at 50%. |
| **N10** | Table 2 caption | Clopper–Pearson one-sided 95% upper bound for 1/200 ≈ **2.37%**, not "≤ 2.3%". |
| **N11** | §5.3 near-null | "Non-vacuously below δ": CPPS-Fix 23/500 = 4.6% has a CP upper bound of ≈ **6.3%**. It is consistent with δ, not demonstrated below it. |
| **N12** | §5.3 sensitivity | "±4.9%" (2155–2383) is only ±4.9% relative to Table A1's 2316. Against Table 2's default 2296.2 it is **−6.1% / +3.8%**. Also, the minimum 2155 beats WCE (2241.6), so the hyperparameters matter and the sweep is effectively tuning on the test matrix. |
| **N13** | §5.1 A100 | "26/144 continuations … vs **29.3** for WOR-CS+Env" compares a live single run with an offline 200-seed mean. The offline-to-offline comparison is **26.64 vs 29.3**, and offline **CPPS-HC-Fix (26.12) beats Unified**. On Nemotron, Unified 36.74 is worse than Fix/Mix at 36.0, and the live run used 37. |
| **N14** | DeepSeek JSON | `globally_determined: false` even though 72/72 cells are halted (all exact, so the winner is fully determined). Either the flag is wrong or "determined" means something undocumented. Data-integrity check needed. |
| **N15** | §5.1 | "Hitting Proposition 1" (cell count vs task bound; |K| missing). Several claims cannot be checked at all: "2.32×–6.20× vs no-env PULSE", "−73.0/−72.9% ms", "−19.8% vs **E1**" (E1 undefined), ">84% of NM two-sided", "−52.2% P1", "42.1% warm RadixCache". |

**Provenance flag.** H100 and Blackwell report *identical* counts (12/72 continued, 0/58 halted mismatches) despite different kernels, different full totals and different winners (R2 vs R0). That may be a coincidence; please include both JSON summaries in the supplement.

### 3.3 What the JSON reveals that the prose does not

1. **Zero statistical content in all live runs.** `relies_on_statistical_elimination: false` in all three A100 JSONs, and offline Unified `stat_latch_frac: 0.0` on both A100 rosters. Every live saving comes from Theorem 2 plus deterministic interval refutation plus continuation. **The live studies do not exercise Theorems 1 or 3 at all.** Say so.
2. **Wall-clock noise floor ≈ 10%.** On DeepSeek-R1-Llama, all 72 cells halt within K = 8, and E0 matches with 0/72 mismatches. Under prefix invariance, E0 and E2 therefore execute *identical trajectories*, yet E2 is reported 10.1% faster. This is effectively an A/A test. It means either ~10% run-to-run variance or a systematic E0 overhead from run order (cold disk, compile, loading). At n = 1, the Blackwell **4.5%** is inside this noise, and every live saving may carry a ~10% order bias.
3. **Four of five live winners are decided by tie-break.**
   - Blackwell: [7,7,4,6], a two-way tie.
   - A100 M=8: full totals [7,**8**,6,2,**8**,**8**,7,7], a three-way tie among R1, R4 and R5.
   - Nemotron and DeepSeek: all four arms score 0/18.

   Only H100 *may* have a strict winner. So "100% exact winner match" mostly tests rank tie-breaking, not meaningful selection.
4. **The A100 M=8 drift favored the reported winner.** R1's P1 total is **9**, above its full total of 8. That is the single halted violation, an HC-envelope breach (ŝ ≤ s* must hold), and it went in R1's favor inside a three-way tie. The certificate holds for E2's realized matrix, which differs from E0's in at least 4 cells. "Exact winner preserved" is partly luck.
5. **The realized-matrix winner may depend on the GPU.** If H100 and Blackwell ran the same 18 tasks, the "exact winner" is R2 on FA3/H100 but R0 on Triton/Blackwell. That seriously weakens the scientific meaning of certifying S* and must be discussed.

### 3.4 The flagship-benchmark story (most important empirical finding)

From Table A1 on SWE-bench, which counterfactually replays logged trajectories:
- **Frontier roster (6/6 M values):** WOR-CS+Env < Unified every time.
- **Rand-10 (5/5 M values):** WOR-CS+Env < Unified every time. The random subsets were inverted 10/10 times, so inversion is the *typical* regime.
- **Unified wins only on the "Clean" roster**, which is the source of the abstract's 15.8%. Since 10/10 random subsets are inverted, the clean roster was probably constructed with knowledge of S*. **The selection protocol is undisclosed.**
- Unified is the single best method in **2 of 22** SWE-bench configurations (Clean M = 4 and M = 8).
- **CPPS-Mix is worse than CPPS-Fix** at Frontier M = 4 (936 vs 928) and M = 12 (2591 vs 2574). Mix is worse than Env-Only at M = 4 (936 vs 925), which contradicts the "no single-η fragility" framing at small M.
- **Table A2 decomposition:** at M = 4, K = 40, cell saving of 54.1% vs a halted fraction of 52.1%. The envelope does essentially all the work at small M. The statistical layer adds ~12 percentage points at M = 12 and ~23 at M = 40.

**The defensible positive claim, which the paper does not make:** across rosters, Unified's *worst-case empirical regret* relative to the best of {CPPS-Mix, WOR-CS+Env} is about **8.8%** (Clean M = 30). For WOR-CS+Env it is about **18.8%** (Clean M = 30), and for CPPS-Mix it is at least **15.1%** (Frontier M = 12). That supports "hedge", empirically. Report it in place of the unproven "minimax-regret" wording.

---

## 4. Prioritized actionable gaps

### P0: must fix before submission (6)

**P0-1. Corollary 1(ii) is sold as a winner-risk certificate it does not provide** *(credibility-level)*
- **Problem:** No composed bound exists, Table A3 shows δ violations under spot-checking, δ_spot and δ_aud are outside the risk budget, the probability statement reads as a posterior, and δ_spot and |K₀| are not stated.
- **Fix:** Either prove a robust-envelope composition, P(error) ≤ δ_aud + δ_spot via v_max-inflated bounds (Section 2, fix A), or rename the result and remove "certified/guarded" from the abstract, contributions, Figure 1, Figure 4 and the Impact Statement. Also fix the posterior wording, the off-by-one, and add "δ_spot = 0.01, |K₀| = …".

**P0-2. Abstract and contribution claims are numerically wrong or overscoped** *(credibility-level; cheap to fix)*
- **Problem:** N1–N7: the Unified 8.4–15.8% misattribution, 3.61×, the M = 12-only PULSE ratio, "rollouts" vs oracle cells, "δ everywhere", 59.8–89.1%, and the Limitations' 0.9–1.6% vs the JSON's 11.5%.
- **Fix:** Rewrite the abstract as "oracle/continuation cells". Write "1.33×–3.60× at M = 12 (0.99×–1.66× at M = 4)". Write "CPPS-Mix −15.8% / Unified −8.4% on a curated clean roster". Restate the Limitations drift as "1/107 halted (0.9%) and 3/26 continuation (11.5%)".

**P0-3. The SWE-bench headline relies on an undisclosed curated roster** *(credibility-level)*
- **Problem:** Unified loses to the authors' own WOR-CS+Env on 11/11 Frontier and Rand-10 configurations. The "Clean" roster appears selected on S*.
- **Fix:** Disclose exactly how the clean roster was built. Move Rand-10 into the main text as the primary SWE-bench result. Add the empirical max-regret table from Section 3.4. Reframe Unified's value as robustness, not dominance.

**P0-4. Live wall-clock evidence lacks a noise model** *(credibility-level)*
- **Problem:** DeepSeek is effectively an A/A test showing a 10.1% gap. Every run is n = 1, E0/E2 order is not randomized, and 4/5 winners are tie-break artifacts.
- **Fix:** Run at least 3 repetitions per GPU configuration with *interleaved, randomized* E0/E2 order and report mean ± s.d. Explain or remove the DeepSeek "saving". Drop 4.5% from the abstract range unless it clears the noise floor. State explicitly that the live runs validate Theorem 2 and the systems path, not Theorems 1 and 3, and that most of them test tie-breaking.

**P0-5. "Minimax-regret" is an unproven theoretical claim** *(cheap)*
- **Fix:** Delete it from the contributions and Section 3.3, or define empirical max-regret over the evaluated rosters and report it (it supports you).

**P0-6. Wrong conference style file** *(mechanical; desk-reject risk)*
- **Problem:** `\usepackage{icml2026}` and `\bibliographystyle{icml2026}` are used for an ICML 2027 submission.
- **Fix:** Switch to `icml2027`. Then re-check the 8-page limit: 4 `figure*`, 2 `table*`, a full-height algorithm and 7 formal statements in 8 two-column pages is very likely over-length or illegibly compressed. Also confirm that `algorithm`/`algorithmic` load with the new style file.

### P1: high-leverage polish

1. **Harmonize tables (N8).** Use one seed count per configuration, or state why Table 2, Table A1 and Table A2 differ.
2. **Define undefined quantities:** Env-Only, E1, the "pairwise disagreement error" metric, "warm RadixCache %", δ_spot, δ_aud, and how Rand-10 subsets are drawn.
3. **Theorem 2 fixes.** Correct the \underline T_ŵ / \overline T_a formulas (count only H = 0 cells as revealed). Limit "zero halted cells" to Atomic-Cell or redefine HC Lazy-Row. Note that interval alignment covers only the D < 0 branch.
4. **Proposition 1.** Define K over the envelope-admissible class. Report |K| and (1 − 2δ)|K| *in tasks* for the 57-task trace, or drop "hitting Proposition 1".
5. **Proposition 3.** State "outcome = deterministic function of seed, batch-invariant" as an explicit assumption. Note that sm_80 and sm_120 Triton break it. Add one live temperature > 0 run on FA3/H100, or soften "drop-in".
6. **Live-to-offline comparisons.** Compare offline means consistently (26.64 vs 29.3) and acknowledge CPPS-HC-Fix 26.12 and the Nemotron 36.0 < 36.74 result.
7. **Mixture claims.** State where the mixture helps (M ≥ 20) and where it hurts (Frontier M ∈ {4, 12}).
8. **Exact-rational engineering.** Report `Fraction` controller overhead and maximum bit-length at 20,000 cells. Soften "float64 breaks soundness" to "naive float64", and mention outward-rounded alternatives.
9. **Stage-0 router.** It is claimed as "directly validated" but never evaluated. Report router decision regret over the Table A2 grid. The ProspectiveSelectorModel's Dirichlet law is unspecified.
10. **Hardware dependence of S*.** Clarify whether H100 and Blackwell used the same 18 tasks. If so, discuss the winner flip (R2 vs R0) as a fundamental limit of certifying a realized matrix.
11. **Statistics hygiene.** CP upper bound 2.4% (N10). Near-null Fix CP upper bound 6.3% (N11). State seed counts behind MBPP+'s "≤ 4% err". Say explicitly that the paired CIs (HE+ [−14.6, −7.7]; MBPP+ [−22.4, −6.2]) reflect *auditor randomness on a single fixed matrix*, not generalization.
12. **Algorithm 1 vs proof.** Remove paused arms from R immediately, or edit the proof's "freezes" language.
13. **Remark 1.** Correct B_{iŵ}(a) = w_i·s*_iŵ.
14. **Provenance.** Ship H100 and Blackwell JSONs, explain the DeepSeek `globally_determined: false` flag, and report A100 GPU-hours (≥ 8.2 h by the controller wall times).
15. **Licenses.** Add Llama-3.1-Nemotron-Nano-8B-v1 (NVIDIA Open Model License / Llama 3.1 Community License). Note that DeepSeek-R1-Distill-Llama-8B inherits Llama 3.1 terms. Cite Nemotron. Use the full model name consistently (Table 1 says "Llama-3.1-Nemotron-8B").
16. **SWE-bench roster.** gpt-5-2-high and gpt-5.2-2025-12-11-high look like near-duplicates. The "disjoint" 6-model PULSE history overlaps model families (kimi, glm, minimax, deepseek). This helps the baseline, so it is not unfair to GateAudit, but disclose it.
17. **SWE-bench envelope validity.** The SWE-bench envelope holds *by construction* because it is a truncation of logged trajectories. Say in §5.2, not only in the Limitations, that 0.0% envelope error there is not empirical evidence.
18. **Bibliography.** Verify the 2026 arXiv entries (2605.10405, 2609.32283, 2611.10611); reviewers will check.
19. **Density.** The main text is close to unreadable: an abstract with ~25 numbers and Section 5.1 written as raw ledger output. Cut about 30% of the numbers in the main text.

---

## 5. Final ICML 2027 acceptance assessment

**Strengths a positive reviewer will cite:**
- Causal envelopes are a genuinely useful and simple idea, with a clean fail-closed design.
- The theory is now mostly airtight, and the risk accounting is honest in Theorem 3.
- Breadth: three benchmarks, three GPU generations, and a real systems path (forking, Step-K continuation with RadixCache).
- Unusually honest USD accounting that shows when the method *loses*.
- Exhaustive-enumeration validation.

**Weaknesses a negative reviewer will cite:**
- The statistical novelty is incremental (SHANGRLA, PPEB, ALPHA, WSR betting).
- On SWE-bench, the method does not beat its own envelope-equipped baseline outside a curated roster.
- Live evidence is n = 1 with a ~10% A/A gap, and four of five live winners are ties.
- The headline "certified spot-check" is not a winner guarantee.
- Certifying a realized-matrix, tie-broken winner has questionable scientific meaning when that matrix shifts across GPUs.
- Several abstract numbers are misattributed.

| Stage | Score | Comment |
|---|---|---|
| NeurIPS review | 6.0 | Borderline |
| Tier-1 mid-point | 6.5 | Earlier P0 and P1 items patched |
| **This version, as submitted** | **6.0** | Theory hardened, but the new live data expose a noise floor, tie-dominated winners and understated drift, and the abstract now overclaims more. Net change is flat to slightly negative. |
| **After P0-1 to P0-6** | **6.5 to 7.0** | A robust-envelope composition (P0-1, fix A) plus a Rand-10-led, honestly framed SWE-bench section would be the strongest single upgrade. |

**Realistic acceptance probability:**
- **As submitted: about 35–40%.** Highly dependent on the reviewer pool. A statistics or RLA reviewer will likely catch Corollary 1(ii) and the curated roster.
- **With all P0s fixed: about 55–65%.** Reaching spotlight (8) would need a live temperature > 0 validation on a batch-invariant stack and a sample-complexity result for Unified that is actually a theorem.
