# GateAudit Tier-1 upgrades: Area Chair and statistical-theory review (ICML 2027)

**Scope.** This review covers only the code and JSON included in your request. I did not see these helpers: `_prepare_directional_proxy_bounds`, `_ScoreBounds` (`record_cell`, `known_cells`, `exact_winner_among`, `beats_deterministically`), the full `pps_draw_ordered_batch`, `_effective_bounds`, `_wor_betting_exact_k_{plus,minus}_ge`, lines 5105–5160 and 5495+ of the LUCB core, `_chunked_survivor_completion`, and `run_row_cpps`. Every verdict that depends on them is marked **conditional**.

**Mapping of earlier concerns.** I'm reading the earlier labels as: F2 = scaling in M, F4 = fairness of the PULSE baseline and its stopping rule, F9 = flaky tests and envelope violations, F11 = stochastic rollouts and the estimand. Correct me if any are mislabeled.

---

## 0. Executive verdict

| Area | Verdict |
|---|---|
| Mixture betting (Thm 1, no Bonferroni factor) | **Valid.** I found no mathematical flaw. |
| O(\|rem\|) fast path, all 3 modes, non-uniform `rw` | **Valid only if one invariant holds** (§2): over-counting is provably safe, under-counting is fatal, and only `under_halting` exposes the code to under-counting. |
| `GateAudit-Unified` split budget δ₁+δ₂ | **Valid, conditional** on what `record_cell` does to `known_cells` (§3.3). I found no peeking, filtration, stopping-time or deterministic-precedence bug in the shown code. Several result flags are mislabeled, but only conservatively. |
| Native PULSE CI-stop | **Not yet a fair baseline.** Degenerate zero-variance CIs, plus a likely double finite-population correction (fpc). |
| Sequential Halving | **Has a bug.** The winner is picked over all arms, not the SH survivors, and the final-round budget leaks to eliminated arms. |
| Flaky fallback | **Valid only when a violation is detected.** Undetectable F₀-cell violations void the guarantee, and your own data show 31.5% error at ε = 2%. |
| Empirics | F4 and F2 are largely addressed. F9 is **exposed, not resolved**. F11 is resolved only if re-framed. There are two new red flags: the units of the cost model, and SWE-bench dollar cost being *worse* than the proxy-free baseline at every M. |

**Tier-1 readiness: 6.5/10 as submitted, up from 6. A clear 7–7.5 is reachable once the P0 items and the top five P1 items are fixed.**

---

## 1. Exact-rational 4-point mixture betting

### 1.1 Supermartingale validity: confirmed

Fix a rival rv and the anchor ŵ. Write the null as H_rv: G ≥ h_rv, where G = Σ_cells g. You can check that `h_map` encodes "rv beats ŵ under tie-breaking" exactly: true[rv] − true[ŵ] = (tots[rv] − tots[ŵ]) + G.

Under H_rv, at any predictable time:

- g ≤ u holds on every remaining cell, and on inactive cells u = 0 while −g ≥ 0.
- Writing b = u − g, this gives Σ_{active∩rem} b ≤ Σ_rem b ≤ U_rem − rem_need = D.

For one sequential PPS-without-replacement draw, given that it lands in A_rv:

  E[X | F, draw ∈ A] = (w_act / W(A)) · Σ_A b / D ≤ 1 whenever w_act = W(A).

Draws that land outside A_rv contribute a factor of 1. So the one-step factor (1−η) + ηX has conditional mean ≤ 1. It is also ≥ 1−η ≥ 3/20 > 0, because b ≥ 0. I checked b ≥ 0 in every mode: in two-sided mode b = rw·val on ŵ cells and b = rw·(1−val) on rv cells.

All L components share the same predictable design. W_t, D and w_act are F_{s−1}-measurable and none of them depends on component wealth, so the uniform average is a nonnegative supermartingale with M₀^mix = 1. The code tests `sum(new_w) ≥ thresh·L`, which is exactly mean ≥ 1/δ. Ville's inequality applies.

### 1.2 The single-null argument for Thm 1 still holds unchanged

An incorrect output requires w* ≠ ŵ and w* to be statistically latched:

- Exact latches are correct by construction.
- Every later winner comes from a set that contains w* unless w* was latched: `exact_winner_among(wave_survivors)`, `surv_after`, or an exact completion.
- Only H_{w*} is true, so only M^mix(w*) needs Ville's bound.

Mixing does not change this argument.

### 1.3 Edge semantics: correct, but document them (P2)

- **D < 0** returns `crossed=True`. This is a correct deterministic rejection, but it relies on every caller guarding with `D_val > 0`. Both callers shown do, but `run_row_cpps` is not shown.
- **D = 0 with b > 0** never latches statistically. The next line, `h − cum_e > U_rem`, latches it exactly, since the new gap equals b > 0. This is correct.
- **"No hyperparameter tuning"** is fine for the grid. But Unified adds three new knobs (§3.5).

---

## 2. Fast-path equivalence (`w_act_rem[rv] == U_rem[rv]`)

The comment's claim, W_t[cell] = U_cell[rv][cell] on A_rv, holds in every mode:

| Mode | A_rv ∩ rem | W_t on A_rv | U_cell | Equal? |
|---|---|---|---|---|
| two_sided | (i,ŵ) with ch=1; (i,rv) with ch=0 | rw·ch[ŵ] = rw; rw·(1−ch[rv]) = rw | same | ✔ |
| under_halting | (i,rv) unknown | rw (rv ∈ live_set) | rw | ✔ |
| over_necessary | (i,ŵ) with ch=1 | rw | rw·ch[ŵ] | ✔ (a ch=0 ŵ cell, if ever present, lies outside A and is harmless) |

Non-uniform `rw` does not matter, because both sides scale by `rw[i]`. Within a wave, `w_act_rem -= Wi` tracks W(A ∩ rem) exactly for sequential PPS without replacement.

**The initialization of U_rem, however, assumes facts about `known_cells` that I cannot see.** The following lemma settles which mismatches matter.

> **Lemma (overcount safety).** Suppose U_rem includes extra mass E ≥ 0 on cells outside the sampling support, so that w_act = W + E and D = D_true + E. Then E[X] = (W+E)Σb / (W(D_true+E)). Since Σb ≤ min(W, D_true):
> - if D_true ≥ W, then E[X] ≤ (W+E)/(D_true+E) ≤ 1;
> - otherwise E[X] ≤ (W+E)D_true / (W(D_true+E)) ≤ 1, because D_true ≤ W.
>
> **Over-counting is therefore always valid and only costs power. Under-counting, meaning a cell in rem ∩ A that U_rem omits, breaks E[X] ≤ 1.**

What this means for each mode:

- **two_sided:** U_rem sums over all i, so it can only over-count. Safe.
- **over_necessary:** U_rem sums over ch[ŵ]=1 and A requires ch=1. Safe.
- **under_halting:** U_rem sums only over hm[i][rv] = 0, but W_t gives positive weight to *every* rem cell in column rv. If `known_cells` fails to contain even one hm = 1 cell, that cell is sampled with Wi = rw, while U_rem and w_act omit it. **That is an invalid martingale.**
  - **(P0-2, conditional.)** Add `assert all((i,c) in bounds.known_cells for i,c in hm==1)`. Also add a one-time O(NM) assertion that U_rem[rv] == Σ_{rem} U_cell[rv], and a randomized property test comparing the fast and naive formulations (cells drawn, wealth, latches) for each mode with random `rw`.

---

## 3. `GateAudit-Unified`

### 3.1 The split-budget proof

The decomposition P(err) ≤ P(E₁) + E[1{reach B, w* ∈ S_τ} · P(B errs | F_τ)] ≤ δ₁ + δ₂ is correct, provided the following conditions hold. I checked each against the code.

- **(C1) Phase A outputs only on E₁ᶜ-safe paths.**
  - The `no live_unpaused ∧ no live_suspect` branch returns ŵ. On E₁ᶜ every rival is exact-latched, or else w* = ŵ.
  - `s_win_pre` uses `wave_all_surv`, which includes the suspects. On E₁ᶜ, w* lies in this set.
  - ✔
- **(C2) Suspect pausing is predictable.** It is decided at the end of wave t from F_t data and applied in wave t+1. This is predictable for t+1 (the docstring's "F_{t−1}" is a matter of indexing). Pausing for futility gives a stopped supermartingale, which can only lower P(E₁).
  - Suspect columns get W_t = 0 in the two-sided and under-halting modes, so no rv cells are revealed that would need updating.
  - The ŵ-cell bookkeeping for suspects (`ui_s`, `gi_s`) matches the live formulas in two_sided and over_necessary. In under_halting, ŵ cells are never drawn.
  - ✔
- **(C3) On E₁ᶜ, w* ∈ S_τ.** w* is never exact-latched and is always globally possible. ✔
- **(C4) Phase B's per-arm CSs are valid conditionally on F_τ.** S* is deterministic and U_c is F_τ-measurable. The new shuffle is uniform over 0..N−1, filtered to U_c, so its marginal law is uniform over U_c. This is the payoff of the design-based framing: Phase A's adaptive choice of which cells to reveal causes **no selection bias**, because only the sampler is random.
  - The shared permutation across arms is harmless: the union bound is taken over the events "arm c's CS *ever* excludes T_c", and Ville applies to arm c's whole stream however its look times are chosen. Bets use only arm-c history.
  - ✔
- **(C5) No evidence is reused.** Phase A enters Phase B only through *exact* revealed values and exact latches. Phase A wealth is discarded. ✔
- **(C6) Union-bound threshold.** `thresh_fr = |active_set|/δ₂`, and the certificates check only active arms. Arms excluded by Phase A latches are trusted at δ₁. ✔
- **(C7) RNG.** With a seed, `rng_b = Random(rng.getrandbits(128))` is a deterministic function of the Phase-A Mersenne Twister state. The theorem should state an "idealized RNG" model (P2).

**The theorem is conditional on the envelope.** In directional modes, "≤ δ for every deterministic S*" must read "for every S* consistent with the F₀ envelope". §5.3 shows why this matters empirically.

### 3.2 Subset mode and the `pre_used_stat_elim` paths

| Path | Correct on E₁ᶜ? | Flag issue |
|---|---|---|
| `poss` empty → completion over `possible_candidates()` | ✔ exact | none |
| `len(poss)==1`, stat used → early certificate | ✔ (w* ∈ poss) | none |
| `len(poss)==1`, no stat → completion | ✔, but **wasteful.** Arms excluded by exact latches lose to ŵ, and ŵ is either in poss or impossible, so h_only = w* is already determined by transitivity (P2) | none |
| `exact_winner_among(poss)` in subset mode | ✔ | `relies_on_stat=pre_used_stat_elim` is correct |
| certificate with `not relies_local`, subset, no stat → `globally_determined=True` | ✔ by transitivity through ŵ | **Semantic mismatch:** `bounds.global_exact_winner()` may be None. Any downstream assertion that relates the two will fail (P2) |
| `_handoff_phase_b`, `len(s_tau)==1`, no stat, no global winner → `early_certificate=True`, `relies=False` | the answer is exactly determined | conservative mislabel (P2) |
| Phase A: all rivals exact-latched → `early_certificate=True` | exact | conservative mislabel (P2) |

Non-subset mode combined with `pre_used_stat_elim=True` cannot occur: any statistical latch makes |S_τ| < M. Good.

### 3.3 Are `known_sum`, `unknown_hat_S` and `offsets` still exact when Phase-A cells are known?

**Yes, if and only if `record_cell` inserts the cell into `known_cells`.** Given that:

- known_sum[c] contains the true values of the F₀-known and Phase-A-revealed cells.
- The streams enumerate U_c exactly.
- Two-sided: the payoffs rw·d + w_max lie in [0, 2w_max], so Σ shifted = T_c + (N_arm·w_max − unknown_hat_S − known_sum) = T_c + offset. ✔
- Directional modes: Σ rw·val = T_c − known_sum. ✔
- The offsets are computed once at Phase-B entry, and Phase-B reveals only update `bounds`. ✔
- Non-active arms have N_arm = 0 (only active arms get streams) and never enter a certificate. ✔

**If `known_cells` holds only F₀ cells**, Phase B (and the flaky fallback, which seeds `clean_bounds` the same way) **re-queries already-paid cells**. Unless `record_cell` is idempotent, that **double-counts lb/ub**. That is a P0 validity bug, and it also inflates `paid_cells`. The docstring ("pre-seeding F_0-known cells via `_prepare…`") is ambiguous on exactly this point.

**(P0-1, conditional.)** At Phase-B and fallback entry, add `assert set(revealed) <= set(bounds.known_cells)`, and add a unit test that `record_cell` is idempotent or raises on a duplicate.

### 3.4 Deterministic precedence and peeking

- Phase A checks the global winner, then `exact_winner_among(wave_all_surv)`, *before* any statistical latch from the same wave is relied on. ✔
- Logical reveals happen one at a time, so latch decisions never see later cells of the same wave. ✔
- Phase B checks the global winner first, then the subset exact winner, and only then the statistical certificate. ✔
- No peeking found.

**Docstring gap (P2).** Phase B is also entered when `rem` is empty or `batch` is empty while unpaused rivals are still live. The common case is over_necessary after all ŵ cells are exhausted, because Phase A never samples rv cells in that mode. The proof covers this case; the docstring should say so.

### 3.5 Naming and hyperparameters (P1)

- **Naming.** In directional modes the Phase-B core runs with `use_two_sided_residual=False`. It is therefore WOR-CS with the envelope (the cheap proxy is used only to initialize the point estimate), not a prediction-powered CS. Calling it "PP-LUCB+Env" misattributes the gain. This matters because PP-LUCB without the envelope sits at ~97% of full cost (§5.1).
- **Hyperparameters.** `phase1_delta_frac=4/5`, `suspect_wealth_thresh=1/4` and `min_suspect_obs=4` need a sensitivity grid, at least {1/2, 2/3, 4/5, 9/10} × {1/8, 1/4, 1/2} × {2, 4, 8}.

---

## 4. New baselines and the flaky fallback

### 4.1 Native PULSE CI-stop: not yet a fair stopping rule (P1-high)

1. **Degenerate zero-variance CIs.** If an arm's post-warmup outcomes are all equal and the β-correction is zero, then z_t = (Σ_{s<t} y_s + k_prev·y)/r_tot equals that common value at every step. So var_z = 0 and se = 0. With `min_ci_samples=5`, a 75%-pass arm shows 5 straight passes with probability ≈ 0.24, and its LCB collapses to the point estimate. This plausibly drives a good part of the 0.15 (unadjusted) and 0.07 (Bonferroni) error rates on SWE M=4. **Fix:** floor the variance (e.g. p̃(1−p̃) with add-½ smoothing, or a Wilson/Agresti–Coull floor), use `min_ci_samples ≥ 20–30`, and re-run. If the error still exceeds δ, your point about CLT peeking stands, and becomes unassailable.
2. **Likely double finite-population correction.** z_t − μ = (k_t/r)(y_t − E[y_t | past]) is a martingale difference whose scale already shrinks as the population depletes. The sample variance of the z_t estimates avg_t (k_t/r)²σ_t², so Var(z̄) ≈ var_z/m *already includes* the without-replacement correction. Multiplying by an extra (1 − m/r) narrows the CI by up to √(1−m/r). Check this against PULSE's published estimator and cite the equation you match.
3. **Minor.** `var_z` uses the cancellation-prone form z_sq_sum − z_sum²/m; use Welford (P2). Bonferroni at α/M is acceptable for one-vs-all separation.

### 4.2 Sequential Halving: not faithful as written (P1)

1. **Winner selection.** The comment says "final winner is still selected from the SH survivor set", but `winner = max(range(M), …)` ranges over *all* arms.
2. **Budget leaks to eliminated arms.** When survivor pools run out, which happens at N = 500 in high-budget runs, `avail` falls back to all arms. Example: SWE M=4 at 2.0× (1842 cells) gives 230/arm in round 1; in round 2 the two survivors can absorb only 270 more each, so ~382 cells go to eliminated arms, which then compete for the win. The non-monotone MBPP M=12 result (2.0× err 0.20 vs 1.5× err 0.195) fits this.
3. **Disclosure items.** `rem_budget // (|S|·rem_rounds)` is a budget-recycling variant, and samples are reused across rounds. Karnin et al.'s analysis assumes per-round allocations of ⌊T/(|S_r|⌈log₂M⌉)⌋. Both choices are reasonable but should be disclosed.

**Fix:** pick the winner from the survivors only; once the survivors are exhausted, stop spending (or, if the comparison must be exactly budget-matched, decide by the survivors' exact totals).

### 4.3 `run_audit_with_flaky_fallback`

- **Discarding F₀-known cells: valid and necessary.** Those values were *inferred* from the violated assumption.
  - Efficiency (P2): any halted cell that was a genuine oracle execution could be kept.
- **Keeping the observed cells: valid only if the oracle is idempotent**, i.e. S* is defined as the first-call realization and that realization does not depend on query order. Flaky tests break exactly this assumption, so the target must be stated (it ties to F11).
- **Fresh-randomness fallback at full δ: valid conditionally on detection.** Entry into the fallback is F-measurable, the fallback uses only fresh randomness, and the known values are exact.
- **The guarantee is narrower than claimed (P0-4).** P(err) ≤ δ + P(violation present ∧ undetected ∧ affects the output). In under_halting, violations inside F₀-known cells are **never queried, so never detected**. The "fail-closed" wrapper therefore offers no protection against the most likely failure mode (§5.3).
- **Minor (P2).** `recording_oracle` records values *before* `_call_oracle_strict` validates them, so extra or invalid keys could reach `observed`. Record after validation.

**Recommended rigorous fix: certify the envelope itself.** Draw a uniform without-replacement spot-check of K F₀-known cells (re-executed through the oracle). Run a Waudby-Smith–Ramdas CS on the column-wise violation count V_c at level δ₃. Then inflate U_rem[rv] and the deterministic bounds by V̂_c·w_max. This turns the envelope assumption into a certified quantity, with total risk ≤ δ₁ + δ₂ + δ₃, and degrades gracefully instead of failing silently.

---

## 5. Tier-1 empirics

### 5.1 The halting envelope, not the betting, drives most of the savings (P1-high)

**Unified vs the trivial deterministic envelope-only sequential completion (`env_only_det_seq_mean_cells`):**

| M | Frontier: Unified / Env-only | Δ | Clean: Unified / Env-only | Δ |
|---|---|---|---|---|
| 4 | 923.3 / 925.1 | **−0.2%** | 889.2 / 904.9 | −1.7% |
| 8 | 1587 / 1688 | −6.0% | 1720 / 1777 | −3.2% |
| 12 | 2316 / 2659 | −12.9% | 1777 / 1925 | −7.6% |
| 20 | 2653 / 3806 | −30.3% | 2221 / 2909 | −23.7% |
| 30 | 3204 / 4506 | −28.9% | 2348 / 3327 | −29.4% |
| 40 | 3315 / 4803 | −31.0% | — | — |

- **Small M.** At M ≤ 8 on SWE-bench, the certified statistical machinery adds 0–6% over doing nothing statistical at all.
- **Large M and other benchmarks.** It matters at M ≥ 20 and on HumanEval+/MBPP+ (−42% on MBPP M=4, −59% on HumanEval M=12). This is your real story, and it should be stated in exactly these terms.
- **PP adds almost nothing.** PP-LUCB without the envelope sits at 97% of full cost on SWE M=4.
- **Identical fixed-η and mixture runs.** Fixed-η and mixture produce *identical* means on SWE step40 M=4 (934.44) and HumanEval M=4/12 (287.0, with zero variance in waves and tasks across seeds). That implies statistical latches never fire there. **Report the fraction of runs with ≥1 statistical latch.**

### 5.2 The PULSE comparison is asymmetric (resolves F4 only partly)

The CI-stopped results look strong in cells:

| Setting | Unified (% cells / err) | Native PULSE CI-Bonferroni | PULSE-ext CI-Bonferroni |
|---|---|---|---|
| SWE M=4 | 46.1 / 0 | 88.7 / **0.07** | 87.2 / 0.04 |
| SWE M=12 | 38.3 / 0 | 84.0 / 0.005 | 76.5 / 0.015 |
| HE M=12 | 13.4 / 0 | 40.4 / 0 | 30.3 / 0 |
| MBPP M=12 | 20.4 / 0.005 | 51.2 / 0.015 | 34.8 / 0.035 |

But on HumanEval M=12, the *trivial envelope-only* baseline (32.5%) already beats Native PULSE CI (40.4%). The baselines are denied roughly 1000+ cells of free information. The same asymmetry affects the fixed-budget sweeps at B_ref (58% PULSE error on SWE M=4).

**Required baselines:** **PULSE+Env, UCB-E+Env and SH+Env.** Pre-seed the F₀-known cells and run each method on U_c only. Without them, a reviewer will say the comparison measures the value of the envelope rather than the algorithm. The 200-seed sweep itself is well-powered: the standard error is ≤ 3.5 percentage points.

### 5.3 Flaky stress test: F9 is exposed, not resolved (P0-4)

- **Directional error exceeds δ.** Directional Unified error is 0 → 0 → **0.04** → **0.315** at ε ∈ {0, 0.5, 1, 2}%. At ε = 2% that is 6× δ.
- **The injection only hits unqueried cells.** Directional mean cells stay **constant at 924.5** for every ε. So the injection only touched cells that were never queried, which is precisely the case the wrapper cannot detect.
- **The 100% catch rate comes from a different model.** The fallback's catch rate of 1.0 is measured under a different injection model (violations in queried cells), and its 96% cell cost means it is effectively a full run. Two-sided Unified stays at 0 error but costs ~97.5%.

The honest summary is a sharp trade-off: trust the envelope and accept silent failure when flaky rates exceed ~1%, or pay nearly full price. The paper must document the injection model, state the theorem's scope, and ideally implement the envelope certification from §4.3.

The HumanEval over_necessary result (0 error, constant 258.55 cells) needs the same explanation of which cells the injection touched.

### 5.4 Cost-model red flags

- **(P0-3) Units.** Full-run cost per cell is ≈ **$0.43 for SWE-bench** (867/2000), versus ≈ **$106 for HumanEval** (69.4k/656), $81 for HumanEval M=12, and $75 for MBPP. SWE-bench should be far more expensive per cell, not 175–245× cheaper. The cost model is almost certainly mixing units (tokens, cents or milliseconds against dollars). Every `cost_saving_pct` is unreliable until this is fixed.
- **(P1-high) SWE-bench dollar costs are inverted.** Proxy-free WOR-CS LUCB is cheaper in USD than Unified at **every** M:

  | M | 4 | 8 | 12 | 20 | 30 | 40 |
  |---|---|---|---|---|---|---|
  | Unified ÷ WOR-CS (USD) | 1.01 | 1.10 | 1.13 | 1.39 | 1.39 | **1.56** |

  On clean M=30 the ratio is 1.33. Cell savings of 53–83% turn into 0.7–17% dollar savings, which implies the proxy is charged at roughly 70–98% of a full run. Either justify treating the proxy as a sunk or already-available artifact (for example, leaderboard trajectories), or say plainly that on SWE-bench GateAudit saves verifier calls, not dollars.
- **Tasks touched.** `mean_tasks` is 477–495 of 500, so per-task environment setup costs are barely saved.

### 5.5 Scaling to M = 40 (F2: largely resolved, with caveats)

- **Coverage.** The sweep spans two regimes (inverted and clean) and reports the share of F₀-possible arms (26 of 40).
- **No uniform winner.** Unified is never the best method:
  - frontier M=40: +0.9% vs PP-LUCB+Env;
  - clean M=30: **+8.8%** vs Atom-CPPS-mix (2348 vs 2158);
  - clean M=20: +5.7%.

  Frame it as a minimax-regret hedge, not as dominance.
- **(P1) Instances, seeds and CIs.**
  - The sweeps use **one nested prefix per M**: report 10–20 random M-subsets of the 40 arms, plus a top-M near-frontier sweep.
  - Part of the savings growth comes from adding old, easily dominated arms (Llama-4-Maverick, Qwen2.5-Coder).
  - The number of seeds is missing for the scaling blocks (0.01 resolution suggests 100). Report Clopper–Pearson bounds on error and paired-seed CIs on cell differences.
  - Gaps like 923 vs 921 are within noise: the same SWE M=4 setting varies by ±7 cells across the two JSON blocks.
- **(P1) Non-vacuity of δ.** All error rates are 0. Add near-null instances (w* barely beats ŵ) that show the error approaching δ, so readers can see that δ is not vacuous.

### 5.6 Two-level stochastic composition (F11: resolved only if re-framed)

- **What the data show.** `composed_pop_err == oracle_pop_err` to four decimals at every R, with matrix error 0/300. GateAudit adds **no** error relative to running the full matrix. The right claim is: *"P(GateAudit ≠ full-run winner) ≤ δ, so GateAudit is a δ-faithful substitute for full evaluation for any downstream question."* This is strong and true.
- **What it does not show.** It is *not* a population-level guarantee. At R=1, oracle_pop_err = 3.3% exceeds the implied δ_pop = 0.025, and nothing in the procedure controls that term.
- **Fix the framing.** Either drop the "composed δ" language or add an explicit superpopulation CS.
- **Coupling argument.** The deferred-decision coupling (each cell queried once, outcome law independent of the sampler) should appear in the appendix.

---

## 6. Issue register

### P0: must fix (validity or claim-breaking)

| ID | Issue | Fix |
|---|---|---|
| P0-1 *(conditional)* | Phase B and the fallback assume `record_cell` ⇒ `known_cells`. Otherwise cells are re-queried and lb/ub double-counted. | Add assertions and an idempotence test; prove the invariant in the appendix. |
| P0-2 *(conditional)* | In under_halting, under-counting U_rem when an hm=1 cell is missing from `known_cells` is fatal (Lemma in §2). | Assert the invariant and an O(NM) U_rem cross-check; add a fast-vs-naive property test for all modes. |
| P0-3 | Cost units inconsistent across benchmarks (SWE $0.43/cell vs HumanEval $106/cell). | Audit the cost model; recompute every cost column. |
| P0-4 | The directional guarantee and the "fail-closed" claim are void under unqueried envelope violations (31.5% error at ε = 2%). | Restate the theorem's scope; document the injection model; implement the certified envelope spot-check (§4.3) or retract the robustness claims. |

### P1: should fix before the ICML draft

1. Report that SWE-bench USD cost is *higher* than proxy-free WOR-CS at every M, and justify the proxy-cost accounting.
2. Add envelope-seeded baselines (PULSE+Env, UCB-E+Env, SH+Env); report the envelope-only gap (§5.1) as a headline ablation.
3. Native PULSE CI: variance floor, larger `min_ci_samples`, resolve the double fpc, cite the matching PULSE equation; re-run.
4. Sequential Halving: winner from survivors only, no leakage to eliminated arms; disclose the budget-recycling and sample-reuse variants; re-run.
5. Seeds, Clopper–Pearson bounds and paired CIs everywhere; random-subset and near-frontier M sweeps; near-null instances that show non-vacuous δ.
6. Sensitivity grid for Unified's three new hyperparameters.
7. Statistical-latch diagnostics (explain why fixed-η equals mixture exactly).
8. Rename the directional "PP-LUCB+Env" to WOR-CS+Env, or show the proxy actually contributes.
9. Re-frame the stochastic composition as "δ-faithful to full evaluation"; drop or justify the composed population-level δ.
10. Define the estimand S* under flaky or stochastic oracles (first-call realization plus a coupling lemma).

### P2: minor and polish

- Flag semantics: `globally_determined=True` in subset mode without a matching `global_exact_winner`; `early_certificate=True` on exactly-determined paths (Phase A all-exact, `_handoff` with a single survivor).
- Return directly instead of completing on `len(poss)==1` with no statistical elimination.
- Unified docstring: list the empty-`rem` and empty-batch handoff paths.
- Document that `D<0 ⇒ crossed=True` and require the `D>0` guard in all callers, including `run_row_cpps`.
- State the idealized-RNG model; seeding Phase B from Mersenne Twister output is fine under it.
- `audit(engine="cpps", eta_grid=…)` silently becomes a mixture; `not cheap` fails on numpy arrays.
- Use Welford variance in PULSE; record oracle outputs only after strict validation.
- In the fallback, keep halted cells that were genuine oracle executions.
- Not auditable here: `run_row_cpps` (mixture path, Thm 2).

---

## 7. Updated readiness score

- **Theory: 7.5/10.** Mixture validity and the split-budget proof are sound; the remaining risks are two implementation invariants to assert.
- **Implementation of the GateAudit engines: 7/10, conditional on P0-1 and P0-2.**
- **Baselines: 5.5/10.** The PULSE CI degeneracy, the SH bug and the missing envelope seeding.
- **Empirical narrative: 5.5/10.** Cost units, SWE-bench dollar inversion, flaky failure, the envelope confound.

**Overall Tier-1 readiness: 6.5/10.** ICML odds as submitted are about 40–45%. With all P0 items and P1 items 1–5 fixed, this becomes a defensible **7–7.5**, with odds of about 55–60%. That assumes the paper is framed honestly: GateAudit is an exact-risk certifier that exploits directional halting envelopes, gives its largest gains at large M and on cheap-proxy benchmarks, and is δ-faithful to full evaluation.
