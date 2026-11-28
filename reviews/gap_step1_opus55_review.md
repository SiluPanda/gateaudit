# GateAudit Step 1: Peer Review (WOR-CS LUCB, PP-LUCB, SWE-bench K-sweep)

**Scope.** I reviewed only the excerpts in your message: `baselines.py` lines 4800–5371 and `run_external_benchmarks.py` lines 905–1085. Your message did not include `tests/test_baselines.py` lines 1640–1740, `run_external_benchmarks.py` lines 620–720, `_snapshot_and_validate`, `_ScoreBounds` or `AuditResult`. I can't review those, and any finding that depends on them is marked **conditional**.

---

## Verdict: **PASS WITH MINOR FIXES**

- **Statistical core:** I found no reachable P0. The martingales, monotonicity, union bound and exact-rational certification all hold, with proof sketches below.
- **Conditional items:** two checks in `_snapshot_and_validate` must be confirmed.
- **K-sweep:** the dollar analysis is arithmetically correct. However, the "HC vs proxy-free" conclusion is **not publishable as framed**, because it compares only against the weakest proxy-free baseline (see P1-1).

---

## Soundness checks I verified (no action needed)

1. **Each arm's process is a martingale, for uniform and non-uniform weights.**
   - Arm c's j-th observation is always `perms[c][j]` (5202, 5263). The policy only decides *how far* along each arm's permutation to go, never *which* row comes next.
   - λ_j uses only arm c's earlier draws (5290–5293), including draws earlier in the same wave.
   - μ_j = (T − z_prev)/(D·(N−j)) is exactly the mean of arm c's remaining population.
   - With independent permutations, the next draw is uniform over arm c's remaining rows even given every arm's history. So E[F_j | 𝓕_{j−1}] = 1 under the global filtration.
   - Non-uniform `rw` only changes the population values y_i = rw_i·val/w_max ∈ [0,1]. Validity holds; only efficiency suffers.
   - Each factor is ≥ 1 − c > 0, given c < 1 (see P1-3).
   - Ville's inequality on sup_j of each arm's own process covers every stopping rule.

2. **Monotonicity is watertight.**
   - For y ≥ 0, f(μ) = 1 + min(λ, c/μ)(y − μ) is 1 + λ(y − μ) when μ ≤ c/λ and 1 − c + cy/μ otherwise. Both pieces are decreasing and continuous at the switch point.
   - The edge branches fit the order: ∞ when u<0, or u=0 with num>0; factor 1 when u=0 with num=0, which equals the μ→0⁺ limit.
   - Mirror the argument for K⁻ with v = 1 − μ.
   - This depends on λ_pred **not depending on S**. Any future change that makes λ depend on the hypothesised mean breaks the binary search. Add a comment and a property test.

3. **The union bound at M/δ is valid.** The error event {ĥ ≠ w*} is contained in {L_ĥ > S*_ĥ} ∪ {U_{w*} < S*_{w*}}, and both tie cases check out:
   - If ĥ ranks ahead of w* on ties, then S*_{w*} > S*_ĥ strictly, contradicting L_ĥ ≥ U_{w*}.
   - Otherwise S*_{w*} ≥ S*_ĥ, contradicting L_ĥ > U_{w*}.
   - So P(error) ≤ (M−1)·δ/M + δ/M = δ. Only K⁺ for losers and K⁻ for the winner enter the budget.
   - Clamping to `[bounds.lb, bounds.ub]` (5046–5047) only moves bounds that have already failed back toward the true value. It is safe.
   - When U_cs < lb, verifying at `lb+1` is still implied by monotonicity.

4. **Exact-rational verification and walk-back are correct when `st > 0`.**
   - Each walk loop stops at the first `cand` with exact K(cand∓1) ≥ M/δ, or at the deterministic bound.
   - The `u_num > u_den` (μ > 1) case in K⁺ is harmless: the cap keeps the factor ≥ 1−c, and K⁻ flags the impossibility.
   - The `v_num == 0 ∧ num_j < D_scale` impossibility check is correct even for non-uniform weights.

5. **The loop always terminates.** Every wave pulls at least one new cell or returns. The `assert` at 5271 holds because, once every possible arm is fully observed, the deterministic winner exists.

---

## P0: none reachable in the code shown

---

## P1 (fix before the comparisons go in the paper)

**P1-1. The K-sweep only compares against Row Poll, the weakest proxy-free baseline** (955–956, docstring 982–983).
- The claim "expensive P1 prefixes lose in API dollars" depends entirely on which proxy-free baseline you compare to.
- `run_wor_cs_lucb` costs nothing upfront and is likely far cheaper than Row Poll.
- **Fix:** add `wor_cs_lucb` (billed at full cost per queried cell) to each worker. Report per-seed paired differences (HC − baseline) with confidence intervals, not just the means at 1052–1059.

**P1-2. PP-LUCB scaling is unfair under non-uniform `row_weights`** (5297, 5005).
- `num_val = rw·(d+1)` means a *perfect* proxy gives y = rw/(2w_max). That varies across rows, so the residual's variance includes the spread of the weights. This undercuts the whole point of prediction-powered inference.
- **Fix:** use `num_val = rw·d + w_max` ∈ [0, 2w_max] with `offset = N·w_max − hat_S[c]`. A perfect proxy then gives y ≡ ½.
- Uniform weights are unaffected.

**P1-3. Conditional: `bet_cap` must satisfy 0 < c ≤ 1, preferably c < 1, inside `_snapshot_and_validate`.**
- If c > 1, factors can go negative.
- The code then returns `-inf` / `False` (4860, 4931), which effectively truncates the factor to 0. Truncating raises E[max(f,0)] above 1, so the process is **no longer a supermartingale**.
- If the validator does not enforce c ≤ 1, this is **P0**.

**P1-4. Latent unverified-bound hole in the walk-back** (5119/5124–5130 and 5137/5142–5148).
- If `st_h ≤ 0`, the walk loop is skipped and `L_cs[h] = l_eff[h] − 1` is set without verification. That value can still be above `lb`, and the certificate is then re-checked against it (5153).
- The `U` side has the same problem.
- It is unreachable today, because `L_cs > 0` implies `L_step > 0`. The fix is still one line: when `st ≤ 0`, set `L_cs[h] = bounds.lb[h]` and `U_cs[c] = bounds.ub[c]`.

**P1-5. Independent per-arm permutations aren't needed and hurt the `paid_tasks` metric** (5011–5016, comment at 4989–4991).
- A single shared task permutation is equally valid. Each arm's process is still a martingale in its own filtration, and the union bound uses only per-arm sup events.
- What fails under sharing is only the *global*-filtration property, which the argument never needs. The docstring overstates the requirement.
- Independent permutations spread cells across up to M× more distinct tasks. That makes `_count_tasks(revealed)` worse than it needs to be, and misrepresents cost when tasks have fixed setup costs (e.g. SWE-bench Docker).
- **Fix:** default to a shared permutation and fix the docstring.

**P1-6. PP-LUCB has to sample halted cells whose values are already known.**
- `run_pp_lucb` receives no `hm` mask, yet halted cells have d ≡ 0 deterministically.
- If the SWE-bench comparisons around line 905 use the halting proxy, PP-LUCB pays oracle cells that Atom CPPS-HC gets for free. That is a strawman.
- **Fix:** either pass `hm` and sample only non-halted rows per arm (adjusting N_c and the offset), or report PP-LUCB paid cells excluding halted ones. Also bill PP-LUCB's P1 prefix in dollar tables, since it consumes the proxy too.

**P1-7. Misleading metric label** (1068–1069).
- `atom_cpps_hc_cell_saving_pct` ignores that every cell was run for up to K calls.
- Rename it to `continuation_cell_saving_pct` so it isn't read as an end-to-end saving.

**P1-8. Cost-model claims need stated assumptions** (docstring 980–981, 1011–1028).
- K/L is an upper bound on prefix spend only if per-call cost never decreases. Prompt caching can violate this: the first call often pays the cache write for the large system/repo prefix.
- The quadratic model is the *optimistic* bound for HC (zero intercept, smallest P1 share). Say explicitly that the two models bracket the truth only under affine context growth.
- The continuation tail `full − p1` assumes the cache is still warm when resuming. A later resume pays a one-time uncached re-prefill of the K-turn context, plus environment checkpoint costs. Model or disclose this.
- If the trajectories contain per-call costs, use the actual cumulative cost at call K instead of either model.

**P1-9. `set(q_hc)` and `set(q_rp)` hide duplicate billing** (945, 956).
- A real API charges every time a cell is re-queried.
- **Fix:** `assert len(q_hc) == len(set(q_hc)) == r_hc.paid_cells` (same for Row Poll), or bill the full list.

---

## P2 (polish)

1. **Float `delta`** (973; 5335, conditional). If `Fraction(0.05)` is used directly, δ is slightly above 0.05, which contradicts the "100% exact" claim. Use `Fraction(str(delta))` or require a `Fraction`.
2. **Point estimator** (5172–5174). `obs_sum_w/obs_w·W_tot` is a ratio estimator, biased under non-uniform weights. `(N/n)·Σrw·val` is unbiased. This affects only how `h_t` is chosen, not validity.
3. **Certificate checks all M arms** (5112, 5133). Checking only `poss` is enough, since w* is never deterministically beaten. Current behaviour is sound but wastes exact checks on impossible arms.
4. **Walk-back is a linear scan** (5125, 5143), costing O(gap·t) exact products. Use binary search, and keep the history of (value, step) pairs so a walk-back never drops below a bound verified earlier.
5. **Asymmetric α split.** α_U + (M−1)α_L ≤ δ, so e.g. α_U = δ/2, α_L = δ/(2(M−1)) may tighten the M−1 challenger upper bounds that LUCB is bottlenecked on. Optional ablation.
6. **Bet cap on accurate proxies.** With μ ≈ ½, the cap c/μ ≈ 1.5 limits variance adaptivity for very accurate proxies (mismatch ≲ 2%). Separate betting confidence sequences on the false-negative and false-positive counts would exploit residual sparsity. This is a stronger extra variant, not required for a faithful adaptation of Ao et al.
7. **Robustness:**
   - The `assert` at 5271 disappears under `python -O`; raise an exception instead.
   - `ch[0]` at 5362 crashes before validation when `cheap` is empty.
   - Use keyword arguments for `AuditResult` (5158–5165, 5180, 5272). Positional booleans are fragile, and I couldn't check field semantics without the class definition.
   - Confirm `early_certificate=False` on deterministic early stops matches the other baselines.
8. **Performance.** `_update_arm_cs` costs about O(log W · t) per touched arm per wave in pure Python, roughly 10⁷–10⁸ `log1p` calls per run at N=500, M=12. Consider caching, since the history only grows by appending.
9. **K-sweep hygiene:**
   - `mp.get_context("fork")` (990) is unsafe on macOS with Accelerate/ObjC.
   - `min(1.0, …)` at 1015/1024 is redundant.
   - Validate that `cost_usd_matrix` has no NaN or missing entries.
   - Report Row Poll's `paid_tasks`.
   - The first-M-columns model subset (996) should be randomised or justified.
   - Add Clopper–Pearson intervals on error rates, since n=100 gives only 1% resolution.
10. **Tests** (not provided, so I couldn't audit them). At minimum, add:
    - Monte-Carlo coverage of `sup_j K_j(S*) < M/δ` with adversarial allocation.
    - A property test that float/exact K is monotone in S.
    - Edge cases: N=1, M=2, `b_cells=1`, non-uniform weights, all-tie rankings.
    - Rejection of `bet_cap ≥ 1`.
    - Agreement between the exact and float paths.
    - A check that the PP point estimate is unbiased under uniform weights.
