You are an adversarial NeurIPS 2026 statistical & systems peer reviewer (Claude Opus 5.5) auditing **Step 1 of the GateAudit NeurIPS Gap-Patching Pass**:
1. Two new sequential anytime-valid $\delta$-PAC LUCB comparators in `gateaudit/baselines.py` (exported in `gateaudit/__init__.py` and tested in `tests/test_baselines.py`):
   - `run_wor_cs_lucb`: Waudby-Smith & Ramdas without-replacement betting confidence sequences inside batched LUCB (`alpha = delta / M`).
   - `run_pp_lucb`: Prediction-Powered anytime-valid WOR betting LUCB adapted from Ao et al. (2026, `arXiv:2601.21471`) on bounded two-sided residuals $d_{ic} = s^*_{ic} - \hat{s}_{ic} \in [-1, 1]$ (`alpha = delta / M`).
2. The `SWE-bench Verified` checkpoint-horizon `K` sweep & net API dollar cost analysis (`run_swebench_k_sweep`) in `scripts/run_external_benchmarks.py` (evaluating linear `K/L` and quadratic `K(K+1)/(L(L+1))` prefix cost models against proxy-free `Row Poll`).

Please read the exact implementation and tests directly from disk:
- `/Users/silupanda/.gemini/antigravity/scratch/gateaudit/gateaudit/baselines.py` (lines 4800–5390)
- `/Users/silupanda/.gemini/antigravity/scratch/gateaudit/tests/test_baselines.py` (lines 1640–1740)
- `/Users/silupanda/.gemini/antigravity/scratch/gateaudit/scripts/run_external_benchmarks.py` (lines 620–720 and 900–1100)

Audit ruthlessly for ANY mathematical, statistical, algorithmic, or engineering flaw:
1. **Martingale & Stopping-Time Soundness (`run_wor_cs_lucb` & `run_pp_lucb`)**:
   - Is each arm's one-sided betting process $K_t^+(S)$ / $K_t^-(S)$ a strictly valid nonnegative martingale with $\mathbb{E}[F_j \mid \mathcal{F}_{j-1}] = 1$ under the GLOBAL filtration across adaptive batched LUCB arm selection, for BOTH uniform AND non-uniform positive integer `row_weights`?
   - Is the monotonicity claim ($K_t^+(S)$ non-increasing in $S$, $K_t^-(S)$ non-decreasing in $S$) mathematically watertight for binary search over $S \in [L_{\mathrm{det}}, U_{\mathrm{det}}]$?
   - Is the $M$-arm union bound ($\alpha^+ = \alpha^- = \delta/M$, threshold $M/\delta$ instead of $2M/\delta$) rigorously valid under strict `tie_ranks` and arbitrary stopping times, including clamping `L_eff` / `U_eff` to `[bounds.lb, bounds.ub]`?
   - Check the exact-rational fallback when `_check_certified_winner` walks `L_cs[h]` down or `U_cs[c]` up, and check whether `L_step[c]` / `U_step[c]` or `u_num == 0` / `v_num == 0` / `u_num > u_den` have ANY edge-case bug!
   - Check whether `PP-LUCB` is a fair, non-strawman adaptation of Ao et al. (2026) and whether any subtle bias or bug exists in its residual scaling or point estimator.
2. **`SWE-bench` `K`-Sweep Cost Accounting (`run_swebench_k_sweep`)**:
   - Check linear vs. quadratic prefix cost formulas, continuation tail billing (`max(0, full_cost - p1_cost)`), and whether comparing `Atom CPPS-HC` net API USD cost against proxy-free `Row Poll` USD cost is completely apples-to-apples and bug-free.
3. **API / Validation / Edge Cases**:
   - Check zero-oracle-call validation, `b_cells = 1`, `N = 1`, `M = 2`, non-uniform `row_weights`, tie-breaking, and `AuditResult` field semantics (`globally_determined`, `relies_on_statistical_elimination`, `early_certificate`, `used_completion`).

Organize your review into:
- **Verdict**: PASS / PASS WITH MINOR FIXES / BLOCKED
- **P0 (Critical soundness / correctness bugs — must fix before proceeding)**
- **P1 (Important fairness / edge-case / modeling improvements)**
- **P2 (Optional polish)**
Be concise, exact (cite line numbers), and uncompromising.
