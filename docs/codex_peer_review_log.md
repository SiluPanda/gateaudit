# 12-Round Adversarial Peer-Review Log (`gpt-6.2-astra` @ `ultra`)

All 12 rounds ran via `codex-cli 0.169.0` (`gpt-6.2-astra`, `model_reasoning_effort="ultra"`, live `--search` + Python execution) across **three independent sessions** to eliminate sycophancy and confirmation bias:
1. **Rounds 1–9 (Persistent Adversarial Reviewer #1):** Session `01a20050-7413-7be3-a0f5-7d3f4b478550` (`GhostKV` v1–v4 $\to$ pivot to `DecAudit` / `CPPS-Audit` v1–v6).
2. **Rounds 10–11 (Blind Cold Reviewer #2):** Fresh zero-history isolated session `01a200fb-c200-7431-a552-7fb2f9a5b6cf` (`CPPS-Audit` v6 $\to$ `GateAudit` v7).
3. **Round 12 (Final Blind 3-Reviewer + Area Chair Meta-Review Panel):** Brand-new zero-history isolated session on clean standalone `GateAudit` v8 + `cpps_engine_v8.py` + `cpps_v8_records.jsonl`.

---

## Complete 12-Round Score & Verdict Trajectory

| Round | Reviewer / Session | Spec Audited | Scores (Today / Pre-GPU) | Projected Ceiling (Post-GPU) | Key Verdict & Breakthrough | Verbatim Review |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Reviewer #1 | `DeFragKV` v1 | COLM `3.0`, NeurIPS `3.0` | — | **Reject.** Caught Oct 2026 scoop (`SUR`, `2610.17338`), disproved Prop 1 via cross-cut RoPE phase shift, invalidated 4.2× warm denominator & `Qwen3-32B` 80GB fit. | `round1_review.md` |
| **2** | Reviewer #1 | `GhostArbitrate` v2 | COLM `5.5`, NeurIPS `5.0` | — | **Fund pilot, not paper.** Validated Layer-1 identity; caught `EditLocal` coverage overlap, `U`-clock & ancestry bugs; proposed fork-at-update `SWE-bench`. | `round2_review.md` |
| **3** | Reviewer #1 | `GhostKV` v3 $\to$ v4 | COLM `6.5`, NeurIPS `6.0` | `7.5–8.0` *(conditional)* | **Lock pilot.** Proved `SWE-bench` Pass@1 has <18% McNemar power; audited `Qwen3-8B` Jinja & `Llama-3.1` BPE boundary traps; built 3-way Week-2 gate. | `round3_review.md` |
| **4** | Reviewer #1 | Pivot Audit (`GhostKV` vs. B1) | — | — | **Strategic Pivot.** Estimated ~55% Week-2 stop probability on `GhostKV` (`PatchKV` `2609.26219`, `Context Has a Price` `2611.22238`); recommended pivoting to **B1: Risk-Limiting Audits for Multi-Fidelity Decisions**. | `round4_review.md` |
| **5** | Reviewer #1 | `DecAudit` v1 | NeurIPS `5.5` | — | **Core Theory Breakthrough.** Uniform comparison failed at $N=32$ and Product-of-Strata lost multiway $\to$ invented **Active-Conditioned Unclipped Weighted `CPPS-WOR`** (Theorem 1). | `round5_review.md` |
| **6** | Reviewer #1 | `DecAudit` v2 | NeurIPS `5.0` | — | **Adversarial Bug Hunt.** Caught sentinel string `"__UNSEEN_0__"` collision (risk 1) and `1e-12 -> inf` continuous-score bug (risk `1/12`); fixed in `cpps_manifest.py`. | `round6_review.md` |
| **7** | Reviewer #1 | `CPPS-Audit` v3 | NeurIPS `4.5` | — | **Systems Discovery.** Caught uncharged close-race completion, `num <= 0` polling bug (`4/24`), and per-cell RAG prefill explosion (`20.75` vs `4.14` PFLOPs) $\to$ discovered **Occupancy Reversal**. | `round7_review.md` |
| **8** | Reviewer #1 | `CPPS-Audit` v4 | NeurIPS `5.5` | — | **Certifier Hardening.** Caught `1/70` wrong early certificate after full census, unsafe `rng=None`, and end-wave DFS mismatch; fixed in `cpps_manifest_v5.py`. | `round8_review.md` |
| **9** | Reviewer #1 | `CPPS-Audit` v5 | NeurIPS/COLM `6.0` | — | **Production Engine.** Caught separate-absorbing DFS bug (`1/72` vs exact `1/66`), survivor vs. global lock conflation, and lazy-oracle boundary; shipped `cpps_engine_v6.py`. | `round9_review.md` |
| **10** | **Blind Cold Reviewer #2** | `CPPS-Audit` v6 | MLSys `4`, NeurIPS `4`, COLM `4` | — | **Killer Workload Pivot.** Rejected 3-dataset rubric sprawl; surfaced `PULSE` (`2605.10405`); proposed **frozen executable agent harness selection (`AppWorld`)** where grouped judges cannot run counterfactual loops; caught float `10**200` overflow, unchunked completion waves, and Prop 2 quantifier. | `round10_cold_review.md` |
| **11** | Cold Reviewer #2 (Rebuttal) | `GateAudit` v7 | **MLSys `6`**, COLM `5`, NeurIPS `5` *(Scope `8`, Soundness `7`)* | — | **"The pivot worked; fund the pilot."** Anchored on *HarnessGrad* + *ACON*; caught float-mode `delta=1e-310` `inf>=inf` counterexample & `tie_ranks` mutation; killed `Qwen3-1.7B` proxy (`0.0%` AppWorld); required common-prefix forking, joint 4-candidate residuals, `Native PULSE` vs `PULSE-ext`, and executable 5-row precedence. | `round11_review.md` |
| **12** | **Blind 3-Reviewer + AC Panel** | `GateAudit` v8 | **MLSys std `4`, COLM `4`, NeurIPS `4`** *(Soundness `7`, Scope `7`, Orig `6`, Sig `6`, Repro `6`, Rigor `5`)* | **MLSys std `8/10` · COLM 2027 `7/10` · NeurIPS `6/10`** | **GO for bounded `AppWorld dev` pilot; HOLD `test_normal`.** Byte-verified all 28,700 records, 8,000 mutation runs, and 6,984 exact-branch enumerations (45,026 paths, **0 risk violations**). Caught 6 double-rounded Table 1 entries, `make_matrix_oracle` pre-coercion bug, `_forced_order_test_only` public hook, and MLSys 2027 deadline timing — **all fixed in v8.1**. | `round12_panel_review.md` |

---

## Key Technical & Scientific Transformations Across Rounds 1–12

1. **From Scooped KV-Cache Repair to Original Executable Harness Selection (`Rounds 1–4 & 10`):** Pivoted out of crowded KV-repair (`SUR`, `PatchKV`) into exact finite-suite decision auditing, then eliminated rubric-judging shortcuts by focusing cleanly on **fixed-suite executable agent harness selection** (`AppWorld`), where a grouped judge cannot synthesize counterfactual multi-turn environment states.
2. **Bulletproof Exact-Rational Statistical Certifier (`Rounds 5–12`):** Theorem 1 (`Active-Conditioned Unclipped Weighted CPPS-WOR`) survived **8 consecutive adversarial rounds** — including **6,984 exact-branch enumerations (45,026 terminal paths)** and **8,000 hostile-callback mutation runs** in Round 12 with **zero risk-limit violations**. Every implementation edge case (sentinel collision, `num <= 0`, uncharged close-race completion, post-census certificate flag, separate-absorbing DFS, float `10**200` overflow, `delta=1e-310` `inf>=inf`, float coordinate keys, caller mutation, `make_matrix_oracle` coercion, public forced-order bypass) was caught and permanently eliminated in `cpps_engine_v8.py`.
3. **Falsifiable, Non-Confounded Systems Protocol (`Rounds 10–12`):** Separated physical **Occupancy Reversal** from statistical **Common-Offset Cancellation**, added **common-prefix trajectory forking** so Full Execution gets its strongest legitimate optimization, replaced scalar $\hat{\varepsilon}$ with a **binary-compatible 4-bit conditional transition model** $\widehat{P}(S^*_i \mid \hat{S}_i)$, accounted for **post-P1 cache state**, split deterministic Regime A from deployment normal-mode Regime B with matched accepted utility, quarantined constructed 16K–32K stress tests in the Appendix, and locked a **GO/HOLD bounded `AppWorld dev` pilot** before spending budget on `test_normal`.

---

## Final Artifact & Code Index
- **Final Locked Paper Blueprint (`v8.1`):** [paper_spec_decaudit.md](./paper_spec_decaudit.md)
- **Archived Bounded Pilot Alternative (`GhostKV` v4):** `paper_spec_defragkv.md`
- **Verified Exact-Rational Certified Engine:** `cpps_engine_v8.py`
- **Byte-Verified 28,700-Record Ledger (`SHA-256: dd9cb78c...`):** `cpps_v8_records.jsonl`
- **All 12 Verbatim Reviews:** R1 (`round1_review.md`) · R2 (`round2_review.md`) · R3 (`round3_review.md`) · R4 (`round4_review.md`) · R5 (`round5_review.md`) · R6 (`round6_review.md`) · R7 (`round7_review.md`) · R8 (`round8_review.md`) · R9 (`round9_review.md`) · R10 (Cold) (`round10_cold_review.md`) · R11 (`round11_review.md`) · R12 (Blind 3-Rev + AC Panel) (`round12_panel_review.md`)
