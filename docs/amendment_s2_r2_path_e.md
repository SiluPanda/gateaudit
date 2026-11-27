# Dated Protocol Amendment: `S2-R2-PATH-E` (2026-11-27)

**Parent Blueprint:** `docs/paper_spec_decaudit.md` (v8.1) & `docs/amendment_s2_r1_path_d.md` (`S2-R1-PATH-D`)
**Triggering Finding:** Path D Attempt #2 (`path_d_pilot_v1_20261126T234348Z_78f567ff`) honored gate stop (`stop_proxy_inversion_or_severe_drift`) diagnosing Turn-1 prompt & reasoning shift under `enable_thinking=False` proxy (`P1=[1,3,3,2]` vs `Full=[4,3,2,2]`, `84.62%` pairwise error).
**Protected Split Disposition:** `test_normal` (168 tasks / 56 families) remains strictly on **HOLD**; `test_challenge` (417 tasks) remains **deferred**. Zero protected task executions, trajectories, or scores have occurred.

---

## 1. Root Cause of `S2-R1-PATH-D` Gate Stop & Causal Prefix-Invariance Remedy

1. **Empirical Diagnosis from Path D Attempt #2 (`path_d_pilot_v1_20261126T234348Z_78f567ff`):**
   - Stage B (isolation & same-PID DB reset) and Stage C (`20.11%` cold-to-cold prefix-forking wall-clock reduction, `12/12` `appworld_db_state_v3` equivalence) passed cleanly on `1× NVIDIA H100 80GB HBM3`.
   - Stage D executed fresh 6-family (`18`-task) `S0–S3` screening: Full TGC `[4, 3, 2, 2]` (`S0_anchor_v3` unique winner) vs. non-thinking `mode="p1"` TGC `[1, 3, 3, 2]` (`84.62%` pairwise error), triggering `ProxyFallbackTracker` stop (`stop_proxy_inversion_or_severe_drift`) and saving ~44 minutes of H100 compute.
   - Root cause: `make_path_d_scaffold_harnesses(mode="p1")` set `enable_thinking=False` (injecting `<think>\n\n</think>\n\n` on Turn 1 in Qwen3-8B's chat template and suppressing chain-of-thought planning) and lowered `max_generation_tokens` (`4096 -> 1024`), altering the causal execution trajectory from Turn 1 onward.
2. **Causal Prefix-Invariant Step-$K$ Checkpointing (`Theorem 2(a)`, `CPPS-HC`):**
   - Because `max_steps` never enters `PINNED_SYSTEM_PROMPT`, `APPWORLD_PROTOCOL_BODY_V3`, or `HarnessContextBuilder.build_next_prompt()`, defining $h_c^{(K)} = \texttt{replace}(h_c, \texttt{max\_steps}=K)$ ($K=8$) under deterministic FA3 decoding (`temperature=0.0, top_p=1.0, decode_seed=42`) guarantees bit-identical prefix trajectories on steps $1 \dots K$.
   - Whenever a proxy rollout halts before hitting the step cap ($H_{ic} = \mathbb{I}[\text{calls}_{ic} \le K \land \text{terminal\_reason}_{ic} \neq \texttt{"step\_limit\_reached"}] = 1$), its terminal database state and `TGC` outcome are causally identical to the 40-step Full rollout ($s^*_{ic} = \hat{s}_{ic}$), while unhalted rollouts ($H_{ic}=0$) are gated conservatively to $\hat{s}_{ic} = 0 \le s^*_{ic}$.
   - Under `Theorem 2(a)` (`run_row_cpps_halting` / `run_atomic_cell_cpps_halting`), active-set caps tighten from $w_i \hat{s}_{i\hat{w}} + w_i(1 - \hat{s}_{ia})$ to $U_{i\hat{w}}^{\text{HC}}(a) = 0$ and $U_{ia}^{\text{HC}}(a) = w_i(1 - H_{ia})$ (zero oracle calls on halted cells!), preserving exact anytime-valid $\Pr[\text{wrong winner}] \le \delta$ without Bonferroni factors.

---

## 2. Precommitted `S2-R2-PATH-E` Experimental Protocol (`dev` ONLY)

1. **Frozen 4-Harness Scaffold Roster (`make_path_e_harnesses`, `R0–R3`, controlled 1-variable ablation vs. `S0–S3`):**
   - `R0_anchor_v3`: `full_history`, `enable_thinking=True`, `max_generation_tokens=4096`, `PINNED_SYSTEM_PROMPT` (exact anchor matching `phase1b_dev_v3` `C0` and `path_d_pilot` `S0`).
   - `R1_schema_first`: `full_history`, `enable_thinking=True`, `max_generation_tokens=4096`, `S1_schema_first` API-schema-first scaffold prompt.
   - `R2_decompose_plan`: `full_history`, `enable_thinking=True`, `max_generation_tokens=4096`, `S2_decompose_plan` decomposition scaffold prompt.
   - `R3_verify_guard`: `full_history`, `enable_thinking=True`, `max_generation_tokens=4096`, `S3_verify_guard` pre/post-action verification scaffold prompt.
   - Paired Step-8 Proxy Roster (`mode="p1"`): `dataclass_replace(h, max_steps=8)` for each `h` in `R0–R3`, with `p1_halting_gated=True` on `SGLangAppWorldBackend` (controlled single-variable replacement of `S2-R1-PATH-D`'s non-thinking `mode="p1"` proxy on the exact same 4 scaffolds).
2. **Strictly Disjoint Calibration & Live Stage E Evaluation Splits (from frozen `rank_path_d_families`):**
   - **Calibration Split (`ranked_fams[:6]`, `6` intact families = `18` tasks, `72` cells):** Execute fresh cold Step-8 Proxy (`72` cells) and fresh cold Independent Full (`72` cells); verify `18/18` `R0` Full agreement against pinned `phase1b_dev_v3` `C0`, verify `0` halting invariance violations (`H_{ic}=1 => p1_raw == full`), evaluate `ProxyFallbackTracker`, and fit `ProspectiveSelectorModel` (`fit_transition_model_from_dev` + `ServingCostModel` measured from calibration per-cell latencies) strictly on `ranked_fams[:6]`.
   - **Disjoint Evaluation Split (`ranked_fams[6:12]`, `6` intact families = `18` tasks, `72` cells, ZERO overlap with calibration):**
     - **Arm E0 (`fixed_full_no_proxy` / Full Reference Cohort):** Verified `/flush_cache`, live `run_sealed_cohort_policy(..., policy_arm="fixed_full_no_proxy")`, measuring live `72`-cell Full makespan, `18/18` `R0 == phase1b_dev_v3 C0` cross-run reproducibility, and establishing the `18 × 4` `ref_outcomes` reference matrix. *(Shared Turn-1 prefix forking cold-to-cold savings were already established in Path D Stage C: `20.11%` wall-clock reduction, `12/12` `appworld_db_state_v3` equivalence).*
     - **Arm E2 (`atomic_cell_cpps_hc` — Primary Theorem 2(a) Live Arm, executed immediately after `E0`):** Verified `/flush_cache` (gated on empirical remaining-time bound covering `1.15 × est_p1 + unhalted_full_ceiling + 75s`, floor `600s`), live cold Step-8 Proxy (`run_p1_proxy`) followed by warm `run_atomic_cell_cpps_halting` via `backend.execute_cell_batch`, measuring end-to-end live wall-clock (`p1_wall_ms + audit_wall_ms`), post-P1 KV cache residency, `100%` revealed-cell agreement, `0` halting invariance violations, and 40-step oracle cell savings (`paid_cells` vs `72`).
     - **Arm E1 (`prospective`):** Optional live `run_sealed_cohort_policy(..., policy_arm="prospective")` when empirical worst-case remaining-time reserve (`>= 1.15 × (obs_p1_s + e0_elapsed_s) + 120s`, floor `900s`) is satisfied, plus exact disjoint-cohort 200-seed audit comparison on the measured `eval_6fam` matrices.
     - **Arm E3 (`fixed_row_poll`):** Optional live proxy-free row-polling comparator when empirical remaining-time reserve (`>= 1.15 × e0_elapsed_s + 120s`, floor `780s`) is satisfied.
3. **Immutable Budget & Zero-Paid-Spend Constraints:**
   - `HARD_MAX_PATH_E_ALLOC_MIN = 82` (`4,920s * $4.7124/hr = $6.44028 -> ceil4 = $6.4403 <= $9.00` single-run ceiling).
   - Fits strictly inside the **unchanged** `$11.50` cumulative ledger ceiling (`$4.9402` settled across Path D Attempts #1 & #2 + `$6.4403` max reservation = `$11.3805 <= $11.50`) and inside the **`$8.97` remaining free Modal Starter credits** (`$30.00 - $21.03` closed-hour settled; `billed_cost == $0.00` strictly enforced at pre-launch and closed-hour settlement).
