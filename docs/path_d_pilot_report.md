# GateAudit Path D `1× NVIDIA H100 80GB HBM3` Dev Pilot Report

**Date:** 2026-11-26  
**Protocol Amendment:** `S2-R1-PATH-D` (`docs/amendment_s2_r1_path_d.md`, parent blueprint `docs/paper_spec_decaudit.md`)  
**Pre-Launch Peer Reviews:** Blind zero-history `S2-R1`–`S2-R34` (`gpt-6.2-astra ultra`), `S2-R35` & `S2-R36` (`agy --model gemini-4-carbon-high`, both `VERDICT: GO FOR PATH D DEV PILOT`, `6/6 PASS`, `0` P0 blockers)  
**Protected Split Disposition:** `AppWorld test_normal` (`168` tasks / `56` families) remains strictly on **HOLD**; `test_challenge` (`417` tasks) remains **deferred**. Zero protected task executions occurred.

---

## 1. Live H100 Execution & Provenance Summary

- **Hardware & Pinned Stack:** `1× NVIDIA H100 80GB HBM3` (`81,559 MiB`, driver `620.70.06`), `lmsysorg/sglang:v0.5.10.post1-cu130-runtime` (`sglang 0.5.10.post1`, `torch 2.9.1+cu130`, CUDA `13.0`, FA3 BF16, `--enable-deterministic-inference`), `/opt/appworld-venv` (`appworld 0.1.3.post1`, `transformers 4.51.3`), `Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218` (all 9 metadata + weight `.safetensors` SHA-256s verified pre-boot).
- **Default-Deny Dev Extraction:** `1,416` dev files materialized (`15,305` non-dev members denied; `extracted_content_sha256 = af84d4ef8e05e14b6d6251b52d21a2fd3f3cee572be68681e063b463baae52b1`).
- **Attempt #1 (`path_d_pilot_v1_20261126T222536Z_4ccead13`, Modal app `ap-hoksSt7WcsEor3CCDiFO4I`):** Stopped fail-closed after `6.6s` of Stage B driver runtime (`0` Stage C/D/E tasks run) because live SGLang `0.5.10.post1` returns a two-line HTTP 200 `/flush_cache` confirmation string while the pre-run allowlist matched single-line `"Cache flushed."`. Fixed the narrow allowlist in `gateaudit/live_sglang.py`, added closed-hour reservation-hold settlement in `gateaudit/spend_guard.py`, re-verified `88/88` pytest + `debug_cpu` + blind `S2-R36` `GO`, and settled Attempt #1 against closed-hour Modal billing.
- **Attempt #2 (`path_d_pilot_v1_20261126T234348Z_78f567ff`, Modal app `ap-jgx61zaVRHl8Um6KRw0yat`):** Completed cleanly (`status = completed_ok`, `driver_rc = 0`, `timed_out = false`, `3,365.0s` driver / `3,480.7s` = `58.0 min` total container wall, `1,940` live SGLang calls, `14,988,198` prompt tokens, `13,694,259` KV-cached tokens, `852,296` completion tokens, **`0` KV retractions**).

---

## 2. Stage B, C, D, & E Results

### Stage B — Integrity, Cache Flush, & Isolation (`66.71s`) — **PASS**
- Source: `runs/modal_h100/path_d_pilot_v1_20261126T234348Z_78f567ff/stage_b_integrity.json`
- Dev-only page-cache prewarm: `1,382` files (`138.1 MB`) in `0.079s`.
- Verified `/flush_cache` eviction sentinel: `cold = 0/60 -> warm = 59/60 -> post_flush = 0/60`, `final_flush_ok = true`, `verified_eviction = true`.
- 2-phase barrier isolation & same-PID reset (`appworld_db_state_v3`): `10/10` checks passed, identical raw unstripped controlled outputs (`"ISO_STEP1_OK"`), mutation detected under identical transcripts, and exact same-PID SQLite DB restore (`pid 659`).

### Stage C — Order-Balanced 3-Condition Fork Timing Control (`1,265.37s`) — **PASS (`retain_pilot_speed_claim = true`)**
- Source: `runs/modal_h100/path_d_pilot_v1_20261126T234348Z_78f567ff/stage_c_fork_control.json`

| Family (Arm Order) | `I_cold` | `F_cold` | `F_after_I` (Warm Control) | Clean Cold Saving | Main Calls (`I -> F`) | `appworld_db_state_v3` Equiv. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `23cf851` (`F_cold, I_cold, F_after_I`) | `85.875s` | `54.713s` | `37.506s` | `31.162s` (`36.29%`) | `48 -> 12` (`-75.0%`) | `6/6` `equivalent` |
| `df61dc5` (`I_cold, F_after_I, F_cold`) | `410.067s` | `341.480s` | `334.461s` | `68.587s` (`16.73%`) | `160 -> 99` (`-38.1%`) | `6/6` `equivalent` |
| **Pooled (2 blocks, 8 workers)** | **`495.942s`** | **`396.194s`** | `371.966s` | **`99.749s` (`20.11%`)** | **`208 -> 111` (`-46.63%`)** | **`12/12` `equivalent`** |

- Both preregistered speed gates passed (`F_cold < I_cold` on both blocks and pooled `20.11% >= 10%`), with `115,679 -> 57,927` (`-49.93%`) billed completion tokens and `2.47s` total fork replay overhead. Warm carryover (`F_cold - F_after_I`) was `24.227s` (`6.1%` pooled; `31.45%` on `23cf851`). Scope is descriptive of the two selected C-roster families.

### Stage D — 100%-Fresh `S0–S3` 6-Family Screen (`2,024.98s`, `144` Fresh Cells) — **Honored Gate Stop (`GATE_PASSED = false`)**
- Sources: `runs/modal_h100/path_d_pilot_v1_20261126T234348Z_78f567ff/stage_d_scaffold_screen.json`, `stage_d_screen_decision.json`
- **Anchor Check (`df61dc5`, `S0_anchor_v3`):** `100%` exact deterministic reproduction vs. both same-run Stage C `C0` (`mismatches = []`) and pinned historical `phase1b_dev_v3` (`reproduced_exact = true`, `historical_labels_reused = 0`).
- **Screen Matrix (`18` tasks: `37a8675, 4fab96f, 68ee2c9, 383cbac, d4e9306, df61dc5`):**
  - Full TGC (`40` steps, `4096` gen): `S0_anchor_v3 = 4`, `S1_schema_first = 3`, `S2_decompose_plan = 2`, `S3_verify_guard = 2` (true winner: `S0_anchor_v3`, margin `1`).
  - P1 TGC (`12` steps, `1024` gen): `S0_anchor_v3 = 1`, `S1_schema_first = 3`, `S2_decompose_plan = 3`, `S3_verify_guard = 2` (cheap P1 winner: `S1_schema_first`, reversing true winner).
- **Screen Gates:**
  1. `disagreeing_families >= 3`: **FAIL** (`2/6`: `d4e9306`, `df61dc5`).
  2. `P1 all_candidates_agree_frac <= 0.85`: **PASS** (`0.7778` = `14/18`).
  3. `P1 error_rate_on_full_disagreements <= 0.50`: **FAIL** (`0.8462` = `11/13` pairs; `ProxyFallbackTracker` -> `invoke_single_fallback`).
- **Proxy-Inversion Mechanism:** Zero `<think>` truncations occurred across all `72` P1 cells. Even on `3–5`-step tasks (`d4e9306_1..3`, `68ee2c9_1`), altering the prompt budget/horizon cue (`12/1024` vs. `40/4096`) flipped binary outcomes in both directions (`S0`: `3/3 -> 0/3` on `d4e9306`, `0 -> 1` on `68ee2c9_1`).

### Stage E — Live Audit Smoke Test
- Source: `runs/modal_h100/path_d_pilot_v1_20261126T234348Z_78f567ff/stage_e_live_audit_smoke.json` -> `status = "not_measured"`, `reason = "stage_d_screen_gate_failed"`.

---

## 3. Local 200-Seed Offline Replays (`\$0` GPU, `seeds 100..299`, `delta = 0.05`, `b_cells = 16`)
- Sources: `runs/modal_h100/path_d_pilot_v1_20261126T234348Z_78f567ff/path_d_s0_s3_screen_replay_200seeds.json`, `runs/modal_h100/phase1b_dev_v3/phase1b_dev_analysis.json`

| Method | Fresh `S0–S3` (`18` tasks / `72` cells, inverted P1) | Pinned `C0–C3` (`57` tasks / `228` cells, margin `1`) |
| :--- | :---: | :---: |
| **Row CPPS** | `67.33` cells, `0.0%` err (`0/200`) | `225.92` cells, `2.0%` err (`4/200`) |
| **Atom CPPS** | `66.15` cells, `0.0%` err (`0/200`) | `228.00` cells, `0.0%` err (`0/200`) |
| **Row ALPHA** | `68.12` cells, `0.0%` err (`0/200`) | `228.00` cells, `0.0%` err (`0/200`) |
| **Atom ALPHA** | `66.25` cells, `0.0%` err (`0/200`) | `228.00` cells, `0.0%` err (`0/200`) |
| **Row Poll (Fallback)** | `67.04` cells (`34.0%` early cert), `0.0%` err (`0/200`) | `228.00` cells, `0.0%` err (`0/200`) |
| **Cell Poll** | `67.99` cells, `1.5%` err (`3/200`) | `219.85` cells, `3.0%` err (`6/200`) |
| **PULSE-ext (fixed-budget)** | `60.0% / 47.5% / 29.0% / 15.5%` err (`16/32/48/64`) | `73.0% / 69.5% / 67.0% / 62.5% / 32.0%` err (`40..200`) |
| **UCB-E (fixed-budget)** | `39.5% / 58.0% / 36.5% / 8.5%` err (`16/32/48/64`) | `79.5% / 74.0% / 72.5% / 66.0% / 38.0%` err (`40..200`) |

---

## 4. Closed-Hour Verified Modal Billing Reconciliation

- **Deployed Spend Authority:** `gateaudit-spend-authority` (`authority_code_sha256 = 073bfbc96a0e59cb3349c4ec05b4360c86342433ea24f0789bee2e4ae1bdaad4`, `ledger_state_sha256 = d401af12221389efd918fe99e870c6cab3dfc22633063e573b57f42f4c631ff3`).
- **Attempt #1 (`ap-hoksSt7WcsEor3CCDiFO4I`):** `failed_verified_stopped`, `billing_authority_verified = true`, `0` unresolved; attributed compute `\$0.22253109` (`H100 \$0.18652869`, `CPU \$0.01786898`, `Memory \$0.01813342`; egress `\$2.1e-7`); settled ledger cost `\$0.2401` (`\$0.24000021` workspace delta).
- **Attempt #2 (`ap-jgx61zaVRHl8Um6KRw0yat`):** `completed_ok`, `billing_authority_verified = true`, `0` unresolved; attributed compute `\$4.57121996` (`23:00Z \$1.26457250` + `00:00Z \$3.30664746`; `H100 \$3.83149927`, `CPU \$0.36724076`, `Memory \$0.37247993`; egress `\$2.1e-7`); settled ledger cost `\$4.7001` (`\$4.70000021` workspace delta).
- **Total New Path D Spend:** `\$4.79375105` attributed compute / `\$4.9402` settled cumulative ledger (`<= \$11.50` cap; `\$6.5598` unused).
- **Account Billing Cycle (`2026-11`, ends `2026-12-01T00:00:00Z`):** `billed_cost = \$0.00`, `plan_cost = \$0.00`, `credits = -\$21.03000000`, metered compute `\$21.02857156`, remaining Starter free-trial credits `\$8.97`.
