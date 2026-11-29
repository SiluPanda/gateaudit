# GateAudit

**Exact-rational, causal-envelope risk-limiting audits with adaptive re-anchoring for fixed-suite executable agent evaluation.**

> **ICML 2027 Manuscript & Multi-GPU Artifacts:** Includes the pip-installable `gateaudit` package (`CPPS-Mix`, causal envelopes `CPPS-HC`/`CPPS-OC`, `GateAudit-Unified`, `Hypergeometric Envelope Spot-Check`, and envelope-seeded comparators), real `M=40` `SWE-bench Verified` scaling (`20,000` cells), `EvalPlus` (`HumanEval+` / `MBPP+`), and live closed-loop `AppWorld dev` GPU execution ledgers across `NVIDIA H100 80GB`, `RTX PRO 6000 Blackwell 96GB`, and `A100 40GB` (`Qwen3-8B` plus two zero-signal `Llama-3.1` tie-break runs). Per `AppWorld` maintainer policy, `test_normal` and `test_challenge` remain strictly **sealed / never materialized**.

## 10-Line Quickstart

```bash
pip install -e .
```

```python
import gateaudit

# cheap: N x M binary proxy matrix; oracle: callable taking [(task_idx, arm_idx), ...] -> {(i, c): 0|1}
res = gateaudit.audit(
    cheap=proxy_matrix,          # e.g., Step-K halted outcomes or EvalPlus base_input
    oracle=eval_batch_oracle,    # evaluates only queried cells on demand
    halted_mask=halted_mask,     # optional N x M mask for proxy_mode="under_halting"
    proxy_mode="under_halting",  # "under_halting" | "over_necessary" | "two_sided"
    engine="unified",            # "unified" (default) | "cpps_mix" | "cpps" | "wor_cs_env"
    delta=0.05,                  # exact finite-sample wrong-winner risk <= delta
    b_cells=16,                  # parallel worker wave batch size
    seed=42,
)
print(f"Certified winner: arm {res.winner} | paid {res.paid_cells} cells")
```

For environments with potential silent violations on skipped $\mathcal{F}_0$-envelope cells, call `gateaudit.run_hypergeometric_spotcheck_audit(...)` (aliased to `run_certified_spotcheck_audit`) to draw $K_{\mathrm{spot}}$ settled cells without replacement and fail closed to conditional proxy-free `WOR-CS LUCB` upon any discrepancy.

## Repository Layout

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **Top-Level API** | `gateaudit/__init__.py` | Pip-installable `gateaudit.audit(...)` entry point & public exports. |
| **Core Certifier** | `gateaudit/certifier.py` | Exact-rational (`fractions.Fraction`) 4-point mixture `CPPS-Mix`, `CPPS-HC`/`CPPS-OC`, deterministic precedence, survivor completion, atomic JSON ledgers. |
| **Unified & Baselines** | `gateaudit/baselines.py` | `GateAudit-Unified` (Phase A mixture CPPS + Phase B conditional survivor WOR-CS), `Hypergeometric Envelope Spot-Check`, `WOR-CS+Env`, Welford+Jeffreys `Native PULSE CI-stop (+Env)`, `PULSE-ext (+Env)`, `Sequential Halving (+Env)`, `UCB-E (+Env)`. |
| **Isolated Workers** | `gateaudit/appworld_pool.py` | Process-isolated `spawn` worker pool with SQLite digests (`appworld_db_state_v3`) and default-deny `dev`-only fixture verification. |
| **Forking & Serving** | `gateaudit/forking.py`, `gateaudit/live_sglang.py` | Turn-1 prefix forking, Step-$K$ continuation against warm `SGLang RadixCache`, verified `/flush_cache` eviction sentinels. |
| **Prospective Router** | `gateaudit/selector.py`, `gateaudit/runner.py` | Two-stage blind prospective unit & Stage-0 cost router, sealed blinded cohort runner. |
| **Benchmarks & Figures** | `scripts/run_tier1_benchmarks.py`, `scripts/run_tier1_patch_benchmarks.py`, `scripts/tier2_live_driver.py`, `scripts/generate_icml_artifacts.py` | End-to-end reproduction of all Tier-1 CPU benchmarks, Tier-2 Colab A100 live GPU runs, vector PDF figures (`paper/figures/fig1..fig4`), LaTeX tables, and ICML manuscript (`paper/main.pdf`). |

## Zero-GPU Reproduction & Verification

```bash
# Run full unit & regression test suite
.venv/bin/pytest -q

# Regenerate all ICML vector PDF figures, LaTeX tables/macros, and paper/main.pdf ($0 GPU)
.venv/bin/python scripts/generate_icml_artifacts.py
(cd paper && tectonic -X compile main.tex)
```

## AppWorld Maintainer Compliance

- Official splits verified against upstream `test_load_task_ids.py`: `train` (90 / 30 families), `dev` (57 / 19 families), `test_normal` (168 / 56 families — **sealed**), `test_challenge` (417 / 139 families — **sealed**).
- `prepare_verified_dev_appworld_dir` enforces default-deny extraction (`skipped_non_dev=15305`) so `test_normal` and `test_challenge` are never materialized on local or cloud disks.

## Cryptographic Provenance Manifest (SHA-256)

Every manuscript metric, figure, and table is generated directly from the verified artifacts below:

| Artifact | SHA-256 |
| :--- | :--- |
| `paper/main.pdf` | `25dff7e4eac5ec679ba216812b1fd3555a2dd468d75fb5234a87706e83201133` |
| `runs/tier1_benchmarks/tier1_summary.json` | `83932d6f5dca8a15d257f0bae536efa45944953d37e8aa177b4fdcb8bbeacdb5` |
| `runs/tier1_benchmarks/tier1_patch_summary.json` | `bd2cfacffc3ceef2fafd9d0273574920d10a16961bd150e1d2a1656ee60ce3e9` |
| `runs/tier1_benchmarks/exact_rational_verification_receipt.json` | `1fdbf7797e3d727b698f6148f66aa06162b48d010e8c6a1bbe67ac57d407ef97` |
| `runs/external_benchmarks/external_benchmarks_summary.json` | `2cfdd9c855591717bd287a178ba1211ca7b39e6ce9157ebc375a6a7bb0c6b045` |
| `data/external_benchmarks/swebench_verified_41_matrix.json` | `7bcf71dda40819bb96112dec4a8b4987d0322efb13fe32dd1c698a2d5199555e` |
| `runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_full_forked.json` | `d04030cda8a08221f44a2511a233398b6be314395c8916f6a37e2593d6989cdb` |
| `runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_live_audit_smoke.json` | `5cd4810073c35344958e5497dfcec1c584647b4106f5641c30cb9394daebf680` |
| `runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_cpps_hc.json` | `21f6b6f4d902e4eb6a4a82e65dc5a4c542cff1750063a4eca032622e92f92e77` |
| `runs/colab_pro_plus/colab_e0_e2_e3_20261128T003139Z/stage_e_arm_full_forked.json` | `83347bc6b6f196667ef986a272016517549b32f6ef48f429de6fdcbaac7156c8` |
| `runs/colab_pro_plus/colab_e0_e2_e3_20261128T003139Z/stage_e_arm_cpps_hc.json` | `78ab03d656b3179cba2bd2fcdd4c5c70d4bd1a02a84133950998202f1a2826d7` |
| `runs/colab_pro_plus/tier2_a100_20261128/t2c/t2c_qwen3_m8_summary.json` | `7d461f9cf89d7cc54469bda5bd1e5343b40bb40fa3f8a946e9c3010f0c4159e0` |
| `runs/colab_pro_plus/tier2_a100_20261128/t2b_nemotron/t2b_nemotron_llama8b_summary.json` | `1095bed374fd28046cba2a851bf9ac5f889905df1f1b96fa97bc509e6f82e488` |
| `runs/colab_pro_plus/tier2_a100_20261128/t2b/t2b_deepseek_llama8b_summary.json` | `deee331c018d14f19dbb6756a00946b3a9a4dd4b66b6bf268681e2765dc6f46e` |
