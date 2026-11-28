# GateAudit

**Exact-rational, active-conditioned row & cell risk-limiting audits for fixed-suite executable agent harness selection.**

> **Current Status (NeurIPS Manuscript & Live Multi-GPU Artifacts Complete):** All local modules (`M1`–`M8`), causal-envelope extensions (`CPPS-HC` / `CPPS-OC`), live `1× NVIDIA H100 80GB HBM3` (`runs/modal_h100/`) and `1× NVIDIA RTX PRO 6000 Blackwell 96GB` (`runs/colab_pro_plus/`) `AppWorld dev` execution ledgers, multi-benchmark evaluations (`SWE-bench Verified`, `HumanEval+`, `MBPP+` under `runs/external_benchmarks/`), and the NeurIPS manuscript (`paper/main.pdf`) are SHA-256-verified and reproducible locally. Per `AppWorld` maintainer policy, `test_normal` and `test_challenge` remain strictly **untouched / held out**.

## Repository Layout

| Milestone | Module | Responsibility |
| :---: | :--- | :--- |
| **Spec** | `docs/paper_spec_decaudit.md` | Pinned pre-GPU paper blueprint (`v8.1`, §3–§4.5 estimands, compliance rules, and 5-row decision precedence). |
| **M1** | `gateaudit/certifier.py` | Exact-rational (`fractions.Fraction`) active-conditioned unclipped `CPPS-WOR` for Lazy-Row & Atomic-Cell, deterministic precedence, chunked survivor completion, exact Proposition 3 break-evens, atomic strict-JSON ledger writer. |
| **M2** | `gateaudit/baselines.py` | Predictable null-slack `ALPHA`-adaptive weighted-WOR, faithful empirical-mean `UCB-E`, Lemma-1 `PULSE-ext`, and same-task-ID `Native-PULSE-adapted` fixed-budget comparators. |
| **M3** | `gateaudit/appworld_pool.py` | Process-isolated `spawn` worker pool with cross-call `(experiment_name, task_id)` leasing, verified reply envelopes, typed pool exceptions, intact 3-variant AppWorld family partitioning, and read-only fixture guards. |
| **M4** | `gateaudit/harnesses.py` | Frozen `C0–C3` context-engineering harnesses, deterministic `compute_harness_roster_sha256`, pinned `Qwen3-8B` HuggingFace chat-tokenizer adapter, and strict P1 fallback tracker. |
| **M5** | `gateaudit/forking.py` | Recursive subgroup trajectory forking up to first prompt divergence with live builder transfer, explicit action replay verification, 3-way equivalence verdict (`equivalent \| mismatch \| inconclusive`), and run-level partial-receipt error preservation. |
| **M6** | `gateaudit/selector.py` | Two-stage blind prospective unit selector: split-sample Stage 0, deeply immutable transition model with canonical-law fingerprinting, lossless exact-rational cost parameters, unified exact wave-occupancy pricer, overflow-safe MC SE. |
| **M7** | `gateaudit/runner.py` | Sealed blinded cohort runner with opaque alias & protected-split guards, preflight & immediate P1 validation, authenticated full-census receipts, JSON-round-trip-verifiable pre-audit route manifests, single-domain timing provenance, and full-matrix vs. observed-path residency invariance. |
| **M8** | `gateaudit/analysis.py` | Exact-rational boundary arithmetic (`0.80 / 0.90 / 0.95 / -0.01 / 5%`), scale-invariant stratified & paired cohort-cluster approximate simultaneous bootstrap, menu-derived `H`, receipt-bound `X`, exact 5-row decision precedence, and provenance-bound confirmatory gating (`evaluate_confirmatory_preregistered_decision`). |

## Quick Verification (Zero-GPU)

```bash
# Run full unit & regression test suite
.venv/bin/pytest -v

# Run non-authorizing synthetic zero-GPU smoke test (M1..M8)
.venv/bin/python scripts/run_dry_e2e_pilot.py

# Verify pinned single-H100 Phase-1 preflight scaffold (dry-run only; fails closed on --execute & unapproved test_normal)
bash scripts/launch_h100_pilot.sh --dry-run

# Regenerate all NeurIPS vector PDF figures, LaTeX metric/table macros, and paper/main.pdf ($0 GPU)
.venv/bin/python scripts/generate_neurips_artifacts.py
(cd paper && tectonic -X compile main.tex)
```

## AppWorld Maintainer Compliance

- Official splits verified against upstream `test_load_task_ids.py`: `train` (90 / 30 families), `dev` (57 / 19 families), `test_normal` (168 / 56 families), `test_challenge` (417 / 139 families — **deferred**).
- `test_normal` is **strictly held** until Phase-1 bounded `dev` screening & calibration pass and emit an approved JSON Phase-2 manifest (`phase1_dev_gate_passed: true`, `export_trajectories: false`, verified SHA-256).
- Plaintext trajectories, prompts, and task-level breakdowns are **never** exported on protected splits (`ProtectedSplitComplianceError`).
- `SealedCohortRecord` derives/verifies `is_protected_test` from `split`, rejects subclasses, and serializes exclusively through a hardcoded field allowlist.
