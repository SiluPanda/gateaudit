You are conducting a blind, zero-history pre-launch engineering, statistical soundness, and Modal spend-safety review (`Round S2-R38`, re-verifying all `S2-R37` fixes) for `GateAudit` (`S2-R2-PATH-E`) before a single live `1x H100 80GB HBM3` Modal run (`--mode path_e_pilot --max-allocation-minutes 82 --amendment-id S2-R2-PATH-E`).

IMPORTANT EXECUTION CONSTRAINT:
- Do NOT run the full `pytest` suite (it takes ~9 minutes); if you want to run targeted tests, run ONLY fast targeted checks such as `.venv/bin/pytest -q tests/test_certifier.py` or `.venv/bin/pytest -q tests/test_live_sglang.py -k "test_s2_r37 or test_s2_r36"`.
- Do NOT invoke `modal run` or `modal deploy`.

Please read and audit the exact code and protocol in:
1. `docs/amendment_s2_r2_path_e.md`
2. `gateaudit/certifier.py` (Theorem 2: `run_row_cpps_halting`, `run_atomic_cell_cpps_halting`, `run_row_cpps_overapprox`, `run_atomic_cell_cpps_overapprox`, `_prepare_directional_proxy_bounds`, `_ScoreBounds.record_cell`, `_chunked_survivor_completion`)
3. `gateaudit/live_sglang.py` (`make_path_e_harnesses`, `SGLangAppWorldBackend` `p1_halting_gated` and `last_p1_halted_mask`)
4. `gateaudit/spend_guard.py` (`HARD_MAX_PATH_E_ALLOC_MIN = 82`, `BILLABLE_MODES`, `_validate_ledger_dict` line 1126, `MIGRATED_PRIOR_AUTHORITY_CODE_SHA256` including `"073bfbc9..."`, `platform_timeout_seconds_for_mode`, `validate_launch_limits`, `execute_spend_authority_op`)
5. `scripts/h100_driver.py` (`PATH_E_CAL_FAMILY_COUNT = 6`, `PATH_E_EVAL_FAMILY_COUNT = 6`, `FROZEN_PATH_E_MANIFEST`, `verify_path_e_cpu_manifest`, `verify_path_e_turn1_prefix_structure`, `_run_path_e_pilot` including Stage D calibration and Stage E arm ordering `E0 -> E2 -> E1 -> E3` + conservative empirical `_remaining_s()` guards)
6. `scripts/modal_pilot.py` (`PATH_E_PLATFORM_TIMEOUT_S`, `run_path_e_h100`, `expected_summary_name == "path_e_summary.json"`, `debug_appworld_venv_cpu`, `main`)

Verify all five critical dimensions:
1. **Theorem 2 (`CPPS-HC` & `CPPS-OC`) Supermartingale & Deterministic-Precedence Soundness:**
   - Verify exact algebraic alignment, nonnegativity, zero-cap implication, `t=0` flags, and `_chunked_survivor_completion`.
2. **Causal Prefix Invariance & Controlled 1-Variable Scaffold Ablation (`make_path_e_harnesses`):**
   - Verify `R0_anchor_v3`, `R1_schema_first`, `R2_decompose_plan`, `R3_verify_guard` match `S0–S3` Full prompts (`[4, 3, 2, 2]` unique winner `R0` on `ranked_fams[:6]`), share `enable_thinking=True, max_generation_tokens=4096, temperature=0.0, top_p=1.0, decode_seed=42`, change ONLY `max_steps=8` in `mode="p1"`, and match `FROZEN_PATH_E_MANIFEST` SHA-256 hashes.
3. **Strict Split Disjointness, Protected-Split Hold, & Empirical Wall-Clock Budget Safety:**
   - Verify `test_normal` and `test_challenge` remain untouched; `cal_fams = ranked_fams[:6]` (`18` tasks = `72` cells) and `eval_fams = ranked_fams[6:12]` (`18` tasks = `72` cells) are strictly disjoint; `Arm E2` (`atomic_cell_cpps_hc`) runs immediately after `Arm E0` inside the `82 min` (`~4,624s` net driver) H100 budget; and `E2`, `E1`, and `E3` have conservative empirical `_remaining_s()` guards so `h100_driver.py` writes `path_e_summary.json` cleanly before `deadline_mono`.
4. **Zero-Paid-Spend & Cumulative Ledger Safety (`_validate_ledger_dict` + `execute_spend_authority_op`):**
   - Verify `_validate_ledger_dict` accepts `"path_e_pilot"` via `BILLABLE_MODES`, `82 min -> $6.4403 <= $9.00` single-run ceiling, `$4.9402 + $6.4403 = $11.3805 <= $11.50` cumulative ceiling, and `<= $8.97` remaining free Modal Starter credits (`$30.00 - $21.03`; `billed_cost == $0.00`).
5. **Subprocess Teardown & Receipt Finalization:**
   - Verify `expected_summary_name == "path_e_summary.json"` for `mode == "path_e_pilot"` in `scripts/modal_pilot.py`.

Report any P0/P1 defects with exact file and line numbers, and conclude on the final line with either:
`VERDICT: GO`
or
`VERDICT: NO-GO`
