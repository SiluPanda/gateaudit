You are conducting a blind, zero-history pre-launch engineering, statistical soundness, and Modal spend-safety review (`Round S2-R37`) for `GateAudit` (`S2-R2-PATH-E`) before a single live `1x H100 80GB HBM3` Modal run (`--mode path_e_pilot --max-allocation-minutes 82 --amendment-id S2-R2-PATH-E`).

IMPORTANT EXECUTION CONSTRAINT:
- Do NOT run the full `pytest` suite (it takes ~9 minutes); if you want to run targeted tests, run ONLY fast targeted checks such as `.venv/bin/pytest -q tests/test_certifier.py` or `.venv/bin/pytest -q tests/test_live_sglang.py -k "test_s2_r36"`.
- Do NOT invoke `modal run` or `modal deploy`.

Please read and audit the exact code and protocol in:
1. `docs/amendment_s2_r2_path_e.md`
2. `gateaudit/certifier.py` (specifically `_ScoreBounds.record_cell`, `_prepare_directional_proxy_bounds`, `run_row_cpps`, `run_atomic_cell_cpps`, `run_row_cpps_halting`, `run_atomic_cell_cpps_halting`, `run_row_cpps_overapprox`, `run_atomic_cell_cpps_overapprox`, `_chunked_survivor_completion`, and compatibility with `summarize_records_direct`)
3. `gateaudit/live_sglang.py` (`make_path_e_harnesses`, `SGLangAppWorldBackend` `p1_halting_gated` and `last_p1_halted_mask`)
4. `gateaudit/spend_guard.py` (`HARD_MAX_PATH_E_ALLOC_MIN = 82`, `BILLABLE_MODES`, `MIGRATED_PRIOR_AUTHORITY_CODE_SHA256` including `"073bfbc9..."`, `platform_timeout_seconds_for_mode`, `validate_launch_limits`)
5. `scripts/h100_driver.py` (`FROZEN_PATH_E_MANIFEST`, `verify_path_e_cpu_manifest`, `verify_path_e_turn1_prefix_structure`, `_run_path_e_pilot`)
6. `scripts/modal_pilot.py` (`PATH_E_PLATFORM_TIMEOUT_S`, `run_path_e_h100`, `debug_appworld_venv_cpu`, `main`)

Verify all five critical dimensions:
1. **Theorem 2 (`CPPS-HC` & `CPPS-OC`) Supermartingale & Deterministic-Precedence Soundness:**
   - Under `proxy_mode="under_halting"` (`H_{ic} in {0,1}`, `H_{ic}=0 => cheap_{ic}=0`, `H_{ic}=1 => full_{ic} == cheap_{ic}`, `full_{ic} >= cheap_{ic}`): verify `U_i^{HC}(a) = w_i(1 - H_{ia})`, `U_{i,w_hat}^{HC}(a) = 0`, `U_{i,a}^{HC}(a) = w_i(1 - H_{ia})`, nonnegativity `b_u(a) >= 0`, `e_u(a) <= 0` whenever `U_u(a) == 0`, exact algebraic alignment between `_ScoreBounds` (pre-seeded with `H_{ic} == 1`) and `h_map[rv] - cum_e[rv] > U_rem[rv]`, `t=0` zero-cell return flags, and `_chunked_survivor_completion` when `w_hat` fails to beat a surging rival.
   - Under `proxy_mode="over_necessary"` (`full_{ic} <= cheap_{ic}`): verify `U_i^{OC}(a) = w_i cheap_{i,w_hat}`, `U_{i,w_hat}^{OC}(a) = w_i cheap_{i,w_hat}`, `U_{i,a}^{OC}(a) = 0`, nonnegativity `b_u(a) >= 0`, `e_u(a) <= 0` whenever `U_u(a) == 0`, and survivor completion when `w_hat` collapses.
2. **Causal Prefix Invariance of `make_path_e_harnesses`:**
   - Verify all 4 harnesses (`R0–R3`) share compatible decoding parameters (`enable_thinking=True, max_generation_tokens=4096, temperature=0.0, top_p=1.0, decode_seed=42`) required by `_snapshot_and_validate_harnesses`, that `mode="p1"` changes ONLY `max_steps=8`, and that `FROZEN_PATH_E_MANIFEST` hashes match actual computed hashes.
3. **Strict Split Disjointness & Protected-Split Hold:**
   - Verify `test_normal` and `test_challenge` are never touched; `cal_fams = ranked_fams[:6]` (`18` tasks) and `eval_fams = ranked_fams[6:16]` (`30` tasks) are strictly disjoint; and `Arm E0`, `Arm E1`, `Arm E2`, `Arm E3` verify `/flush_cache` at every cold boundary and validate authoritative on-disk reveal ledgers.
4. **Zero-Paid-Spend & Cumulative Ledger Safety:**
   - Verify `82 min = 4920s * $4.7124/hr = $6.44028 -> ceil4 = $6.4403 <= $9.00` single-run cap, `$4.9402` settled + `$6.4403` = `$11.3805 <= $11.50` unchanged ledger ceiling, and `<= $9.1747` remaining free Modal credits (`billed_cost == $0.00`).
5. **Subprocess Teardown & Receipt Finalization:**
   - Verify `expected_summary_name == "path_e_summary.json"` for `mode == "path_e_pilot"` in `scripts/modal_pilot.py`.

Report any P0/P1 defects with exact file and line numbers, and conclude on the final line with either:
`VERDICT: GO`
or
`VERDICT: NO-GO`
