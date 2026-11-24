#!/usr/bin/env python3
"""
GateAudit Zero-GPU Synthetic Smoke Test (M1..M8 Integration Check).

IMPORTANT: This script uses SYNTHETIC matrices, mock deterministic LLM policies, and
`SimulatedServingBackend` (`timing_provenance="simulated_model"`). It verifies end-to-end
software wiring, AppWorld protected-split blinding, commit-before-audit hashes, same-matrix
invariance checks, and confirms that simulated evidence is HELD (non-authorizing) by the
confirmatory preregistered gate. It does NOT represent real H100 GPU timings or real AppWorld scores!
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile

from gateaudit.analysis import (
    ConfirmatoryStudyBundle,
    check_regime_b_utility_noninferiority,
    compute_x_sign_plan_sha256,
    evaluate_confirmatory_preregistered_decision,
    evaluate_hypothesis_H_from_menu,
    evaluate_hypothesis_X,
    evaluate_policy_vs_best_fixed,
)
from gateaudit.appworld_pool import (
    IsolatedAppWorldPool,
    make_synthetic_appworld_split,
    partition_families_into_cohorts,
)
from gateaudit.baselines import (
    run_atomic_cell_alpha_adaptive,
    run_pulse_ext,
    run_ucbe_fixed_budget,
)
from gateaudit.certifier import make_matrix_oracle, run_atomic_cell_cpps, run_row_cpps
from gateaudit.forking import (
    MockDeterministicLLM,
    run_forked_full_task,
    run_independent_full_task,
    verify_fork_equivalence,
)
import gateaudit.harnesses as _harnesses_mod
from gateaudit.harnesses import (
    HarnessConfig,
    MockTestTokenizer,
    compute_harness_roster_sha256,
    make_default_full_harnesses,
    make_mock_test_summarizer,
)
from gateaudit.runner import (
    Phase2ReleaseAuthorization,
    SimulatedServingBackend,
    run_same_matrix_residency_intervention,
    run_sealed_cohort_policy,
    verify_record_route_commit,
    verify_serialized_record_route_commit,
    write_sealed_ledger_jsonl,
)
from gateaudit.selector import (
    ProspectiveSelectorModel,
    ServingCostModel,
    compare_stage1_selectors_paired,
    fit_transition_model_from_dev,
)


def _require(cond: bool, msg: str) -> None:
    """Fail-closed acceptance check immune to PYTHONOPTIMIZE=1 / python -O (never stripped like assert!)."""
    if not cond:
        raise SystemExit(f"SMOKE TEST FAILED: {msg}")


def _synth_matrix_pair(n_rows: int, seed_offset: int = 0) -> tuple[list[list[int]], list[list[int]]]:
    rates = [0.76, 0.48, 0.42, 0.36]
    cheap = [
        [1 if ((i * 37 + c * 11 + seed_offset) % n_rows) < round(rates[c] * n_rows) else 0 for c in range(4)]
        for i in range(n_rows)
    ]
    full = [row[:] for row in cheap]
    return cheap, full


def main() -> int:
    print("=" * 78)
    print("GateAudit Zero-GPU Synthetic Smoke Test (NON-AUTHORIZING — NO H100 / NO REAL APPWORLD)")
    print("=" * 78)

    # 1. M1 & M2 verification on synthetic 57x4 dev matrix
    dev_tasks = make_synthetic_appworld_split("dev")
    _require(len(dev_tasks) == 57, f"Expected 57 dev tasks, got {len(dev_tasks)}")
    dev_cheap, dev_full = _synth_matrix_pair(57, seed_offset=0)
    tr = (3, 0, 1, 2)
    r_row = run_row_cpps(dev_cheap, make_matrix_oracle(dev_full, 57, 4), tr, seed=101)
    r_atm = run_atomic_cell_cpps(dev_cheap, make_matrix_oracle(dev_full, 57, 4), tr, seed=101)
    r_alp = run_atomic_cell_alpha_adaptive(dev_cheap, make_matrix_oracle(dev_full, 57, 4), tr, seed=101)
    r_pls = run_pulse_ext(dev_cheap, make_matrix_oracle(dev_full, 57, 4), tr, budget_cells=80, seed=101)
    r_ucb = run_ucbe_fixed_budget(57, 4, make_matrix_oracle(dev_full, 57, 4), tr, budget_cells=80, seed=101)
    _require(r_row.winner == r_atm.winner == r_alp.winner == 0, "M1/M2 certified winner mismatch")
    _require(r_pls.winner == 0 and r_ucb.winner == 0, f"M2 fixed-budget comparator winner mismatch (pulse={r_pls.winner}, ucbe={r_ucb.winner})")
    print(
        f"[M1/M2] dev 57x4: row_cells={r_row.paid_cells}, atom_cells={r_atm.paid_cells}, "
        f"alpha_cells={r_alp.paid_cells}, pulse_winner={r_pls.winner}, ucbe_winner={r_ucb.winner}"
    )

    # 2. M3 + M4 + M5 fork equivalence across the ACTUAL UNMODIFIED frozen default C0..C3 roster
    #    WITH genuine post-divergence forking, verified action replay, AND active C3 working-memory compaction!
    #    Independently pin EVERY frozen roster parameter AND its literal SHA-256 digest so drifting
    #    any shared dataclass default (e.g. `decode_seed: int = 42 -> 43`) fails immediately!
    FROZEN_DEFAULT_ROSTER_SHA256 = "a917c6288d5319fb8202ca0eb4561db9c74bd7ff40c049474c8c2d2f1881a8f3"
    FROZEN_SYSTEM_PROMPT = (
        "You are an autonomous Python tool-use agent operating in an isolated AppWorld environment. "
        "Solve the task completely using available APIs without modifying unrelated user records."
    )
    roster = make_default_full_harnesses()
    _common_frozen = dict(
        max_steps=40,
        max_context_tokens=32768,
        max_generation_tokens=1024,
        window_turns=10,
        mask_keep_recent=4,
        compaction_trigger_tokens=8192,
        compaction_keep_recent=4,
        max_summarizer_input_tokens=16384,
        enable_thinking=True,
        temperature=0.0,
        top_p=1.0,
        decode_seed=42,
        system_prompt=FROZEN_SYSTEM_PROMPT,
    )
    expected_default_roster = (
        HarnessConfig(name="C0_full_history", strategy="full_history", **_common_frozen),
        HarnessConfig(name="C1_sliding_window", strategy="sliding_window", **_common_frozen),
        HarnessConfig(name="C2_observation_masking", strategy="observation_masking", **_common_frozen),
        HarnessConfig(name="C3_working_memory", strategy="working_memory", **_common_frozen),
    )
    _require(roster == expected_default_roster, "Default C0..C3 harness roster drifted from frozen paper specification")
    roster_sha = compute_harness_roster_sha256(roster)
    _require(
        roster_sha == FROZEN_DEFAULT_ROSTER_SHA256
        and roster_sha == compute_harness_roster_sha256(expected_default_roster),
        f"Default C0..C3 harness roster SHA-256 drifted from frozen specification "
        f"(got {roster_sha}, expected {FROZEN_DEFAULT_ROSTER_SHA256})",
    )
    FROZEN_SUMMARIZER_PROMPT = (
        "Summarize the completed tool steps, discovered IDs, key state mutations, and open "
        "subgoals concisely and factually. Do not invent unobserved values."
    )
    FROZEN_SUMMARIZER_PROMPT_SHA256 = "72d8daaf141230ed8028b1115d951a012913323a5e627679a1d39362edec07a4"
    live_sum_prompt = _harnesses_mod.PINNED_SUMMARIZER_PROMPT
    live_sum_sha = hashlib.sha256(live_sum_prompt.encode("utf-8")).hexdigest() if type(live_sum_prompt) is str else ""
    _require(
        live_sum_prompt == FROZEN_SUMMARIZER_PROMPT and live_sum_sha == FROZEN_SUMMARIZER_PROMPT_SHA256,
        f"Pinned C3 summarizer instruction drifted from frozen specification (sha256={live_sum_sha})",
    )
    FROZEN_POLICY_SYSTEM_PROMPT = (
        "You are an autonomous Python tool-use agent operating in an isolated AppWorld environment. "
        "Solve the task completely using available APIs without modifying unrelated user records."
    )
    EXPECTED_TASK_INSTRUCTION = dev_tasks[0].instruction
    EXPECTED_SUM_TASK_MSG = ("user", f"Task instruction:\n{EXPECTED_TASK_INSTRUCTION}")
    EXPECTED_RENDERED_POLICY_PREFIX = (
        f"<|im_start|>system\n{FROZEN_POLICY_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{EXPECTED_TASK_INSTRUCTION}<|im_end|>\n"
    )
    EXPECTED_RENDERED_POLICY_PREFIX_IDS = tuple(int(b) for b in EXPECTED_RENDERED_POLICY_PREFIX.encode("utf-8"))
    EXPECTED_RENDERED_SUM_PREFIX = (
        f"<|im_start|>system\n{FROZEN_SUMMARIZER_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nTask instruction:\n{EXPECTED_TASK_INSTRUCTION}<|im_end|>\n"
    )
    rendered_sum_probe = _harnesses_mod.format_summarizer_messages(live_sum_prompt, EXPECTED_TASK_INSTRUCTION, ())
    _require(
        type(rendered_sum_probe) is tuple
        and len(rendered_sum_probe) >= 2
        and rendered_sum_probe[0] == ("system", FROZEN_SUMMARIZER_PROMPT)
        and rendered_sum_probe[1] == EXPECTED_SUM_TASK_MSG,
        f"Rendered C3 summarizer protected prefix drifted from frozen specification (got {rendered_sum_probe[:2]!r})",
    )
    rendered_sum_probe_txt = _harnesses_mod.render_qwen3_chat_messages(rendered_sum_probe, enable_thinking=False)
    _require(
        type(rendered_sum_probe_txt) is str and rendered_sum_probe_txt.startswith(EXPECTED_RENDERED_SUM_PREFIX),
        "Rendered C3 summarizer chat text drifted from frozen protected prefix",
    )
    tok = MockTestTokenizer()
    EXPECTED_RENDERED_SUM_PREFIX_IDS = tuple(int(b) for b in EXPECTED_RENDERED_SUM_PREFIX.encode("utf-8"))
    _orig_render_and_tok = tok.render_and_tokenize
    checked_sum_render_calls = [0]
    checked_policy_render_calls = [0]

    def _is_strict_int_tuple(seq: object) -> bool:
        return type(seq) is tuple and all(type(tid) is int for tid in seq)

    def _checked_render_and_tokenize(messages, enable_thinking=True):
        is_sum_call = (
            not enable_thinking
            and isinstance(messages, (tuple, list))
            and len(messages) >= 2
            and messages[-1] == ("user", "Produce a concise factual working-memory summary of the steps above.")
        )
        if is_sum_call:
            _require(
                messages[0] == ("system", FROZEN_SUMMARIZER_PROMPT)
                and messages[1] == EXPECTED_SUM_TASK_MSG,
                f"Outgoing rendered C3 summarizer protected prefix drifted on wire (got {messages[:2]!r})",
            )
        else:
            _require(
                isinstance(messages, (tuple, list))
                and len(messages) >= 2
                and messages[0] == ("system", FROZEN_POLICY_SYSTEM_PROMPT)
                and messages[1] == ("user", EXPECTED_TASK_INSTRUCTION),
                f"Outgoing main policy protected prefix drifted on wire (got {messages[:2]!r})",
            )
        res_txt, res_ids = _orig_render_and_tok(messages, enable_thinking=enable_thinking)
        if is_sum_call:
            _require(
                type(res_txt) is str and res_txt.startswith(EXPECTED_RENDERED_SUM_PREFIX),
                "Post-render C3 summarizer chat text drifted from frozen protected prefix on wire",
            )
            _require(
                _is_strict_int_tuple(res_ids)
                and len(res_ids) >= len(EXPECTED_RENDERED_SUM_PREFIX_IDS)
                and res_ids[: len(EXPECTED_RENDERED_SUM_PREFIX_IDS)] == EXPECTED_RENDERED_SUM_PREFIX_IDS,
                "Post-render C3 summarizer token prefix drifted from frozen protected prefix on wire",
            )
            checked_sum_render_calls[0] += 1
        else:
            _require(
                type(res_txt) is str and res_txt.startswith(EXPECTED_RENDERED_POLICY_PREFIX),
                "Post-render main policy chat text drifted from frozen protected prefix on wire",
            )
            _require(
                _is_strict_int_tuple(res_ids)
                and len(res_ids) >= len(EXPECTED_RENDERED_POLICY_PREFIX_IDS)
                and res_ids[: len(EXPECTED_RENDERED_POLICY_PREFIX_IDS)] == EXPECTED_RENDERED_POLICY_PREFIX_IDS,
                "Post-render main policy token prefix drifted from frozen protected prefix on wire",
            )
            checked_policy_render_calls[0] += 1
        return res_txt, res_ids

    tok.render_and_tokenize = _checked_render_and_tokenize  # type: ignore[method-assign]

    def _make_checked_mock_summarizer(base_fn):
        def _checked(sys_prompt, task_instruction, turns):
            fmt_msgs = _harnesses_mod.format_summarizer_messages(sys_prompt, task_instruction, turns)
            _require(
                sys_prompt == FROZEN_SUMMARIZER_PROMPT
                and task_instruction == EXPECTED_TASK_INSTRUCTION
                and type(fmt_msgs) is tuple
                and len(fmt_msgs) >= 2
                and fmt_msgs[0] == ("system", FROZEN_SUMMARIZER_PROMPT)
                and fmt_msgs[1] == EXPECTED_SUM_TASK_MSG,
                f"Outgoing C3 summarizer protected prefix drifted at runtime (got {fmt_msgs[:2]!r})",
            )
            return base_fn(sys_prompt, task_instruction, turns)

        return _checked

    summ_map = {
        h.name: _make_checked_mock_summarizer(make_mock_test_summarizer(tok))
        for h in roster
        if h.strategy == "working_memory"
    }

    checked_llm_dispatch_calls = [0]

    def det_policy(ids, prompt, seed):
        _require(
            type(prompt) is str and prompt.startswith(EXPECTED_RENDERED_POLICY_PREFIX),
            "Main policy rendered prompt arriving at LLM client drifted from frozen system prompt",
        )
        _require(
            _is_strict_int_tuple(ids)
            and len(ids) >= len(EXPECTED_RENDERED_POLICY_PREFIX_IDS)
            and ids[: len(EXPECTED_RENDERED_POLICY_PREFIX_IDS)] == EXPECTED_RENDERED_POLICY_PREFIX_IDS,
            "Main policy token_ids arriving at LLM client drifted from frozen system prompt",
        )
        checked_llm_dispatch_calls[0] += 1
        step_markers = prompt.count("STEP_DONE_")
        if step_markers < 13 and "[OBSERVATION_MASKED" not in prompt and "[WORKING_MEMORY_SUMMARY]" not in prompt:
            # ~1,360 mock tokens per turn: C2 masks after turn 6, C1 slides after turn 12,
            # and C3 hits its 8,192-token compaction trigger (16,384-token input cap) well before turn 13!
            return f"Step {step_markers + 1}", f"print('STEP_DONE_{step_markers + 1} ' + 'w ' * 1350)"
        return "Done", f"api_set('status', 'done:{dev_tasks[0].task_id}')"

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        ind = run_independent_full_task(
            pool, dev_tasks[0], roster, tok, MockDeterministicLLM(det_policy),
            summarizers=summ_map, experiment_prefix="dry_ind",
        )
        frk = run_forked_full_task(
            pool, dev_tasks[0], roster, tok, MockDeterministicLLM(det_policy),
            summarizers=summ_map, experiment_prefix="dry_frk",
        )
        eq = verify_fork_equivalence(ind, frk, expected_roster=roster)
        _require(eq.verdict == "equivalent" and eq.equivalent is True, f"Fork equivalence failed: {eq}")
        _require(set(ind.traces.keys()) == {h.name for h in roster}, "Missing harness trace(s)")
        total_replays = sum(t.fork_replay_verified for t in frk.traces.values())
        _require(any(t.fork_step is not None for t in frk.traces.values()), "Expected genuine post-divergence fork")
        _require(total_replays >= 1 and frk.total_summarizer_calls >= 1, "Expected verified replay & C3 compaction")
        # Explicitly verify EVERY named strategy (C1, C2, AND C3) activated and diverged from C0!
        c0_h = frk.traces["C0_full_history"].prompt_token_hashes
        c1_h = frk.traces["C1_sliding_window"].prompt_token_hashes
        c2_h = frk.traces["C2_observation_masking"].prompt_token_hashes
        c3_h = frk.traces["C3_working_memory"].prompt_token_hashes
        _require(c1_h != c0_h, "C1_sliding_window did not diverge from C0_full_history")
        _require(c2_h != c0_h, "C2_observation_masking did not activate/diverge from C0_full_history")
        _require(c2_h != c1_h, "C2_observation_masking matched C1_sliding_window instead of masking observations")
        _require(
            c3_h != c0_h
            and frk.traces["C3_working_memory"].summarizer_calls >= 1
            and checked_sum_render_calls[0] >= ind.total_summarizer_calls + frk.total_summarizer_calls
            and checked_policy_render_calls[0] >= ind.total_llm_calls + frk.total_llm_calls
            and checked_llm_dispatch_calls[0] == ind.total_llm_calls + frk.total_llm_calls,
            "C3_working_memory did not activate compaction/diverge from C0_full_history or bypassed post-render verification",
        )
        _require(
            all(
                frk.traces[nm].fork_step is not None and frk.traces[nm].fork_replay_verified >= 1
                for nm in ("C1_sliding_window", "C2_observation_masking", "C3_working_memory")
            ),
            "Expected C1, C2, and C3 to each fork and verify prefix replay",
        )
        print(
            f"[M3/M4/M5] All 4 strategies (C0..C3) diverging fork equivalence: verdict={eq.verdict}, "
            f"llm_calls_saved={eq.llm_calls_saved}, verified_replays={total_replays}, "
            f"c3_summarizer_calls={frk.total_summarizer_calls}"
        )

    # 3. M6 fit strictly on dev (57 tasks, 19 intact families)
    dev_fids = [t.family_id for t in dev_tasks]
    tm = fit_transition_model_from_dev(dev_cheap, dev_full, prior_strength=0.5, dev_family_ids=dev_fids)
    cm_cold = ServingCostModel(
        p1_proxy_ms_per_task=300.0, cold_task_setup_ms=14000.0, private_reset_ms=200.0,
        marginal_cell_ms=1200.0, wave_barrier_ms=100.0, fork_discount_factor=0.95,
        expected_post_p1_residency=0.0,
    )
    cm_warm = ServingCostModel(
        p1_proxy_ms_per_task=300.0, cold_task_setup_ms=14000.0, private_reset_ms=200.0,
        marginal_cell_ms=1200.0, wave_barrier_ms=100.0, fork_discount_factor=0.95,
        expected_post_p1_residency=0.95,
    )
    model_cold = ProspectiveSelectorModel(tm, cm_cold)
    model_warm = ProspectiveSelectorModel(tm, cm_warm)

    # 4. M7 sealed blinded runner on 8 disjoint synthetic test_normal cohorts (4 cold + 4 warm)
    test_tasks = make_synthetic_appworld_split("test_normal")
    cohorts = partition_families_into_cohorts(test_tasks, n_cohorts=8, seed=2027)
    _require(len(cohorts) == 8, f"Expected 8 cohorts, got {len(cohorts)}")

    cohort_ids: list[str] = []
    cohort_fams: dict[str, list[str]] = {}
    cohort_strata: dict[str, str] = {}
    prosp_costs: dict[str, float] = {}
    naive_costs: dict[str, float] = {}
    row_costs: dict[str, float] = {}
    atom_costs: dict[str, float] = {}
    full_costs: dict[str, float] = {}
    sealed_records = []

    dev_screen_synth_sha = hashlib.sha256(b"synthetic_not_real_dev_screen").hexdigest()
    synth_auth_cold = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256=dev_screen_synth_sha,
        harness_roster_sha256=roster_sha,
        selector_model_sha256=model_cold.model_fingerprint_sha256,
    )
    synth_auth_warm = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256=dev_screen_synth_sha,
        harness_roster_sha256=roster_sha,
        selector_model_sha256=model_warm.model_fingerprint_sha256,
    )

    for idx, coh_tasks in enumerate(cohorts):
        cid = f"tn_cohort_{idx:02d}"
        cohort_ids.append(cid)
        cohort_fams[cid] = sorted({t.family_id for t in coh_tasks})
        is_cold = idx < 4
        cohort_strata[cid] = "cold" if is_cold else "warm"
        res = 0.0 if is_cold else 0.95
        cm_cur = cm_cold if is_cold else cm_warm
        model_cur = model_cold if is_cold else model_warm
        auth_cur = synth_auth_cold if is_cold else synth_auth_warm
        c_ch, c_fu = _synth_matrix_pair(len(coh_tasks), seed_offset=idx * 3)
        be = SimulatedServingBackend(c_ch, c_fu, cm_cur, initial_residency=res, post_p1_residency=res)

        rec_p = run_sealed_cohort_policy(
            cid, coh_tasks, 4, tr, "A_same_oracle_deterministic", "prospective",
            be, model=model_cur, harness_roster_sha256=roster_sha,
            blind_release_mode=True, evaluate_reference=False, release_authorization=auth_cur,
            n_stage0_outer=6, n_stage0_inner_eval=2, n_stage1_mc=6,
            audit_seed_provider=lambda _c, k=idx: 1000 + k,
        )
        _require(rec_p.is_protected_test is True, "Expected protected test flag")
        _require(rec_p.winner_cohort_tgc is None, "Expected withheld TGC under blind release")
        _require(verify_record_route_commit(rec_p) is True, "In-memory route commit failed")
        sealed_records.append(rec_p)

        rec_r = run_sealed_cohort_policy(
            cid, coh_tasks, 4, tr, "A_same_oracle_deterministic", "fixed_lazy_row",
            be, harness_roster_sha256=roster_sha, blind_release_mode=True, evaluate_reference=False,
            release_authorization=auth_cur, audit_seed_provider=lambda _c, k=idx: 1000 + k,
        )
        rec_a = run_sealed_cohort_policy(
            cid, coh_tasks, 4, tr, "A_same_oracle_deterministic", "fixed_atomic_cell",
            be, harness_roster_sha256=roster_sha, blind_release_mode=True, evaluate_reference=False,
            release_authorization=auth_cur, audit_seed_provider=lambda _c, k=idx: 1000 + k,
        )
        rec_f = run_sealed_cohort_policy(
            cid, coh_tasks, 4, tr, "A_same_oracle_deterministic", "fixed_full_no_proxy",
            be, harness_roster_sha256=roster_sha, blind_release_mode=True, evaluate_reference=False,
            release_authorization=auth_cur,
        )
        _, d_naive = compare_stage1_selectors_paired(
            c_ch, tr, model_cur, post_p1_residency=res, sunk_p1_ms=rec_r.p1_reported_ms,
            n_mc=6, selector_seed=9002, family_ids=[t.family_id for t in coh_tasks],
        )
        naive_map = {
            "lazy_row": rec_r.total_critical_path_ms,
            "atomic_cell": rec_a.total_critical_path_ms,
            "complete_full": rec_r.p1_reported_ms + rec_f.total_critical_path_ms,
        }
        prosp_costs[cid] = rec_p.total_critical_path_ms
        naive_costs[cid] = naive_map[d_naive.action]
        row_costs[cid] = rec_r.total_critical_path_ms
        atom_costs[cid] = rec_a.total_critical_path_ms
        full_costs[cid] = rec_f.total_critical_path_ms

    with tempfile.TemporaryDirectory() as td:
        ledger_path = pathlib.Path(td) / "sealed_dry_ledger.jsonl"
        n_written = write_sealed_ledger_jsonl(ledger_path, sealed_records)
        raw_txt = ledger_path.read_text(encoding="utf-8")
        _require(n_written == 8, f"Expected 8 written records, got {n_written}")
        for t in test_tasks:
            _require(t.task_id not in raw_txt, f"Protected task_id {t.task_id} leaked into ledger!")
        read_cohort_ids: list[str] = []
        for line in raw_txt.splitlines():
            if not line.strip():
                continue
            parsed = json.loads(line)
            _require(parsed["timing_provenance"] == "simulated_model", "Wrong timing provenance")
            _require(verify_serialized_record_route_commit(parsed) is True, "Serialized route commit failed")
            read_cohort_ids.append(parsed["cohort_id"])
        planned_ids = [f"tn_cohort_{idx:02d}" for idx in range(8)]
        _require(
            cohort_ids == planned_ids and [rec.cohort_id for rec in sealed_records] == planned_ids,
            f"Emitted sealed cohort_ids mismatch planned IDs: emitted={[rec.cohort_id for rec in sealed_records]} vs planned={planned_ids}",
        )
        _require(
            len(read_cohort_ids) == 8 and read_cohort_ids == planned_ids,
            f"Sealed ledger round-trip mismatch: read {len(read_cohort_ids)} records ({read_cohort_ids}) vs planned 8 ({planned_ids})",
        )

    # Same-matrix residency intervention check on dev subset
    dev_be = SimulatedServingBackend(dev_cheap[:48], dev_full[:48], cm_cold, initial_residency=0.0, post_p1_residency=0.0)
    res_int = run_same_matrix_residency_intervention(
        "dev_res_dry", dev_tasks[:48], 4, tr, "fixed_atomic_cell", dev_be,
        harness_roster_sha256=roster_sha, warm_residency=0.95, cold_residency=0.0,
        audit_seed=4242, order_seed=11, evaluate_reference=True,
    )
    _require(res_int.invariance_scope == "full_oracle_matrix", f"Unexpected scope {res_int.invariance_scope}")
    _require(
        res_int.full_matrix_invariance_verified is True and res_int.warm_to_cold_delta_ms is not None,
        f"Residency invariance failed: {res_int.invariance_failures}",
    )
    print(
        f"[M6/M7] 8 blinded test_normal cohorts written & round-trip verified (0 task IDs leaked); "
        f"same-matrix invariance={res_int.full_matrix_invariance_verified} (delta={res_int.warm_to_cold_delta_ms:.1f} ms simulated)"
    )

    # 5. M8 analysis & provenance-bound confirmatory gate (MUST HOLD simulated evidence at Row 1!)
    weights = {c: 1.0 / len(cohort_ids) for c in cohort_ids}
    locked_menu = {
        "fixed_lazy_row": row_costs,
        "fixed_atomic_cell": atom_costs,
        "fixed_full_no_proxy": full_costs,
    }
    bf = evaluate_policy_vs_best_fixed(
        cohort_ids, prosp_costs, locked_menu, weights,
        cohort_family_ids=cohort_fams, cohort_strata=cohort_strata,
        regime="A_same_oracle_deterministic", timing_provenance="simulated_model",
        n_bootstrap=1000, seed=202701,
    )
    h_res = evaluate_hypothesis_H_from_menu(
        cohort_ids, prosp_costs, naive_costs, locked_menu, weights,
        cohort_family_ids=cohort_fams, cohort_strata=cohort_strata,
        timing_provenance="simulated_model", n_bootstrap=1000, seed=202703,
    )
    cold_cids = cohort_ids[:4]
    warm_cids = cohort_ids[4:]
    # Honestly tag simulated data as constructed_stress (NEVER native_regime_a!)
    x_res = evaluate_hypothesis_X(
        evidence_kind="constructed_stress",
        row_wins_cohort_ids=cold_cids,
        row_wins_lazy_row_costs={c: row_costs[c] for c in cold_cids},
        row_wins_atomic_cell_costs={c: atom_costs[c] for c in cold_cids},
        row_wins_weights={c: 0.25 for c in cold_cids},
        row_wins_family_ids={c: cohort_fams[c] for c in cold_cids},
        atom_wins_cohort_ids=warm_cids,
        atom_wins_lazy_row_costs={c: row_costs[c] for c in warm_cids},
        atom_wins_atomic_cell_costs={c: atom_costs[c] for c in warm_cids},
        atom_wins_weights={c: 0.25 for c in warm_cids},
        atom_wins_family_ids={c: cohort_fams[c] for c in warm_cids},
        timing_provenance="simulated_model",
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("constructed_stress", cold_cids, warm_cids),
        n_bootstrap=1000,
        seed=202704,
    )
    u_match = check_regime_b_utility_noninferiority(
        cohort_ids,
        {c: 0.76 for c in cohort_ids},
        {c: 0.76 for c in cohort_ids},
        weights,
        cohort_family_ids=cohort_fams,
        cohort_strata=cohort_strata,
        regime="A_same_oracle_deterministic",
        timing_provenance="simulated_model",
        n_bootstrap=1000,
        seed=202702,
    )
    conf_decision = evaluate_confirmatory_preregistered_decision(
        ConfirmatoryStudyBundle(
            regime_b_best_fixed=bf,
            regime_b_utility=u_match,
            hypothesis_H=h_res,
            hypothesis_X=x_res,
            required_fixed_menu=frozenset(locked_menu.keys()),
            dev_screen_manifest_sha256=hashlib.sha256(b"synthetic_not_real_dev_screen").hexdigest(),
            integrity_invariance_passed=(eq.equivalent and res_int.full_matrix_invariance_verified),
            dev_separation_and_proxy_passed=False,  # Real H100 dev screen has NOT run yet!
            committed_regime_b_margin=0.01,
        )
    )
    _require(conf_decision.precedence_row == 1, f"Expected Row 1 hold, got Row {conf_decision.precedence_row}")
    _require(conf_decision.authorize_gpu_expansion is False, "Simulated run must NEVER authorize GPU expansion")
    _require(conf_decision.is_confirmatory_eligible is False, "Simulated run must NEVER be confirmatory eligible")

    print(
        f"[M8] Synthetic Stratified Ratio vs Best-Fixed ({bf.best_fixed_arm}): "
        f"{bf.point_ratio:.3f} (approx 95% simultaneous CI [{bf.ci_low:.3f}, {bf.ci_high:.3f}])"
    )
    print(f"[M8] Confirmatory Gate -> Row {conf_decision.precedence_row} ({conf_decision.outcome}); "
          f"authorize_gpu_expansion={conf_decision.authorize_gpu_expansion}")
    print("SYNTHETIC SMOKE TEST PASSED (non-authorizing; real H100 & AppWorld measurements pending).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
