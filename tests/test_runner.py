from dataclasses import dataclass, replace
from fractions import Fraction as Fr
import json
import pytest

from gateaudit.appworld_pool import make_synthetic_appworld_split, partition_families_into_cohorts
from gateaudit.harnesses import compute_harness_roster_sha256, make_default_full_harnesses
from gateaudit.runner import (
    BackendCapabilityError,
    CacheResidencySnapshot,
    FullExecutionReceipt,
    ProtectedSplitComplianceError,
    RegimeBConfig,
    SealedCohortRecord,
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
    fit_transition_model_from_dev,
)


ROSTER_SHA = compute_harness_roster_sha256(make_default_full_harnesses())
ALT_ROSTER_SHA = compute_harness_roster_sha256(make_default_full_harnesses(max_steps=30))


def _make_clean_pair(N: int):
    rates = [0.76, 0.48, 0.42, 0.36]
    ch = [[1 if ((i * 37 + c * 11) % N) < round(rates[c] * N) else 0 for c in range(4)] for i in range(N)]
    return ch, [r[:] for r in ch]


def test_m7_1_sealed_export_boundary_opaque_alias_blind_release_and_subclass_rejection(tmp_path):
    test_tasks = make_synthetic_appworld_split("test_normal")
    cohorts = partition_families_into_cohorts(test_tasks, n_cohorts=8, seed=42)
    c0 = cohorts[0]  # 21 tasks / 7 intact families
    assert all(t.is_protected_test for t in c0)

    dev_ch, dev_fu = _make_clean_pair(57)
    tm = fit_transition_model_from_dev(dev_ch, dev_fu, prior_strength=0.5)
    cm = ServingCostModel(
        p1_proxy_ms_per_task=400.0, cold_task_setup_ms=4000.0, private_reset_ms=200.0,
        marginal_cell_ms=2500.0, wave_barrier_ms=100.0, fork_discount_factor=0.95,
        expected_post_p1_residency=0.5,
    )
    model = ProspectiveSelectorModel(tm, cm)
    c_ch, c_fu = _make_clean_pair(len(c0))
    backend = SimulatedServingBackend(c_ch, c_fu, cm, initial_residency=0, post_p1_residency=0.5)

    # 1. Refuse trajectory export on protected test_normal BEFORE spending any compute!
    with pytest.raises(ProtectedSplitComplianceError):
        run_sealed_cohort_policy(
            "tn_c0", c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "prospective",
            backend, model=model, harness_roster_sha256=ROSTER_SHA, export_trajectories=True,
        )
    assert len(backend.logged_batches) == 0

    # 2. Refuse task_id or family_id smuggled into cohort_id!
    with pytest.raises(ProtectedSplitComplianceError):
        run_sealed_cohort_policy(
            c0[0].task_id, c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            backend, harness_roster_sha256=ROSTER_SHA,
        )

    # 3. Refuse placeholder harness_roster_sha256!
    with pytest.raises(ValueError, match="64-hex"):
        run_sealed_cohort_policy(
            "tn_c0", c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            backend, harness_roster_sha256="unspecified_roster",
        )

    # 4. Refuse protected test_normal EXECUTION ITSELF without Phase2ReleaseAuthorization (0 backend compute spent!),
    # AND refuse immediate reference eval on protected split when blind_release_mode=True even with auth!
    from gateaudit.runner import Phase2ReleaseAuthorization

    with pytest.raises(ProtectedSplitComplianceError, match="HOLD on protected AppWorld split"):
        run_sealed_cohort_policy(
            "tn_c0", c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            backend, harness_roster_sha256=ROSTER_SHA, blind_release_mode=True, evaluate_reference=False,
        )
    assert len(backend.logged_batches) == 0

    synth_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="d" * 64,
        harness_roster_sha256=ROSTER_SHA,
        selector_model_sha256=model.model_fingerprint_sha256,
    )
    with pytest.raises(ProtectedSplitComplianceError):
        run_sealed_cohort_policy(
            "tn_c0", c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            backend, harness_roster_sha256=ROSTER_SHA, blind_release_mode=True, evaluate_reference=True,
            release_authorization=synth_auth,
        )

    # 5. Authorized blinded run succeeds, withholds reference feedback, and verifies BOTH in-memory AND after JSON round-trip!
    seen_commits = []

    def seed_provider(committed):
        seen_commits.append(committed)
        assert len(committed.route_commit_sha256) == 64
        return 55555

    rec = run_sealed_cohort_policy(
        "tn_c0", c0, 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "prospective",
        backend, model=model, harness_roster_sha256=ROSTER_SHA, audit_seed_provider=seed_provider,
        release_authorization=synth_auth,
        n_stage0_outer=6, n_stage0_inner_select=6, n_stage0_inner_eval=2, n_stage1_mc=6,
    )
    assert rec.is_protected_test is True
    assert rec.winner_cohort_tgc is None and rec.oracle_correct_vs_cohort_winner is None
    assert rec.timing_provenance == "simulated_model"
    assert rec.total_critical_path_ms == rec.p1_reported_ms + rec.execution_reported_ms
    assert rec.controller_wall_ms >= 0.0
    assert verify_record_route_commit(rec) is True

    # 6. Subclass rejection & derived is_protected_test vs split consistency!
    @dataclass(frozen=True)
    class LeakyRecord(SealedCohortRecord):
        secret_leak: str = "task_dump"

    with pytest.raises(TypeError):
        LeakyRecord(**rec.__dict__, secret_leak="oops")  # type: ignore[arg-type]

    dev_c = make_synthetic_appworld_split("dev")[:3]
    dev_be = SimulatedServingBackend([[1, 0]] * 3, [[1, 0]] * 3, cm)
    dev_rec = run_sealed_cohort_policy(
        "dev_ok", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
        dev_be, harness_roster_sha256=ROSTER_SHA,
    )
    with pytest.raises(ValueError, match="conflicts with split"):
        replace(dev_rec, is_protected_test=True)

    # 7. Bad non-scalar winner_cohort_tgc from rogue backend MUST be rejected!
    bad_tgc_be = SimulatedServingBackend([[1, 0]] * 3, [[1, 0]] * 3, cm)
    bad_tgc_be.aggregate_winner_tgc_and_exact_match = lambda tasks, tr, w: ([1, 0, 1], True)  # type: ignore[method-assign,return-value]
    with pytest.raises(ValueError):
        run_sealed_cohort_policy(
            "dev_bad_tgc", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            bad_tgc_be, harness_roster_sha256=ROSTER_SHA, evaluate_reference=True,
        )

    # 8. JSON round-trip verification (including integer 0 residency -> float 0.0 canonicalization!)
    out_file = tmp_path / "sealed.jsonl"
    assert write_sealed_ledger_jsonl(out_file, [rec]) == 1
    raw = out_file.read_text(encoding="utf-8")
    assert c0[0].task_id not in raw
    parsed = json.loads(raw.strip())
    assert parsed["cohort_id"] == "tn_c0" and parsed["final_action"] == rec.final_action
    assert verify_serialized_record_route_commit(parsed) is True


def test_m7_2_m7_3_short_p1_matrix_preflight_and_authentic_full_wave_accounting():
    dev_c = make_synthetic_appworld_split("dev")[:3]
    cm = ServingCostModel(10.0, 100.0, 0.0, 50.0, 0.0)

    class ShortP1Backend(SimulatedServingBackend):
        def __init__(self):
            super().__init__([(1, 0), (0, 1), (0, 1)], [(1, 0), (0, 1), (0, 1)], cm)
            self.begin_calls = 0
            self.p1_calls = 0

        def begin_cohort_run(self, cohort_id, tasks):
            self.begin_calls += 1
            super().begin_cohort_run(cohort_id, tasks)

        def run_p1_proxy(self, tasks):
            self.p1_calls += 1
            return ((1, 0),), 10.0, self.observe_cache("post_p1")

    short_be = ShortP1Backend()
    with pytest.raises(ValueError):
        run_sealed_cohort_policy(
            "dev_short", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
            short_be, harness_roster_sha256=ROSTER_SHA, b_cells=2,
        )

    # Preflight rejects bad delta, noncallable provider, undersized b_cells, AND bogus optional model BEFORE begin_cohort_run!
    preflight_be = ShortP1Backend()
    for kwargs in (
        {"delta": 1.5, "b_cells": 2},
        {"audit_seed_provider": "not_callable", "b_cells": 2},  # type: ignore[dict-item]
        {"b_cells": 1},
        {"model": object(), "b_cells": 2},  # type: ignore[dict-item]
    ):
        with pytest.raises(ValueError):
            run_sealed_cohort_policy(
                "dev_pre", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
                preflight_be, harness_roster_sha256=ROSTER_SHA, **kwargs,
            )
    assert preflight_be.begin_calls == 0 and preflight_be.p1_calls == 0

    # M7-3: 3 tasks x 2 candidates capped at b_cells=2 -> 3 waves of size 2
    be_full = SimulatedServingBackend([(1, 0), (0, 1), (0, 1)], [(1, 0), (0, 1), (0, 1)], cm)
    rec_full = run_sealed_cohort_policy(
        "dev_full", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
        be_full, harness_roster_sha256=ROSTER_SHA, b_cells=2, evaluate_reference=True,
    )
    assert rec_full.paid_cells == 6 and rec_full.paid_waves == 3 and rec_full.max_executed_batch == 2
    assert rec_full.globally_determined is True and rec_full.winner == 1

    # Rogue backend returning wave_sizes=(6,) OR full_census_verified=False MUST be rejected!
    class RogueWaveBackend(SimulatedServingBackend):
        def __init__(self, waves, verified):
            super().__init__([(1, 0)] * 3, [(1, 0)] * 3, cm)
            self._waves = waves
            self._ver = verified

        def run_full_forked_cohort(self, tasks, tie_ranks, b_cells):
            r = super().run_full_forked_cohort(tasks, tie_ranks, b_cells)
            return FullExecutionReceipt(
                winner=r.winner, wave_sizes=self._waves, paid_tasks=3, reported_elapsed_ms=r.reported_elapsed_ms,
                post_exec_cache=r.post_exec_cache, outcome_digest_sha256=r.outcome_digest_sha256,
                full_census_verified=self._ver, outcome_matrix=r.outcome_matrix,
            )

    with pytest.raises(ValueError):
        run_sealed_cohort_policy(
            "dev_rogue_w", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            RogueWaveBackend((6,), True), harness_roster_sha256=ROSTER_SHA, b_cells=2,
        )
    with pytest.raises(ValueError, match="full_census_verified"):
        run_sealed_cohort_policy(
            "dev_rogue_v", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            RogueWaveBackend((2, 2, 2), False), harness_roster_sha256=ROSTER_SHA, b_cells=2,
        )


def test_m7_4_m7_5_m7_6_calibrated_residency_per_run_reset_manifest_and_strict_seed():
    dev_c = make_synthetic_appworld_split("dev")[:3]
    fids = [t.family_id for t in dev_c]
    tm = fit_transition_model_from_dev([(1, 0)] * 3, [(1, 0)] * 3, dev_family_ids=fids)
    cm = ServingCostModel(
        p1_proxy_ms_per_task=25.0, cold_task_setup_ms=100.0, private_reset_ms=0.0,
        marginal_cell_ms=0.0, wave_barrier_ms=0.0, expected_post_p1_residency=0.0,
    )
    model = ProspectiveSelectorModel(tm, cm)
    be = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm, initial_residency=0.0, post_p1_residency=0.0)
    rec = run_sealed_cohort_policy(
        "dev_res0", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "prospective",
        be, model=model, harness_roster_sha256=ROSTER_SHA, b_cells=6,
        n_stage0_outer=6, n_stage0_inner_eval=2, n_stage1_mc=6,
    )
    assert rec.stage0_action == "full_forked_no_proxy"
    assert rec.predicted_post_p1_residency == 0.0
    assert rec.n_stage0_inner_select == rec.n_stage1_mc == 6

    # M7-5: Reusing simulator across two identical calls prices opens identically!
    cm2 = ServingCostModel(10.0, 100.0, 30.0, 20.0, 0.0)
    be_reuse = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm2, initial_residency=0.0, post_p1_residency=0.0)
    r1 = run_sealed_cohort_policy(
        "dev_r1", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _c: 77,
    )
    r2 = run_sealed_cohort_policy(
        "dev_r2", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _c: 77,
    )
    assert r1.execution_reported_ms == r2.execution_reported_ms and r1.execution_reported_ms > 0.0

    # M7-6: Changing task order, tie_ranks, delta, eta, b_cells, or harness_roster_sha256 changes commit hash!
    base = run_sealed_cohort_policy(
        "dev_m", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll",
        be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(3, 4),
        audit_seed_provider=lambda _c: 99,
    )
    assert verify_record_route_commit(base) is True
    variants = [
        run_sealed_cohort_policy("dev_m", list(reversed(dev_c)), 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(3, 4), audit_seed_provider=lambda _c: 99),
        run_sealed_cohort_policy("dev_m", dev_c, 2, [1, 0], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(3, 4), audit_seed_provider=lambda _c: 99),
        run_sealed_cohort_policy("dev_m", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 10), eta=Fr(3, 4), audit_seed_provider=lambda _c: 99),
        run_sealed_cohort_policy("dev_m", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(1, 2), audit_seed_provider=lambda _c: 99),
        run_sealed_cohort_policy("dev_m", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=4, delta=Fr(1, 20), eta=Fr(3, 4), audit_seed_provider=lambda _c: 99),
        run_sealed_cohort_policy("dev_m", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll", be_reuse, harness_roster_sha256=ALT_ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(3, 4), audit_seed_provider=lambda _c: 99),
    ]
    for v in variants:
        assert v.route_commit_sha256 != base.route_commit_sha256
        assert verify_record_route_commit(v) is True

    # S1-R8 M7-6 regression: Integer residency 0 on CacheResidencySnapshot round-trips identically through JSON!
    snap_int = CacheResidencySnapshot("pre_p1", 0, 0, 0, 0)  # type: ignore[arg-type]
    assert type(snap_int.estimated_task_residency) is float and snap_int.estimated_task_residency == 0.0

    for bad_seed in (True, 2.7, "17", -1):
        with pytest.raises(ValueError):
            run_sealed_cohort_policy(
                "dev_s", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll",
                be_reuse, harness_roster_sha256=ROSTER_SHA, b_cells=2,
                audit_seed_provider=lambda _c, s=bad_seed: s,  # type: ignore[misc,return-value]
            )


def test_m7_7_m7_8_residency_intervention_full_matrix_vs_observed_path_and_regime_b():
    dev_tasks = make_synthetic_appworld_split("dev")
    cohort = dev_tasks[:48]
    ch, fu = _make_clean_pair(48)
    cm = ServingCostModel(
        p1_proxy_ms_per_task=300.0, cold_task_setup_ms=15000.0, private_reset_ms=200.0,
        marginal_cell_ms=1000.0, wave_barrier_ms=100.0,
    )
    backend = SimulatedServingBackend(ch, fu, cm, initial_residency=0.0, post_p1_residency=0.0)

    res_row = run_same_matrix_residency_intervention(
        "dev_res", cohort, 4, [3, 0, 1, 2], "fixed_lazy_row", backend,
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0,
        audit_seed=4242, order_seed=11, evaluate_reference=True,
    )
    res_atm = run_same_matrix_residency_intervention(
        "dev_res", cohort, 4, [3, 0, 1, 2], "fixed_atomic_cell", backend,
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0,
        audit_seed=4242, order_seed=11, evaluate_reference=True,
    )
    assert res_row.invariance_scope == "full_oracle_matrix" and res_row.full_matrix_invariance_verified is True
    assert res_atm.invariance_scope == "full_oracle_matrix" and res_atm.full_matrix_invariance_verified is True
    assert res_atm.warm_record.total_critical_path_ms < res_row.warm_record.total_critical_path_ms
    assert res_row.cold_record.total_critical_path_ms < res_atm.cold_record.total_critical_path_ms

    # Equal treatments rejected
    with pytest.raises(ValueError):
        run_same_matrix_residency_intervention(
            "dev_eq", cohort[:3], 4, [3, 0, 1, 2], "fixed_lazy_row", backend,
            harness_roster_sha256=ROSTER_SHA, warm_residency=0.5, cold_residency=0.5,
        )

    # S1-R8 M7-7 Witness 1: Unqueried losing-bit flip on a 3-row lazy audit MUST fail full-matrix invariance!
    class UnqueriedFlipBackend(SimulatedServingBackend):
        def apply_residency_treatment(self, target_residency, lock_post_p1_residency=True):
            snap, tok = super().apply_residency_treatment(target_residency, lock_post_p1_residency)
            # Flip ONLY row 2's losing candidate bit (1->0) between warm & cold!
            self._full = ((1, 0), (1, 0), (1, 1)) if target_residency > 0.5 else ((1, 0), (1, 0), (1, 0))
            return snap, tok

    flip_be = UnqueriedFlipBackend([(1, 0), (1, 0), (1, 0)], [(1, 0), (1, 0), (1, 1)], cm)
    res_flip = run_same_matrix_residency_intervention(
        "dev_flip", cohort[:3], 2, [0, 1], "fixed_lazy_row", flip_be,
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0,
        b_cells=2, audit_seed=42, evaluate_reference=True,
    )
    assert res_flip.full_matrix_invariance_verified is False
    assert res_flip.invariance_verified is False
    assert res_flip.warm_to_cold_delta_ms is None

    # S1-R8 M7-7 Witness 2: Backend without oracle_matrix_commitment_sha256 is explicitly scoped as observed_path_only!
    class NoOracleCommitBackend(SimulatedServingBackend):
        def oracle_matrix_commitment_sha256(self, tasks):
            return None

    no_oc_be = NoOracleCommitBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    res_obs = run_same_matrix_residency_intervention(
        "dev_obs", cohort[:3], 2, [0, 1], "fixed_lazy_row", no_oc_be,
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_obs.invariance_scope == "observed_path_only"
    assert res_obs.observed_path_invariance_verified is True
    assert res_obs.full_matrix_invariance_verified is False
    assert res_obs.invariance_verified is False

    # S1-R8 M7-7 Witness 3: Backend that mutates/clears its batch list in-place does NOT erase outcome digest!
    class MutatingBatchBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            out, ms = super().execute_cell_batch(tasks, list(batch))
            batch.clear()  # Mutate caller's list!
            return out, ms

    mut_be = MutatingBatchBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    rec_mut = run_sealed_cohort_policy(
        "dev_mutb", cohort[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        mut_be, harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _c: 11,
    )
    ref_be = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    rec_ref = run_sealed_cohort_policy(
        "dev_mutb", cohort[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        ref_be, harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _c: 11,
    )
    assert rec_mut.outcome_digest_sha256 == rec_ref.outcome_digest_sha256

    # M7-8: Fail-closed Regime B capability + locked margin <= 0.01 + 64-hex manifest!
    with pytest.raises(BackendCapabilityError):
        run_sealed_cohort_policy(
            "dev_b_fail", cohort[:3], 2, [0, 1], "B_deployment_normal", "fixed_full_no_proxy",
            SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA,
        )
    with pytest.raises(ValueError, match="0.01"):
        RegimeBConfig(utility_noninferiority_margin=0.05, serving_engine_manifest_sha256="b" * 64)
    with pytest.raises(ValueError, match="64-hex"):
        RegimeBConfig(utility_noninferiority_margin=0.01, serving_engine_manifest_sha256="not_a_sha")

    be_b = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm, allow_simulated_regime_b=True)
    rec_b = run_sealed_cohort_policy(
        "dev_b_ok", cohort[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy", be_b,
        harness_roster_sha256=ROSTER_SHA,
    )
    assert rec_b.regime == "A_same_oracle_deterministic"
    rec_b = run_sealed_cohort_policy(
        "dev_b_ok", cohort[:3], 2, [0, 1], "B_deployment_normal", "fixed_full_no_proxy", be_b,
        harness_roster_sha256=ROSTER_SHA,
        regime_b_config=RegimeBConfig(utility_noninferiority_margin=0.01, serving_engine_manifest_sha256="b" * 64),
    )
    assert rec_b.regime == "B_deployment_normal" and rec_b.regime_b_manifest_sha256 is not None
    assert verify_record_route_commit(rec_b) is True


def test_s1_r9_runner_entropy_protected_challenge_phase2_auth_hex_and_full_census_check():
    """
    S1-R9 M7 regressions:
      1. Production run without audit_seed_provider uses os_system_random_per_draw even at delta=1e-12.
      2. split=='test_challenge' rejected immediately before spending compute.
      3. test_normal evaluate_reference=True requires BOTH blind_release_mode=False AND Phase2ReleaseAuthorization.
      4. Non-hex 64-char outcome_digest_sha256 rejected strictly.
      5. Full-census run contradicting evaluate_reference raises ValueError.
      6. Mid-run mutation of backend_revision cannot break verify_record_route_commit.
    """
    from gateaudit.runner import Phase2ReleaseAuthorization

    cm = ServingCostModel(10.0, 100.0, 0.0, 50.0, 0.0)
    dev_c = make_synthetic_appworld_split("dev")[:6]
    ch6 = [(1, 0)] * 6
    be_prod = SimulatedServingBackend(ch6, ch6, cm)

    # 1. Production run without audit_seed_provider -> os_system_random_per_draw at delta=1e-12
    rec_prod = run_sealed_cohort_policy(
        "dev_prod", dev_c, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        be_prod, harness_roster_sha256=ROSTER_SHA, delta=Fr(1, 10**12), b_cells=2,
    )
    assert rec_prod.audit_seed_source == "os_system_random_per_draw"
    assert rec_prod.winner == 0 and verify_record_route_commit(rec_prod) is True

    # 2. test_challenge strictly rejected BEFORE spending compute!
    chal = make_synthetic_appworld_split("test_challenge")[:3]
    be_chal = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    with pytest.raises(ProtectedSplitComplianceError, match="test_challenge"):
        run_sealed_cohort_policy(
            "tc_0", chal, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            be_chal, harness_roster_sha256=ROSTER_SHA,
        )
    assert len(be_chal.logged_batches) == 0

    # 3. test_normal evaluate_reference=True requires explicit Phase2ReleaseAuthorization!
    tn = make_synthetic_appworld_split("test_normal")[:3]
    be_tn = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    with pytest.raises(ProtectedSplitComplianceError, match="Phase2ReleaseAuthorization"):
        run_sealed_cohort_policy(
            "tn_no_auth", tn, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            be_tn, harness_roster_sha256=ROSTER_SHA, blind_release_mode=False, evaluate_reference=True,
        )
    auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="c" * 64,
        harness_roster_sha256=ROSTER_SHA,
        selector_model_sha256="e" * 64,
    )
    rec_tn_auth = run_sealed_cohort_policy(
        "tn_auth_ok", tn, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
        be_tn, harness_roster_sha256=ROSTER_SHA, blind_release_mode=False, evaluate_reference=True,
        release_authorization=auth,
    )
    assert rec_tn_auth.winner_cohort_tgc == 1.0 and rec_tn_auth.oracle_correct_vs_cohort_winner is True

    # S1-R11/R12 M7 regressions: authorization bound to wrong roster, tampered manifest_sha256,
    # OR unknown extra manifest keys (e.g. run_label) MUST fail closed!
    with pytest.raises(ProtectedSplitComplianceError, match="harness_roster_sha256"):
        run_sealed_cohort_policy(
            "tn_wrong_r", tn, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            be_tn, harness_roster_sha256=ALT_ROSTER_SHA, blind_release_mode=True, release_authorization=auth,
        )
    with pytest.raises(ProtectedSplitComplianceError, match="manifest_sha256 mismatch"):
        Phase2ReleaseAuthorization(
            approved_split="test_normal", phase1_dev_gate_passed=True, export_trajectories=False,
            dev_screen_manifest_sha256="c" * 64, harness_roster_sha256=ROSTER_SHA,
            selector_model_sha256="e" * 64, manifest_sha256="f" * 64,
        )
    import hashlib
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as td_m:
        mp = pathlib.Path(td_m) / "manifest_extra.json"
        m_dict = auth.to_manifest_dict()
        mp.write_text(json.dumps(m_dict), encoding="utf-8")
        assert Phase2ReleaseAuthorization.from_manifest_json(mp) == auth
        m_extra = dict(m_dict, run_label="extra_unhashed")
        mp.write_text(json.dumps(m_extra), encoding="utf-8")
        with pytest.raises(ProtectedSplitComplianceError, match="schema mismatch"):
            Phase2ReleaseAuthorization.from_manifest_json(mp)
        body_extra = {k: v for k, v in m_extra.items() if k != "manifest_sha256"}
        m_extra_rehash = dict(
            body_extra,
            manifest_sha256=hashlib.sha256(
                json.dumps(body_extra, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest(),
        )
        mp.write_text(json.dumps(m_extra_rehash), encoding="utf-8")
        with pytest.raises(ProtectedSplitComplianceError, match="schema mismatch"):
            Phase2ReleaseAuthorization.from_manifest_json(mp)

    # 4. Non-hex 64-char outcome_digest_sha256 rejected in FullExecutionReceipt and SealedCohortRecord!
    with pytest.raises(ValueError, match="64-hex"):
        FullExecutionReceipt(
            winner=0, wave_sizes=(2, 2, 2), paid_tasks=3, reported_elapsed_ms=10.0,
            post_exec_cache=CacheResidencySnapshot("post_exec", 0.0, 0, 3, 3),
            outcome_digest_sha256="g" * 64, full_census_verified=True,
        )
    with pytest.raises(ValueError, match="64-hex"):
        replace(rec_prod, outcome_digest_sha256="z" * 64)

    # 5. Full-census winner contradicting reference check MUST fail loudly!
    class LyingWinnerBackend(SimulatedServingBackend):
        def run_full_forked_cohort(self, tasks, tie_ranks, b_cells):
            r = super().run_full_forked_cohort(tasks, tie_ranks, b_cells)
            return replace(r, winner=1 - r.winner)

    with pytest.raises(ValueError, match="contradicts the reference oracle"):
        run_sealed_cohort_policy(
            "dev_lying", dev_c[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            LyingWinnerBackend([(1, 0)] * 3, [(1, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA,
            evaluate_reference=True,
        )

    # 6. Mid-run mutation of backend_revision cannot break frozen commit consistency!
    class MutatingRevBackend(SimulatedServingBackend):
        def __init__(self):
            super().__init__([(1, 0)] * 3, [(1, 0)] * 3, cm, backend_revision="rev_initial")

        def run_full_forked_cohort(self, tasks, tie_ranks, b_cells):
            self.backend_revision = "rev_mutated_midrun"
            return super().run_full_forked_cohort(tasks, tie_ranks, b_cells)

    rec_mut_rev = run_sealed_cohort_policy(
        "dev_mrev", dev_c[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
        MutatingRevBackend(), harness_roster_sha256=ROSTER_SHA,
    )
    assert rec_mut_rev.backend_revision == "rev_initial"
    assert verify_record_route_commit(rec_mut_rev) is True

    # 7. S1-R10/R11 M7 regressions: trailing-newline hex rejected, cold-side extra retry FAILS invariance,
    #    general census contradiction rejected, mixed provenance/revision fails, contradictory oracle fails
    #    even with require_full_matrix_commitment=False, Fr(1,3) residency seals cleanly, and JSON false rejected!
    with pytest.raises(ProtectedSplitComplianceError, match="64-hex"):
        Phase2ReleaseAuthorization(
            approved_split="test_normal", phase1_dev_gate_passed=True, export_trajectories=False,
            dev_screen_manifest_sha256="a" * 64, harness_roster_sha256=ROSTER_SHA,
            selector_model_sha256="e" * 64, manifest_sha256=("a" * 64) + "\n",
        )
    with pytest.raises(ValueError, match="64-hex"):
        RegimeBConfig(utility_noninferiority_margin=0.01, serving_engine_manifest_sha256=("b" * 64) + "\n")

    # Lazy-Row full census contradicting reference MUST raise ValueError!
    class LyingRefLazyBackend(SimulatedServingBackend):
        def aggregate_winner_tgc_and_exact_match(self, tasks, tie_ranks, winner):
            return 0.0, False

    with pytest.raises(ValueError, match="contradicts the reference oracle"):
        run_sealed_cohort_policy(
            "dev_lazy_lie", dev_c[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
            LyingRefLazyBackend([(0, 0)] * 3, [(0, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA,
            b_cells=2, evaluate_reference=True,
        )

    # Mixed warm simulated_model/rev1 vs cold measured_wall/rev2 intervention MUST fail invariance!
    class MixedClockBackend(SimulatedServingBackend):
        def apply_residency_treatment(self, target_residency, lock_post_p1_residency=True):
            snap, tok = super().apply_residency_treatment(target_residency, lock_post_p1_residency)
            if target_residency > 0.5:
                self.timing_provenance = "simulated_model"
                self.backend_revision = "rev1"
            else:
                self.timing_provenance = "measured_wall"
                self.backend_revision = "rev2"
            return snap, tok

        def run_p1_proxy(self, tasks):
            mat, ms, snap = super().run_p1_proxy(tasks)
            return mat, (0.0 if self.timing_provenance == "measured_wall" else ms), snap

        def execute_cell_batch(self, tasks, batch):
            out, ms = super().execute_cell_batch(tasks, batch)
            return out, (0.0 if self.timing_provenance == "measured_wall" else ms)

    res_mix = run_same_matrix_residency_intervention(
        "dev_mixclk", dev_c[:3], 2, [0, 1], "fixed_lazy_row",
        MixedClockBackend([(1, 0)] * 3, [(1, 0)] * 3, cm, harness_roster_sha256=ROSTER_SHA),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_mix.invariance_verified is False and res_mix.warm_to_cold_delta_ms is None
    assert any("timing_provenance" in f for f in res_mix.invariance_failures)

    # Known contradictory oracle commitments MUST fail even when require_full_matrix_commitment=False!
    class ContradictOracleBackend(SimulatedServingBackend):
        def oracle_matrix_commitment_sha256(self, tasks):
            return ("1" * 64) if self._residency > 0.5 else ("2" * 64)

    res_contra = run_same_matrix_residency_intervention(
        "dev_contra", dev_c[:3], 2, [0, 1], "fixed_lazy_row", ContradictOracleBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
        require_full_matrix_commitment=False,
    )
    assert res_contra.invariance_verified is False and res_contra.warm_to_cold_delta_ms is None

    # Exact Fraction expected_post_p1_residency seals cleanly & serialized verifier rejects JSON false!
    tm_fr = fit_transition_model_from_dev([(1, 0)] * 3, [(1, 0)] * 3)
    cm_fr = ServingCostModel(10.0, 100.0, 0.0, 50.0, 0.0, expected_post_p1_residency=Fr(1, 3))
    rec_fr = run_sealed_cohort_policy(
        "dev_fr_res", dev_c[:3], 2, [0, 1], "A_same_oracle_deterministic", "prospective",
        SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm_fr),
        model=ProspectiveSelectorModel(tm_fr, cm_fr), harness_roster_sha256=ROSTER_SHA,
        b_cells=2, n_stage0_outer=2, n_stage0_inner_eval=1, n_stage1_mc=2, use_family_blocks=False,
    )
    assert verify_record_route_commit(rec_fr) is True
    from gateaudit.runner import _serialize_sealed_record_allowlist
    raw_d = _serialize_sealed_record_allowlist(rec_fr)
    raw_d["pre_p1_cache"]["estimated_task_residency"] = False  # JSON bool false != 0.0!
    assert verify_serialized_record_route_commit(raw_d) is False

    class ExtraColdRetryBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            out, ms = super().execute_cell_batch(tasks, batch)
            if self._residency < 0.5:
                self.record_trace_event("cold_extra_tool_retry")
                ms += 5000.0
            return out, ms

    retry_be = ExtraColdRetryBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    res_retry = run_same_matrix_residency_intervention(
        "dev_retry", dev_c[:3], 2, [0, 1], "fixed_lazy_row", retry_be,
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_retry.invariance_verified is False
    assert res_retry.warm_to_cold_delta_ms is None
    assert any("execution_trace_digest_sha256 mismatch" in f for f in res_retry.invariance_failures)

    class ScoreOnlyBackend(SimulatedServingBackend):
        def execution_trace_digest_sha256(self, tasks):
            return None

    res_sc = run_same_matrix_residency_intervention(
        "dev_sc", dev_c[:3], 2, [0, 1], "fixed_lazy_row", ScoreOnlyBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_sc.invariance_scope == "score_only_unverified_trace"
    assert res_sc.invariance_verified is False and res_sc.warm_to_cold_delta_ms is None

    # S1-R12 M7 regressions:
    #   a) Serialized route-commit verifier rejects JSON bools for selector seeds and tie_ranks!
    for bad_field, bad_val in (
        ("selector_seed_stage0", True),
        ("selector_seed_stage1", False),
        ("tie_ranks", [False, 1]),
    ):
        raw_b = _serialize_sealed_record_allowlist(rec_fr)
        raw_b[bad_field] = bad_val
        assert verify_serialized_record_route_commit(raw_b) is False

    #   b) Contradictory globally_determined=True + oracle_correct_vs_cohort_winner=False rejected by
    #      SealedCohortRecord AND write_sealed_ledger_jsonl!
    with pytest.raises(ValueError, match="Contradictory SealedCohortRecord"):
        replace(rec_tn_auth, globally_determined=True, oracle_correct_vs_cohort_winner=False)

    #   c) RegimeBConfig rejects Fr(1, 100) + Fr(1, 10**20) exceeding exact 1/100!
    with pytest.raises(ValueError, match="utility_noninferiority_margin"):
        RegimeBConfig(
            utility_noninferiority_margin=Fr(1, 100) + Fr(1, 10**20),  # type: ignore[arg-type]
            serving_engine_manifest_sha256="a" * 64,
        )

    #   d) Incomplete cell_trace_digests_sha256 covering only 1 of 6 purchased cells MUST fail invariance!
    class PartialCellTraceBackend(SimulatedServingBackend):
        def cell_trace_digests_sha256(self, tasks):
            full_ct = super().cell_trace_digests_sha256(tasks)
            assert full_ct is not None
            return {(0, 0): full_ct[(0, 0)]}

    res_partial_ct = run_same_matrix_residency_intervention(
        "dev_partct", dev_c[:3], 2, [0, 1], "fixed_full_no_proxy",
        PartialCellTraceBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_partial_ct.invariance_verified is False
    assert res_partial_ct.full_matrix_invariance_verified is False
    assert any("incomplete cell_trace_digests_sha256 coverage" in f for f in res_partial_ct.invariance_failures)

    # S1-R13 M7 regressions:
    #   a) Mutable Mapping backend read ONCE (cannot log [1,0] rows and return winner=1!)
    from collections.abc import Mapping as _AbcMapping

    class MutatingOnSecondReadMap(_AbcMapping):
        def __init__(self, first_vals, second_vals):
            self._first = dict(first_vals)
            self._second = dict(second_vals)
            self._reads = {}

        def __getitem__(self, k):
            n = self._reads.get(k, 0)
            self._reads[k] = n + 1
            return self._first[k] if n == 0 else self._second[k]

        def __iter__(self):
            return iter(self._first)

        def __len__(self):
            return len(self._first)

    class TwoFaceBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            out, ms = super().execute_cell_batch(tasks, batch)
            flipped = {k: 1 - v for k, v in out.items()}
            return MutatingOnSecondReadMap(out, flipped), ms

    rec_2f = run_sealed_cohort_policy(
        "dev_2face", dev_c[:3], 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        TwoFaceBackend([(1, 0)] * 3, [(1, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA, b_cells=2,
    )
    assert rec_2f.winner == 0  # Scored strictly from the single-read logged snapshot!

    #   b) Full census with conflicting independent oracle_matrix_commitment_sha256 FAILS invariance!
    class WrongOracleFullBackend(SimulatedServingBackend):
        def oracle_matrix_commitment_sha256(self, tasks):
            return "9" * 64  # disagrees with actual full-census matrix digest!

    res_wo = run_same_matrix_residency_intervention(
        "dev_wo", dev_c[:3], 2, [0, 1], "fixed_full_no_proxy",
        WrongOracleFullBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=2,
    )
    assert res_wo.invariance_verified is False and res_wo.full_matrix_invariance_verified is False
    assert any("contradicts independent oracle_matrix_commitment_sha256" in f for f in res_wo.invariance_failures)

    #   c) Toggling globally_determined=False on a full-census record with oracle_correct=False rejected!
    with pytest.raises(ValueError, match="Contradictory full-census|Contradictory SealedCohortRecord"):
        replace(rec_tn_auth, globally_determined=False, oracle_correct_vs_cohort_winner=False)

    #   d) RegimeBConfig preserves exact rational margin without float64 rounding or underflow!
    m_sub = Fr(1, 100) - Fr(1, 10**40)
    m_tiny = Fr(1, 10**400)
    cfg_sub = RegimeBConfig(utility_noninferiority_margin=m_sub, serving_engine_manifest_sha256="a" * 64)
    cfg_tiny = RegimeBConfig(utility_noninferiority_margin=m_tiny, serving_engine_manifest_sha256="a" * 64)
    assert cfg_sub.utility_noninferiority_margin == m_sub and cfg_sub.utility_noninferiority_margin != Fr(1, 100)
    assert cfg_tiny.utility_noninferiority_margin == m_tiny and cfg_tiny.utility_noninferiority_margin > 0

    # S1-R14 M7 regressions:
    #   a) Lazy-Row purchasing ALL 12/12 cells (all zeros) against contradictory all-ones independent
    #      oracle commitment MUST fail invariance (suppressing timing delta) AND standalone run rejects!
    class LyingLazyFullGridBackend(SimulatedServingBackend):
        def oracle_matrix_commitment_sha256(self, tasks):
            return hashlib.sha256(
                json.dumps([[1, 1, 1, 1]] * len(tasks), separators=(",", ":")).encode("utf-8")
            ).hexdigest()

    zeros_3x4 = [[0, 0, 0, 0]] * 3
    res_lazy_full = run_same_matrix_residency_intervention(
        "dev_lazyfull", dev_c[:3], 4, [0, 1, 2, 3], "fixed_lazy_row",
        LyingLazyFullGridBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, warm_residency=0.95, cold_residency=0.0, b_cells=4,
    )
    assert res_lazy_full.warm_record.paid_cells == 12
    assert res_lazy_full.invariance_verified is False
    assert res_lazy_full.full_matrix_invariance_verified is False
    assert res_lazy_full.warm_to_cold_delta_ms is None
    assert any("contradicts independent oracle_matrix_commitment_sha256" in f for f in res_lazy_full.invariance_failures)
    with pytest.raises(ValueError, match="contradicts backend.oracle_matrix_commitment_sha256"):
        run_sealed_cohort_policy(
            "dev_standalone_contra", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic",
            "fixed_full_no_proxy", LyingLazyFullGridBackend(zeros_3x4, zeros_3x4, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4,
        )

    #   b) Impossible per-task capacity (12 cells / 4 candidates with only 1 paid_task!) rejected!
    with pytest.raises(
        ValueError,
        match="Contradictory full-grid|Impossible SealedCohortRecord|Impossible deterministic global certificate",
    ):
        replace(
            res_lazy_full.warm_record,
            paid_cells=12, paid_tasks=1, paid_waves=3, max_executed_batch=4,
        )

    # S1-R15 M7 regressions:
    #   a) Surplus backend cells (OverbuyBackend), malformed extra keys, and type-aliased keys ((bool, float))
    #      MUST all be rejected by lazy_oracle while still keeping strictly 1 value read per requested cell!
    class OverbuyBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            all_cells = [(i, c) for i in range(len(tasks)) for c in range(4)]
            return super().execute_cell_batch(tasks, all_cells)

    class AliasKeysBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            ret, ms = super().execute_cell_batch(tasks, batch)
            return {(bool(i) if i in (0, 1) else i, float(c)): v for (i, c), v in ret.items()}, ms

    with pytest.raises(ValueError, match="surplus or missing backend executions"):
        run_sealed_cohort_policy(
            "dev_overbuy", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
            OverbuyBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 120,
        )
    with pytest.raises(ValueError, match="non-plain-int-tuple key"):
        run_sealed_cohort_policy(
            "dev_alias", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
            AliasKeysBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 120,
        )

    #   b) Authorized protected test_normal intervention with blind_release_mode=True MUST withhold raw
    #      binary test labels (ordered_batch_outcomes == (), outcomes_blinded=True) while remaining verified!
    tn_tasks3 = make_synthetic_appworld_split("test_normal")[:3]
    tn_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="d" * 64, harness_roster_sha256=ROSTER_SHA, selector_model_sha256="e" * 64,
    )
    prot_iv = run_same_matrix_residency_intervention(
        "tn_blind", tn_tasks3, 4, [0, 1, 2, 3], "fixed_lazy_row",
        SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=120,
        blind_release_mode=True, release_authorization=tn_auth,
    )
    assert prot_iv.invariance_verified is True
    assert prot_iv.outcomes_blinded is True
    assert prot_iv.ordered_batch_outcomes == ()
    assert len(prot_iv.ordered_batch_coords) == prot_iv.warm_record.paid_waves

    #   c) ResidencyInterventionResult constructor MUST reject ALL 8 contradictory receipt mutations!
    from types import MappingProxyType
    clean_iv = run_same_matrix_residency_intervention(
        "dev_clean_iv", dev_c[:3], 4, [0, 1, 2, 3], "fixed_lazy_row",
        SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=120,
    )
    for bad_kw in (
        dict(invariance_verified=False),
        dict(warm_to_cold_delta_ms=float("nan")),
        dict(invariance_verified=1, observed_path_invariance_verified=1, full_matrix_invariance_verified=1),
        dict(cell_trace_digests_sha256=MappingProxyType({})),
        dict(execution_trace_digest_sha256="invalid"),
        dict(backend_trace_digest_sha256=None),
        dict(purchased_cells=(), ordered_batch_outcomes=()),
        dict(achieved_warm_residency=0.0, achieved_cold_residency=1.0),
    ):
        with pytest.raises(ValueError):
            replace(clean_iv, **bad_kw)

    # S1-R16 M7 regressions:
    #   a) Legitimate fixed_full_no_proxy residency intervention (audit_seed=None) MUST succeed cleanly!
    full_iv = run_same_matrix_residency_intervention(
        "dev_full_iv", dev_c[:3], 4, [0, 1, 2, 3], "fixed_full_no_proxy",
        SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=120,
    )
    assert full_iv.invariance_verified is True and full_iv.full_matrix_invariance_verified is True
    assert full_iv.audit_seed is None

    #   b) Protected test_normal intervention MUST withhold raw labels EVEN when blind_release_mode=False!
    prot_iv_nb = run_same_matrix_residency_intervention(
        "tn_nonblind", tn_tasks3, 4, [0, 1, 2, 3], "fixed_lazy_row",
        SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=120,
        blind_release_mode=False, release_authorization=tn_auth,
    )
    assert prot_iv_nb.invariance_verified is True and prot_iv_nb.outcomes_blinded is True
    assert prot_iv_nb.ordered_batch_outcomes == ()

    #   c) Reversing blinded ordered_batch_coords MUST fail Merkle trace-envelope verification!
    assert len(prot_iv.ordered_batch_coords) >= 2
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256"):
        replace(prot_iv, ordered_batch_coords=tuple(reversed(prot_iv.ordered_batch_coords)))

    #   d) Claimed achieved_warm/cold_residency MUST reconcile against sealed cache snapshots!
    with pytest.raises(ValueError, match="disagrees with sealed cache snapshots"):
        replace(clean_iv, achieved_warm_residency=0.51, achieved_cold_residency=0.11)

    #   e) SealedCohortRecord MUST reject max_executed_batch > b_cells AND fabricated total_critical_path_ms!
    with pytest.raises(ValueError, match="Impossible SealedCohortRecord physical counters"):
        replace(clean_iv.warm_record, paid_waves=1, max_executed_batch=clean_iv.warm_record.paid_cells)
    with pytest.raises(ValueError, match="Contradictory SealedCohortRecord simulated_model timing"):
        replace(clean_iv.warm_record, total_critical_path_ms=1.0)

    # S1-R17 M7 regressions:
    #   a) Explicit audit_seed=None MUST be accepted for fixed_full_no_proxy (still rejected for lazy arms)!
    full_iv_none = run_same_matrix_residency_intervention(
        "dev_full_iv_none", dev_c[:3], 4, [0, 1, 2, 3], "fixed_full_no_proxy",
        SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=None,
    )
    assert full_iv_none.invariance_verified is True and full_iv_none.audit_seed is None
    with pytest.raises(ValueError, match="audit_seed"):
        run_same_matrix_residency_intervention(
            "dev_lazy_none", dev_c[:3], 4, [0, 1, 2, 3], "fixed_lazy_row",
            SimulatedServingBackend(zeros_3x4, zeros_3x4, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed=None,
        )
    #   b) Tampering ONLY with a completed full-census oracle_matrix_commitment_sha256 MUST fail validation!
    forged_ora = ("0" if full_iv_none.oracle_matrix_commitment_sha256[0] != "0" else "1") * 64
    with pytest.raises(ValueError, match="oracle_matrix_commitment_sha256 disagrees"):
        replace(full_iv_none, oracle_matrix_commitment_sha256=forged_ora)

    # S1-R18 M7 regression: flipped full-census receipt winner MUST be rejected inside the sealed boundary
    # EVEN WITHOUT evaluate_reference=True and under blind_release_mode=True on protected test_normal!
    class FlippedFullReceiptBackend(SimulatedServingBackend):
        def run_full_forked_cohort(self, tasks, tie_ranks, b_cells):
            r = super().run_full_forked_cohort(tasks, tie_ranks, b_cells)
            return replace(r, winner=(r.winner + 1) % 4)

    with pytest.raises(ValueError, match="contradicts exact census winner"):
        run_sealed_cohort_policy(
            "tn_flipped_full", tn_tasks3, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            FlippedFullReceiptBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, release_authorization=tn_auth,
            blind_release_mode=True, evaluate_reference=False,
        )

    # S1-R19 M7 regressions:
    #   a) Blinded protected lazy intervention buying all N*M cells MUST reject oracle_matrix_commitment_sha256 substitution!
    forged_prot_ora = ("0" if prot_iv.oracle_matrix_commitment_sha256[0] != "0" else "1") * 64
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256"):
        replace(prot_iv, oracle_matrix_commitment_sha256=forged_prot_ora)
    #   b) Embedded warm/cold route-commit tampering MUST be caught directly in ResidencyInterventionResult.__post_init__!
    with pytest.raises(ValueError, match="route-commit verification"):
        replace(clean_iv, cold_record=replace(clean_iv.cold_record, route_commit_sha256="0" * 64))

    # S1-R20 M7 regressions:
    #   a) 3-task / 99-family cohort dimension contradiction rejected by constructor AND serialized verifier!
    with pytest.raises(ValueError, match="3 \\* n_families"):
        replace(clean_iv.warm_record, n_families=99)
    from gateaudit.runner import _serialize_sealed_record_allowlist
    raw_bad_fam = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    raw_bad_fam["n_families"] = 99
    assert verify_serialized_record_route_commit(raw_bad_fam) is False
    #   b) measured_wall record with execution_reported_ms=1_000_000 inside controller_wall_ms=0 rejected!
    with pytest.raises(ValueError, match="measured_wall timing"):
        replace(
            full_iv_none.warm_record,
            timing_provenance="measured_wall",
            execution_reported_ms=1_000_000.0,
            controller_wall_ms=0.0,
            total_critical_path_ms=0.0,
        )
    raw_bad_wall = _serialize_sealed_record_allowlist(full_iv_none.warm_record)
    raw_bad_wall["timing_provenance"] = "measured_wall"
    raw_bad_wall["execution_reported_ms"] = 1_000_000.0
    raw_bad_wall["controller_wall_ms"] = 0.0
    raw_bad_wall["total_critical_path_ms"] = 0.0
    assert verify_serialized_record_route_commit(raw_bad_wall) is False

    # S1-R21 M7 regressions:
    #   a) Regime-A full census MUST reject reference winner_cohort_tgc contradicting committed full matrix!
    class LyingUtilityFullBackend(SimulatedServingBackend):
        def aggregate_winner_tgc_and_exact_match(self, tasks, tie_ranks, winner):
            return 0.0, True

    with pytest.raises(ValueError, match="contradicts exact full-census matrix TGC"):
        run_sealed_cohort_policy(
            "dev_lie_tgc", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            LyingUtilityFullBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, evaluate_reference=True,
        )
    #   b) Serialized verifier MUST enforce complete closed ledger schema (reject omitted n_families,
    #      omitted timing block, impossible physical counters, and extra smuggled keys)!
    raw_ok = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    assert verify_serialized_record_route_commit(raw_ok) is True
    assert verify_serialized_record_route_commit({k: v for k, v in raw_ok.items() if k != "n_families"}) is False
    assert verify_serialized_record_route_commit(
        {k: v for k, v in raw_ok.items() if k not in ("stage0_wall_ms", "stage1_wall_ms", "p1_reported_ms", "execution_reported_ms", "controller_wall_ms", "total_critical_path_ms")}
    ) is False
    assert verify_serialized_record_route_commit({**raw_ok, "paid_cells": 0, "paid_waves": -100}) is False
    assert verify_serialized_record_route_commit({**raw_ok, "extra_smuggled": 1}) is False

    # S1-R22 M7 regressions:
    #   a) Zero-purchase record (with or without globally_determined=True) rejected by constructor & serializer!
    with pytest.raises(ValueError, match="Impossible zero-cell"):
        replace(
            clean_iv.warm_record, paid_cells=0, paid_tasks=0, paid_waves=0, max_executed_batch=0,
            globally_determined=True, determined_among_survivors=True, early_certificate=False,
            used_completion=False, used_statistical_elimination=False,
        )
    #   b) Pure deterministic completion without determination rejected (non-full-grid sub-census record)!
    with pytest.raises(ValueError, match="pure deterministic stopping"):
        replace(
            clean_iv.warm_record,
            paid_cells=4, paid_tasks=2, paid_waves=1, max_executed_batch=4,
            globally_determined=False, determined_among_survivors=False,
            early_certificate=False, used_completion=True, used_statistical_elimination=False,
        )
    #   c) paired_provider without audit_seed AND not_applicable on sampled lazy audit rejected!
    with pytest.raises(ValueError, match="paired_provider"):
        replace(clean_iv.warm_record, audit_seed_source="paired_provider", audit_seed=None)
    with pytest.raises(ValueError, match="not_applicable"):
        replace(clean_iv.warm_record, audit_seed_source="not_applicable", audit_seed=None)

    # S1-R23 M7 regressions: semantic field validation (even on rehashed serialized records)!
    for bad_field, bad_val in (
        ("delta_rational", "not-a-probability"),
        ("eta_rational", "2/1"),
        ("n_stage1_mc", 0),
        ("n_stage0_outer", 0),
        ("stage0_action", "invented_action"),
        ("model_fingerprint_sha256", "invented_model"),
        ("regime_b_manifest_sha256", "e" * 64),
    ):
        with pytest.raises(ValueError):
            replace(clean_iv.warm_record, **{bad_field: bad_val})
    with pytest.raises(ValueError, match="regime_b_manifest_sha256"):
        replace(clean_iv.warm_record, regime="B_deployment_normal", regime_b_manifest_sha256=None)

    # S1-R24 M7 regressions:
    #   a) Off-grid Regime-A winner_cohort_tgc (e.g. 0.12345 on N=3), unpaired reference fields, and huge ints
    #      MUST raise ValueError (never OverflowError) and return False in verify_serialized_record_route_commit!
    with pytest.raises(ValueError, match="exact k/"):
        replace(
            clean_iv.warm_record,
            winner_cohort_tgc=0.12345, oracle_correct_vs_cohort_winner=True, reference_eval_wall_ms=1.0,
        )
    with pytest.raises(ValueError, match="all-present or all-None"):
        replace(clean_iv.warm_record, winner_cohort_tgc=1.0, oracle_correct_vs_cohort_winner=None, reference_eval_wall_ms=None)
    raw_huge = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    raw_huge["execution_reported_ms"] = 10**400
    assert verify_serialized_record_route_commit(raw_huge) is False
    #   b) Invalid b_cells in run_same_matrix_residency_intervention MUST fail before touching apply_residency_treatment!
    class _SpyBackend(SimulatedServingBackend):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.touches = 0
        def apply_residency_treatment(self, *a, **kw):
            self.touches += 1
            return super().apply_residency_treatment(*a, **kw)

    spy_b = _SpyBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm)
    with pytest.raises(ValueError, match="b_cells"):
        run_same_matrix_residency_intervention(
            "dev_spy_b0", dev_c[:3], 4, [0, 1, 2, 3], "fixed_lazy_row", spy_b,
            harness_roster_sha256=ROSTER_SHA, b_cells=0,
        )
    assert spy_b.touches == 0

    # S1-R25 M7 regressions:
    #   a) Sub-ULP off-grid Regime-A TGC (0.9999999999999999), 1-of-12 impossible deterministic global cert,
    #      and huge n_tasks=10**400 OverflowError in serialized verifier MUST all fail cleanly!
    with pytest.raises(ValueError, match="exact k/"):
        replace(
            clean_iv.warm_record,
            winner_cohort_tgc=0.9999999999999999, oracle_correct_vs_cohort_winner=True, reference_eval_wall_ms=1.0,
        )
    with pytest.raises(ValueError, match="Impossible deterministic global certificate"):
        replace(
            clean_iv.warm_record,
            paid_cells=1, paid_tasks=1, paid_waves=1, max_executed_batch=1,
            globally_determined=True, determined_among_survivors=True,
            early_certificate=False, used_completion=False, used_statistical_elimination=False,
        )
    raw_big_n = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    raw_big_n["n_tasks"] = 3 * (10**400)
    raw_big_n["n_families"] = 10**400
    assert verify_serialized_record_route_commit(raw_big_n) is False
    #   b) 60-char base alias (65 chars with _warm) MUST fail BEFORE calling apply_residency_treatment!
    spy_b2 = _SpyBackend([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm)
    with pytest.raises(ValueError, match="opaque alias"):
        run_same_matrix_residency_intervention(
            "A" * 60, dev_c[:3], 4, [0, 1, 2, 3], "fixed_lazy_row", spy_b2,
            harness_roster_sha256=ROSTER_SHA, b_cells=4,
        )
    assert spy_b2.touches == 0

    # S1-R26 M7 regressions:
    #   a) Rank-0 winner with perfect TGC=1.0 cannot lose; rank>0 winner with TGC=0.0 cannot win (runtime & record)!
    be_ref_bad = SimulatedServingBackend([(1, 0)] * 6, [(1, 0)] * 6, cm)
    be_ref_bad.aggregate_winner_tgc_and_exact_match = lambda *a: (1.0, False)  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Contradictory reference evaluation"):
        run_sealed_cohort_policy(
            "dev_r26_ref", dev_c[:6], 2, [0, 1], "A_same_oracle_deterministic", "fixed_atomic_cell",
            be_ref_bad, harness_roster_sha256=ROSTER_SHA, b_cells=1, audit_seed_provider=lambda _: 19,
            evaluate_reference=True,
        )
    with pytest.raises(ValueError, match="Contradictory SealedCohortRecord reference evaluation"):
        replace(
            clean_iv.warm_record,
            winner=1, tie_ranks=(0, 1, 2, 3),
            winner_cohort_tgc=0.0, oracle_correct_vs_cohort_winner=True, reference_eval_wall_ms=1.0,
        )
    #   b) Strict JSON float fields reject Fraction on SealedCohortRecord!
    with pytest.raises(ValueError, match="strict finite nonnegative int/float"):
        replace(clean_iv.warm_record, execution_reported_ms=Fr(5, 2), total_critical_path_ms=Fr(5, 2))
    #   c) Deterministic global certificate on N=6, M=3, r=0 MUST reject paid_tasks=2 (and paid_tasks=3, paid_cells=6)!
    rec_det6 = run_sealed_cohort_policy(
        "dev_r26_det", dev_c[:6], 3, [0, 1, 2], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend([(1, 0, 0)] * 6, [(1, 0, 0)] * 6, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=3, delta=Fr(1, 10**50), audit_seed_provider=lambda _: 19,
    )
    assert rec_det6.globally_determined is True and verify_record_route_commit(rec_det6) is True
    with pytest.raises(ValueError, match="Impossible deterministic global certificate"):
        replace(rec_det6, paid_cells=6, paid_tasks=2, paid_waves=2, max_executed_batch=3)
    with pytest.raises(ValueError, match="Impossible deterministic global certificate"):
        replace(rec_det6, paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3)
    #   d) Invalid backend timing_provenance / backend_revision MUST fail BEFORE apply_residency_treatment!
    for attr_nm, attr_val in (("timing_provenance", "bogus"), ("backend_revision", "")):
        spy_meta = _SpyBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
        setattr(spy_meta, attr_nm, attr_val)
        with pytest.raises(ValueError):
            run_same_matrix_residency_intervention(
                "dev_r26_meta", dev_c[:3], 2, [0, 1], "fixed_full_no_proxy", spy_meta,
                harness_roster_sha256=ROSTER_SHA,
            )
        assert spy_meta.touches == 0

    # S1-R27 M7 regressions:
    #   a) Nested CacheResidencySnapshot Fraction(0) MUST fail serialized mapping verifier!
    raw_nested_fr = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    raw_nested_fr["pre_p1_cache"]["estimated_task_residency"] = Fr(0)
    assert verify_serialized_record_route_commit(raw_nested_fr) is False
    raw_nested_fr2 = _serialize_sealed_record_allowlist(clean_iv.warm_record)
    raw_nested_fr2["post_exec_cache"]["estimated_task_residency"] = Fr(0)
    assert verify_serialized_record_route_commit(raw_nested_fr2) is False
    #   b) Huge int warm_to_cold_delta_ms (10**1000) MUST raise ValueError (never OverflowError)!
    with pytest.raises(ValueError, match="overflows float range"):
        replace(clean_iv, warm_to_cold_delta_ms=10**1000)

    # S1-R28 M7 regressions:
    #   a) Row-poll Wave-1 floor rejects 1-cell certificate when N=9, M=3, b_cells=6 (Wave 1 buys 6 cells / 2 rows)!
    dev_9 = make_synthetic_appworld_split("dev")[:9]
    rec_rp9 = run_sealed_cohort_policy(
        "dev_r28_rp9", dev_9, 3, [0, 1, 2], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0, 1)] * 9, [(1, 0, 1)] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=6, audit_seed_provider=lambda _: 9,
    )
    with pytest.raises(ValueError, match="wave-1 floor"):
        replace(
            rec_rp9, paid_tasks=1, paid_cells=1, paid_waves=1, max_executed_batch=1,
            globally_determined=False, determined_among_survivors=False,
            early_certificate=True, used_statistical_elimination=True, used_completion=False,
        )
    #   b) Unknown / nonexistent split rejected by SealedCohortRecord & serialized verifier!
    with pytest.raises(ValueError, match="Invalid or deferred split"):
        replace(rec_rp9, split="not_a_split")

    # S1-R29 M7 regressions:
    #   a) Proxy-weighted CPPS Wave-1 floors derive from committed positive support (NOT full-universe polling),
    #      so genuine 9-task/3-family (12 positive cells < b_cells=16) and 3-task/1-family (8 positive cells/2 rows)
    #      dev screens MUST be accepted and cryptographically bind `p1_wave1_positive_units` in route_commit_sha256!
    c_9_sep = [[1, 1, 1, 1] for _ in range(9)]
    for i_sep in range(3):
        c_9_sep[i_sep][i_sep + 1] = 0
    rec_ac9 = run_sealed_cohort_policy(
        "dev_r29_ac9", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend(c_9_sep, c_9_sep, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 123,
    )
    assert rec_ac9.paid_cells == 12 and rec_ac9.paid_tasks == 9 and rec_ac9.p1_wave1_positive_units == 12
    assert verify_record_route_commit(rec_ac9) is True
    raw_ac9 = _serialize_sealed_record_allowlist(rec_ac9)
    assert verify_serialized_record_route_commit(raw_ac9) is True
    assert verify_serialized_record_route_commit({**raw_ac9, "p1_wave1_positive_units": 10}) is False
    with pytest.raises(ValueError, match="wave-1 floor"):
        replace(rec_ac9, paid_cells=10, max_executed_batch=10)

    c_3_row = ((0, 1, 1, 1), (1, 0, 0, 0), (1, 0, 0, 0))
    for arm_r29, exp_pos in (("fixed_lazy_row", 2), ("fixed_atomic_cell", 8)):
        rec_r3 = run_sealed_cohort_policy(
            f"dev_r29_{arm_r29}", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm_r29,
            SimulatedServingBackend(c_3_row, c_3_row, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 6,
        )
        assert rec_r3.paid_cells == 8 and rec_r3.paid_tasks == 2 and rec_r3.p1_wave1_positive_units == exp_pos
        assert verify_record_route_commit(rec_r3) is True
    with pytest.raises(ValueError, match="p1_wave1_positive_units"):
        replace(rec_rp9, p1_wave1_positive_units=3)

    # S1-R30 M7 regression: multi-wave non-completion row actions require paid_cells >= fw_cells + 2*(paid_tasks - fw_rows)!
    dev_57 = make_synthetic_appworld_split("dev")
    mat_57 = [(1, 0, 0, 0)] * 57
    for arm_r30 in ("fixed_lazy_row", "fixed_row_poll"):
        rec_r30 = run_sealed_cohort_policy(
            f"dev_r30_{arm_r30}", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm_r30,
            SimulatedServingBackend(mat_57, mat_57, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 1,
        )
        assert rec_r30.paid_tasks == 8 and rec_r30.paid_cells == 32 and rec_r30.used_completion is False
        with pytest.raises(ValueError, match="row floor"):
            replace(rec_r30, paid_cells=17)
        with pytest.raises(ValueError, match="row floor"):
            replace(rec_r30, paid_cells=23)
    rec_m2_r30 = run_sealed_cohort_policy(
        "dev_r30_m2", dev_c[:6], 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend([(1, 0)] * 6, [(1, 0)] * 6, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _: 17,
    )
    with pytest.raises(ValueError, match="row floor"):
        replace(rec_m2_r30, paid_cells=7, paid_tasks=4, paid_waves=4, max_executed_batch=2)

    # S1-R30 M7 closure regressions:
    #   a) Non-completion wave capacity rejects inflated paid_waves across ALL 4 purchase actions!
    dev_12 = make_synthetic_appworld_split("dev")[:12]
    mat_12 = tuple((1, 0) for _ in dev_12)
    for arm_w30 in ("fixed_row_poll", "fixed_lazy_row", "fixed_cell_poll", "fixed_atomic_cell"):
        rec_w30 = run_sealed_cohort_policy(
            f"dev_w30_{arm_w30}", dev_12, 2, [0, 1], "A_same_oracle_deterministic", arm_w30,
            SimulatedServingBackend(mat_12, mat_12, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, delta=Fr(1, 10**40), audit_seed_provider=lambda _: 38,
        )
        assert rec_w30.used_completion is False and rec_w30.paid_waves == 3
        with pytest.raises(ValueError, match="wave capacity"):
            replace(rec_w30, paid_waves=4)
    #   b) Post-construction corrupted nested CacheResidencySnapshot (bool / Fraction) rejected by
    #      replace(), verify_record_route_commit() -> False, and write_sealed_ledger_jsonl() -> ValueError!
    import copy as _cp30
    for c_fld, c_val in (
        ("estimated_task_residency", False),
        ("estimated_task_residency", Fr(0)),
        ("global_prefix_hit_tokens", True),
        ("task_specific_hit_tokens", Fr(1, 2)),
    ):
        bad_c30 = _cp30.copy(rec_m2_r30.pre_p1_cache)
        object.__setattr__(bad_c30, c_fld, c_val)
        with pytest.raises(ValueError):
            replace(rec_m2_r30, pre_p1_cache=bad_c30)
        mut_rec30 = _cp30.copy(rec_m2_r30)
        object.__setattr__(mut_rec30, "pre_p1_cache", bad_c30)
        assert verify_record_route_commit(mut_rec30) is False
        with tempfile.TemporaryDirectory(dir="/tmp") as td_w30:
            with pytest.raises(ValueError):
                write_sealed_ledger_jsonl(pathlib.Path(td_w30) / "bad.jsonl", [mut_rec30])

    # S1-R31 M7 closure regressions:
    #   a) Full-census ResidencyInterventionResult rejects non-empty / malformed rehashed ordered_batch_coords!
    from gateaudit.runner import compute_intervention_trace_envelope_sha256 as _cenv31
    bad_fc_coords = (((True, 999),),)
    bad_fc_env = _cenv31(
        backend_trace_digest_sha256=full_iv_none.backend_trace_digest_sha256,
        cell_trace_digests_sha256=full_iv_none.cell_trace_digests_sha256,
        outcome_digest_sha256=full_iv_none.warm_record.outcome_digest_sha256,
        ordered_batch_coords=bad_fc_coords,
        oracle_matrix_commitment_sha256=full_iv_none.oracle_matrix_commitment_sha256,
    )
    with pytest.raises(ValueError, match="fixed_full_no_proxy must have empty"):
        replace(full_iv_none, ordered_batch_coords=bad_fc_coords, execution_trace_digest_sha256=bad_fc_env)
    #   b) Post-construction corrupted Phase2ReleaseAuthorization & RegimeBConfig rejected at consumer boundaries!
    auth_bad31 = _cp30.copy(auth)
    object.__setattr__(auth_bad31, "phase1_dev_gate_passed", False)
    with pytest.raises(ProtectedSplitComplianceError):
        run_sealed_cohort_policy(
            "tn_bad_auth31", tn, 2, [0, 1], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA,
            release_authorization=auth_bad31,
        )
    with pytest.raises(ProtectedSplitComplianceError):
        run_same_matrix_residency_intervention(
            "tn_iv_bad31", tn, 2, [0, 1], "fixed_full_no_proxy",
            SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA,
            release_authorization=auth_bad31,
        )
    cfg_bad31 = _cp30.copy(RegimeBConfig(serving_engine_manifest_sha256="e" * 64))
    object.__setattr__(cfg_bad31, "utility_noninferiority_margin", Fr(1))
    be_rb31 = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    be_rb31.supported_regimes = frozenset({"A_same_oracle_deterministic", "B_deployment_normal"})
    with pytest.raises(ValueError, match="utility_noninferiority_margin"):
        run_sealed_cohort_policy(
            "dev_rb_bad31", dev_c[:3], 2, [0, 1], "B_deployment_normal", "fixed_full_no_proxy",
            be_rb31, regime_b_config=cfg_bad31, harness_roster_sha256=ROSTER_SHA,
        )

    # S1-R32 M7 closure regression: non-completion CPPS cannot purchase more units than initial positive support!
    ch_a32 = [(1, 1, 1, 1)] * 9
    rec_a32 = run_sealed_cohort_policy(
        "dev_r32_supA", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend(ch_a32, ch_a32, cm), harness_roster_sha256=ROSTER_SHA, b_cells=3, audit_seed_provider=lambda _: 1,
    )
    assert rec_a32.p1_wave1_positive_units == 9 and rec_a32.used_completion is False
    with pytest.raises(ValueError, match="positive-support ceiling"):
        replace(rec_a32, paid_cells=12, paid_waves=4)
    ch_r32 = [(1, 0, 0, 0)] * 5 + [(0, 1, 1, 1)] * 4
    rec_r32 = run_sealed_cohort_policy(
        "dev_r32_supR", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend(ch_r32, ch_r32, cm), harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 1,
    )
    assert rec_r32.p1_wave1_positive_units == 5 and rec_r32.used_completion is False
    with pytest.raises(ValueError, match="positive-support ceiling"):
        replace(rec_r32, paid_tasks=7, paid_cells=28, paid_waves=7)

    # S1-R33 M7 closure regressions:
    #   a) Post-construction mutated FullExecutionReceipt (wave_sizes=(0, ...)) rejected at consumer boundary!
    class _BadWavesBe33(SimulatedServingBackend):
        def run_full_forked_cohort(self, *args, **kwargs):
            rc = super().run_full_forked_cohort(*args, **kwargs)
            object.__setattr__(rc, "wave_sizes", (0,) + rc.wave_sizes)
            return rc

    with pytest.raises(ValueError, match="wave_sizes must contain positive strict ints"):
        run_sealed_cohort_policy(
            "dev_r33_badw", dev_c[:3], 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_full_no_proxy",
            _BadWavesBe33([(1, 0, 0, 0)] * 3, [(1, 0, 0, 0)] * 3, cm), harness_roster_sha256=ROSTER_SHA, b_cells=4,
        )
    #   b) Non-completion row_poll / lazy_row reject max_executed_batch=5 when M=4, b_cells=5 (admissible: {2,3,4})!
    for arm33 in ("fixed_row_poll", "fixed_lazy_row"):
        rec33 = run_sealed_cohort_policy(
            f"dev_r33_{arm33}", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm33,
            SimulatedServingBackend([(1, 0, 0, 0)] * 9, [(1, 0, 0, 0)] * 9, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=5, audit_seed_provider=lambda _: 1,
        )
        assert rec33.used_completion is False and rec33.max_executed_batch == 4
        with pytest.raises(ValueError, match="not divisible by any valid survivor count"):
            replace(rec33, max_executed_batch=5)

    # S1-R34 M7 closure regression: N=9, M=3, b_cells=4 forces wave1=3; 2 waves / 5 cells forces wave2=2 -> max=3 (reject 4)!
    for arm34 in ("fixed_row_poll", "fixed_lazy_row"):
        rec34 = run_sealed_cohort_policy(
            f"dev_r34_{arm34}", dev_9, 3, [0, 1, 2], "A_same_oracle_deterministic", arm34,
            SimulatedServingBackend([(1, 0, 0)] * 9, [(1, 0, 0)] * 9, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 1,
        )
        assert rec34.used_completion is False
        with pytest.raises(ValueError, match="2-wave partition|locked-prefix wave floor"):
            replace(rec34, paid_cells=5, paid_tasks=2, paid_waves=2, max_executed_batch=4)

    # S1-R35 M7 closure regressions:
    #   a) Joint row-wave task/survivor coupling (2-wave & 3-wave DP) on row_poll and lazy_row!
    for arm35 in ("fixed_row_poll", "fixed_lazy_row"):
        rec35 = run_sealed_cohort_policy(
            f"dev_r35_{arm35}", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm35,
            SimulatedServingBackend([(1, 0, 0, 0)] * 9, [(1, 0, 0, 0)] * 9, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=8, audit_seed_provider=lambda _: 271,
        )
        assert (rec35.paid_cells, rec35.paid_tasks, rec35.paid_waves, rec35.max_executed_batch) == (16, 4, 2, 8)
        with pytest.raises(ValueError, match="2-wave partition|locked-prefix wave floor"):
            replace(rec35, paid_tasks=5)
        with pytest.raises(ValueError, match="wave/task/survivor partition"):
            replace(rec35, paid_waves=3, paid_cells=24, paid_tasks=7, max_executed_batch=8)
        assert replace(rec35, paid_waves=3, paid_cells=24, paid_tasks=8, max_executed_batch=8).paid_tasks == 8
    #   b) Completion wave-capacity bounds reject impossible 9-wave completion on ALL FOUR sampling actions!
    for arm35c in ("fixed_row_poll", "fixed_lazy_row", "fixed_cell_poll", "fixed_atomic_cell"):
        rec35c = run_sealed_cohort_policy(
            f"dev_r35c_{arm35c}", dev_9, 2, [0, 1], "A_same_oracle_deterministic", arm35c,
            SimulatedServingBackend([(1, 0)] * 9, [(1, 0)] * 9, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 271,
        )
        with pytest.raises(ValueError, match="completion wave capacity"):
            replace(
                rec35c,
                paid_cells=12, paid_tasks=6, paid_waves=9, max_executed_batch=4,
                used_completion=True, globally_determined=True, determined_among_survivors=True,
                early_certificate=False, used_statistical_elimination=False,
            )

    # S1-R36 M7 closure regressions:
    #   a) Survivor deterministic floor (`determined_among_survivors=True`) rejects N=57, M=4 with 4 tasks/16 cells!
    dev_57 = make_synthetic_appworld_split("dev")
    for arm36 in ("fixed_row_poll", "fixed_lazy_row", "fixed_cell_poll", "fixed_atomic_cell"):
        rec36 = run_sealed_cohort_policy(
            f"dev_r36_{arm36}", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm36,
            SimulatedServingBackend([(1, 0, 0, 0)] * 57, [(1, 0, 0, 0)] * 57, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 71,
        )
        with pytest.raises(ValueError, match="Impossible survivor deterministic certificate"):
            replace(
                rec36,
                paid_cells=16, paid_tasks=4, paid_waves=1, max_executed_batch=16,
                globally_determined=False, determined_among_survivors=True,
                used_statistical_elimination=True, early_certificate=False, used_completion=False,
            )
    #   b) Exact non-completion row upper bound & O(1) k==2 DP jump rejects N=168, M=3, b=3, 132 waves, 133 tasks!
    from gateaudit.appworld_pool import TaskDescriptor as _TD36
    dev_168 = [
        _TD36(f"dev_r36f{i // 3:03d}_{(i % 3) + 1}", f"dev_r36f{i // 3:03d}", "dev", (i % 3) + 1, "x")
        for i in range(168)
    ]
    rec168 = run_sealed_cohort_policy(
        "dev_r36_168", dev_168, 3, [0, 1, 2], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0, 0)] * 168, [(1, 0, 0)] * 168, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=3, audit_seed_provider=lambda _: 7,
    )
    with pytest.raises(ValueError, match="wave/task/survivor partition"):
        replace(
            rec168,
            paid_cells=396, paid_tasks=133, paid_waves=132, max_executed_batch=3,
            globally_determined=False, determined_among_survivors=False,
            early_certificate=True, used_completion=False, used_statistical_elimination=True,
        )

    # S1-R37 M7 closure regressions:
    #   a) used_completion=True requires at least one deterministic pairwise dominance (paid_cells >= N and
    #      2*paid_tasks >= N) on ALL FOUR sampling actions!
    for arm37 in ("fixed_row_poll", "fixed_lazy_row", "fixed_cell_poll", "fixed_atomic_cell"):
        rec37 = run_sealed_cohort_policy(
            f"dev_r37_{arm37}", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", arm37,
            SimulatedServingBackend([(1, 0, 0, 0)] * 57, [(1, 0, 0, 0)] * 57, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 71,
        )
        with pytest.raises(ValueError, match="Impossible completion certificate"):
            replace(
                rec37,
                paid_cells=17, paid_tasks=5, paid_waves=2, max_executed_batch=16,
                used_completion=True, globally_determined=False, determined_among_survivors=False,
                used_statistical_elimination=True, early_certificate=False,
            )
    #   b) M=2 with determined_among_survivors=True MUST have globally_determined=True across all 4 actions!
    for arm37_m2 in ("fixed_row_poll", "fixed_lazy_row", "fixed_cell_poll", "fixed_atomic_cell"):
        rec37_m2 = run_sealed_cohort_policy(
            f"dev_r37m2_{arm37_m2}", dev_9, 2, [0, 1], "A_same_oracle_deterministic", arm37_m2,
            SimulatedServingBackend([(1, 0)] * 9, [(1, 0)] * 9, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=4, audit_seed_provider=lambda _: 71,
        )
        with pytest.raises(ValueError, match="M=2 candidates"):
            replace(
                rec37_m2,
                paid_cells=10, paid_tasks=5, paid_waves=3, max_executed_batch=4,
                used_completion=False, globally_determined=False, determined_among_survivors=True,
                used_statistical_elimination=True, early_certificate=False,
            )

    # S1-R38 M7 closure regressions:
    #   a) row_poll exact final-wave rule: on N=9, M=4, b_cells=16, paid_tasks=5 < N=9 cannot take a 1-row wave 2!
    rec38_rp = run_sealed_cohort_policy(
        "dev_r38_rp", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend(((1, 0, 0, 0),) * 5 + ((0, 1, 1, 1),) * 2 + ((1, 0, 0, 0),) * 2,
                                ((1, 0, 0, 0),) * 5 + ((0, 1, 1, 1),) * 2 + ((1, 0, 0, 0),) * 2, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 3,
    )
    assert (rec38_rp.paid_waves, rec38_rp.paid_tasks, rec38_rp.paid_cells) == (2, 8, 32)
    with pytest.raises(ValueError, match="2-wave partition"):
        replace(rec38_rp, paid_tasks=5, paid_cells=20)
    #   b) 8-arm N=81 convex-hull + bitset DP (no 8192 fail-open cap): lazy_row accepts 228 & rejects 227/203;
    #      row_poll accepts 231 & rejects 228/203!
    _base38 = dict(
        n_tasks=81, n_families=27, n_candidates=8, tie_ranks=tuple(range(8)), b_cells=8,
        paid_tasks=80, paid_waves=37, max_executed_batch=8,
        early_certificate=True, used_completion=False, globally_determined=False,
        determined_among_survivors=False, used_statistical_elimination=True, winner=0,
        winner_cohort_tgc=None, oracle_correct_vs_cohort_winner=None, reference_eval_wall_ms=None,
    )
    _lr38_kw = dict(
        **_base38, policy_arm="fixed_lazy_row", final_action="lazy_row",
        p1_matrix_sha256="1" * 64, p1_wave1_positive_units=81,
        p1_cheap_winner=0, p1_cpps_max_rival_pos_units=81, p1_lazy_row_w2_excess=80,
        post_p1_cache=CacheResidencySnapshot("post_p1", 0.0, 0, 0, 0),
    )
    assert replace(rec38_rp, **_lr38_kw, paid_cells=234).paid_cells == 234
    for _bad_c38 in (233, 228, 227, 203):
        with pytest.raises(ValueError, match="wave/task/survivor partition"):
            replace(rec38_rp, **_lr38_kw, paid_cells=_bad_c38)
    assert replace(rec38_rp, **_base38, policy_arm="fixed_row_poll", final_action="row_poll", paid_cells=252).paid_cells == 252
    for _bad_rp38 in (251, 231, 228, 203):
        with pytest.raises(ValueError, match="wave/task/survivor partition"):
            replace(rec38_rp, **_base38, policy_arm="fixed_row_poll", final_action="row_poll", paid_cells=_bad_rp38)

    # S1-R39 M7 closure regression: exact universal statistical-elimination maximum-wealth floor rejects
    # impossible 1-draw statistical certificates on N=3, M=2, delta=1/20, eta=17/20 across ALL FOUR sampling actions!
    dev_3 = make_synthetic_appworld_split("dev")[:3]
    for arm39 in ("fixed_lazy_row", "fixed_atomic_cell", "fixed_row_poll", "fixed_cell_poll"):
        b39 = 2 if arm39 in ("fixed_lazy_row", "fixed_row_poll") else 1
        rec39_base = run_sealed_cohort_policy(
            f"dev_r39_{arm39}", dev_3, 2, [0, 1], "A_same_oracle_deterministic", arm39,
            SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=b39, audit_seed_provider=lambda _: 17,
        )
        with pytest.raises(ValueError, match="statistical elimination|locked-prefix wave floor"):
            replace(
                rec39_base,
                paid_cells=b39, paid_tasks=1, paid_waves=1, max_executed_batch=b39,
                early_certificate=True, used_completion=False, globally_determined=False,
                determined_among_survivors=False, used_statistical_elimination=True,
            )

    # S1-R40 M7 closure regressions:
    #   a) Dev-sized 9x4 cell_poll short final wave (17 cells / 2 waves / 6 tasks < N=9) MUST be rejected!
    rec40_cp = run_sealed_cohort_policy(
        "dev_r40_cp9", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_cell_poll",
        SimulatedServingBackend([(1, 0, 0, 0)] * 9, [(1, 0, 0, 0)] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 79,
    )
    with pytest.raises(ValueError, match="short final wave"):
        replace(
            rec40_cp,
            paid_cells=17, paid_tasks=6, paid_waves=2, max_executed_batch=16,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    #   b) 2D HNF lattice parity check rejects impossible odd cell count (19001) across 1,000 even-sized waves!
    rec40_rp5 = run_sealed_cohort_policy(
        "dev_r40_rp5", dev_9, 5, [0, 1, 2, 3, 4], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0, 0, 0, 0)] * 9, [(1, 0, 0, 0, 0)] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=20, audit_seed_provider=lambda _: 1,
    )
    with pytest.raises(ValueError, match="wave/task/survivor partition"):
        replace(
            rec40_rp5,
            n_tasks=5253, n_families=1751, paid_tasks=5250, paid_cells=19001, paid_waves=1000, max_executed_batch=20,
            globally_determined=True, determined_among_survivors=True,
            used_completion=False, used_statistical_elimination=False, early_certificate=False,
        )
    #   c) Post-256-step exact rational statistical-elimination wealth floor rejects impossible 258-draw latch!
    from math import prod as _prod40
    _n40, _u40, _e40 = 168, 258, Fr(1, 2)
    _f40 = lambda t: (Fr(1) - _e40) + _e40 * Fr(2 * _n40 - t + 1, max(1, _n40 - t))
    _bnd40 = _prod40(_f40(t) for t in range(1, _u40 + 1))
    _pk40 = _prod40(_f40(t) for t in range(1, 257)) * max(_f40(257), _f40(258)) ** 2
    _d40 = Fr(1) / ((_bnd40 + _pk40) / 2)
    rec40_w = run_sealed_cohort_policy(
        "dev_r40_w258", dev_168, 2, [0, 1], "A_same_oracle_deterministic", "fixed_cell_poll",
        SimulatedServingBackend([(1, 0)] * 168, [(1, 0)] * 168, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=1, delta=_d40, eta=_e40, audit_seed_provider=lambda _: 40,
    )
    with pytest.raises(ValueError, match="statistical elimination"):
        replace(
            rec40_w,
            paid_cells=_u40, paid_tasks=_n40, paid_waves=_u40, max_executed_batch=1,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )

    # S1-R41 M7 closure regressions:
    #   a) Dev-sized 9x4 atomic_cell short final wave (P_1=36, b=16, [16, 1] -> paid_cells=17 < 18) MUST be rejected
    #      by both SealedCohortRecord and verify_serialized_record_route_commit, while P_1=35 allows 17!
    rec41_ac = run_sealed_cohort_policy(
        "dev_r41_ac9", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend([(1, 0, 0, 0)] * 9, [(1, 0, 0, 0)] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 41,
    )
    assert rec41_ac.p1_wave1_positive_units == 36
    with pytest.raises(ValueError, match="short final wave"):
        replace(
            rec41_ac,
            paid_waves=2, paid_tasks=9, paid_cells=17, max_executed_batch=16,
            early_certificate=False, used_completion=False, globally_determined=True,
            determined_among_survivors=True, used_statistical_elimination=False,
        )
    assert replace(
        rec41_ac,
        p1_wave1_positive_units=35, paid_waves=2, paid_tasks=9, paid_cells=17, max_executed_batch=16,
        early_certificate=False, used_completion=False, globally_determined=True,
        determined_among_survivors=True, used_statistical_elimination=False,
    ).paid_cells == 17
    #   b) Huge-wave M=4 non-completion row_poll uses exact O(1) 3-point solver (zero fail-open state cap!):
    rec41_rp4 = run_sealed_cohort_policy(
        "dev_r41_rp4", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0, 0, 0)] * 9, [(1, 0, 0, 0)] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 1,
    )
    # 10,000 waves: 1 wave1(4r,16c) + 5000 k=4(20000r,80000c) + 4998 k=3(24990r,74970c) + 1 k=2(8r,16c) = 45002r, 155002c
    assert replace(
        rec41_rp4,
        n_tasks=45003, n_families=15001, paid_waves=10_000, paid_tasks=45_002, paid_cells=155_002, max_executed_batch=16,
        early_certificate=False, used_completion=False, globally_determined=True,
        determined_among_survivors=True, used_statistical_elimination=False,
    ).paid_cells == 155_002
    with pytest.raises(ValueError, match="wave/task/survivor partition"):
        replace(
            rec41_rp4,
            n_tasks=45003, n_families=15001, paid_waves=10_000, paid_tasks=45_002, paid_cells=155_003, max_executed_batch=16,
            early_certificate=False, used_completion=False, globally_determined=True,
            determined_among_survivors=True, used_statistical_elimination=False,
        )

    # S1-R42 M7 closure regressions:
    #   a) Exact first-elimination locked prefix (W_lock=2 for N=57, M=4, b=16, delta=1/20, eta=17/20)
    #      rejects impossible 7-wave / 52-task / 112-cell row_poll receipt (max tasks = 4 + 4 + 5*8 = 48 < 52)!
    dev_57 = make_synthetic_appworld_split("dev")
    rec42_rp57 = run_sealed_cohort_policy(
        "dev_r42_rp57", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0, 0, 0)] * 57, [(1, 0, 0, 0)] * 57, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 77,
    )
    with pytest.raises(ValueError, match="wave/task/survivor partition"):
        replace(
            rec42_rp57,
            paid_waves=7, paid_cells=112, paid_tasks=52, max_executed_batch=16,
            globally_determined=True, determined_among_survivors=True,
            used_statistical_elimination=False, used_completion=False, early_certificate=False, winner=0,
        )
    #   b) Impossible used_completion=True when no main-loop statistical elimination is attainable
    #      (N=3, M=2, b=2, delta=10^-10) MUST be rejected for BOTH row_poll and cell_poll!
    rec42_rp3 = run_sealed_cohort_policy(
        "dev_r42_rp3", dev_3, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 10**10), audit_seed_provider=lambda _: 12,
    )
    with pytest.raises(ValueError, match="completion"):
        replace(rec42_rp3, used_completion=True)
    rec42_cp3 = run_sealed_cohort_policy(
        "dev_r42_cp3", dev_3, 2, [0, 1], "A_same_oracle_deterministic", "fixed_cell_poll",
        SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 10**10), audit_seed_provider=lambda _: 12,
    )
    with pytest.raises(ValueError, match="completion"):
        replace(rec42_cp3, used_completion=True)

    # S1-R43 M7 closure regressions:
    #   a) Full-support M=2 lazy_row (P_1 == N) and atomic_cell (P_1 == 2*N) cannot set used_completion=True
    #      even at N=57, delta=1/20 (sole rival either latches or main loop reveals all cells)!
    for arm43 in ("fixed_lazy_row", "fixed_atomic_cell"):
        rec43_2 = run_sealed_cohort_policy(
            f"dev_r43_{arm43}", dev_57, 2, [0, 1], "A_same_oracle_deterministic", arm43,
            SimulatedServingBackend([(1, 0)] * 57, [(0, 0)] * 57, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, delta=Fr(1, 20), audit_seed_provider=lambda _: 7,
        )
        assert rec43_2.used_completion is False
        with pytest.raises(ValueError, match="completion"):
            replace(rec43_2, used_completion=True)
    #   b) Full-support M=4 atomic_cell (P_1 == N*M = 12) at delta=10^-60 cannot set used_completion=True!
    rec43_4 = run_sealed_cohort_policy(
        "dev_r43_ac4", dev_3, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend([(1, 0, 0, 0)] * 3, [(0, 0, 0, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, delta=Fr(1, 10**60), audit_seed_provider=lambda _: 7,
    )
    assert rec43_4.p1_wave1_positive_units == 12 and rec43_4.used_completion is False
    with pytest.raises(ValueError, match="completion"):
        replace(rec43_4, used_completion=True)

    # S1-R44 M7 closure regressions: exact completion wave-size invariants for M=2 (`atomic_cell` and `lazy_row`)
    # and universal `paid_tasks < N or paid_cells < 2*N => max_comp_short == 0` reject short non-exhausting
    # completion waves from N=3 up to N=3*(2^53+1) while accepting genuine 2*N completions!
    rec44_base = run_sealed_cohort_policy(
        "dev_r44_ac2", dev_3, 2, [0, 1], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend([[0, 0]] * 3, [[1, 1]] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=6, audit_seed_provider=lambda _: 4407,
    )
    assert (rec44_base.paid_cells, rec44_base.paid_waves, rec44_base.max_executed_batch, rec44_base.used_completion) == (6, 2, 3, True)
    for bad_c44 in (4, 5):
        with pytest.raises(ValueError, match="completion"):
            replace(rec44_base, paid_cells=bad_c44)
    for n44 in (57, 3_000_003, 3 * ((1 << 53) + 1)):
        for b44 in (2, 7, 2 * n44):
            if b44 == 2 * n44:
                c44, w44, mx44 = n44 + 1, 2, n44
            else:
                t44 = max(1, n44 // (2 * b44))
                c44, w44, mx44 = n44 + t44 * b44 - 1, (n44 + b44 - 1) // b44 + t44, b44
            if c44 < 2 * n44:
                with pytest.raises(ValueError, match="completion"):
                    replace(
                        rec44_base, n_tasks=n44, n_families=n44 // 3, b_cells=b44,
                        p1_wave1_positive_units=n44, p1_cpps_max_rival_pos_units=n44, paid_cells=c44, paid_tasks=n44,
                        paid_waves=w44, max_executed_batch=mx44,
                    )

    # S1-R46 M7 closure regressions:
    #   a) Exact CPPS first-elimination locked prefix for `lazy_row` rejects impossible 12-cell / 4-task / 3-wave
    #      early certificate on N=57, M=4, b_cells=4 at default eta=17/20, delta=1/20 (where wealth after 2 rows < 20);
    #   b) Sparse positive support (P_1 < N, e.g. N=9, M=4, b_cells=8, P_1=5, eta=1/100) authentic `lazy_row` run
    #      passes both SealedCohortRecord construction and verify_record_route_commit cleanly!
    rec46_lr = run_sealed_cohort_policy(
        "dev_r46_lr57", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend([[1, 0, 0, 0]] * 57, [[1, 0, 0, 0]] * 57, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=4, delta=Fr(1, 20), eta=Fr(17, 20), audit_seed_provider=lambda _: 42,
    )
    assert rec46_lr.paid_waves == 5 and rec46_lr.early_certificate is True
    with pytest.raises(ValueError, match="locked-prefix wave floor"):
        replace(rec46_lr, paid_cells=12, paid_tasks=4, paid_waves=3, max_executed_batch=4)
    _ch46_sp = [[1, 0, 0, 0]] * 5 + [[0, 1, 1, 1]] * 4
    rec46_sp = run_sealed_cohort_policy(
        "dev_r46_lr_sparse", dev_9, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend(_ch46_sp, [[1, 0, 0, 0]] * 9, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=8, delta=Fr(1, 20), eta=Fr(1, 100), audit_seed_provider=lambda _: 46,
    )
    assert rec46_sp.p1_wave1_positive_units == 5 and verify_record_route_commit(rec46_sp)

    # S1-R47 M7 closure regressions:
    #   a) Exact M=2 single-row-wave impossibility rejects flipping only `used_completion=True` on N=6, M=2, b=2 row_poll;
    #   b) Exact non-det pairwise wealth DP & M=2 wave-stopped verifier reject unreachable statistical/global stops on
    #      (N=3, M=3, B=3, delta=2/5) and (N=6, M=2, B=2, delta=1/20 & 2/5)!
    dev_6 = make_synthetic_appworld_split("dev")[:6]
    rec47_rp6 = run_sealed_cohort_policy(
        "dev_r47_rp6", dev_6, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([[0, 0]] * 4 + [[1, 0]] * 2, [[0, 0]] * 4 + [[1, 0]] * 2, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=2, delta=Fr(1, 20), eta=Fr(17, 20), audit_seed_provider=lambda _: 47,
    )
    assert rec47_rp6.used_completion is False and verify_record_route_commit(rec47_rp6)
    with pytest.raises(ValueError, match="used_completion=True is unreachable"):
        replace(rec47_rp6, used_completion=True)
    with pytest.raises(ValueError, match="stopping provenance"):
        replace(
            rec47_rp6, winner=0, paid_cells=8, paid_tasks=4, paid_waves=4, max_executed_batch=2,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    rec47_rp33 = run_sealed_cohort_policy(
        "dev_r47_rp33", dev_3, 3, [0, 1, 2], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([[1, 0, 0]] * 3, [[1, 0, 0]] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=3, delta=Fr(2, 5), eta=Fr(17, 20), audit_seed_provider=lambda _: 47,
    )
    with pytest.raises(ValueError, match="non-deterministic pairwise"):
        replace(
            rec47_rp33, early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )

    # S1-R49 M7 closure regression: two-arm `row_poll` completion with `paid_tasks < N` cannot have ANY
    # short main OR completion wave — reject N=57, T=29, C=58, W=4, cap=16 (requires 64 cells) and N=3_000_000!
    dev_57 = make_synthetic_appworld_split("dev")
    rec49_rp57 = run_sealed_cohort_policy(
        "dev_r49_rp57", dev_57, 2, [0, 1], "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend([[1, 0]] * 57, [[1, 0]] * 57, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, delta=Fr(1, 20), audit_seed_provider=lambda _: 0,
    )
    for _n49, _c49, _t49, _w49 in ((57, 58, 29, 4), (3_000_000, 3_000_002, 1_500_001, 187_501)):
        with pytest.raises(ValueError, match="completion wave capacity"):
            replace(
                rec49_rp57, n_tasks=_n49, n_families=_n49 // 3, paid_cells=_c49, paid_tasks=_t49,
                paid_waves=_w49, max_executed_batch=16, used_completion=True, globally_determined=True,
                determined_among_survivors=True, early_certificate=False, used_statistical_elimination=False,
            )

    # S1-R50 M7 closure regressions: row-major completion cell floor rejects impossible 57x4 b=16
    # W=6 C=96 T=50 (max T=44, needs >=107 cells) for BOTH fixed_row_poll and fixed_lazy_row while
    # accepting T=40; and rejects 57x2 b=16 W=4 C=64 T=40 (needs >=80 cells) while accepting T=32!
    for _arm50 in ("fixed_row_poll", "fixed_lazy_row"):
        _rec50_4 = run_sealed_cohort_policy(
            f"dev_r50_{_arm50}", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", _arm50,
            SimulatedServingBackend([[1, 0, 0, 0]] * 57, [[1, 0, 0, 0]] * 57, cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=16, delta=Fr(1, 20), audit_seed_provider=lambda _: 0,
        )
        _kw50_ok = dict(
            paid_cells=96, paid_tasks=40, paid_waves=6, max_executed_batch=16,
            used_completion=True, globally_determined=True, determined_among_survivors=True,
            early_certificate=False, used_statistical_elimination=False,
        )
        if _arm50 == "fixed_lazy_row":
            _kw50_ok["p1_wave1_positive_units"] = 57
        assert replace(_rec50_4, **_kw50_ok).paid_tasks == 40
        with pytest.raises(ValueError, match="row floor"):
            replace(_rec50_4, **{**_kw50_ok, "paid_tasks": 50})
    assert replace(
        rec49_rp57, paid_cells=64, paid_tasks=32, paid_waves=4, max_executed_batch=16,
        used_completion=True, globally_determined=True, determined_among_survivors=True,
        early_certificate=False, used_statistical_elimination=False,
    ).paid_tasks == 32
    with pytest.raises(ValueError, match="row floor"):
        replace(
            rec49_rp57, paid_cells=64, paid_tasks=40, paid_waves=4, max_executed_batch=16,
            used_completion=True, globally_determined=True, determined_among_survivors=True,
            early_certificate=False, used_statistical_elimination=False,
        )

    # S1-R51 M7 closure regressions:
    #   a) Dev-sized 57x4 all-zero P1 `lazy_row` (b=16, delta=1/20, eta=17/20): commits p1_cheap_winner=0,
    #      p1_cpps_max_rival_pos_units=57, p1_lazy_row_w2_excess=0; genuine 2-wave/32-cell run passes,
    #      impossible 1-wave/16-cell/4-task early certificate (max wealth 3117311991/224000000 < 20) rejected
    #      in BOTH in-memory replace() and serialized verifier, AND tampering p1_lazy_row_w2_excess fails route hash!
    #   b) All-zero P1 `atomic_cell` commits p1_cpps_max_rival_pos_units=57 and rejects 1-wave/16-cell early cert!
    #   c) 3x2 B=2 delta=1/20 `lazy_row` rejects impossible 2-task early cert (exact D-DP) and winner != p1_cheap_winner!
    _rec51_lr = run_sealed_cohort_policy(
        "dev_r51_lr0", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend([(0, 0, 0, 0)] * 57, [(1, 0, 0, 0)] * 57, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 19,
    )
    assert (_rec51_lr.paid_cells, _rec51_lr.paid_tasks, _rec51_lr.paid_waves) == (32, 8, 2)
    assert (_rec51_lr.p1_cheap_winner, _rec51_lr.p1_cpps_max_rival_pos_units, _rec51_lr.p1_lazy_row_w2_excess) == (0, 57, 0)
    assert verify_record_route_commit(_rec51_lr) is True
    with pytest.raises(ValueError, match="locked-prefix wave floor"):
        replace(
            _rec51_lr, paid_cells=16, paid_tasks=4, paid_waves=1, max_executed_batch=16,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    _ser51_lr = _serialize_sealed_record_allowlist(_rec51_lr)
    assert verify_serialized_record_route_commit(_ser51_lr) is True
    assert verify_serialized_record_route_commit({**_ser51_lr, "paid_cells": 16, "paid_tasks": 4, "paid_waves": 1}) is False
    assert verify_serialized_record_route_commit({**_ser51_lr, "p1_lazy_row_w2_excess": 56}) is False
    with pytest.raises(ValueError, match="p1_cheap_winner"):
        replace(_rec51_lr, winner=1)
    _rec51_ac = run_sealed_cohort_policy(
        "dev_r51_ac0", dev_57, 4, [0, 1, 2, 3], "A_same_oracle_deterministic", "fixed_atomic_cell",
        SimulatedServingBackend([(0, 0, 0, 0)] * 57, [(1, 0, 0, 0)] * 57, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=16, audit_seed_provider=lambda _: 19,
    )
    assert _rec51_ac.p1_cpps_max_rival_pos_units == 57 and _rec51_ac.p1_lazy_row_w2_excess is None
    with pytest.raises(ValueError, match="statistical elimination"):
        replace(
            _rec51_ac, paid_cells=16, paid_tasks=16, paid_waves=1, max_executed_batch=16,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    _rec51_32 = run_sealed_cohort_policy(
        "dev_r51_32", dev_3, 2, [0, 1], "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend([(0, 0)] * 3, [(1, 0)] * 3, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _: 42,
    )
    with pytest.raises(ValueError, match="statistical elimination"):
        replace(
            _rec51_32, paid_cells=4, paid_tasks=2, paid_waves=2, max_executed_batch=2,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )

    # S1-R52 M7 closure regressions:
    #   a) Genuine M>=3 non-P1 singleton `early_certificate=True` (winner != p1_cheap_winner when P1
    #      winner was deterministically eliminated while other rivals were statistically eliminated)
    #      MUST seal cleanly rather than falsely raising!
    #   b) M==2 sole-rival invariant rejects forged `p1_cpps_max_rival_pos_units != p1_wave1_positive_units`
    #      for both `fixed_lazy_row` and `fixed_atomic_cell`!
    _mask52 = [11, 12, 12, 12, 8, 5, 5, 11, 12]
    _ch52_9 = [[1, 0, 0, 0]] * 9
    _full52_9 = [[(s >> c) & 1 for c in (0, 1, 2, 3)] for s in _mask52]
    _dev52_9 = make_synthetic_appworld_split("dev")[:9]
    _rec52_ok = run_sealed_cohort_policy(
        "dev_r52_nonp1", _dev52_9, 4, (0, 1, 2, 3), "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend(_ch52_9, _full52_9, cm),
        harness_roster_sha256=ROSTER_SHA, audit_seed_provider=lambda _: 52,
    )
    assert _rec52_ok.winner == 3 and _rec52_ok.p1_cheap_winner == 0 and _rec52_ok.early_certificate is True
    for _m52_pol in ("fixed_lazy_row", "fixed_atomic_cell"):
        _rec52_m2 = run_sealed_cohort_policy(
            f"dev_r52_m2_{_m52_pol}", dev_3, 2, (0, 1), "A_same_oracle_deterministic", _m52_pol,
            SimulatedServingBackend([(1, 0), (1, 0), (1, 0)], [(1, 0), (1, 0), (1, 0)], cm),
            harness_roster_sha256=ROSTER_SHA, b_cells=2, audit_seed_provider=lambda _: 42,
        )
        assert _rec52_m2.p1_cpps_max_rival_pos_units == _rec52_m2.p1_wave1_positive_units
        with pytest.raises(ValueError, match="p1_cpps_max_rival_pos_units"):
            replace(_rec52_m2, p1_cpps_max_rival_pos_units=_rec52_m2.p1_wave1_positive_units + 1)

    # S1-R53 M7 closure regressions:
    #   a) Exact O(1) IFF `atomic_cell` `(P_1, K_max)` geometry rejects impossible `K_max=N` on `P_1=4*N`
    #      at BOTH N=9 (36 / 9) and full dev N=57 (228 / 57);
    #   b) Exact `lazy_row` `M=2` `(P_1, E)` geometry rejects `N=6, P_1=3, E=1` (forces E=0);
    #   c) Exact `row_poll` higher-priority rival check rejects 1-wave `winner=1` early certificate at
    #      N=3, M=3, B=3, delta=eta=0.99, AND rejects `T==N` early_certificate=True and `C==M*T` non-global!
    for _n53_ac in (9, 57):
        _ch53_ac = [[1, 0, 0, 0]] * _n53_ac
        _fu53_ac = [[0, 1, 1, 1]] * _n53_ac
        _rec53_ac = run_sealed_cohort_policy(
            f"dev_r53_ac_{_n53_ac}", make_synthetic_appworld_split("dev")[:_n53_ac], 4, (0, 1, 2, 3),
            "A_same_oracle_deterministic", "fixed_atomic_cell",
            SimulatedServingBackend(_ch53_ac, _fu53_ac, cm),
            harness_roster_sha256=ROSTER_SHA, audit_seed_provider=lambda _: 0,
        )
        assert _rec53_ac.p1_wave1_positive_units == 4 * _n53_ac and _rec53_ac.p1_cpps_max_rival_pos_units == 2 * _n53_ac
        with pytest.raises(ValueError, match="atomic_cell P1 geometry"):
            replace(_rec53_ac, p1_cpps_max_rival_pos_units=_n53_ac)
    _ch53_lr = [[1, 0]] * 3 + [[0, 1]] * 3
    _rec53_lr = run_sealed_cohort_policy(
        "dev_r53_lr", make_synthetic_appworld_split("dev")[:6], 2, (0, 1),
        "A_same_oracle_deterministic", "fixed_lazy_row",
        SimulatedServingBackend(_ch53_lr, _ch53_lr, cm),
        harness_roster_sha256=ROSTER_SHA, audit_seed_provider=lambda _: 0,
    )
    assert _rec53_lr.p1_wave1_positive_units == 3 and _rec53_lr.p1_lazy_row_w2_excess == 0
    with pytest.raises(ValueError, match="p1_lazy_row_w2_excess"):
        replace(_rec53_lr, p1_lazy_row_w2_excess=1)
    _z53_33 = [[0, 0, 0]] * 3
    _rec53_rp = run_sealed_cohort_policy(
        "dev_r53_rp", dev_3, 3, (0, 1, 2),
        "A_same_oracle_deterministic", "fixed_row_poll",
        SimulatedServingBackend(_z53_33, _z53_33, cm),
        harness_roster_sha256=ROSTER_SHA, b_cells=3, delta=Fr(99, 100), eta=Fr(99, 100),
        audit_seed_provider=lambda _: 0,
    )
    with pytest.raises(ValueError, match="higher-priority rival"):
        replace(
            _rec53_rp, winner=1, paid_cells=3, paid_tasks=1, paid_waves=1, max_executed_batch=3,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    with pytest.raises(ValueError, match="early_certificate must be False"):
        replace(
            _rec53_rp, winner=0, paid_cells=7, paid_tasks=3, paid_waves=3, max_executed_batch=3,
            early_certificate=True, used_completion=False, globally_determined=False,
            determined_among_survivors=False, used_statistical_elimination=True,
        )
    with pytest.raises(ValueError, match="implies globally_determined=True"):
        replace(
            _rec53_rp, winner=0, paid_cells=6, paid_tasks=2, paid_waves=2, max_executed_batch=3,
            early_certificate=False, used_completion=False, globally_determined=False,
            determined_among_survivors=True, used_statistical_elimination=True,
        )

    # S1-R54 M7 closure regressions: exact O(1) IFF multi-rival `lazy_row` `(P_1, K_max, w2_excess)`
    # geometry rejects impossible union support claims `(6, 3, P=6, K=3, E=0)`, `(9, 4, P=9, K=5, E=0)`,
    # `(57, 4, P=57, K=29, E=0)`, and `P_1 > K_max` with `E=0`!
    for _n54, _m54, _k54 in ((6, 3, 3), (9, 4, 5), (57, 4, 29)):
        _z54 = [[0] * _m54 for _ in range(_n54)]
        _rec54_lr = run_sealed_cohort_policy(
            f"dev_r54_lr_{_n54}x{_m54}", make_synthetic_appworld_split("dev")[:_n54], _m54, tuple(range(_m54)),
            "A_same_oracle_deterministic", "fixed_lazy_row",
            SimulatedServingBackend(_z54, _z54, cm),
            harness_roster_sha256=ROSTER_SHA, audit_seed_provider=lambda _: 0,
        )
        assert _rec54_lr.p1_wave1_positive_units == _n54 and _rec54_lr.p1_cpps_max_rival_pos_units == _n54
        with pytest.raises(ValueError, match="lazy_row"):
            replace(_rec54_lr, p1_cpps_max_rival_pos_units=_k54)
        with pytest.raises(ValueError, match="p1_lazy_row_w2_excess=0"):
            replace(_rec54_lr, p1_cpps_max_rival_pos_units=_n54 - 1, p1_lazy_row_w2_excess=0)

    # S1-R56 M7 closure regression: shadowing `compute_manifest_sha256` on an unsealed
    # `Phase2ReleaseAuthorization` instance MUST NOT bypass manifest_sha256 verification or pass
    # `_revalidate_exact_dataclass` (rejects extra shadowed attributes before spending any compute)!
    _auth56 = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="c" * 64,
        harness_roster_sha256=ROSTER_SHA,
        selector_model_sha256="e" * 64,
    )
    _bad_auth56 = object.__new__(Phase2ReleaseAuthorization)
    for _k56, _v56 in _auth56.__dict__.items():
        object.__setattr__(_bad_auth56, _k56, _v56)
    object.__setattr__(_bad_auth56, "dev_screen_manifest_sha256", "d" * 64)
    object.__setattr__(
        _bad_auth56,
        "compute_manifest_sha256",
        lambda *a, **kw: _auth56.manifest_sha256,
    )
    _be56 = SimulatedServingBackend([(1, 0)] * 3, [(1, 0)] * 3, cm)
    with pytest.raises(ValueError, match="Damaged or shadowed Phase2ReleaseAuthorization"):
        run_sealed_cohort_policy(
            "tn_shadow56", make_synthetic_appworld_split("test_normal")[:3], 2, [0, 1],
            "A_same_oracle_deterministic", "fixed_full_no_proxy",
            _be56, harness_roster_sha256=ROSTER_SHA, blind_release_mode=False,
            evaluate_reference=True, release_authorization=_bad_auth56,
        )
    assert len(_be56.logged_batches) == 0
    with pytest.raises(ProtectedSplitComplianceError, match="manifest_sha256 mismatch"):
        Phase2ReleaseAuthorization.__post_init__(_bad_auth56)
