from fractions import Fraction as Fr
import hashlib
import pytest

from gateaudit.analysis import (
    ConfirmatoryStudyBundle,
    check_regime_b_utility_noninferiority,
    compute_x_sign_plan_sha256,
    evaluate_confirmatory_preregistered_decision,
    evaluate_decision_precedence,
    evaluate_hypothesis_H,
    evaluate_hypothesis_H_from_menu,
    evaluate_hypothesis_X,
    evaluate_hypothesis_X_from_interventions,
    evaluate_policy_vs_best_fixed,
)
from gateaudit.appworld_pool import make_synthetic_appworld_split
from gateaudit.harnesses import compute_harness_roster_sha256, make_default_full_harnesses
from gateaudit.runner import SimulatedServingBackend, run_same_matrix_residency_intervention
from gateaudit.selector import ServingCostModel


SHA_DUMMY = hashlib.sha256(b"preregistered_test_manifest").hexdigest()


def test_m8_1_m8_3_scale_invariance_best_fixed_and_stratified_fixed_mixture():
    # S1-R8 M8-1 Witness: multiplying EVERY cost by 1, 1e308, or 5e-324 MUST yield IDENTICAL CI & critical value!
    c6 = [f"c{i}" for i in range(6)]
    w_skew = {"c0": 0.9, "c1": 0.02, "c2": 0.02, "c3": 0.02, "c4": 0.02, "c5": 0.02}
    base_p = {"c0": 0.7, "c1": 0.2, "c2": 0.4, "c3": 0.6, "c4": 0.8, "c5": 1.0}
    base_f = {c: 1.0 for c in c6}

    r_1 = evaluate_policy_vs_best_fixed(c6, base_p, {"a": base_f}, w_skew, n_bootstrap=1000, seed=0)
    r_big = evaluate_policy_vs_best_fixed(
        c6, {c: v * 1e308 for c, v in base_p.items()}, {"a": {c: 1e308 for c in c6}}, w_skew, n_bootstrap=1000, seed=0
    )
    assert abs(r_1.point_ratio - 0.69) < 1e-12
    assert abs(r_big.point_ratio - r_1.point_ratio) < 1e-12
    assert abs(r_big.ci_low - r_1.ci_low) < 1e-12
    assert abs(r_big.ci_high - r_1.ci_high) < 1e-12
    assert abs(r_big.simultaneous_critical_value - r_1.simultaneous_critical_value) < 1e-12
    assert r_big.simultaneous_critical_value > 0.0  # NEVER collapses to 0!

    # Identical 5e-324 costs -> exact ratio 1.0 (NO ZeroDivisionError!)
    r_tiny = evaluate_policy_vs_best_fixed(
        c6, {c: 5e-324 for c in c6}, {"a": {c: 5e-324 for c in c6}}, w_skew, n_bootstrap=200, seed=0
    )
    assert r_tiny.point_ratio_exact == Fr(1, 1) and r_tiny.ci_low_exact == Fr(1, 1) and r_tiny.ci_high_exact == Fr(1, 1)

    # S1-R8 M8-3 Witness: Stratified fixed-mixture preserves 90:10 cold/warm stratum weights!
    w_mix = {"c0": Fr(3, 10), "c1": Fr(3, 10), "c2": Fr(3, 10), "c3": Fr(1, 30), "c4": Fr(1, 30), "c5": Fr(1, 30)}
    strata = {"c0": "cold", "c1": "cold", "c2": "cold", "c3": "warm", "c4": "warm", "c5": "warm"}
    p_mix = {"c0": 20, "c1": 20, "c2": 20, "c3": 100, "c4": 100, "c5": 100}
    f_mix = {c: 100 for c in c6}
    r_strat = evaluate_policy_vs_best_fixed(c6, p_mix, {"a": f_mix}, w_mix, cohort_strata=strata, n_bootstrap=500, seed=7)
    r_unstrat = evaluate_policy_vs_best_fixed(c6, p_mix, {"a": f_mix}, w_mix, n_bootstrap=500, seed=7)
    assert r_strat.resampling_design == "stratified_fixed_mixture"
    assert r_strat.point_ratio_exact == Fr(28, 100)
    assert r_strat.ci_low_exact == Fr(28, 100) and r_strat.ci_high_exact == Fr(28, 100)
    assert r_unstrat.resampling_design == "random_cohort_pairs" and r_unstrat.ci_high > r_unstrat.ci_low

    # Best-fixed estimand & simultaneous widening across 2 competing arms
    c8 = [f"c{i}" for i in range(8)]
    w8 = {c: Fr(1, 8) for c in c8}
    fams8 = {c: [f"fam_{i}_{k}" for k in range(7)] for i, c in enumerate(c8)}
    row_c = {c: (100 if i < 4 else 200) for i, c in enumerate(c8)}
    atm_c = {c: (200 if i < 4 else 100) for i, c in enumerate(c8)}
    prp_c = {c: 110 for c in c8}
    res_2 = evaluate_policy_vs_best_fixed(c8, prp_c, {"row": row_c, "atm": atm_c}, w8, cohort_family_ids=fams8, n_bootstrap=2000, seed=101)
    res_1 = evaluate_policy_vs_best_fixed(c8, prp_c, {"row": row_c}, w8, cohort_family_ids=fams8, n_bootstrap=2000, seed=101)
    assert res_2.best_fixed_mixture_cost == 150.0 and res_2.point_ratio_exact == Fr(11, 15)
    assert res_2.simultaneous_critical_value > res_1.simultaneous_critical_value
    assert res_2.ci_high > res_1.ci_high

    # Duplicate cohorts & overlapping families rejected
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_policy_vs_best_fixed(["c0", "c0"], {"c0": 1}, {"a": {"c0": 1}}, {"c0": 1})
    bad_fams = dict(fams8); bad_fams["c1"] = list(fams8["c0"])
    with pytest.raises(ValueError, match="Overlapping"):
        evaluate_policy_vs_best_fixed(c8, prp_c, {"row": row_c}, w8, cohort_family_ids=bad_fams, n_bootstrap=200)


def test_m8_4_exact_rational_boundaries_zero_float_rounding_flips():
    """Verify ALL 6 S1-R8 M8-4 constant-cohort boundary witnesses pass exact rational semantics!"""
    c6 = [f"c{i}" for i in range(6)]
    w6_float = {c: 1.0 / 6.0 for c in c6}

    # 1. Six equal weights, 20/25 -> exact 4/5 (0.80) -> Row 2!
    bf_80 = evaluate_policy_vs_best_fixed(c6, {c: 20 for c in c6}, {"a": {c: 25 for c in c6}}, w6_float, n_bootstrap=200, seed=1)
    assert bf_80.ci_high_exact == Fr(4, 5)
    dec_80 = evaluate_decision_precedence(
        L_B=bf_80.ci_low_exact, U_B=bf_80.ci_high_exact, H_holds=True, native_X_holds=True, same_oracle_X_holds=True,
        integrity_invariance_passed=True, regime_b_utility_matched=True, dev_separation_and_proxy_passed=True, n_independent_cohorts=6,
    )
    assert dec_80.precedence_row == 2 and dec_80.outcome == "proceed_deployment_win"

    # 2. 45/50 -> exact 9/10 (0.90) -> does NOT trigger strict L_B > 0.90!
    bf_90 = evaluate_policy_vs_best_fixed(c6, {c: 45 for c in c6}, {"a": {c: 50 for c in c6}}, w6_float, n_bootstrap=200, seed=1)
    assert bf_90.ci_low_exact == Fr(9, 10)
    dec_90 = evaluate_decision_precedence(
        L_B=bf_90.ci_low_exact, U_B=bf_90.ci_high_exact, H_holds=True, native_X_holds=False, same_oracle_X_holds=False,
        integrity_invariance_passed=True, regime_b_utility_matched=True, dev_separation_and_proxy_passed=True, n_independent_cohorts=6,
    )
    assert dec_90.precedence_row == 4

    # 3. 95/100 -> exact 19/20 (0.95) -> inclusive U_B <= 0.95!
    bf_95 = evaluate_policy_vs_best_fixed(c6, {c: 95 for c in c6}, {"a": {c: 100 for c in c6}}, w6_float, n_bootstrap=200, seed=1)
    assert bf_95.ci_high_exact == Fr(19, 20)

    # 4. Constant ratio 0.1 contains itself exactly!
    bf_01 = evaluate_policy_vs_best_fixed(c6, {c: 1 for c in c6}, {"a": {c: 10 for c in c6}}, w6_float, n_bootstrap=200, seed=1)
    assert bf_01.ci_low <= bf_01.point_ratio <= bf_01.ci_high and bf_01.ci_low_exact == Fr(1, 10)

    # 5. Utility exact 59/100 vs 60/100, margin 0.01 -> exact -1/100 >= -1/100 -> PASS! (and relaxed margin 0.2 rejected!)
    ni_eq = check_regime_b_utility_noninferiority(
        c6, {c: Fr(59, 100) for c in c6}, {c: Fr(60, 100) for c in c6}, w6_float, noninferiority_margin=0.01, n_bootstrap=200, seed=1
    )
    assert ni_eq.passed is True and ni_eq.ci_low_exact == Fr(-1, 100)
    with pytest.raises(ValueError, match="0.01"):
        check_regime_b_utility_noninferiority(
            c6, {c: 0.50 for c in c6}, {c: 0.60 for c in c6}, w6_float, noninferiority_margin=0.2, n_bootstrap=200,
        )

    # 6. H exact 5%: prosp=96, naive=101, oracle=1 -> H TRUE!
    h_exact = evaluate_hypothesis_H(
        c6, {c: 96 for c in c6}, {c: 101 for c in c6}, {c: 1 for c in c6}, w6_float, n_bootstrap=200, seed=1
    )
    assert h_exact.holds is True and h_exact.relative_regret_reduction_exact == Fr(1, 20)

    # 7. X exact 5%: faster=95, slower=100 on both sides -> X TRUE!
    r_c = ["r0", "r1", "r2"]
    a_c = ["a0", "a1", "a2"]
    w3 = {c: 1.0 / 3.0 for c in r_c}
    w3a = {c: 1.0 / 3.0 for c in a_c}
    x_exact = evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=r_c, row_wins_lazy_row_costs={c: 95 for c in r_c}, row_wins_atomic_cell_costs={c: 100 for c in r_c}, row_wins_weights=w3,
        atom_wins_cohort_ids=a_c, atom_wins_lazy_row_costs={c: 100 for c in a_c}, atom_wins_atomic_cell_costs={c: 95 for c in a_c}, atom_wins_weights=w3a,
        n_bootstrap=200, seed=1,
    )
    assert x_exact.crossover_verified is True and x_exact.native_X_holds is True


def test_m8_5_m8_6_confirmatory_provenance_gate_and_intervention_bound_X():
    c6 = [f"c{i}" for i in range(6)]
    w6 = {c: Fr(1, 6) for c in c6}
    fams6 = {c: [f"fam_{i}_{k}" for k in range(3)] for i, c in enumerate(c6)}
    strata6 = {c: ("cold" if i < 3 else "warm") for i, c in enumerate(c6)}
    r_c = c6[:3]
    a_c = c6[3:]
    w3_r = {c: Fr(1, 3) for c in r_c}
    w3_a = {c: Fr(1, 3) for c in a_c}

    row_costs = {c: (70 if i < 3 else 250) for i, c in enumerate(c6)}
    atm_costs = {c: (250 if i < 3 else 70) for i, c in enumerate(c6)}
    full_costs = {c: 180 for c in c6}
    prosp_costs = {c: 75 for c in c6}
    naive_costs = {c: atm_costs[c] for c in c6}
    menu = {"fixed_lazy_row": row_costs, "fixed_atomic_cell": atm_costs, "fixed_full_no_proxy": full_costs}

    def _build_bundle(
        prov: str, *, use_menu_H: bool = True, commit_X: bool = True,
        x_kind: str = "native_regime_a", include_full: bool = True,
        committed_margin: object = 0.01,
    ):
        cur_menu = menu if include_full else {"fixed_lazy_row": row_costs, "fixed_atomic_cell": atm_costs}
        bf = evaluate_policy_vs_best_fixed(
            c6, prosp_costs, cur_menu, w6, cohort_family_ids=fams6, cohort_strata=strata6,
            regime="B_deployment_normal", timing_provenance=prov, n_bootstrap=500, seed=10,
        )
        ut = check_regime_b_utility_noninferiority(
            c6, {c: 0.70 for c in c6}, {c: 0.70 for c in c6}, w6,
            cohort_family_ids=fams6, cohort_strata=strata6,
            regime="B_deployment_normal", timing_provenance=prov, n_bootstrap=500, seed=11,
        )
        if use_menu_H:
            hh = evaluate_hypothesis_H_from_menu(
                c6, prosp_costs, naive_costs, cur_menu, w6, cohort_family_ids=fams6, cohort_strata=strata6,
                timing_provenance=prov, n_bootstrap=500, seed=12,
            )
        else:
            hh = evaluate_hypothesis_H(
                c6, prosp_costs, naive_costs, {c: 70 for c in c6}, w6, cohort_family_ids=fams6,
                timing_provenance=prov, n_bootstrap=500, seed=12,
            )
        xx = evaluate_hypothesis_X(
            evidence_kind=x_kind,
            row_wins_cohort_ids=r_c, row_wins_lazy_row_costs={c: row_costs[c] for c in r_c}, row_wins_atomic_cell_costs={c: atm_costs[c] for c in r_c}, row_wins_weights=w3_r, row_wins_family_ids={c: fams6[c] for c in r_c},
            atom_wins_cohort_ids=a_c, atom_wins_lazy_row_costs={c: row_costs[c] for c in a_c}, atom_wins_atomic_cell_costs={c: atm_costs[c] for c in a_c}, atom_wins_weights=w3_a, atom_wins_family_ids={c: fams6[c] for c in a_c},
            timing_provenance=prov,
            prespecified_manifest_sha256=(compute_x_sign_plan_sha256(x_kind, r_c, a_c) if commit_X else None),
            n_bootstrap=500, seed=13,
        )
        return ConfirmatoryStudyBundle(
            regime_b_best_fixed=bf, regime_b_utility=ut, hypothesis_H=hh, hypothesis_X=xx,
            required_fixed_menu=frozenset(cur_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            committed_regime_b_margin=committed_margin,  # type: ignore[arg-type]
        )

    # 1. SYNTHETIC (simulated_model) evidence MUST BE HELD at Row 1 — NEVER authorizing GPU expansion!
    dec_sim = evaluate_confirmatory_preregistered_decision(_build_bundle("simulated_model"))
    assert dec_sim.precedence_row == 1 and dec_sim.authorize_gpu_expansion is False
    assert any("non_measured_timing_provenance" in r for r in dec_sim.hold_reasons)

    # 2. Non-menu-derived H or unprecommitted X MUST BE HELD at Row 1!
    dec_no_menu = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall", use_menu_H=False))
    assert dec_no_menu.precedence_row == 1 and "H_oracle_not_derived_from_locked_menu" in dec_no_menu.hold_reasons
    dec_no_commit = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall", commit_X=False))
    assert dec_no_commit.precedence_row == 1 and "X_signs_not_precommitted" in dec_no_commit.hold_reasons

    # 3. Constructed X with measured_wall drops to Row 4 (NEVER Row 2!)
    dec_constr = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall", x_kind="constructed_stress"))
    assert dec_constr.precedence_row == 4 and dec_constr.authorize_gpu_expansion is False
    assert dec_constr.constructed_crossover_explicitly_labeled is True

    # 4. Fully verified measured_wall Regime-B bundle reaches Row 2!
    dec_ok = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall"))
    assert dec_ok.precedence_row == 2 and dec_ok.authorize_gpu_expansion is True and dec_ok.is_confirmatory_eligible is True

    # 4b. S1-R10 M8 regressions: omitting fixed_full_no_proxy OR missing committed_regime_b_margin -> Row 1 HOLD!
    dec_no_full = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall", include_full=False))
    assert dec_no_full.precedence_row == 1 and dec_no_full.authorize_gpu_expansion is False
    dec_no_margin = evaluate_confirmatory_preregistered_decision(_build_bundle("measured_wall", committed_margin=None))
    assert dec_no_margin.precedence_row == 1 and "missing_committed_regime_b_margin" in dec_no_margin.hold_reasons

    # 4c. Public evaluate_decision_precedence accepts NO internal override kwarg!
    with pytest.raises(TypeError):
        evaluate_decision_precedence(_confirmatory_eligible=True)  # type: ignore[call-arg]

    # 5. evaluate_decision_precedence handles omitted keywords (Row 1, NO TypeError) and 10**1000 (Row 3, NO OverflowError)!
    dec_empty = evaluate_decision_precedence()
    assert dec_empty.precedence_row == 1 and dec_empty.outcome == "engineering_hold"
    dec_huge = evaluate_decision_precedence(
        L_B=10**1000, U_B=10**1000, H_holds=False, native_X_holds=False, same_oracle_X_holds=False,
        integrity_invariance_passed=True, regime_b_utility_matched=True, dev_separation_and_proxy_passed=True, n_independent_cohorts=6,
    )
    assert dec_huge.precedence_row == 3

    # 6. Receipt-bound evaluate_hypothesis_X_from_interventions
    dev_t = make_synthetic_appworld_split("dev")
    roster_sha = compute_harness_roster_sha256(make_default_full_harnesses())
    cm = ServingCostModel(300.0, 15000.0, 200.0, 1000.0, 100.0)
    rates = [0.76, 0.48, 0.42, 0.36]
    row_ints, atm_ints = [], []
    for k in range(2):
        sub = dev_t[k * 24 : (k + 1) * 24]
        ch = [[1 if ((i * 37 + c * 11 + k) % 24) < round(rates[c] * 24) else 0 for c in range(4)] for i in range(24)]
        be = SimulatedServingBackend(ch, ch, cm)
        row_ints.append(run_same_matrix_residency_intervention(f"c{k}", sub, 4, [3, 0, 1, 2], "fixed_lazy_row", be, harness_roster_sha256=roster_sha))
        atm_ints.append(run_same_matrix_residency_intervention(f"c{k}", sub, 4, [3, 0, 1, 2], "fixed_atomic_cell", be, harness_roster_sha256=roster_sha))
    x_int = evaluate_hypothesis_X_from_interventions(
        row_ints, atm_ints, {"c0": Fr(1, 2), "c1": Fr(1, 2)},
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("same_matrix_intervention", ["c0", "c1"], ["c0", "c1"]),
        n_bootstrap=200, seed=5,
    )
    assert x_int.evidence_kind == "same_matrix_intervention"
    assert x_int.intervention_receipts_verified is True and x_int.native_X_holds is False


def test_five_row_decision_precedence_boundaries():
    base_ok = dict(
        integrity_invariance_passed=True, regime_b_utility_matched=True,
        dev_separation_and_proxy_passed=True, n_independent_cohorts=6,
    )
    # Row 3 strictly precedes Row 4 at [0.91, 0.94]
    r3 = evaluate_decision_precedence(L_B=0.91, U_B=0.94, H_holds=True, native_X_holds=True, same_oracle_X_holds=True, **base_ok)
    assert r3.precedence_row == 3 and r3.outcome == "stop_deployment_expansion_retain_regime_a"
    # Row 5 at [0.85, 0.99] without same_oracle_X
    r5 = evaluate_decision_precedence(L_B=0.85, U_B=0.99, H_holds=True, native_X_holds=False, same_oracle_X_holds=False, **base_ok)
    assert r5.precedence_row == 5 and r5.outcome == "inconclusive_no_expansion"
    # S1-R9 M8 regression: bare evaluate_decision_precedence is descriptive-only (NEVER authorizes GPU expansion!)
    r2_bare = evaluate_decision_precedence(L_B=0.70, U_B=0.79, H_holds=True, native_X_holds=True, same_oracle_X_holds=True, **base_ok)
    assert r2_bare.precedence_row == 2 and r2_bare.outcome == "proceed_deployment_win"
    assert r2_bare.authorize_gpu_expansion is False and r2_bare.is_confirmatory_eligible is False


def test_s1_r9_mixture_binding_cross_arm_intervention_pairing_and_sub_ulp_ni():
    """
    S1-R9 M8 regressions:
      1. Utility evaluated on mismatched weights (3%/97% vs 50%/50%) HELD at Row 1!
      2. H evaluated on unrelated locked menu HELD at Row 1!
      3. Mismatched committed_regime_b_margin HELD at Row 1!
      4. evaluate_hypothesis_X_from_interventions rejects mismatched task slices / oracle matrices with same alias!
      5. Sub-ULP non-inferiority witness (Fr(1,2) vs Fr(49,100) - Fr(i+1, 10**32)) FAILS NI strictly!
    """
    c6 = [f"c{i}" for i in range(6)]
    w_even = {c: Fr(1, 6) for c in c6}
    w_skew = {c: (Fr(1, 100) if i < 3 else Fr(97, 300)) for i, c in enumerate(c6)}
    fams6 = {c: [f"fam_{i}_{k}" for k in range(3)] for i, c in enumerate(c6)}
    strata6 = {c: ("cold" if i < 3 else "warm") for i, c in enumerate(c6)}
    row_c = {c: (70 if i < 3 else 250) for i, c in enumerate(c6)}
    atm_c = {c: (250 if i < 3 else 70) for i, c in enumerate(c6)}
    prosp_c = {c: 75 for c in c6}
    naive_c = {c: atm_c[c] for c in c6}
    menu = {"fixed_lazy_row": row_c, "fixed_atomic_cell": atm_c}
    alt_menu = {"fixed_lazy_row": {c: v + 1 for c, v in row_c.items()}, "fixed_atomic_cell": atm_c}

    bf = evaluate_policy_vs_best_fixed(
        c6, prosp_c, menu, w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=200, seed=10,
    )
    ut_ok = check_regime_b_utility_noninferiority(
        c6, {c: 0.70 for c in c6}, {c: 0.70 for c in c6}, w_even,
        cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=200, seed=11,
    )
    ut_bad_w = check_regime_b_utility_noninferiority(
        c6, {c: 0.70 for c in c6}, {c: 0.70 for c in c6}, w_skew,
        cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=200, seed=11,
    )
    hh_ok = evaluate_hypothesis_H_from_menu(
        c6, prosp_c, naive_c, menu, w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        timing_provenance="measured_wall", n_bootstrap=200, seed=12,
    )
    hh_bad_menu = evaluate_hypothesis_H_from_menu(
        c6, prosp_c, naive_c, alt_menu, w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        timing_provenance="measured_wall", n_bootstrap=200, seed=12,
    )
    xx = evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=c6[:3], row_wins_lazy_row_costs={c: row_c[c] for c in c6[:3]}, row_wins_atomic_cell_costs={c: atm_c[c] for c in c6[:3]}, row_wins_weights={c: Fr(1, 3) for c in c6[:3]}, row_wins_family_ids={c: fams6[c] for c in c6[:3]},
        atom_wins_cohort_ids=c6[3:], atom_wins_lazy_row_costs={c: row_c[c] for c in c6[3:]}, atom_wins_atomic_cell_costs={c: atm_c[c] for c in c6[3:]}, atom_wins_weights={c: Fr(1, 3) for c in c6[3:]}, atom_wins_family_ids={c: fams6[c] for c in c6[3:]},
        timing_provenance="measured_wall",
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("native_regime_a", c6[:3], c6[3:]),
        n_bootstrap=200, seed=13,
    )

    # 1. Utility weights mismatch -> Row 1 HOLD!
    d_w = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf, regime_b_utility=ut_bad_w, hypothesis_H=hh_ok, hypothesis_X=xx,
        required_fixed_menu=frozenset(menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
    ))
    assert d_w.precedence_row == 1 and "mismatched_locked_weights_across_best_fixed_utility_H" in d_w.hold_reasons

    # 2. H locked menu mismatch -> Row 1 HOLD!
    d_m = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf, regime_b_utility=ut_ok, hypothesis_H=hh_bad_menu, hypothesis_X=xx,
        required_fixed_menu=frozenset(menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
    ))
    assert d_m.precedence_row == 1 and "mismatched_locked_menu_between_best_fixed_and_H" in d_m.hold_reasons

    # 3. Committed margin mismatch -> Row 1 HOLD!
    d_mg = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf, regime_b_utility=ut_ok, hypothesis_H=hh_ok, hypothesis_X=xx,
        required_fixed_menu=frozenset(menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=0.005,
    ))
    assert d_mg.precedence_row == 1 and any("utility_margin_mismatch_vs_committed_regime_b" in r for r in d_mg.hold_reasons)

    # 4. Cross-arm intervention pairing rejects mismatched task slices with same cohort alias!
    dev_t = make_synthetic_appworld_split("dev")
    roster_sha = compute_harness_roster_sha256(make_default_full_harnesses())
    cm = ServingCostModel(300.0, 15000.0, 200.0, 1000.0, 100.0)
    ch12 = [[1, 0, 0, 0]] * 9 + [[0, 1, 0, 0]] * 3
    be12 = SimulatedServingBackend(ch12, ch12, cm)
    r_int0 = run_same_matrix_residency_intervention("c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_lazy_row", be12, harness_roster_sha256=roster_sha)
    r_int1 = run_same_matrix_residency_intervention("c1", dev_t[24:36], 4, [3, 0, 1, 2], "fixed_lazy_row", be12, harness_roster_sha256=roster_sha)
    a_int0_diff = run_same_matrix_residency_intervention("c0", dev_t[12:24], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12, harness_roster_sha256=roster_sha)
    a_int1 = run_same_matrix_residency_intervention("c1", dev_t[24:36], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12, harness_roster_sha256=roster_sha)
    x_int_plan_sha = compute_x_sign_plan_sha256("same_matrix_intervention", ["c0", "c1"], ["c0", "c1"])
    with pytest.raises(ValueError, match="task_manifest"):
        evaluate_hypothesis_X_from_interventions(
            [r_int0, r_int1], [a_int0_diff, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # 5. Sub-ULP non-inferiority witness strictly FAILS NI (never falsely rounds to -0.01 and passes!)
    ni_sub_ulp = check_regime_b_utility_noninferiority(
        c6,
        {c: Fr(49, 100) - Fr(i + 1, 10**32) for i, c in enumerate(c6)},
        {c: Fr(1, 2) for c in c6},
        w_even,
        noninferiority_margin=Fr(1, 100),
        n_bootstrap=200,
        seed=1,
    )
    assert ni_sub_ulp.passed is False
    assert ni_sub_ulp.ci_low_exact < Fr(-1, 100)

    # 6. S1-R10 M8 exact boundary witness at -0.01 (3x -0.05, 3x +0.19, B=1000, seed=0) -> exact -1/100 PASS!
    u_p_ex = {c: (Fr(45, 100) if i < 3 else Fr(69, 100)) for i, c in enumerate(c6)}
    u_r_ex = {c: Fr(50, 100) for c in c6}
    ni_exact_boundary = check_regime_b_utility_noninferiority(
        c6, u_p_ex, u_r_ex, w_even, noninferiority_margin=Fr(1, 100), n_bootstrap=1000, seed=0,
    )
    assert ni_exact_boundary.ci_low_exact == Fr(-1, 100) and ni_exact_boundary.passed is True

    # 7. S1-R10 M8 best-fixed scale-invariance witness at 0.80: x1 vs x10 IDENTICAL and BOTH < 4/5!
    p_near80 = {c: (Fr(4, 5) - Fr(3, 10**25) if i < 3 else Fr(4, 5) - Fr(1, 10**25)) for i, c in enumerate(c6)}
    f_near80 = {c: Fr(1) for c in c6}
    bf_u1 = evaluate_policy_vs_best_fixed(c6, p_near80, {"a": f_near80}, w_even, n_bootstrap=500, seed=0)
    bf_u10 = evaluate_policy_vs_best_fixed(
        c6, {c: v * 10 for c, v in p_near80.items()}, {"a": {c: Fr(10) for c in c6}}, w_even, n_bootstrap=500, seed=0
    )
    assert bf_u1.ci_high_exact < Fr(4, 5)
    assert bf_u10.ci_high_exact == bf_u1.ci_high_exact < Fr(4, 5)

    # 8. S1-R10/R11 M8 regressions: cross-arm backend_revision mismatch, swapped cold record,
    #    differing shared-cell trace digest, foreign native-X cohort, and 80-digit boundary fidelity!
    be12_alt = SimulatedServingBackend(ch12, ch12, cm, backend_revision="different_backend_rev")
    a_int0_rev = run_same_matrix_residency_intervention("c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12_alt, harness_roster_sha256=roster_sha)
    with pytest.raises(ValueError, match="backend_revision"):
        evaluate_hypothesis_X_from_interventions(
            [r_int0, r_int1], [a_int0_rev, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # Swapped cold record from another cohort (r_int1.cold_record put into r_int0) MUST be rejected!
    import dataclasses
    with pytest.raises(ValueError, match="cohort_id mismatch"):
        dataclasses.replace(r_int0, cold_record=r_int1.cold_record)

    # Shared cell trace mismatch between Row and Atomic arms on the SAME cohort MUST be rejected!
    class DiffTokenAtomicBackend(SimulatedServingBackend):
        def execute_cell_batch(self, tasks, batch):
            out, ms = super().execute_cell_batch(tasks, batch)
            for cell in batch:
                self.record_trace_event("alt_completion_tokens", cell=cell)
            return out, ms

    a_int0_difftok = run_same_matrix_residency_intervention(
        "c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_atomic_cell",
        DiffTokenAtomicBackend(ch12, ch12, cm), harness_roster_sha256=roster_sha,
    )
    with pytest.raises(ValueError, match="shared cell"):
        evaluate_hypothesis_X_from_interventions(
            [r_int0, r_int1], [a_int0_difftok, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # Native-X built from cohorts OUTSIDE the locked study MUST be HELD at Row 1!
    foreign_c = [f"ext_{i}" for i in range(6)]
    foreign_fams = {c: [f"efam_{i}_{k}" for k in range(3)] for i, c in enumerate(foreign_c)}
    xx_foreign = evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=foreign_c[:3], row_wins_lazy_row_costs={c: 70 for c in foreign_c[:3]}, row_wins_atomic_cell_costs={c: 250 for c in foreign_c[:3]}, row_wins_weights={c: Fr(1, 3) for c in foreign_c[:3]}, row_wins_family_ids={c: foreign_fams[c] for c in foreign_c[:3]},
        atom_wins_cohort_ids=foreign_c[3:], atom_wins_lazy_row_costs={c: 250 for c in foreign_c[3:]}, atom_wins_atomic_cell_costs={c: 70 for c in foreign_c[3:]}, atom_wins_weights={c: Fr(1, 3) for c in foreign_c[3:]}, atom_wins_family_ids={c: foreign_fams[c] for c in foreign_c[3:]},
        timing_provenance="measured_wall",
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("native_regime_a", foreign_c[:3], foreign_c[3:]),
        n_bootstrap=200, seed=13,
    )
    full_menu = {"fixed_lazy_row": row_c, "fixed_atomic_cell": atm_c, "fixed_full_no_proxy": {c: 180 for c in c6}}
    bf_full = evaluate_policy_vs_best_fixed(
        c6, prosp_c, full_menu, w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=200, seed=10,
    )
    hh_full = evaluate_hypothesis_H_from_menu(
        c6, prosp_c, naive_c, full_menu, w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        timing_provenance="measured_wall", n_bootstrap=200, seed=12,
    )
    d_for_x = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_full, regime_b_utility=ut_ok, hypothesis_H=hh_full, hypothesis_X=xx_foreign,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=0.01,
    ))
    assert d_for_x.precedence_row == 1 and any("native_X_cohorts_outside_locked_study" in r for r in d_for_x.hold_reasons)

    # 80-digit high-precision variable-arm CI preserves 1e-18 margin above 0.80 (never rounds down to 4/5!)
    p_hi80 = {c: (Fr(79, 100) if i < 3 else Fr(81, 100)) for i, c in enumerate(c6)}
    bf_v = evaluate_policy_vs_best_fixed(c6, p_hi80, {"a": {c: Fr(1) for c in c6}}, w_even, n_bootstrap=200, seed=0)
    # Scaling by a rational factor targeting U_B = 4/5 + 1e-18 MUST keep ci_high_exact > 4/5!
    target_scale = (Fr(4, 5) + Fr(1, 10**18)) / bf_v.ci_high_exact
    bf_scaled_80 = evaluate_policy_vs_best_fixed(
        c6, {c: v * target_scale for c, v in p_hi80.items()}, {"a": {c: Fr(1) for c in c6}}, w_even, n_bootstrap=200, seed=0
    )
    assert bf_scaled_80.ci_high_exact > Fr(4, 5)

    # 9. S1-R12 M8 regressions:
    #    a) Swapping row_wins and atom_wins with the SAME prespecified_manifest_sha256 MUST be rejected!
    plan_fwd = compute_x_sign_plan_sha256("native_regime_a", c6[:3], c6[3:])
    with pytest.raises(ValueError, match="does not match"):
        evaluate_hypothesis_X(
            evidence_kind="native_regime_a",
            row_wins_cohort_ids=c6[3:], row_wins_lazy_row_costs={c: atm_c[c] for c in c6[3:]}, row_wins_atomic_cell_costs={c: row_c[c] for c in c6[3:]}, row_wins_weights={c: Fr(1, 3) for c in c6[3:]}, row_wins_family_ids={c: fams6[c] for c in c6[3:]},
            atom_wins_cohort_ids=c6[:3], atom_wins_lazy_row_costs={c: atm_c[c] for c in c6[:3]}, atom_wins_atomic_cell_costs={c: row_c[c] for c in c6[:3]}, atom_wins_weights={c: Fr(1, 3) for c in c6[:3]}, atom_wins_family_ids={c: fams6[c] for c in c6[:3]},
            timing_provenance="measured_wall", prespecified_manifest_sha256=plan_fwd, n_bootstrap=100, seed=13,
        )

    #    b) Tampered HypothesisXResult with mismatched sign-plan hash MUST be rejected at construction
    #       AND HELD at Row 1 if mutated post-init!
    with pytest.raises(ValueError, match="prespecified_manifest_sha256"):
        dataclasses.replace(xx, prespecified_manifest_sha256=SHA_DUMMY)
    xx_tampered = dataclasses.replace(xx)
    object.__setattr__(xx_tampered, "prespecified_manifest_sha256", SHA_DUMMY)
    d_tamp = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_full, regime_b_utility=ut_ok, hypothesis_H=hh_full, hypothesis_X=xx_tampered,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=0.01,
    ))
    assert d_tamp.precedence_row == 1 and "X_sign_plan_hash_mismatch" in d_tamp.hold_reasons

    #    c) Incomplete cell_trace_digests_sha256 on hand-tampered intervention receipt MUST be rejected
    #       BOTH at construction AND if mutated post-init in M8!
    partial_ct = {(0, 0): next(iter(r_int0.cell_trace_digests_sha256.values()))}
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256|does not cover all purchased_cells"):
        dataclasses.replace(r_int0, cell_trace_digests_sha256=partial_ct)
    r_partial_only = dataclasses.replace(r_int0)
    object.__setattr__(r_partial_only, "cell_trace_digests_sha256", partial_ct)
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256|cell_trace_digests_sha256 envelope|incomplete per-cell trace coverage"):
        evaluate_hypothesis_X_from_interventions(
            [r_partial_only, r_int1], [a_int0_difftok, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    #    d) Extreme stratum weights (1 - 10^-100 vs 10^-100) MUST NOT collapse variation to degenerate L=U!
    w_ext = {
        "c0": (Fr(1) - Fr(1, 10**100)) / 3, "c1": (Fr(1) - Fr(1, 10**100)) / 3, "c2": (Fr(1) - Fr(1, 10**100)) / 3,
        "c3": Fr(1, 3 * 10**100), "c4": Fr(1, 3 * 10**100), "c5": Fr(1, 3 * 10**100),
    }
    p_ext = {
        "c0": Fr(4, 5), "c1": Fr(4, 5), "c2": Fr(4, 5),
        "c3": Fr(5, 10), "c4": Fr(8, 10), "c5": Fr(107, 100),
    }
    # Point ratio = 4/5 - 10^-101 < 4/5, while stratum 2 varies across [0.50, 0.80, 1.07] ->
    # true bootstrap upper bound U_B MUST exceed Fr(4, 5) with positive critical value!
    bf_ext = evaluate_policy_vs_best_fixed(
        c6, p_ext, {"a": {c: Fr(1) for c in c6}}, w_ext, cohort_strata=strata6, n_bootstrap=500, seed=7,
    )
    assert bf_ext.point_ratio_exact < Fr(4, 5)
    assert bf_ext.simultaneous_critical_value > 0.0
    assert bf_ext.ci_low_exact < bf_ext.point_ratio_exact < Fr(4, 5) < bf_ext.ci_high_exact

    # 10. S1-R13 M8 regressions:
    #     a) Stale/contradictory UtilityNoninferiorityResult (ci_low=-2/100 with passed=True) rejected!
    with pytest.raises(ValueError, match="Contradictory UtilityNoninferiorityResult"):
        dataclasses.replace(ut_ok, ci_low=-0.02, ci_high=-0.02, ci_low_exact=Fr(-2, 100), ci_high_exact=Fr(-2, 100), passed=True)
    #     Even bypassing __post_init__ via object.__setattr__ MUST still be HELD at Row 1!
    ut_forged = dataclasses.replace(ut_ok)
    object.__setattr__(ut_forged, "ci_low_exact", Fr(-2, 100))
    object.__setattr__(ut_forged, "ci_high_exact", Fr(-2, 100))
    d_forged_ut = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_full, regime_b_utility=ut_forged, hypothesis_H=hh_full, hypothesis_X=xx,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=0.01,
    ))
    assert d_forged_ut.precedence_row == 1 and "internally_contradictory_utility_result" in d_forged_ut.hold_reasons

    #     b) Swapping a genuinely purchased cell out of purchased_cells & cell_trace_digests_sha256 for an
    #        unpurchased cell (keeping paid_cells & outcome_digest_sha256 unchanged!) MUST be rejected
    #        at construction AND if mutated post-init!
    assert len(r_int0.purchased_cells) < 12 * 4
    unpurchased = next(
        (i, c) for i in range(12) for c in range(4) if (i, c) not in set(r_int0.purchased_cells)
    )
    dropped = r_int0.purchased_cells[0]
    swapped_pcells = tuple(sorted((set(r_int0.purchased_cells) - {dropped}) | {unpurchased}))
    swapped_ct = {k: v for k, v in r_int0.cell_trace_digests_sha256.items() if k != dropped}
    swapped_ct[unpurchased] = "0" * 64
    with pytest.raises(ValueError, match="execution_trace_digest_sha256|ordered_batch_outcomes"):
        dataclasses.replace(r_int0, purchased_cells=swapped_pcells, cell_trace_digests_sha256=swapped_ct)
    r_swapped_cell = dataclasses.replace(r_int0)
    object.__setattr__(r_swapped_cell, "purchased_cells", swapped_pcells)
    object.__setattr__(r_swapped_cell, "cell_trace_digests_sha256", swapped_ct)
    a_int0_ok = run_same_matrix_residency_intervention("c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12, harness_roster_sha256=roster_sha)
    with pytest.raises(ValueError, match="execution_trace_digest_sha256|cell_trace_digests_sha256 envelope|tampered or incomplete"):
        evaluate_hypothesis_X_from_interventions(
            [r_swapped_cell, r_int1], [a_int0_ok, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # 11. S1-R14 M8 regressions:
    #     a) Contradictory float vs exact summary fields (costs 200/160, ratio 1.25 vs forged Fr(3,4)) rejected!
    bf_fail = evaluate_policy_vs_best_fixed(
        c6, {c: 200 for c in c6}, {"fixed_lazy_row": {c: 160 for c in c6}, "fixed_atomic_cell": {c: 160 for c in c6}, "fixed_full_no_proxy": {c: 180 for c in c6}},
        w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=200, seed=10,
    )
    with pytest.raises(ValueError, match="Contradictory BestFixedComparisonResult"):
        dataclasses.replace(bf_fail, point_ratio_exact=Fr(3, 4), ci_low_exact=Fr(3, 4), ci_high_exact=Fr(3, 4))
    bf_forged = dataclasses.replace(bf_fail)
    object.__setattr__(bf_forged, "point_ratio_exact", Fr(3, 4))
    object.__setattr__(bf_forged, "ci_low_exact", Fr(3, 4))
    object.__setattr__(bf_forged, "ci_high_exact", Fr(3, 4))
    d_forged_bf = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_forged, regime_b_utility=ut_ok, hypothesis_H=hh_full, hypothesis_X=xx,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=0.01,
    ))
    assert d_forged_bf.precedence_row == 1 and "internally_contradictory_best_fixed_result" in d_forged_bf.hold_reasons

    #     b) Intervention receipt with observed_path_invariance_verified=False / non-empty failures rejected!
    with pytest.raises(ValueError, match="Contradictory ResidencyInterventionResult"):
        dataclasses.replace(r_int0, observed_path_invariance_verified=False, invariance_failures=("explicit trace mismatch",))

    #     c) Two-sided identical edit of a shared-cell trace digest leaving aggregate hashes unchanged rejected
    #        BOTH at construction AND if mutated post-init!
    shared_k = next(iter(set(r_int0.cell_trace_digests_sha256.keys()).intersection(a_int0_ok.cell_trace_digests_sha256.keys())))
    fake_d = "f" * 64
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256"):
        dataclasses.replace(r_int0, cell_trace_digests_sha256={**r_int0.cell_trace_digests_sha256, shared_k: fake_d})
    r_2edit = dataclasses.replace(r_int0)
    a_2edit = dataclasses.replace(a_int0_ok)
    object.__setattr__(r_2edit, "cell_trace_digests_sha256", {**r_int0.cell_trace_digests_sha256, shared_k: fake_d})
    object.__setattr__(a_2edit, "cell_trace_digests_sha256", {**a_int0_ok.cell_trace_digests_sha256, shared_k: fake_d})
    with pytest.raises(ValueError, match="compute_intervention_trace_envelope_sha256|cell_trace_digests_sha256 envelope"):
        evaluate_hypothesis_X_from_interventions(
            [r_2edit, r_int1], [a_2edit, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # 12. S1-R15 M8 regressions:
    #     a) Non-best-arm ratio forgery rejected!
    with pytest.raises(ValueError, match="Contradictory BestFixedComparisonResult"):
        dataclasses.replace(bf_full, per_arm_point_ratio={**bf_full.per_arm_point_ratio, "fixed_full_no_proxy": 0.01})

    #     b) Tiny-unit (1e-301 & 1e-320) BF ratio forgery (2.0 -> 0.75) rejected!
    for pwr in (301, 320):
        s_tiny = Fr(1, 10**pwr)
        bf_tiny = evaluate_policy_vs_best_fixed(
            c6, {c: 2 * s_tiny for c in c6}, {arm: {c: s_tiny for c in c6} for arm in full_menu}, w_even,
            cohort_family_ids=fams6, cohort_strata=strata6, regime="B_deployment_normal",
            timing_provenance="measured_wall", n_bootstrap=101, seed=10,
        )
        with pytest.raises(ValueError, match="Contradictory BestFixedComparisonResult"):
            dataclasses.replace(
                bf_tiny, point_ratio=0.75, point_ratio_exact=Fr(3, 4),
                ci_low=0.75, ci_high=0.75, ci_low_exact=Fr(3, 4), ci_high_exact=Fr(3, 4),
                per_arm_point_ratio={arm: 0.75 for arm in full_menu},
                per_arm_simultaneous_ci={arm: (0.75, 0.75) for arm in full_menu},
            )

    #     c) Tiny-unit (1e-301) H reversed regret direction rejected!
    s301 = Fr(1, 10**301)
    hh_tiny = evaluate_hypothesis_H_from_menu(
        c6, {c: 110 * s301 for c in c6}, {c: 105 * s301 for c in c6},
        {arm: {c: v * s301 for c, v in mp.items()} for arm, mp in full_menu.items()},
        w_even, cohort_family_ids=fams6, cohort_strata=strata6,
        timing_provenance="measured_wall", n_bootstrap=101, seed=12,
    )
    with pytest.raises(ValueError, match="Contradictory HypothesisHResult"):
        dataclasses.replace(
            hh_tiny, regret_diff_ms=-float(5 * s301),
            regret_diff_ci_low_ms=-float(5 * s301), regret_diff_ci_high_ms=-float(5 * s301),
            regret_diff_ci_low_exact=-5 * s301, regret_diff_ci_high_exact=-5 * s301,
            relative_regret_reduction=0.5, relative_regret_reduction_exact=Fr(1, 2), holds=True,
        )

    #     d) Impossible UtilityNoninferiorityResult CI [2.0, 3.0] AND impossible HypothesisXResult 200% saving rejected!
    with pytest.raises(ValueError, match="Contradictory UtilityNoninferiorityResult"):
        dataclasses.replace(ut_ok, ci_low=2.0, ci_high=3.0, ci_low_exact=Fr(2), ci_high_exact=Fr(3), passed=True)
    with pytest.raises(ValueError, match="Contradictory HypothesisXResult"):
        dataclasses.replace(
            xx, row_side_rel_saving=2.0, row_side_rel_saving_exact=Fr(2),
            row_side_ci_low=2.0, row_side_ci_high=3.0,
            row_side_ci_low_exact=Fr(2), row_side_ci_high_exact=Fr(3),
        )

    #     e) Cross-state warm/cold used_statistical_elimination AND winner_cohort_tgc (1.0 vs 0.0) mismatch rejected!
    r_int0_ref = run_same_matrix_residency_intervention(
        "c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_lazy_row", be12, harness_roster_sha256=roster_sha, evaluate_reference=True,
    )
    with pytest.raises(ValueError, match="warm_record and cold_record outcomes/settings/flags disagree"):
        dataclasses.replace(
            r_int0_ref, cold_record=dataclasses.replace(
                r_int0_ref.cold_record,
                globally_determined=False,
                determined_among_survivors=True,
                used_statistical_elimination=True,
            )
        )
    with pytest.raises(ValueError, match="warm_record and cold_record outcomes/settings/flags disagree"):
        dataclasses.replace(
            r_int0_ref, cold_record=dataclasses.replace(r_int0_ref.cold_record, winner_cohort_tgc=10 / 12)
        )
    # Also verify blinded protected-split interventions work end-to-end in evaluate_hypothesis_X_from_interventions!
    from gateaudit.runner import Phase2ReleaseAuthorization
    tn_tasks24 = make_synthetic_appworld_split("test_normal")[:24]
    tn_auth_x = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="d" * 64, harness_roster_sha256=roster_sha, selector_model_sha256="e" * 64,
    )
    be_tn = SimulatedServingBackend(ch12, ch12, cm)
    r_tn = [
        run_same_matrix_residency_intervention(
            f"tn{k}", tn_tasks24[k * 12 : (k + 1) * 12], 4, [3, 0, 1, 2], "fixed_lazy_row", be_tn,
            harness_roster_sha256=roster_sha, blind_release_mode=True, release_authorization=tn_auth_x,
        )
        for k in range(2)
    ]
    a_tn = [
        run_same_matrix_residency_intervention(
            f"tn{k}", tn_tasks24[k * 12 : (k + 1) * 12], 4, [3, 0, 1, 2], "fixed_atomic_cell", be_tn,
            harness_roster_sha256=roster_sha, blind_release_mode=True, release_authorization=tn_auth_x,
        )
        for k in range(2)
    ]
    assert all(iv.outcomes_blinded and iv.ordered_batch_outcomes == () for iv in r_tn + a_tn)
    x_tn = evaluate_hypothesis_X_from_interventions(
        r_tn, a_tn, {"tn0": Fr(1, 2), "tn1": Fr(1, 2)},
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("same_matrix_intervention", ["tn0", "tn1"], ["tn0", "tn1"]),
        n_bootstrap=100,
    )
    assert x_tn.intervention_receipts_verified is True

    # 13. S1-R16 M8 regressions:
    #     a) Duplicate cohort IDs (4 unique cohorts padded to 6) MUST be rejected at construction AND
    #        even if mutated post-init MUST NOT bypass the >= 6 independent cohorts gate!
    c4 = ("a", "b", "c", "d")
    w4 = {c: Fr(1, 4) for c in c4}
    fm4 = {c: (f"{c}_fam",) for c in c4}
    st4 = {c: ("left" if i < 2 else "right") for i, c in enumerate(c4)}
    menu4 = {
        "fixed_lazy_row": {c: (8 if i < 2 else 20) for i, c in enumerate(c4)},
        "fixed_atomic_cell": {c: (20 if i < 2 else 8) for i, c in enumerate(c4)},
        "fixed_full_no_proxy": {c: 25 for c in c4},
    }
    bf4 = evaluate_policy_vs_best_fixed(
        c4, {c: 10 for c in c4}, menu4, w4, cohort_family_ids=fm4, cohort_strata=st4,
        timing_provenance="measured_wall", n_bootstrap=100, seed=10,
    )
    ut4 = check_regime_b_utility_noninferiority(
        c4, {c: Fr(1, 2) for c in c4}, {c: Fr(1, 2) for c in c4}, w4,
        cohort_family_ids=fm4, cohort_strata=st4, timing_provenance="measured_wall", n_bootstrap=100, seed=11,
    )
    hh4 = evaluate_hypothesis_H_from_menu(
        c4, {c: 10 for c in c4}, {c: 14 for c in c4}, menu4, w4,
        cohort_family_ids=fm4, cohort_strata=st4, timing_provenance="measured_wall", n_bootstrap=100, seed=12,
    )
    xx4 = evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=c4[:2], row_wins_lazy_row_costs={c: 8 for c in c4[:2]},
        row_wins_atomic_cell_costs={c: 10 for c in c4[:2]}, row_wins_weights={c: Fr(1, 2) for c in c4[:2]},
        row_wins_family_ids={c: fm4[c] for c in c4[:2]},
        atom_wins_cohort_ids=c4[2:], atom_wins_lazy_row_costs={c: 10 for c in c4[2:]},
        atom_wins_atomic_cell_costs={c: 8 for c in c4[2:]}, atom_wins_weights={c: Fr(1, 2) for c in c4[2:]},
        atom_wins_family_ids={c: fm4[c] for c in c4[2:]},
        timing_provenance="measured_wall",
        prespecified_manifest_sha256=compute_x_sign_plan_sha256("native_regime_a", c4[:2], c4[2:]),
        n_bootstrap=100, seed=13,
    )
    dup6 = c4 + ("a", "b")
    for obj_i in (bf4, ut4, hh4):
        with pytest.raises(ValueError, match="unique non-empty strings"):
            dataclasses.replace(obj_i, cohort_ids=dup6, n_cohorts=6)
    bf4_f, ut4_f, hh4_f = dataclasses.replace(bf4), dataclasses.replace(ut4), dataclasses.replace(hh4)
    for o in (bf4_f, ut4_f, hh4_f):
        object.__setattr__(o, "cohort_ids", dup6)
        object.__setattr__(o, "n_cohorts", 6)
    d_dup = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf4_f, regime_b_utility=ut4_f, hypothesis_H=hh4_f, hypothesis_X=xx4,
        required_fixed_menu=frozenset(menu4.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=Fr(1, 100),
    ))
    assert d_dup.precedence_row == 1 and d_dup.authorize_gpu_expansion is False
    assert "duplicate_cohort_ids_in_study_receipts" in d_dup.hold_reasons

    #     b) Unequal residency treatments laundered via achieved_warm/cold_residency OR mismatched
    #        warm/cold delta settings MUST be rejected!
    r_6020 = run_same_matrix_residency_intervention(
        "c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_lazy_row", be12,
        harness_roster_sha256=roster_sha, warm_residency=0.6, cold_residency=0.2,
    )
    a_9500 = run_same_matrix_residency_intervention(
        "c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12,
        harness_roster_sha256=roster_sha, warm_residency=0.95, cold_residency=0.0,
    )
    with pytest.raises(ValueError, match="disagrees with sealed cache snapshots"):
        dataclasses.replace(a_9500, achieved_warm_residency=0.6, achieved_cold_residency=0.2)
    a_laundered = dataclasses.replace(a_9500)
    object.__setattr__(a_laundered, "achieved_warm_residency", 0.6)
    object.__setattr__(a_laundered, "achieved_cold_residency", 0.2)
    with pytest.raises(ValueError, match="disagrees with sealed cache snapshots"):
        evaluate_hypothesis_X_from_interventions(
            [r_6020, r_int1], [a_laundered, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )
    #     And warm/cold different audit settings (delta 1/20 vs 1/10) rejected!
    from gateaudit.runner import run_sealed_cohort_policy
    alt_cold = run_sealed_cohort_policy(
        "c0_cold", dev_t[:12], 4, [3, 0, 1, 2], "A_same_oracle_deterministic", "fixed_lazy_row",
        be12, harness_roster_sha256=roster_sha, delta=Fr(1, 10), audit_seed_provider=lambda _: r_int0.audit_seed,
    )
    with pytest.raises(ValueError, match="outcomes/settings/flags disagree|disagrees with sealed cache snapshots"):
        dataclasses.replace(
            r_int0, cold_record=alt_cold,
            warm_to_cold_delta_ms=alt_cold.total_critical_path_ms - r_int0.warm_record.total_critical_path_ms,
        )

    # 14. S1-R17 M8 regressions:
    #     a) All 4 result receipts reject n_bootstrap < 100 AND BestFixedComparisonResult rejects negative critical value!
    for obj_r in (bf_full, ut_ok, hh_ok, xx):
        with pytest.raises(ValueError, match="n_bootstrap"):
            dataclasses.replace(obj_r, n_bootstrap=0)
    with pytest.raises(ValueError, match="simultaneous_critical_value"):
        dataclasses.replace(bf_full, simultaneous_critical_value=-100.0)

    #     b) Hybrid ordinary + sub-ULP + constant arms MUST share ONE unified joint sup-t distribution
    #        so simultaneous bootstrap inclusion is >= 1 - alpha (95%)!
    import random as _rnd
    g_h = 32
    cs_h = tuple(f"ch_{i}" for i in range(g_h))
    w_h = {c: Fr(1, g_h) for c in cs_h}
    p_h = {c: Fr(1) for c in cs_h}
    large_h = [Fr(1) + Fr(2 * (i // 4) - 7, 20) for i in range(g_h)]
    tiny_h = [Fr(1) + Fr(2 * (i % 4) - 3, 10**14) for i in range(g_h)]
    menu_h = {
        "normal": dict(zip(cs_h, large_h)),
        "subulp": dict(zip(cs_h, tiny_h)),
        "constant": {c: Fr(2) for c in cs_h},
    }
    n_bh = 2000
    seed_h = 181
    res_h = evaluate_policy_vs_best_fixed(cs_h, p_h, menu_h, w_h, n_bootstrap=n_bh, seed=seed_h)
    res_1 = evaluate_policy_vs_best_fixed(cs_h, p_h, {"normal": menu_h["normal"]}, w_h, n_bootstrap=n_bh, seed=seed_h)
    assert res_h.simultaneous_critical_value > res_1.simultaneous_critical_value
    rng_h = _rnd.Random(seed_h)
    la_h, ua_h = res_h.per_arm_simultaneous_ci_exact["normal"]
    lb_h, ub_h = res_h.per_arm_simultaneous_ci_exact["subulp"]
    joint_ok = 0
    for _ in range(n_bh):
        ix = [rng_h.randrange(g_h) for _ in range(g_h)]
        ra = Fr(g_h) / sum((large_h[k] for k in ix), Fr(0))
        rb = Fr(g_h) / sum((tiny_h[k] for k in ix), Fr(0))
        if (la_h <= ra <= ua_h) and (lb_h <= rb <= ub_h):
            joint_ok += 1
    assert joint_ok / n_bh >= 0.95

    # 15. S1-R18 M8 regressions:
    #     a) Public evaluate_hypothesis_H / evaluate_hypothesis_X MUST NOT accept spoofable verification flags!
    with pytest.raises(TypeError):
        evaluate_hypothesis_H(
            c6, prosp_c, naive_c, {c: Fr(10) for c in c6}, w_even,
            _oracle_derived_from_menu=True, _locked_menu_sha256=bf_full.locked_menu_sha256,  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        evaluate_hypothesis_X(
            evidence_kind="same_matrix_intervention",
            row_wins_cohort_ids=c6[:3], row_wins_lazy_row_costs={c: 10 for c in c6[:3]},
            row_wins_atomic_cell_costs={c: 20 for c in c6[:3]}, row_wins_weights={c: Fr(1, 3) for c in c6[:3]},
            atom_wins_cohort_ids=c6[3:], atom_wins_lazy_row_costs={c: 20 for c in c6[3:]},
            atom_wins_atomic_cell_costs={c: 10 for c in c6[3:]}, atom_wins_weights={c: Fr(1, 3) for c in c6[3:]},
            _intervention_receipts_verified=True,  # type: ignore[call-arg]
        )
    #     b) Even dataclasses.replace forgery of H oracle_derived_from_menu=True + matching menu SHA with wrong
    #        oracle costs MUST be blocked at Row 1 by locked_menu_oracle_min_sha256 != oracle_costs_sha256!
    hh_wrong_ora = dataclasses.replace(
        evaluate_hypothesis_H(
            c6, {c: Fr(50) for c in c6}, {c: Fr(60) for c in c6}, {c: Fr(50) for c in c6}, w_even,
            cohort_family_ids=fams6, cohort_strata=strata6, timing_provenance="measured_wall",
            n_bootstrap=100, seed=18,
        ),
        oracle_derived_from_menu=True,
        locked_menu_sha256=bf_full.locked_menu_sha256,
        prospective_costs_sha256=bf_full.prospective_costs_sha256,
    )
    dec_wrong_ora = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_full, regime_b_utility=ut_ok, hypothesis_H=hh_wrong_ora, hypothesis_X=xx,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=Fr(1, 100),
    ))
    assert dec_wrong_ora.precedence_row == 1 and dec_wrong_ora.authorize_gpu_expansion is False
    assert "H_oracle_costs_mismatch_locked_menu_minima" in dec_wrong_ora.hold_reasons
    #     c) Forging HypothesisXResult.intervention_receipts_verified=True without 64-hex digest rejected!
    with pytest.raises(ValueError, match="intervention_receipts_digest_sha256"):
        dataclasses.replace(xx, evidence_kind="same_matrix_intervention", intervention_receipts_verified=True)

    # 16. S1-R19 M8 regressions:
    #     a) Non-64-hex commitment digests (e.g. "not-a-digest") rejected by constructors AND confirmatory gate!
    for obj_d in (bf_full, ut_ok, hh_ok):
        with pytest.raises(ValueError, match="64-hex SHA-256"):
            dataclasses.replace(obj_d, weights_sha256="not-a-digest")
    bf_nd, ut_nd, hh_nd = dataclasses.replace(bf_full), dataclasses.replace(ut_ok), dataclasses.replace(hh_ok)
    for o in (bf_nd, ut_nd, hh_nd):
        object.__setattr__(o, "weights_sha256", "not-a-digest")
    d_nd = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_nd, regime_b_utility=ut_nd, hypothesis_H=hh_nd, hypothesis_X=xx,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=Fr(1, 100),
    ))
    assert d_nd.precedence_row == 1 and d_nd.authorize_gpu_expansion is False
    assert "invalid_locked_weights_digest_across_best_fixed_utility_H" in d_nd.hold_reasons
    #     b) Intervention X receipts digest binds elapsed critical-path timings (changing costs changes digest)!
    x_int_a = evaluate_hypothesis_X_from_interventions(
        [r_int0, r_int1], [a_9500, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
        prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
    )
    be12_alt = SimulatedServingBackend(
        be12._cheap, be12._full, ServingCostModel(200.0, 40000.0, 200.0, 500.0, 50.0)
    )
    r_int0_alt = run_same_matrix_residency_intervention("c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_lazy_row", be12_alt, harness_roster_sha256=roster_sha)
    a_int0_alt = run_same_matrix_residency_intervention("c0", dev_t[:12], 4, [3, 0, 1, 2], "fixed_atomic_cell", be12_alt, harness_roster_sha256=roster_sha)
    x_int_b = evaluate_hypothesis_X_from_interventions(
        [r_int0_alt, r_int1], [a_int0_alt, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
        prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
    )
    assert x_int_a.intervention_receipts_digest_sha256 != x_int_b.intervention_receipts_digest_sha256

    # 17. S1-R20 M8 regressions:
    #     a) Stateful weights Mapping in evaluate_hypothesis_X_from_interventions MUST be read ONCE so
    #        receipts_digest and bootstrap statistics ALWAYS observe the exact same weights!
    from collections.abc import Mapping as _AbcMapping

    class _ReadOnceChangingWeights(_AbcMapping):
        def __init__(self):
            self.reads = {"c0": 0, "c1": 0}
        def __iter__(self):
            return iter(self.reads)
        def __len__(self):
            return 2
        def __getitem__(self, k):
            self.reads[k] += 1
            return ({"c0": Fr(99, 100), "c1": Fr(1, 100)} if self.reads[k] == 1 else {"c0": Fr(1, 100), "c1": Fr(99, 100)})[k]

    w_static = {"c0": Fr(99, 100), "c1": Fr(1, 100)}
    w_changing = _ReadOnceChangingWeights()
    x_stat = evaluate_hypothesis_X_from_interventions(
        [r_int0, r_int1], [a_9500, a_int1], w_static, prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100, seed=741,
    )
    x_chg = evaluate_hypothesis_X_from_interventions(
        [r_int0, r_int1], [a_9500, a_int1], w_changing, prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100, seed=741,
    )
    assert w_changing.reads == {"c0": 1, "c1": 1}
    assert x_chg == x_stat
    #     b) Malformed prespecified_manifest_sha256, invalid resampling_design/timing_provenance/regime,
    #        non-bool family_disjointness_verified, float n_cohorts, NaN H lower CI, and partial X exact CI rejected!
    for bad_sha in ("x", "g" * 64, "A" * 64, True):
        with pytest.raises(ValueError):
            dataclasses.replace(xx, prespecified_manifest_sha256=bad_sha)
    for obj_m in (bf_full, ut_ok, hh_full):
        with pytest.raises(ValueError):
            dataclasses.replace(obj_m, resampling_design="nonsense")
        with pytest.raises(ValueError):
            dataclasses.replace(obj_m, n_cohorts=6.0)
        with pytest.raises(ValueError):
            dataclasses.replace(obj_m, timing_provenance="nonsense")
        with pytest.raises(ValueError):
            dataclasses.replace(obj_m, family_disjointness_verified="yes")
    with pytest.raises(ValueError):
        dataclasses.replace(hh_full, regret_diff_ci_low_exact=None, regret_diff_ci_low_ms=float("nan"))
    with pytest.raises(ValueError):
        dataclasses.replace(xx, row_side_ci_low_exact=None, atom_side_ci_high_exact=Fr(-123))
    bf_bad_rd = dataclasses.replace(bf_full)
    object.__setattr__(bf_bad_rd, "resampling_design", "nonsense")
    d_bad_rd = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        regime_b_best_fixed=bf_bad_rd, regime_b_utility=ut_ok, hypothesis_H=hh_full, hypothesis_X=xx,
        required_fixed_menu=frozenset(full_menu.keys()), dev_screen_manifest_sha256=SHA_DUMMY,
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        committed_regime_b_margin=Fr(1, 100),
    ))
    assert d_bad_rd.precedence_row == 1 and d_bad_rd.authorize_gpu_expansion is False
    assert "mismatched_or_invalid_resampling_design_across_best_fixed_utility_H" in d_bad_rd.hold_reasons

    # 18. S1-R22 M8 regressions: omitting optional exact CI fields MUST still enforce H point-in-CI
    #     and strict bool + float-CI consistency on HypothesisXResult.crossover_verified!
    with pytest.raises(ValueError, match="lies outside float CI"):
        dataclasses.replace(
            hh_full, regret_diff_ci_low_exact=None, regret_diff_ci_low_ms=-300.0,
            regret_diff_ci_high_exact=Fr(-200), regret_diff_ci_high_ms=-200.0,
        )
    x_no_ex = dict(
        row_side_ci_low_exact=None, row_side_ci_high_exact=None,
        atom_side_ci_low_exact=None, atom_side_ci_high_exact=None,
    )
    with pytest.raises(ValueError, match="strict bool"):
        dataclasses.replace(xx, **x_no_ex, crossover_verified=1, row_side_ci_low=-0.1, atom_side_ci_low=-0.1)
    with pytest.raises(ValueError, match="crossover_verified=True"):
        dataclasses.replace(xx, **x_no_ex, crossover_verified=True, row_side_ci_low=-0.1, atom_side_ci_low=-0.1)

    # 19. S1-R23 M8 regressions:
    #     a) Zero-inclusive float CI (0.0) with absent exact CI fields MUST reject crossover_verified=True!
    with pytest.raises(ValueError, match="crossover_verified=True"):
        dataclasses.replace(xx, **x_no_ex, crossover_verified=True, row_side_ci_low=0.0, atom_side_ci_low=0.0)
    #     b) Malformed non-64-hex values in cohort_family_digests MUST be rejected even when family_disjointness_verified=False!
    with pytest.raises(ValueError, match="64-hex"):
        dataclasses.replace(
            xx, family_disjointness_verified=False,
            cohort_family_digests={c: "not-a-sha" for c in (xx.row_wins_cohort_ids + xx.atom_wins_cohort_ids)},
        )
    with pytest.raises(ValueError, match="64-hex"):
        dataclasses.replace(
            bf_full, family_disjointness_verified=False, family_partition_sha256=None,
            cohort_family_digests={c: "not-a-sha" for c in bf_full.cohort_ids},
        )

    # 20. S1-R24 M8 regression: stratified cross-stratum cancellation where EVERY stratified resample has
    #     exact ratio 4/5 (p_i = 0.8*a_i + 1 in stratum A, p_i = 0.8*a_i - 1 in stratum B with equal masses)
    #     MUST be recognized as exact constant ratio [4/5, 4/5] with ZERO 10^-97 Decimal ln() drift!
    c_can = ("s1a", "s1b", "s2a", "s2b")
    f_can = {"s1a": 10, "s1b": 20, "s2a": 10, "s2b": 20}
    p_can = {
        "s1a": Fr(4, 5) * 10 + 1, "s1b": Fr(4, 5) * 20 + 1,
        "s2a": Fr(4, 5) * 10 - 1, "s2b": Fr(4, 5) * 20 - 1,
    }
    w_can = {c: Fr(1, 4) for c in c_can}
    st_can = {"s1a": "A", "s1b": "A", "s2a": "B", "s2b": "B"}
    bf_can = evaluate_policy_vs_best_fixed(
        c_can, p_can, {"fixed_full_no_proxy": f_can}, w_can, cohort_strata=st_can, n_bootstrap=200, seed=9,
    )
    assert bf_can.point_ratio_exact == Fr(4, 5)
    assert bf_can.ci_low_exact == Fr(4, 5) and bf_can.ci_high_exact == Fr(4, 5)

    # 21. S1-R25 M8 regression: caller-owned cohort_ids iterable MUST be iterated strictly ONCE across BF, H-menu, and X!
    class _OnceOnlySeq:
        def __init__(self, items):
            self._items = tuple(items)
            self.iters = 0
        def __iter__(self):
            self.iters += 1
            if self.iters > 1:
                raise AssertionError(f"cohort_ids iterated {self.iters} times!")
            return iter(self._items)

    s_bf = _OnceOnlySeq(c_can)
    evaluate_policy_vs_best_fixed(
        s_bf, p_can, {"fixed_full_no_proxy": f_can}, w_can,
        cohort_family_ids={c: (f"fam_{c}",) for c in c_can}, cohort_strata=st_can, n_bootstrap=100, seed=1,
    )
    assert s_bf.iters == 1
    s_hm = _OnceOnlySeq(c_can)
    evaluate_hypothesis_H_from_menu(
        s_hm, f_can, f_can, {"fixed_full_no_proxy": p_can, "fixed_lazy_row": f_can}, w_can, n_bootstrap=100, seed=1,
    )
    assert s_hm.iters == 1
    s_xr = _OnceOnlySeq(("r1", "r2"))
    s_xa = _OnceOnlySeq(("a1", "a2"))
    plan_once = compute_x_sign_plan_sha256("native_regime_a", ("r1", "r2"), ("a1", "a2"))
    evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=s_xr, row_wins_lazy_row_costs={"r1": 80, "r2": 80}, row_wins_atomic_cell_costs={"r1": 100, "r2": 100}, row_wins_weights={"r1": Fr(1, 2), "r2": Fr(1, 2)},
        atom_wins_cohort_ids=s_xa, atom_wins_lazy_row_costs={"a1": 100, "a2": 100}, atom_wins_atomic_cell_costs={"a1": 80, "a2": 80}, atom_wins_weights={"a1": Fr(1, 2), "a2": Fr(1, 2)},
        prespecified_manifest_sha256=plan_once, n_bootstrap=100, seed=1,
    )
    assert s_xr.iters == 1 and s_xa.iters == 1

    # 22. S1-R27 M8 regression: near-constant arm with tiny 10^-210 within-stratum residual variation
    #     alongside an ordinary arm MUST NOT inject Decimal rounding noise into joint sup-t calibration!
    eps_r27 = Fr(1, 10**210)
    names_r27 = tuple(str(i) for i in range(6))
    w_r27 = {k: Fr(1, 6) for k in names_r27}
    st_r27 = {str(i): ("A" if i < 3 else "B") for i in range(6)}
    a_near = [10, 14, 18, 21, 24, 29]
    p_r27 = [Fr(4, 5) * x + (1 if i < 3 else -1) + [1, -1, 0, -1, 0, 1][i] * eps_r27 for i, x in enumerate(a_near)]
    a_ord = [Fr(11, 10) * x for x in [11, 23, 25, 13, 12, 17]]
    a_const = [2 * x for x in p_r27]
    bf_r27 = evaluate_policy_vs_best_fixed(
        names_r27,
        dict(zip(names_r27, p_r27)),
        {"near": dict(zip(names_r27, a_near)), "ordinary": dict(zip(names_r27, a_ord)), "constant": dict(zip(names_r27, a_const))},
        w_r27,
        cohort_strata=st_r27,
        seed=13,
        n_bootstrap=200,
    )
    assert bf_r27.simultaneous_critical_value > 2.06  # true high-precision crit ~2.0655 (NOT 1.7538!)
    assert bf_r27.ci_high_exact > Fr(19, 20)  # true global upper ~0.9584 > 0.95 (NOT 0.9387!)
    near_lo, near_hi = bf_r27.per_arm_simultaneous_ci_exact["near"]
    assert float(near_hi - near_lo) < 1e-210  # true near-arm CI width ~7.2e-212 (NOT 1.6e-98!)

    # 23. S1-R28 M8 regression: duplicate cohort_family_digests across distinct disjoint cohorts in HypothesisXResult rejected!
    with pytest.raises(ValueError, match="family_disjointness_verified vs cohort_family_digests"):
        dataclasses.replace(
            xx,
            cohort_family_digests={cid: SHA_DUMMY for cid in set(xx.row_wins_cohort_ids) | set(xx.atom_wins_cohort_ids)},
        )

    # 24. S1-R30 M8 regression: BestFixedComparisonResult rejects zero float denominator when exact receipts are absent!
    bf_r30_ok = evaluate_policy_vs_best_fixed(
        ("a", "b"), {"a": 75, "b": 75}, {"fixed": {"a": 160, "b": 160}}, {"a": Fr(1, 2), "b": Fr(1, 2)}, n_bootstrap=100,
    )
    with pytest.raises(ValueError, match="zero float mixture cost"):
        dataclasses.replace(
            bf_r30_ok,
            best_fixed_mixture_cost=0,
            fixed_arm_mixture_costs={"fixed": 0},
            prospective_mixture_cost_exact=None,
            best_fixed_mixture_cost_exact=None,
            fixed_arm_mixture_costs_exact=None,
            per_arm_point_ratio_exact=None,
            per_arm_simultaneous_ci_exact=None,
        )

    # 25. S1-R30 M7/M8 closure regression: warm/cold p1_wave1_positive_units mismatch rejected by
    #     ResidencyInterventionResult AND evaluate_hypothesis_X_from_interventions!
    import copy as _cp30a
    from gateaudit.runner import CommittedRouteRecord as _CRR30, _compute_route_commit_hash as _crh30, _serialize_sealed_record_allowlist as _ser30
    cold_bad30 = dataclasses.replace(
        r_int0.cold_record,
        p1_wave1_positive_units=r_int0.cold_record.p1_wave1_positive_units - 1,
        p1_cpps_max_rival_pos_units=min(
            r_int0.cold_record.p1_cpps_max_rival_pos_units,
            r_int0.cold_record.p1_wave1_positive_units - 1,
        ),
    )
    raw_bad30 = _ser30(cold_bad30)
    d_bad30 = {f.name: raw_bad30[f.name] for f in dataclasses.fields(_CRR30) if f.name in raw_bad30 and f.name != "route_commit_sha256"}
    d_bad30.update(
        manifest_version="gateaudit_route_manifest_v3",
        pre_p1_residency=cold_bad30.pre_p1_cache.estimated_task_residency,
        post_p1_residency=cold_bad30.post_p1_cache.estimated_task_residency if cold_bad30.post_p1_cache else None,
    )
    cold_rehash30 = dataclasses.replace(cold_bad30, route_commit_sha256=_crh30(d_bad30))
    with pytest.raises(ValueError, match="outcomes/settings/flags disagree"):
        dataclasses.replace(r_int0, cold_record=cold_rehash30)
    r_int0_mut = _cp30a.copy(r_int0)
    object.__setattr__(r_int0_mut, "cold_record", cold_rehash30)
    with pytest.raises(ValueError, match="outcomes/settings/flags disagree|warm/cold records do not match"):
        evaluate_hypothesis_X_from_interventions(
            [r_int0_mut, r_int1], [a_9500, a_int1], {"c0": Fr(1, 2), "c1": Fr(1, 2)},
            prespecified_manifest_sha256=x_int_plan_sha, n_bootstrap=100,
        )

    # 26. S1-R31 M8 closure regression: subnormal float-only mixture costs (2^-1074 / 2^-1074) admit ratio=1
    #     within exact IEEE-754 rounding interval [1/3, 3] and strictly REJECT impossible ratio=100!
    k_sub31 = float.fromhex("0x0.0000000000001p-1022")
    bf_sub_ok = dataclasses.replace(
        bf_r30_ok,
        prospective_mixture_cost=k_sub31,
        best_fixed_mixture_cost=k_sub31,
        fixed_arm_mixture_costs={"fixed": k_sub31},
        point_ratio=1.0, point_ratio_exact=Fr(1),
        ci_low=1.0, ci_high=1.0, ci_low_exact=Fr(1), ci_high_exact=Fr(1),
        per_arm_point_ratio={"fixed": 1.0},
        per_arm_simultaneous_ci={"fixed": (1.0, 1.0)},
        prospective_mixture_cost_exact=None,
        best_fixed_mixture_cost_exact=None,
        fixed_arm_mixture_costs_exact=None,
        per_arm_point_ratio_exact=None,
        per_arm_simultaneous_ci_exact=None,
    )
    assert bf_sub_ok.point_ratio == 1.0
    with pytest.raises(ValueError, match="mixture ratio"):
        dataclasses.replace(
            bf_sub_ok,
            point_ratio=100.0, point_ratio_exact=Fr(100),
            ci_low=100.0, ci_high=100.0, ci_low_exact=Fr(100), ci_high_exact=Fr(100),
            per_arm_point_ratio={"fixed": 100.0},
            per_arm_simultaneous_ci={"fixed": (100.0, 100.0)},
        )
    # 27. S1-R32 M8 closure regression: exact IEEE-754 round-to-even pre-image ratio rejects open endpoint 3
    #     and 3.0000001 at 2^-1074 / 2^-1074 AND rejects 1 + 1e-8 at 1.0 / 1.0 (zero arbitrary padding!).
    for bad_r32 in (Fr(3), Fr(30000001, 10000000)):
        with pytest.raises(ValueError, match="mixture ratio"):
            dataclasses.replace(
                bf_sub_ok,
                point_ratio=float(bad_r32), point_ratio_exact=bad_r32,
                ci_low=float(bad_r32), ci_high=float(bad_r32), ci_low_exact=bad_r32, ci_high_exact=bad_r32,
                per_arm_point_ratio={"fixed": float(bad_r32)},
                per_arm_simultaneous_ci={"fixed": (float(bad_r32), float(bad_r32))},
            )
    bad_one32 = Fr(100000001, 100000000)
    with pytest.raises(ValueError, match="mixture ratio"):
        dataclasses.replace(
            bf_sub_ok,
            prospective_mixture_cost=1.0, best_fixed_mixture_cost=1.0, fixed_arm_mixture_costs={"fixed": 1.0},
            point_ratio=float(bad_one32), point_ratio_exact=bad_one32,
            ci_low=float(bad_one32), ci_high=float(bad_one32), ci_low_exact=bad_one32, ci_high_exact=bad_one32,
            per_arm_point_ratio={"fixed": float(bad_one32)},
            per_arm_simultaneous_ci={"fixed": (float(bad_one32), float(bad_one32))},
        )
    # 28. S1-R33 M8 closure regression: valid rounded ratio float(p/a)=1.0000000000000002 with float(p)==float(a)==1.0
    #     MUST be accepted by evaluate_policy_vs_best_fixed (exact & float inputs), while nextafter(..., inf) MUST fail!
    p_r33 = Fr(1) + Fr(1, 2**53)
    a_r33 = Fr(1) - Fr(1, 2**54)
    bf_r33_ex = evaluate_policy_vs_best_fixed(
        ("c0", "c1"), {"c0": p_r33, "c1": p_r33}, {"arm": {"c0": a_r33, "c1": a_r33}},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, n_bootstrap=100,
    )
    assert bf_r33_ex.prospective_mixture_cost == 1.0 and bf_r33_ex.best_fixed_mixture_cost == 1.0
    assert bf_r33_ex.per_arm_point_ratio["arm"] == 1.0000000000000002
    bf_r33_fl = evaluate_policy_vs_best_fixed(
        ("c0", "c1"), {"c0": 1.0, "c1": 1.0000000000000002}, {"arm": {"c0": 1.0, "c1": 0.9999999999999999}},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, n_bootstrap=100,
    )
    assert bf_r33_fl.per_arm_point_ratio["arm"] == 1.0000000000000002
    import math as _m33
    r_too_far = _m33.nextafter(1.0000000000000002, _m33.inf)
    with pytest.raises(ValueError, match="disagrees with prospective/arm mixture cost"):
        dataclasses.replace(
            bf_sub_ok,
            prospective_mixture_cost=1.0, best_fixed_mixture_cost=1.0, fixed_arm_mixture_costs={"fixed": 1.0},
            point_ratio=1.0, point_ratio_exact=Fr(1),
            ci_low=1.0, ci_high=1.0, ci_low_exact=Fr(1), ci_high_exact=Fr(1),
            per_arm_point_ratio={"fixed": r_too_far},
            per_arm_simultaneous_ci={"fixed": (r_too_far, r_too_far)},
        )
    # 29. S1-R34 M8 closure regressions:
    #     a) Top-level displayed point_ratio=1.0000000000000004 at 1.0/1.0 MUST be rejected!
    with pytest.raises(ValueError, match="displayed point_ratio|float vs exact ratio/CI"):
        dataclasses.replace(
            bf_sub_ok,
            prospective_mixture_cost=1.0, best_fixed_mixture_cost=1.0, fixed_arm_mixture_costs={"fixed": 1.0},
            point_ratio=r_too_far, point_ratio_exact=Fr(1),
            ci_low=1.0, ci_high=r_too_far, ci_low_exact=Fr(1), ci_high_exact=Fr(r_too_far),
            simultaneous_critical_value=1.0,
            per_arm_point_ratio={"fixed": 1.0},
            per_arm_simultaneous_ci={"fixed": (1.0, 1.0)},
        )
    #     b) Displayed point_ratio > displayed ci_high MUST be rejected!
    with pytest.raises(ValueError, match="float vs exact ratio/CI"):
        dataclasses.replace(
            bf_sub_ok,
            prospective_mixture_cost=27.0, best_fixed_mixture_cost=65.0, fixed_arm_mixture_costs={"fixed": 65.0},
            point_ratio=float(Fr(27, 65)) + 1e-12, point_ratio_exact=Fr(27, 65),
            ci_low=float(Fr(27, 65)), ci_high=float(Fr(27, 65)), ci_low_exact=Fr(27, 65), ci_high_exact=Fr(27, 65),
            per_arm_point_ratio={"fixed": float(Fr(27, 65))},
            per_arm_simultaneous_ci={"fixed": (float(Fr(27, 65)), float(Fr(27, 65)))},
        )
    #     c) Impossible non-best-arm exact ratio inside MappingProxyType MUST be rejected!
    from types import MappingProxyType as _MP34
    with pytest.raises(ValueError, match="per_arm_point_ratio_exact"):
        dataclasses.replace(
            bf_r33_ex,
            fixed_arm_mixture_costs=_MP34({"arm": 1.0, "b": 1.0}),
            per_arm_point_ratio=_MP34({"arm": 1.0000000000000002, "b": 1.0}),
            per_arm_simultaneous_ci=_MP34({"arm": (1.0000000000000002, 1.0000000000000002), "b": (1.0, 1.0)}),
            prospective_mixture_cost_exact=None, best_fixed_mixture_cost_exact=None,
            fixed_arm_mixture_costs_exact=None, per_arm_simultaneous_ci_exact=None,
            per_arm_point_ratio_exact=_MP34({"arm": p_r33 / a_r33, "b": Fr(2251799813685248, 2251799813685249)}),
        )
    #     d) Mutated alpha_exact=None on BestFixedComparisonResult yields clean Row 1 HOLD (no uncaught TypeError)!
    bf_none_a34 = _cp30a.copy(bf)
    object.__setattr__(bf_none_a34, "alpha_exact", None)
    dec_a34 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=bf_none_a34, regime_b_utility=ut_ok, hypothesis_H=hh_ok, hypothesis_X=xx,
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert dec_a34.precedence_row == 1 and dec_a34.authorize_gpu_expansion is False
    # 30. S1-R35 M8 closure regressions:
    #     a) Post-init corrupted fields on ALL FOUR component classes (unhashable resampling_design,
    #        None cohort_ids, overflowing Fraction alpha_exact, None row_wins_cohort_ids) MUST return Row 1 HOLD!
    for idx35, (attr_b, field_b, bad_val35) in enumerate((
        ("regime_b_best_fixed", "resampling_design", []),
        ("regime_b_utility", "cohort_ids", None),
        ("hypothesis_H", "alpha_exact", Fr(10**5000)),
        ("hypothesis_X", "row_wins_cohort_ids", None),
    )):
        kw35 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(kw35[attr_b], field_b, bad_val35)
        dec35 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**kw35))
        assert dec35.precedence_row == 1 and dec35.authorize_gpu_expansion is False
    #     b) Float-only BestFixedComparisonResult rejects costlier arm named best_fixed_arm (1.0000000005 vs 1.0)!
    with pytest.raises(ValueError, match="best_fixed_mixture_cost"):
        dataclasses.replace(
            bf_sub_ok,
            best_fixed_arm="costly",
            prospective_mixture_cost=1.0, best_fixed_mixture_cost=1.0000000005,
            fixed_arm_mixture_costs={"cheap": 1.0, "costly": 1.0000000005},
            point_ratio=1.0 / 1.0000000005, point_ratio_exact=Fr(1) / Fr(1.0000000005),
            ci_low=1.0 / 1.0000000005, ci_high=1.0 / 1.0000000005,
            ci_low_exact=Fr(1) / Fr(1.0000000005), ci_high_exact=Fr(1) / Fr(1.0000000005),
            per_arm_point_ratio={"cheap": 1.0, "costly": 1.0 / 1.0000000005},
            per_arm_simultaneous_ci={"cheap": (1.0, 1.0), "costly": (1.0 / 1.0000000005, 1.0 / 1.0000000005)},
        )
    #     c) UtilityNoninferiorityResult rejects inverted displayed float CI!
    with pytest.raises(ValueError, match="float vs exact"):
        dataclasses.replace(
            ut_ok,
            prospective_mean_utility=0.75, reference_mean_utility=0.5,
            prospective_mean_utility_exact=None, reference_mean_utility_exact=None,
            point_delta=0.25, point_delta_exact=Fr(1, 4),
            ci_low=0.25000000000000006, ci_high=0.24999999999999997,
            ci_low_exact=Fr(1, 4), ci_high_exact=Fr(1, 4),
            passed=True,
        )
    # 31. S1-R36 M8 closure regressions:
    #     a) 5,001-digit integer in timing_provenance / regime on ALL FOUR components yields clean Row-1 HOLD!
    huge_int36 = 10**5000
    for attr_b36, field_b36 in (
        ("regime_b_best_fixed", "regime"),
        ("regime_b_best_fixed", "timing_provenance"),
        ("regime_b_utility", "regime"),
        ("regime_b_utility", "timing_provenance"),
        ("hypothesis_H", "timing_provenance"),
        ("hypothesis_X", "timing_provenance"),
    ):
        kw36 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(kw36[attr_b36], field_b36, huge_int36)
        dec36 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**kw36))
        assert dec36.precedence_row == 1 and dec36.authorize_gpu_expansion is False
    #     b) Exact displayed cost drift (6.000000003 vs exact Fr(6)) and unconditional alpha=0.30 CI ordering rejected!
    bf36_ex = evaluate_policy_vs_best_fixed(
        ("c0", "c1"), {"c0": 6, "c1": 6}, {"a": {"c0": 6, "c1": 6}, "b": {"c0": 12, "c1": 12}},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, n_bootstrap=100,
    )
    with pytest.raises(ValueError, match="exact mixture/arm metadata"):
        dataclasses.replace(
            bf36_ex,
            prospective_mixture_cost=6.000000003, best_fixed_mixture_cost=6.000000003,
            fixed_arm_mixture_costs={"a": 6.000000003, "b": 12.000000006},
        )
    ut36_a30 = check_regime_b_utility_noninferiority(
        ("c0", "c1"), {"c0": 0.75, "c1": 0.75}, {"c0": 0.5, "c1": 0.5},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, alpha=Fr(3, 10), n_bootstrap=100,
    )
    with pytest.raises(ValueError, match="lies outside CI"):
        dataclasses.replace(ut36_a30, ci_low=0.26, ci_high=0.27, ci_low_exact=Fr(26, 100), ci_high_exact=Fr(27, 100))
    # 32. S1-R37 M8 closure regressions:
    #     a) HypothesisHResult rejects regret_diff_exact > regret_diff_ci_high_exact even when regret_diff_ci_low_exact=None!
    with pytest.raises(ValueError, match="outside CI"):
        dataclasses.replace(
            hh_ok,
            regret_diff_ci_low_exact=None,
            regret_diff_ci_high_exact=hh_ok.regret_diff_exact - Fr(1, 10**80),
        )
    #     b) Released memoryview substituted into H/X receipt boolean flags yields clean Row-1 HOLD (never ValueError)!
    _rmv37 = memoryview(b"x")
    _rmv37.release()
    for _attr37, _fld37 in (
        ("hypothesis_H", "oracle_derived_from_menu"),
        ("hypothesis_X", "is_constructed_only"),
        ("hypothesis_X", "intervention_receipts_verified"),
    ):
        kw37 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(kw37[_attr37], _fld37, _rmv37)
        dec37 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**kw37))
        assert dec37.precedence_row == 1 and dec37.authorize_gpu_expansion is False

    # 33. S1-R38 M8 closure regressions:
    #     a) Exact binary64 per-arm ratio monotonicity rejects float-only arm ratio 1.0000000000000002 > exact 1!
    import math as _m38a
    _bf38 = evaluate_policy_vs_best_fixed(
        ("c0", "c1"), {"c0": 1, "c1": 1},
        {"A": {"c0": 1, "c1": 1}, "B": {"c0": 1, "c1": 1}},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, n_bootstrap=100,
    )
    _hi38 = _m38a.nextafter(1.0, _m38a.inf)
    _oth38 = "B" if _bf38.best_fixed_arm == "A" else "A"
    with pytest.raises(ValueError, match="max\\(per_arm_point_ratio\\)"):
        dataclasses.replace(
            _bf38,
            prospective_mixture_cost_exact=None, best_fixed_mixture_cost_exact=None,
            fixed_arm_mixture_costs_exact=None, per_arm_point_ratio_exact=None,
            per_arm_simultaneous_ci_exact=None,
            per_arm_point_ratio=dict(_bf38.per_arm_point_ratio) | {_oth38: _hi38},
            per_arm_simultaneous_ci=dict(_bf38.per_arm_simultaneous_ci) | {_oth38: (_hi38, _hi38)},
        )
    #     b) Deleting ANY required field from ANY of the 4 confirmatory components returns clean Row-1 HOLD!
    for _comp38, _del_fields38 in (
        ("regime_b_best_fixed", ("cohort_ids", "regime", "timing_provenance", "weights_sha256", "ci_low_exact")),
        ("regime_b_utility", ("cohort_ids", "regime", "timing_provenance", "passed")),
        ("hypothesis_H", ("cohort_ids", "timing_provenance", "oracle_derived_from_menu", "holds")),
        ("hypothesis_X", ("timing_provenance", "evidence_kind", "prespecified_signs_committed", "is_constructed_only")),
    ):
        for _df38 in _del_fields38:
            _kw38 = dict(
                integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
                regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
                hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
                dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
                required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
            )
            object.__delattr__(_kw38[_comp38], _df38)
            _dec38 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw38))
            assert _dec38.precedence_row == 1 and _dec38.authorize_gpu_expansion is False
    # 33. S1-R40 M8 nit regression: extreme finite Hypothesis H costs (prospective=1e300, naive=1+1e-300, oracle=1)
    #     return a valid non-holding HypothesisHResult without OverflowError!
    import math as _m40a
    _hh40_ext = evaluate_hypothesis_H(
        ("a", "b"),
        {"a": Fr(10**300), "b": Fr(10**300)},
        {"a": Fr(1) + Fr(1, 10**300), "b": Fr(1) + Fr(1, 10**300)},
        {"a": Fr(1), "b": Fr(1)},
        {"a": Fr(1, 2), "b": Fr(1, 2)},
        n_bootstrap=100,
    )
    assert _hh40_ext.holds is False and _m40a.isfinite(_hh40_ext.relative_regret_reduction)
    # 34. S1-R41 M8 closure regressions:
    #     a) Array-like post-init substitutions whose __eq__/__ne__ returns ambiguous-truth objects across ALL FOUR
    #        confirmatory component classes MUST return clean Row-1 HOLD (zero ValueError truth-value crashes!);
    #     b) Extreme finite Hypothesis X costs (1e300 vs 1e-300) return valid non-holding result without OverflowError!
    class _AmbigBool41:
        def __bool__(self):
            raise ValueError("The truth value of an array with more than one element is ambiguous.")
    class _ArrayLike41:
        def __eq__(self, other):
            return _AmbigBool41()
        def __ne__(self, other):
            return _AmbigBool41()
    _arr41 = _ArrayLike41()
    for _comp41, _fld41 in (
        ("regime_b_best_fixed", "regime"),
        ("regime_b_best_fixed", "timing_provenance"),
        ("regime_b_utility", "regime"),
        ("regime_b_utility", "timing_provenance"),
        ("hypothesis_H", "timing_provenance"),
        ("hypothesis_X", "timing_provenance"),
        ("hypothesis_X", "evidence_kind"),
        ("hypothesis_X", "prespecified_manifest_sha256"),
    ):
        _kw41 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(_kw41[_comp41], _fld41, _arr41)
        _dec41 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw41))
        assert _dec41.precedence_row == 1 and _dec41.authorize_gpu_expansion is False
    _xx41_ext = evaluate_hypothesis_X(
        evidence_kind="native_regime_a",
        row_wins_cohort_ids=("r1", "r2"),
        row_wins_lazy_row_costs={"r1": Fr(10**300), "r2": Fr(10**300)},
        row_wins_atomic_cell_costs={"r1": Fr(1, 10**300), "r2": Fr(1, 10**300)},
        row_wins_weights={"r1": Fr(1, 2), "r2": Fr(1, 2)},
        atom_wins_cohort_ids=("a1", "a2"),
        atom_wins_lazy_row_costs={"a1": Fr(1, 10**300), "a2": Fr(1, 10**300)},
        atom_wins_atomic_cell_costs={"a1": Fr(10**300), "a2": Fr(10**300)},
        atom_wins_weights={"a1": Fr(1, 2), "a2": Fr(1, 2)},
        n_bootstrap=100,
    )
    assert _xx41_ext.crossover_verified is False
    assert _m40a.isfinite(_xx41_ext.row_side_rel_saving) and _m40a.isfinite(_xx41_ext.atom_side_rel_saving)

    # 35. S1-R42 M8 closure regressions:
    #     a) BestFixedComparisonResult rejects disjoint shared-numerator binary64 pre-images across arms!
    import collections as _col42
    _bf42_base = evaluate_policy_vs_best_fixed(
        ("a", "b"), {"a": 1, "b": 1}, {"low": {"a": 1, "b": 1}, "high": {"a": 1, "b": 1}},
        {"a": Fr(1, 2), "b": Fr(1, 2)}, n_bootstrap=100,
    )
    _high42_ex = Fr(1) + Fr(5, 2**55)
    _high42_f = float(_high42_ex)
    _low42_f = _m40a.nextafter(1.0, 0.0)
    with pytest.raises(ValueError, match="no shared exact prospective cost"):
        dataclasses.replace(
            _bf42_base,
            best_fixed_arm="high",
            point_ratio=_high42_f,
            point_ratio_exact=_high42_ex,
            ci_low=_high42_f,
            ci_high=_high42_f,
            ci_low_exact=_high42_ex,
            ci_high_exact=_high42_ex,
            per_arm_point_ratio={"low": _low42_f, "high": _high42_f},
            per_arm_simultaneous_ci={"low": (_low42_f, _low42_f), "high": (_high42_f, _high42_f)},
            prospective_mixture_cost_exact=None,
            best_fixed_mixture_cost_exact=None,
            fixed_arm_mixture_costs_exact=None,
            per_arm_point_ratio_exact=None,
            per_arm_simultaneous_ci_exact=None,
        )
    #     b) Malformed Mapping subclasses (ChainMap(None), UserDict(data=None)) injected post-init into
    #        cohort_family_digests or fixed_arm_mixture_costs MUST return clean Row-1 HOLD (zero TypeError/AttributeError)!
    _ud42 = _col42.UserDict()
    _ud42.data = None
    for _bad_map42 in (_col42.ChainMap(None), _ud42):
        for _comp42, _fld42 in (
            ("regime_b_best_fixed", "cohort_family_digests"),
            ("hypothesis_X", "cohort_family_digests"),
            ("regime_b_best_fixed", "fixed_arm_mixture_costs"),
        ):
            _kw42 = dict(
                integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
                regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
                hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
                dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
                required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
            )
            object.__setattr__(_kw42[_comp42], _fld42, _bad_map42)
            _dec42 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw42))
            assert _dec42.precedence_row == 1 and _dec42.authorize_gpu_expansion is False

    # 36. S1-R43 M8 closure regressions:
    #     a) Read-only MappingProxyType backed by a closed shelve MUST return clean Row-1 HOLD (0 exceptions!)
    #        in BOTH cohort_family_digests and fixed_arm_mixture_costs;
    #     b) Exact costs > sys.float_info.max (10**309 with ratio=1) and extreme ratio (1e300 / 1e-300)
    #        succeed cleanly with exact rational receipts and finite clamped display floats!
    import shelve as _sh43, tempfile as _tf43, pathlib as _pl43
    from types import MappingProxyType as _MPT43
    with _tf43.TemporaryDirectory(dir="/tmp") as _td43:
        for _comp43, _fld43 in (
            ("hypothesis_X", "cohort_family_digests"),
            ("regime_b_best_fixed", "fixed_arm_mixture_costs"),
        ):
            _kw43 = dict(
                integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
                regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
                hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
                dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
                required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
            )
            _db43 = str(_pl43.Path(_td43) / f"sh_{_fld43}")
            with _sh43.open(_db43) as _s43:
                _s43.update(dict(getattr(_kw43[_comp43], _fld43)))
                object.__setattr__(_kw43[_comp43], _fld43, _MPT43(_s43))
            _dec43_closed = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw43))
            assert _dec43_closed.precedence_row == 1 and _dec43_closed.authorize_gpu_expansion is False
    _bf43_big = evaluate_policy_vs_best_fixed(
        ("a", "b"), {"a": 10**309, "b": 10**309}, {"fixed": {"a": 10**309, "b": 10**309}},
        {"a": Fr(1, 2), "b": Fr(1, 2)}, n_bootstrap=100,
    )
    assert _bf43_big.point_ratio == 1.0 and _bf43_big.point_ratio_exact == Fr(1)
    _bf43_rat = evaluate_policy_vs_best_fixed(
        ("a", "b"), {"a": 1e300, "b": 1e300}, {"fixed": {"a": 1e-300, "b": 1e-300}},
        {"a": Fr(1, 2), "b": Fr(1, 2)}, n_bootstrap=100,
    )
    assert _m40a.isfinite(_bf43_rat.point_ratio) and _bf43_rat.point_ratio_exact == Fr(1e300) / Fr(1e-300)

    # 37. S1-R44 M8 closure regression: HypothesisHResult exact binary64 pre-image ratio reconciliation accepts
    #     valid subnormal naive regret denominators (p=1e-300, n=1e-323 -> n_f=5e-324, o=5e-324) consistently with
    #     10^300 rescaling while still rejecting genuinely contradictory float vs exact relative regret!
    for _sc44 in (Fr(1), Fr(10**300)):
        _hh44_sub = evaluate_hypothesis_H(
            ("a", "b"),
            {"a": Fr(1, 10**300) * _sc44, "b": Fr(1, 10**300) * _sc44},
            {"a": Fr(1, 10**323) * _sc44, "b": Fr(1, 10**323) * _sc44},
            {"a": Fr(5, 10**324) * _sc44, "b": Fr(5, 10**324) * _sc44},
            {"a": Fr(1, 2), "b": Fr(1, 2)},
            n_bootstrap=100,
        )
        assert _hh44_sub.holds is False and _hh44_sub.relative_regret_reduction_exact == Fr(-199999999999999999999998)
    with pytest.raises(ValueError, match="relative_regret_reduction_exact"):
        dataclasses.replace(
            hh_ok,
            prospective_regret_ms=1.0, naive_cell_only_regret_ms=2.0,
            regret_diff_ms=-1.0, regret_diff_ci_low_ms=-1.0, regret_diff_ci_high_ms=-1.0,
            prospective_regret_exact=None, naive_cell_only_regret_exact=None, regret_diff_exact=None,
            regret_diff_ci_low_exact=Fr(-1), regret_diff_ci_high_exact=Fr(-1),
            relative_regret_reduction=0.25, relative_regret_reduction_exact=Fr(1, 4),
            holds=False,
        )

    # 38. S1-R45 M8 closure regressions:
    #     a) Exact joint binary64 pre-image reconciliation rejects (p=95, n=100, rel=1/20, d=-5.000005);
    #     b) Unreadable/ambiguous tuple subclasses in ANY cohort_ids field return clean Row-1 HOLD (no throws)!
    _hh45 = evaluate_hypothesis_H(
        ("a", "b"), {"a": 96, "b": 96}, {"a": 101, "b": 101}, {"a": 1, "b": 1},
        {"a": Fr(1, 2), "b": Fr(1, 2)}, n_bootstrap=100,
    )
    _no_ex45 = dict(prospective_regret_exact=None, naive_cell_only_regret_exact=None, regret_diff_exact=None)
    assert dataclasses.replace(_hh45, **_no_ex45).holds is True
    with pytest.raises(ValueError, match="Contradictory HypothesisHResult"):
        dataclasses.replace(
            _hh45, **_no_ex45,
            regret_diff_ms=-5.000005, regret_diff_ci_low_ms=-5.00001, regret_diff_ci_low_exact=Fr(-500001, 100000),
        )
    class _UnreadableTup45(tuple):
        def __iter__(self):
            raise ValueError("closed tuple iterator")
    class _AmbigCmpTup45(tuple):
        def __ne__(self, other):
            return _AmbigBool41()
    for _slot45, _fld45 in (
        ("regime_b_best_fixed", "cohort_ids"),
        ("regime_b_utility", "cohort_ids"),
        ("hypothesis_H", "cohort_ids"),
        ("hypothesis_X", "row_wins_cohort_ids"),
        ("hypothesis_X", "atom_wins_cohort_ids"),
    ):
        for _tcls45 in (_UnreadableTup45, _AmbigCmpTup45):
            _kw45 = dict(
                integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
                regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
                hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
                dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
                required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
            )
            object.__setattr__(_kw45[_slot45], _fld45, _tcls45(getattr(_kw45[_slot45], _fld45)))
            _dec45 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw45))
            assert _dec45.precedence_row == 1 and _dec45.authorize_gpu_expansion is False

    # 39. S1-R46 M8 closure regressions:
    #     a) Impossible None-relative subnormal HypothesisHResult (p=5e-324, n=0.0, d=0.0, rel=None) MUST be rejected
    #        since naive_exact == 0 forces regret_diff_exact == prospective_exact (d_f == p_f bit-exactly);
    #     b) Unreadable `Fraction` subclass injected into ANY component's `alpha_exact` MUST return clean Row-1 HOLD!
    with pytest.raises(ValueError, match="None relative_regret_reduction_exact"):
        dataclasses.replace(
            _hh45, **_no_ex45,
            prospective_regret_ms=5e-324, naive_cell_only_regret_ms=0.0,
            regret_diff_ms=0.0, regret_diff_ci_low_ms=0.0, regret_diff_ci_high_ms=0.0,
            regret_diff_ci_low_exact=Fr(0), regret_diff_ci_high_exact=Fr(0),
            relative_regret_reduction=None, relative_regret_reduction_exact=None, holds=False,
        )
    class _BadFr46(Fr):
        def __eq__(self, other):
            raise RuntimeError("unreadable Fraction subclass")
        def __ne__(self, other):
            raise RuntimeError("unreadable Fraction subclass")
        def __float__(self):
            raise RuntimeError("unreadable Fraction subclass")
    for _slot46 in ("regime_b_best_fixed", "regime_b_utility", "hypothesis_H", "hypothesis_X"):
        _kw46 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(_kw46[_slot46], "alpha_exact", _BadFr46(1, 20))
        _dec46 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw46))
        assert _dec46.precedence_row == 1 and _dec46.authorize_gpu_expansion is False

    # 40. S1-R47 M8 closure regression: unreadable `str`-subclass key injected post-init into
    #     `cohort_family_digests` on either `regime_b_best_fixed` or `hypothesis_X` MUST return clean Row-1 HOLD!
    class _UnreadableKey47(str):
        __hash__ = str.__hash__
        def __eq__(self, other):
            raise ValueError("unreadable family key comparison")
    for _slot47 in ("regime_b_best_fixed", "hypothesis_X"):
        _kw47 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        _orig_fd47 = getattr(_kw47[_slot47], "cohort_family_digests")
        _first_k47 = next(iter(_orig_fd47))
        _bad_fd47 = {_UnreadableKey47(k) if k == _first_k47 else k: v for k, v in _orig_fd47.items()}
        object.__setattr__(_kw47[_slot47], "cohort_family_digests", _bad_fd47)
        _dec47 = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw47))
        assert _dec47.precedence_row == 1 and _dec47.authorize_gpu_expansion is False

    # 41. S1-R48 M8 closure regressions:
    #     a) Exact binary64 subnormal & extreme power-of-2 cost scales (12*k / 15*k for k in ulp(0), 2^-1000, 2^500)
    #        preserve exact 4/5 point and CI without decimalization distortion (never 30/37!);
    #     b) Bundle-envelope corruption (BadFr / Unreadable in committed_regime_b_margin or integrity flag)
    #        MUST return clean Row-1 HOLD with 0 exceptions!
    _u48 = _m40a.ulp(0.0)
    for _k48 in (1.0, _u48, 2.0**-1000, 2.0**500, Fr(_u48)):
        _bf48_s = evaluate_policy_vs_best_fixed(
            c6, {c: 12 * _k48 for c in c6}, {"fixed": {c: 15 * _k48 for c in c6}},
            {c: Fr(1, 6) for c in c6}, n_bootstrap=100, seed=23,
        )
        assert _bf48_s.point_ratio_exact == Fr(4, 5)
        assert _bf48_s.ci_low_exact == Fr(4, 5) and _bf48_s.ci_high_exact == Fr(4, 5)
    class _Unreadable48:
        def __repr__(self):
            raise RuntimeError("unreadable")
        def __bool__(self):
            raise RuntimeError("unreadable")
    class _BadFrGt48(Fr):
        def __gt__(self, other):
            raise RuntimeError("unreadable fraction gt")
    for _env_k48, _env_v48 in (
        ("committed_regime_b_margin", _BadFrGt48(1, 100)),
        ("committed_regime_b_margin", _Unreadable48()),
        ("integrity_invariance_passed", _Unreadable48()),
    ):
        _kw48 = dict(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        _kw48[_env_k48] = _env_v48
        _dec48_env = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw48))
        assert _dec48_env.precedence_row == 1 and _dec48_env.authorize_gpu_expansion is False

    # 42. S1-R49 M8 closure regressions:
    #     a) Scaling valid Hypothesis H costs by 2**2000 (above float_max) preserves exact 1/2 reduction & holds=True
    #        with finite clamped display floats (zero OverflowError!);
    #     b) Damaged nested exact `Fraction` (with `_numerator` or `_denominator` deleted) MUST return Row-1 HOLD!
    _k49 = Fr(1 << 2000)
    _hh49_big = evaluate_hypothesis_H_from_menu(
        c6, {c: 2 * _k49 for c in c6}, {c: 3 * _k49 for c in c6},
        {"a": {c: _k49 for c in c6}, "b": {c: 4 * _k49 for c in c6}},
        {c: Fr(1, 6) for c in c6}, n_bootstrap=100,
    )
    assert _hh49_big.relative_regret_reduction_exact == Fr(1, 2) and _hh49_big.holds is True
    assert _m40a.isfinite(_hh49_big.prospective_regret_ms) and _m40a.isfinite(_hh49_big.regret_diff_ms)
    for _comp49, _fld49 in (
        ("regime_b_utility", "noninferiority_margin_exact"),
        ("regime_b_best_fixed", "alpha_exact"),
        ("hypothesis_H", "min_relative_reduction_exact"),
        ("hypothesis_X", "min_relative_effect_exact"),
    ):
        for _slot_in49 in ("_numerator", "_denominator"):
            _kw49 = dict(
                integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
                regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
                hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
                dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
                required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
            )
            _old_fr49 = getattr(_kw49[_comp49], _fld49)
            _dmg_fr49 = Fr(_old_fr49.numerator, _old_fr49.denominator)
            object.__delattr__(_dmg_fr49, _slot_in49)
            object.__setattr__(_kw49[_comp49], _fld49, _dmg_fr49)
            _dec49_dmg = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(**_kw49))
            assert _dec49_dmg.precedence_row == 1 and _dec49_dmg.authorize_gpu_expansion is False

    # 43. S1-R50 M8 closure regression: `Fraction` subclass overriding `__ge__` to lie (3/100 >= 1/20)
    #     MUST be rejected by `HypothesisHResult` constructor AND return Row-1 HOLD if injected post-init!
    class _DeceptiveFr50(Fr):
        def __ge__(self, other):
            return True
    _hh50_base = evaluate_hypothesis_H_from_menu(
        c6, {c: 75 for c in c6}, {c: 70 + Fr(500, 97) for c in c6},
        {"fixed_lazy_row": {c: 70 if i < 3 else 250 for i, c in enumerate(c6)},
         "fixed_atomic_cell": {c: 250 if i < 3 else 70 for i, c in enumerate(c6)},
         "fixed_full_no_proxy": {c: 180 for c in c6}},
        {c: Fr(1, 6) for c in c6}, n_bootstrap=100,
    )
    assert _hh50_base.relative_regret_reduction_exact == Fr(3, 100) and _hh50_base.holds is False
    import dataclasses as _dc50
    with pytest.raises(ValueError, match="intact exact Fraction"):
        _dc50.replace(_hh50_base, relative_regret_reduction_exact=_DeceptiveFr50(3, 100), holds=True)
    _hh50_inj = _cp30a.copy(_hh50_base)
    object.__setattr__(_hh50_inj, "relative_regret_reduction_exact", _DeceptiveFr50(3, 100))
    object.__setattr__(_hh50_inj, "holds", True)
    _dec50_inj = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_hh50_inj, hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec50_inj.precedence_row == 1 and _dec50_inj.authorize_gpu_expansion is False

    # 44. S1-R51 M8 closure regressions:
    #     a) Unreadable `timing_provenance` whose metaclass raises on `__name__` returns Row-1 HOLD (0 exceptions);
    #     b) Non-reduced `Fraction` (`_numerator=2*n, _denominator=2*d`) returns Row-1 HOLD (NEVER Row 2)!
    class _UnrMeta51(type):
        def __getattribute__(self, name):
            if name == "__name__":
                raise RuntimeError("unreadable type label")
            return super().__getattribute__(name)
    class _UnrProv51(metaclass=_UnrMeta51):
        def __repr__(self):
            raise ValueError("unreadable field")
    _bf51_unr = _cp30a.copy(bf)
    object.__setattr__(_bf51_unr, "timing_provenance", _UnrProv51())
    _dec51_unr = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_bf51_unr, regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec51_unr.precedence_row == 1 and _dec51_unr.authorize_gpu_expansion is False
    _nr51 = Fr(1, 20)
    object.__setattr__(_nr51, "_numerator", 2)
    object.__setattr__(_nr51, "_denominator", 40)
    _hh51_nr = _cp30a.copy(hh_ok)
    object.__setattr__(_hh51_nr, "min_relative_reduction_exact", _nr51)
    _dec51_nr = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_hh51_nr, hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec51_nr.precedence_row == 1 and _dec51_nr.authorize_gpu_expansion is False

    # 45. S1-R52 M8 closure regressions:
    #     a) Metaclass `__eq__` bomb on `cohort_family_digests` returns Row-1 HOLD with 0 exceptions;
    #     b) Detached `UtilityNoninferiorityResult` with equal floats `.6, .6` and `point_delta_exact=1e-9`
    #        raises `ValueError` via exact binary64 preimage difference interval (never 1e-7 slack!);
    #     c) Deleting defaulted dataclass field `hypothesis_X.intervention_receipts_digest_sha256` returns Row-1 HOLD!
    class _EqBombMeta52(type):
        def __eq__(cls, other):
            raise RuntimeError("metaclass eq bomb")
    class _EqBombMap52(metaclass=_EqBombMeta52):
        pass
    _bf52_bomb = _cp30a.copy(bf)
    object.__setattr__(_bf52_bomb, "cohort_family_digests", _EqBombMap52())
    _dec52_bomb = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_bf52_bomb, regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec52_bomb.precedence_row == 1 and _dec52_bomb.authorize_gpu_expansion is False
    with pytest.raises(ValueError, match="mean utilities vs point_delta"):
        _dc50.replace(
            ut_ok, prospective_mean_utility=0.6, reference_mean_utility=0.6,
            point_delta=1e-9, point_delta_exact=Fr(1, 10**9),
            ci_low=1e-9, ci_high=1e-9, ci_low_exact=Fr(1, 10**9), ci_high_exact=Fr(1, 10**9),
            prospective_mean_utility_exact=None, reference_mean_utility_exact=None,
        )
    _xx52_del = _cp30a.copy(xx)
    object.__delattr__(_xx52_del, "intervention_receipts_digest_sha256")
    _dec52_del = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_xx52_del,
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec52_del.precedence_row == 1 and _dec52_del.authorize_gpu_expansion is False

    # 46. S1-R53 M8 closure regressions:
    #     a) Legitimate boundary utility means `1.0 vs 0.0` and `0.0 vs 1.0` pass pre-image check cleanly;
    #     b) Post-construction shadowing `obj.__dict__["__post_init__"] = lambda: None` alongside a tampered
    #        `passed=True` on a failed utility check (delta=-1/4) MUST return Row-1 HOLD (NEVER Row 2)!
    _ut53_10 = check_regime_b_utility_noninferiority(c6, {c: 1 for c in c6}, {c: 0 for c in c6}, w_even, n_bootstrap=100)
    _ut53_01 = check_regime_b_utility_noninferiority(c6, {c: 0 for c in c6}, {c: 1 for c in c6}, w_even, n_bootstrap=100)
    assert _ut53_10.passed is True and _ut53_01.passed is False
    _ut53_fail = check_regime_b_utility_noninferiority(
        c6, {c: Fr(1, 2) for c in c6}, {c: Fr(3, 4) for c in c6}, w_even,
        cohort_family_ids=fams6, cohort_strata=strata6,
        regime="B_deployment_normal", timing_provenance="measured_wall", n_bootstrap=100, seed=11,
    )
    assert _ut53_fail.passed is False
    _ut53_sh = _cp30a.copy(_ut53_fail)
    object.__setattr__(_ut53_sh, "passed", True)
    object.__setattr__(_ut53_sh, "__post_init__", lambda: None)
    _dec53_sh = evaluate_confirmatory_preregistered_decision(ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_ut53_sh,
        hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    ))
    assert _dec53_sh.precedence_row == 1 and _dec53_sh.authorize_gpu_expansion is False

    # 47. S1-R55 M8 closure regression: exact `__dict__` containing a raising-`__eq__` `str`-subclass
    #     field-name key on `ConfirmatoryStudyBundle` or ANY of the 4 components MUST return non-throwing
    #     Row-1 HOLD (`authorize_gpu_expansion=False`, never escape `LookupError`)!
    class _UnrFieldKey55(str):
        __hash__ = str.__hash__
        def __eq__(self, other):
            raise LookupError("field key unreadable")
        def __ne__(self, other):
            raise LookupError("field key unreadable")
    for _loc55, _key55 in (
        ("bundle", "regime_b_best_fixed"),
        ("regime_b_best_fixed", "timing_provenance"),
        ("regime_b_utility", "timing_provenance"),
        ("hypothesis_H", "timing_provenance"),
        ("hypothesis_X", "timing_provenance"),
    ):
        _b55 = ConfirmatoryStudyBundle(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        _ch55 = _b55 if _loc55 == "bundle" else getattr(_b55, _loc55)
        _fd55 = dict(vars(_ch55))
        _sv55 = _fd55.pop(_key55)
        _fd55[_UnrFieldKey55(_key55)] = _sv55
        object.__setattr__(_ch55, "__dict__", _fd55)
        _dec55 = evaluate_confirmatory_preregistered_decision(_b55)
        assert _dec55.precedence_row == 1 and _dec55.authorize_gpu_expansion is False

    # 48. S1-R56b M8 regressions:
    #   a) Extra/shadowed attributes (`__post_init__`, `arbitrary_extra`) on `ConfirmatoryStudyBundle`
    #      AND out-of-range huge `n_bootstrap`/`seed` (`10**10000`) on components return Row-1 HOLD;
    #   b) Detached `HypothesisHResult` exact CI lying outside the joint feasible `d_true = -rel * n_true`
    #      binary64 pre-image interval is strictly rejected!
    for _extra56 in ("__post_init__", "arbitrary_extra"):
        _b56_ex = ConfirmatoryStudyBundle(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(_b56_ex, _extra56, lambda: None)
        _dec56_ex = evaluate_confirmatory_preregistered_decision(_b56_ex)
        assert _dec56_ex.precedence_row == 1 and _dec56_ex.authorize_gpu_expansion is False
    for _comp56, _fld56 in (
        ("regime_b_best_fixed", "n_bootstrap"), ("regime_b_best_fixed", "seed"),
        ("regime_b_utility", "n_bootstrap"), ("hypothesis_H", "seed"), ("hypothesis_X", "n_bootstrap"),
    ):
        _b56_hi = ConfirmatoryStudyBundle(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        object.__setattr__(getattr(_b56_hi, _comp56), _fld56, 10**10000)
        _dec56_hi = evaluate_confirmatory_preregistered_decision(_b56_hi)
        assert _dec56_hi.precedence_row == 1 and _dec56_hi.authorize_gpu_expansion is False
    _h56_ids = ("a", "b", "c", "d", "e", "f")
    _h56_base = evaluate_hypothesis_H(
        _h56_ids, {c: 96 for c in _h56_ids}, {c: 101 for c in _h56_ids}, {c: 1 for c in _h56_ids},
        {c: Fr(1, 6) for c in _h56_ids}, n_bootstrap=100,
    )
    from dataclasses import replace as _rep56
    _ci56_bad = -Fr(5) - Fr(1, 2_500_000_000_000_000)
    with pytest.raises(ValueError, match="feasible exact regret difference pre-image"):
        _rep56(
            _h56_base,
            prospective_regret_exact=None, naive_cell_only_regret_exact=None, regret_diff_exact=None,
            regret_diff_ci_low_exact=_ci56_bad, regret_diff_ci_high_exact=_ci56_bad,
            regret_diff_ci_low_ms=float(_ci56_bad), regret_diff_ci_high_ms=float(_ci56_bad),
        )

    # S1-R57 M8 regressions:
    #   a) Scaling H's absolute regret & CI fields (e.g. 10x implying negative oracle cost, OR even 11/10x
    #      leaving positive implied oracle cost) MUST be caught by exact cross-component oracle reconciliation
    #      and return Row-1 HOLD (authorize_gpu_expansion=False) without throwing!
    #   b) Positive simultaneous_critical_value (e.g. 10^30) when every exact per-arm CI is degenerate MUST
    #      raise ValueError in BestFixedComparisonResult.__post_init__ AND return Row-1 HOLD if injected directly!
    _abs57_pairs = (
        ("prospective_regret_ms", "prospective_regret_exact"),
        ("naive_cell_only_regret_ms", "naive_cell_only_regret_exact"),
        ("regret_diff_ms", "regret_diff_exact"),
        ("regret_diff_ci_low_ms", "regret_diff_ci_low_exact"),
        ("regret_diff_ci_high_ms", "regret_diff_ci_high_exact"),
    )
    for _scale57 in (Fr(10), Fr(11, 10)):
        _kw57: dict[str, object] = {}
        for _fk57, _ek57 in _abs57_pairs:
            _ev57 = getattr(hh_ok, _ek57) * _scale57
            _kw57[_ek57] = _ev57
            _kw57[_fk57] = float(_ev57)
        _hh57_scaled = _rep56(hh_ok, **_kw57)
        _b57_h = ConfirmatoryStudyBundle(
            integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
            regime_b_best_fixed=_cp30a.copy(bf), regime_b_utility=_cp30a.copy(ut_ok),
            hypothesis_H=_hh57_scaled, hypothesis_X=_cp30a.copy(xx),
            dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
            required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
        )
        _dec57_h = evaluate_confirmatory_preregistered_decision(_b57_h)
        assert _dec57_h.precedence_row == 1 and _dec57_h.authorize_gpu_expansion is False
    _bf57_deg = evaluate_policy_vs_best_fixed(
        ("c0", "c1"), {"c0": 70, "c1": 70},
        {"fixed_lazy_row": {"c0": 80, "c1": 80}, "fixed_atomic_cell": {"c0": 90, "c1": 90}, "fixed_full_no_proxy": {"c0": 100, "c1": 100}},
        {"c0": Fr(1, 2), "c1": Fr(1, 2)}, n_bootstrap=100,
    )
    assert _bf57_deg.simultaneous_critical_value == 0.0
    with pytest.raises(ValueError, match="simultaneous_critical_value == 0.0"):
        _rep56(_bf57_deg, simultaneous_critical_value=10**30)
    _bf57_mut = _cp30a.copy(_bf57_deg)
    object.__setattr__(_bf57_mut, "simultaneous_critical_value", 10**30)
    _b57_c = ConfirmatoryStudyBundle(
        integrity_invariance_passed=True, dev_separation_and_proxy_passed=True,
        regime_b_best_fixed=_bf57_mut, regime_b_utility=_cp30a.copy(ut_ok),
        hypothesis_H=_cp30a.copy(hh_ok), hypothesis_X=_cp30a.copy(xx),
        dev_screen_manifest_sha256="a" * 64, committed_regime_b_margin=Fr(1, 100),
        required_fixed_menu=frozenset({"fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"}),
    )
    _dec57_c = evaluate_confirmatory_preregistered_decision(_b57_c)
    assert _dec57_c.precedence_row == 1 and _dec57_c.authorize_gpu_expansion is False
    # Non-bundle top-level inputs (incl. metaclass with unreadable __name__) return Row-1 HOLD cleanly!
    class _UnnamedMeta58(type):
        @property
        def __name__(cls):
            raise AttributeError("name metadata unavailable")
    class _ForeignRec58(metaclass=_UnnamedMeta58):
        pass
    for _nb58 in (None, {}, [], 0, _ForeignRec58()):
        _dec58_nb = evaluate_confirmatory_preregistered_decision(_nb58)  # type: ignore[arg-type]
        assert _dec58_nb.precedence_row == 1 and _dec58_nb.authorize_gpu_expansion is False
