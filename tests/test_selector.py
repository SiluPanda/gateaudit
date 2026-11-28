import math
import random
import pytest

from gateaudit.selector import (
    ConditionalBitTransitionModel,
    ProspectiveSelectorModel,
    ServingCostModel,
    compare_stage1_selectors_paired,
    fit_transition_model_from_dev,
    select_stage0_pre_proxy,
    select_stage1_cell_count_only,
    select_stage1_post_proxy,
)


def _make_clean_pair(N: int):
    rates = [0.75, 0.45, 0.40, 0.35]
    ch = [[1 if ((i * 37 + c * 11) % N) < round(rates[c] * N) else 0 for c in range(4)] for i in range(N)]
    return ch, [r[:] for r in ch]


def test_m6_1_stage0_eliminates_jensen_perfect_information_bias():
    """
    Exact S1-R6 M6-1 reproducer:
      - Direct full = 1,500 ms; ideal blind P1 = 1,650 ms; naive E[min] = 1,402 ms.
      - Split-sample Stage 0 MUST route to `full_forked_no_proxy` (NOT `acquire_p1_proxy`)!
    """
    tm = fit_transition_model_from_dev([(0, 0)] * 40, [(0, 0), (0, 1)] * 20)
    model = ProspectiveSelectorModel(tm, ServingCostModel(150.0, 0.0, 0.0, 1000.0, 0.0, 0.75))
    d = select_stage0_pre_proxy(
        1, 2, (0, 1), model, 0.0, 0.0, b_cells=2,
        n_outer_mc=80, n_inner_select=6, n_inner_eval=4, selector_seed=0,
    )
    assert d.action == "full_forked_no_proxy"
    assert d.predicted_full_continuation_ms == 1500.0
    assert d.predicted_p1_continuation_ms > 1500.0


def test_m6_2_stage0_symmetric_decision_point_and_future_stage1_overhead():
    tm = fit_transition_model_from_dev([(0, 0)] * 10, [(0, 0)] * 10)
    cm_low_s1 = ServingCostModel(
        p1_proxy_ms_per_task=25.0, cold_task_setup_ms=100.0, private_reset_ms=0.0,
        marginal_cell_ms=0.0, wave_barrier_ms=0.0, expected_stage1_selector_ms=5.0,
        expected_post_p1_residency=0.5,
    )
    d_p1 = select_stage0_pre_proxy(
        1, 2, (0, 1), ProspectiveSelectorModel(tm, cm_low_s1), 0.0,
        b_cells=2, n_outer_mc=4, n_inner_select=2, n_inner_eval=2, selector_seed=1,
    )
    assert d_p1.action == "acquire_p1_proxy"
    assert abs(d_p1.predicted_p1_continuation_ms - 80.0) < 1e-9

    cm_high_s1 = ServingCostModel(
        p1_proxy_ms_per_task=25.0, cold_task_setup_ms=100.0, private_reset_ms=0.0,
        marginal_cell_ms=0.0, wave_barrier_ms=0.0, expected_stage1_selector_ms=35.0,
        expected_post_p1_residency=0.5,
    )
    d_full = select_stage0_pre_proxy(
        1, 2, (0, 1), ProspectiveSelectorModel(tm, cm_high_s1), 0.0,
        b_cells=2, n_outer_mc=4, n_inner_select=2, n_inner_eval=2, selector_seed=1,
    )
    assert d_full.action == "full_forked_no_proxy"


def test_m6_3_m6_4_m6_6_immutability_numerical_stability_and_wave_occupancy():
    # M6-3: transitions mapping AND dev_family_blocks deeply frozen & validated; complete {0,1}^M support enforced!
    tm = fit_transition_model_from_dev([(0, 0), (1, 0)], [(0, 0), (1, 0)])
    with pytest.raises(TypeError):
        tm.transitions[(0, 0)] = (((2, -1), 1.0),)  # type: ignore[index]
    with pytest.raises(ValueError):
        tm.sample_full_matrix([(False, 0.0)], random.Random(0))  # type: ignore[list-item]
    with pytest.raises(ValueError):
        tm.sample_full_matrix([], random.Random(0))

    # Caller-owned mutable dev_family_blocks list MUST be deeply copied/frozen & validated!
    mut_row = [0, 0]
    mut_blocks = [[(mut_row, [1, 1]), ([0, 0], [1, 1]), ([0, 0], [1, 1])]]
    tm_direct = ConditionalBitTransitionModel(
        M=2, n_dev_tasks=3,
        transitions=dict(tm.transitions),
        cheap_pattern_probs=tm.cheap_pattern_probs,
        dev_family_blocks=mut_blocks,  # type: ignore[arg-type]
        dev_fingerprint_sha256="a" * 64,
    )
    mut_row[0] = 2
    mut_blocks.append([([0, 0], [2, -1])] * 3)
    assert tm_direct.dev_family_blocks == ((((0, 0), (1, 1)), ((0, 0), (1, 1)), ((0, 0), (1, 1))),)

    # Reject non-binary block entries, incomplete target support, and incomplete cheap_pattern_probs!
    with pytest.raises(ValueError):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=3, transitions=dict(tm.transitions), cheap_pattern_probs=tm.cheap_pattern_probs,
            dev_family_blocks=[(((0, 0), (2, -1)),) * 3], dev_fingerprint_sha256="a" * 64,  # type: ignore[arg-type]
        )
    incomplete_trans = dict(tm.transitions)
    incomplete_trans[(0, 0)] = (((0, 0), 1.0),)  # missing 3 targets!
    with pytest.raises(ValueError):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2, transitions=incomplete_trans, cheap_pattern_probs=tm.cheap_pattern_probs,
            dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )
    with pytest.raises(ValueError):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2, transitions=dict(tm.transitions), cheap_pattern_probs=(((0, 0), 1.0),),
            dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )

    # M6-4 / S1-R11 / S1-R13: subnormal 5e-324 AND unsampleable 1e-300 CDF bins rejected strictly;
    # positive 1e-12 prior preserves strictly sampleable support cleanly!
    with pytest.raises(ValueError, match="unsampleable/underflowed"):
        fit_transition_model_from_dev([[0, 0]], [[1, 1]], prior_strength=5e-324)
    with pytest.raises(ValueError, match="unsampleable/underflowed"):
        fit_transition_model_from_dev([[0, 0]], [[1, 1]], prior_strength=1e-300)
    with pytest.raises(ValueError, match="unsampleable/underflowed"):
        fit_transition_model_from_dev([[0, 0]], [[1, 1]], cheap_prior_total_mass=1e-300)
    # S1-R14 M6 regressions: direct ConditionalBitTransitionModel rejects unsampleable 1e-300 bins
    # even when dominant mass is FIRST, AND 8-candidate prior rejection raises ValueError (never NameError)!
    tiny_dist = (((0, 0), 1.0 - 3e-300), ((0, 1), 1e-300), ((1, 0), 1e-300), ((1, 1), 1e-300))
    with pytest.raises(ValueError, match="unsampleable"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2,
            transitions={u: tiny_dist for u in tm.transitions},
            cheap_pattern_probs=tm.cheap_pattern_probs,
            dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="unsampleable"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2,
            transitions=dict(tm.transitions),
            cheap_pattern_probs=tiny_dist,
            dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="Factorized transition prior"):
        fit_transition_model_from_dev([[0] * 8] * 500, [[0] * 8] * 500)
    tm_tiny = fit_transition_model_from_dev([[0, 0]], [[1, 1]], prior_strength=1e-12)
    assert all(p > 0.0 for _, p in tm_tiny.transitions[(0, 0)])
    assert abs(sum(p for _, p in tm_tiny.transitions[(1, 1)]) - 1.0) < 1e-12
    cm_huge = ServingCostModel(0.0, 0.0, 0.0, 1e308, 0.0, 0.5, 0.0, 2.0)
    full_ms = cm_huge.predict_full_forked_wall_ms(1, 2, 2, 0.0)
    assert math.isfinite(full_ms) and full_ms == 5e307
    with pytest.raises(ValueError):
        cm_huge.predict_audit_wall_ms(-1.0, 1.0, 1.0, 0.0)

    cm_1e200 = ServingCostModel(0.0, 0.0, 0.0, 1e200, 0.0, 1.0, 0.0, 1.0)
    d_big = select_stage1_post_proxy(
        [(0, 1), (0, 1), (0, 0)], (0, 1), ProspectiveSelectorModel(tm, cm_1e200),
        post_p1_residency=1.0, sunk_p1_ms=0.0, b_cells=2, n_mc=5, selector_seed=19,
    )
    assert d_big.best_vs_runner_up_se_ms is not None and math.isfinite(d_big.best_vs_runner_up_se_ms)

    # Single MC draw MUST return None SE (unavailable uncertainty, NOT 0.0!)
    d_one_s1 = select_stage1_post_proxy(
        [(0, 1), (0, 0)], (0, 1), ProspectiveSelectorModel(tm, cm_1e200),
        post_p1_residency=1.0, sunk_p1_ms=0.0, b_cells=2, n_mc=1, selector_seed=7,
    )
    assert d_one_s1.best_vs_runner_up_se_ms is None
    d_one_s0 = select_stage0_pre_proxy(
        2, 2, (0, 1), ProspectiveSelectorModel(tm, cm_1e200), 0.0, 0.0,
        b_cells=2, n_outer_mc=1, n_inner_select=1, n_inner_eval=1, selector_seed=7,
    )
    assert d_one_s0.predicted_diff_se_ms is None

    # M6-6: 1-cell wave pays >= 1 slot AND full execution [4,2] at conc=3 EXACTLY matches wave-sequence pricer (233.333... ms)!
    cm_conc = ServingCostModel(0.0, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 100.0)
    assert cm_conc.predict_wave_sequence_wall_ms([1], paid_tasks=1, cache_residency=1.0) == 100.0
    cm_c3 = ServingCostModel(0.0, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 3.0)
    assert cm_c3.predict_full_forked_wall_ms(3, 2, 4, 1.0) == cm_c3.predict_wave_sequence_wall_ms([4, 2], 3, 1.0)
    assert abs(cm_c3.predict_full_forked_wall_ms(3, 2, 4, 1.0) - (700.0 / 3.0)) < 1e-12


def test_m6_5_m6_7_paired_comparison_occupancy_reversal_and_family_block_preservation():
    # M6-5: Exact S1-R7 proportional tie witness (marginal=0.1, mean 5.2 cells -> ZERO 0.52 vs 0.5200000000000001 drift!)
    tm_tie = fit_transition_model_from_dev([(0, 1), (0, 1), (0, 0)], [(1, 1), (0, 0), (1, 1)])
    cm_p1 = ServingCostModel(0.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 1.0)
    d_t, d_c = compare_stage1_selectors_paired(
        [(0, 1), (0, 1), (0, 0)], (0, 1), ProspectiveSelectorModel(tm_tie, cm_p1),
        post_p1_residency=1.0, sunk_p1_ms=0.0, b_cells=2, n_mc=5, selector_seed=19,
    )
    assert d_t.action == d_c.action

    # M6-7: Strict 3-variant intact families, no truncation, and actual family grouping committed into fingerprint!
    dev_ch = [(0, 0)] * 6
    dev_fu = [(0, 0)] * 3 + [(1, 1)] * 3
    fids_a = ["fam_A", "fam_A", "fam_A", "fam_B", "fam_B", "fam_B"]
    fids_b = ["fam_A", "fam_B", "fam_A", "fam_B", "fam_A", "fam_B"]
    tm_a = fit_transition_model_from_dev(dev_ch, dev_fu, dev_family_ids=fids_a)
    tm_b = fit_transition_model_from_dev(dev_ch, dev_fu, dev_family_ids=fids_b)
    assert tm_a.dev_fingerprint_sha256 != tm_b.dev_fingerprint_sha256

    # Reject 2-row "families" and refuse truncating a triple during sampling (N=4 % 3 != 0)
    with pytest.raises(ValueError):
        fit_transition_model_from_dev([(0, 0)] * 4, [(0, 0)] * 4, dev_family_ids=["f1", "f1", "f2", "f2"])
    with pytest.raises(ValueError):
        tm_a.sample_cheap_matrix(4, random.Random(0), use_family_blocks=True)

    # Full model fingerprint reflects cost, expected_post_p1_residency, 2**53 vs 2**53+1, AND replaced transition law!
    from dataclasses import replace

    m1 = ProspectiveSelectorModel(tm_a, ServingCostModel(10.0, 100.0, 0.0, 10.0, 0.0, expected_post_p1_residency=0.0))
    m2 = ProspectiveSelectorModel(tm_a, ServingCostModel(10.0, 100.0, 0.0, 10.0, 0.0, expected_post_p1_residency=0.5))
    assert m1.model_fingerprint_sha256 != m2.model_fingerprint_sha256

    m_big1 = ProspectiveSelectorModel(tm_a, ServingCostModel(0.0, 0.0, 0.0, 2**53, 0.0))
    m_big2 = ProspectiveSelectorModel(tm_a, ServingCostModel(0.0, 0.0, 0.0, 2**53 + 1, 0.0))
    assert m_big1.model_fingerprint_sha256 != m_big2.model_fingerprint_sha256

    alt_trans = dict(tm_a.transitions)
    alt_trans[(0, 0)] = (((0, 0), 0.1), ((0, 1), 0.2), ((1, 0), 0.3), ((1, 1), 0.4))
    tm_replaced = replace(tm_a, transitions=alt_trans)
    assert tm_replaced.canonical_law_sha256 != tm_a.canonical_law_sha256
    assert ProspectiveSelectorModel(tm_replaced, m1.cost_model).model_fingerprint_sha256 != m1.model_fingerprint_sha256

    # S1-R17 M6 regression: family-block resampling MUST respect prior_strength AND cheap_prior_total_mass!
    tm_sharp = fit_transition_model_from_dev(dev_ch, dev_fu, prior_strength=1e-4, dev_family_ids=fids_a)
    rng_sharp = random.Random(7)
    sharp_homog = sum(
        1 for _ in range(50)
        if len(set(tm_sharp.sample_full_matrix([(0, 0)] * 3, rng_sharp, family_ids=["test_f", "test_f", "test_f"]))) == 1
    )
    assert sharp_homog == 50  # With tiny prior_strength, matched family draws preserve exact empirical block correlation!

    tm_smooth = fit_transition_model_from_dev(dev_ch, dev_fu, prior_strength=1000.0, dev_family_ids=fids_a)
    rng_smooth = random.Random(7)
    smooth_heterog = sum(
        1 for _ in range(200)
        if len(set(tm_smooth.sample_full_matrix([(0, 0)] * 3, rng_smooth, family_ids=["test_f", "test_f", "test_f"]))) > 1
    )
    assert smooth_heterog > 20  # High prior_strength continuously mixes matched family draws with smoothed transitions!

    # Stage-0 cheap family-block sampling also mixes empirical dev families with smoothed cheap_pattern_probs!
    tm_1fam = fit_transition_model_from_dev([(0, 0)] * 3, [(0, 0)] * 3, dev_family_ids=["f0"] * 3, cheap_prior_total_mass=1.0)
    non_zero_cheap = sum(
        1 for s_idx in range(100)
        if tm_1fam.sample_cheap_matrix(3, random.Random(s_idx), use_family_blocks=True)[0] != ((0, 0),) * 3
    )
    assert non_zero_cheap > 0

    # Occupancy crossover on clean 64x4: warm -> atomic_cell, cold heavy -> lazy_row (while cell_count stays atomic_cell)
    ch64, fu64 = _make_clean_pair(64)
    tm64 = fit_transition_model_from_dev(ch64, fu64, prior_strength=0.5)
    m_warm = ProspectiveSelectorModel(tm64, ServingCostModel(500.0, 500.0, 50.0, 2000.0, 100.0))
    m_cold = ProspectiveSelectorModel(tm64, ServingCostModel(500.0, 20000.0, 500.0, 1000.0, 100.0))
    d_warm = select_stage1_post_proxy(ch64, [3, 0, 1, 2], m_warm, post_p1_residency=0.9, sunk_p1_ms=32000.0, n_mc=6, selector_seed=201)
    d_cold, d_naive = compare_stage1_selectors_paired(ch64, [3, 0, 1, 2], m_cold, post_p1_residency=0.0, sunk_p1_ms=32000.0, n_mc=6, selector_seed=202)
    assert d_warm.action == "atomic_cell"
    assert d_cold.action == "lazy_row"
    assert d_naive.action == "atomic_cell"


def test_s1_r9_exact_fraction_validation_and_pricing():
    """S1-R9 M6 regression: exact Fraction bounds reject 1+1e-40 and price Fr(1,3) without float rounding!"""
    from fractions import Fraction as Fr

    with pytest.raises(ValueError, match="fork_discount_factor"):
        ServingCostModel(0.0, 0.0, 0.0, 1.0, 0.0, fork_discount_factor=Fr(1) + Fr(1, 10**40))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected_post_p1_residency"):
        ServingCostModel(0.0, 0.0, 0.0, 1.0, 0.0, expected_post_p1_residency=Fr(1) + Fr(1, 10**40))  # type: ignore[arg-type]

    cm = ServingCostModel(0.0, 3, 0.0, 0.0, 0.0)
    assert cm._effective_task_open_exact(Fr(1, 3)) == Fr(2, 1)
    assert cm.predict_wave_sequence_wall_exact([2], 1, Fr(1, 3)) == Fr(2, 1)
    assert cm.predict_full_forked_wall_exact(1, 2, 2, Fr(1, 3)) == Fr(2, 1)
    assert cm.predict_audit_wall_ms(2, 1, 1, Fr(1, 3)) == 2.0

    # S1-R10 M6 regressions:
    # 1. Public select_stage0_pre_proxy preserves exact Fraction residency (1 - 1e-20) * 1e20 == 1.0 ms (NOT 0.0!)
    tm = fit_transition_model_from_dev([(1, 0)] * 4, [(1, 0)] * 4)
    cm_ext = ServingCostModel(
        p1_proxy_ms_per_task=Fr(1, 2),
        cold_task_setup_ms=10**20,
        private_reset_ms=0,
        marginal_cell_ms=0,
        wave_barrier_ms=0,
        expected_post_p1_residency=Fr(1, 1),
    )
    d0_exact = select_stage0_pre_proxy(
        1, 2, (0, 1), ProspectiveSelectorModel(tm, cm_ext),
        initial_residency=Fr(1) - Fr(1, 10**20),
        expected_post_p1_residency=Fr(1),
        b_cells=2, n_outer_mc=2, n_inner_select=2, n_inner_eval=2, selector_seed=0,
    )
    assert d0_exact.predicted_full_continuation_ms == 1.0
    assert d0_exact.predicted_p1_continuation_ms == 0.5
    assert d0_exact.action == "acquire_p1_proxy"

    # 2. Task-identity-aware per_task_cold_setup_ms distinguishes heavy setup on task 0 vs task 1!
    cm_het = ServingCostModel(0.0, 0.0, 0.0, 10.0, 0.0)
    ch2 = [(1, 0), (1, 0)]
    d_pt_a = select_stage1_post_proxy(
        ch2, (0, 1), ProspectiveSelectorModel(tm, cm_het), post_p1_residency=Fr(0), sunk_p1_ms=0,
        b_cells=2, n_mc=6, selector_seed=11, per_task_cold_setup_ms=[10000, 0],
    )
    d_pt_b = select_stage1_post_proxy(
        ch2, (0, 1), ProspectiveSelectorModel(tm, cm_het), post_p1_residency=Fr(0), sunk_p1_ms=0,
        b_cells=2, n_mc=6, selector_seed=11, per_task_cold_setup_ms=[0, 0],
    )
    assert d_pt_a.predicted_post_proxy_ms["complete_full"] > d_pt_b.predicted_post_proxy_ms["complete_full"]
    assert d_pt_a.predicted_post_proxy_ms["complete_full"] - d_pt_b.predicted_post_proxy_ms["complete_full"] == 10000.0

    # 3. S1-R11 M6 regression: default 2% tie margin is exact Fr(1, 50) (NOT binary64 0.02 > 1/50)!
    # Full = 1, P1 = 49/50 - 1e-20 -> exact saving = 1/50 + 1e-20 > 1/50 -> MUST pick acquire_p1_proxy!
    cm_margin = ServingCostModel(
        p1_proxy_ms_per_task=Fr(49, 50) - Fr(1, 10**20),
        cold_task_setup_ms=Fr(1), private_reset_ms=0, marginal_cell_ms=0, wave_barrier_ms=0,
        expected_post_p1_residency=Fr(1),
    )
    m_def = ProspectiveSelectorModel(tm, cm_margin)
    assert m_def.stage0_full_tie_margin == Fr(1, 50)
    d_m2 = select_stage0_pre_proxy(
        1, 2, (0, 1), m_def, initial_residency=Fr(0), expected_post_p1_residency=Fr(1),
        b_cells=2, n_outer_mc=2, n_inner_select=2, n_inner_eval=2, selector_seed=0,
    )
    assert d_m2.action == "acquire_p1_proxy"

    # 4. S1-R12 M6 regressions:
    #    a) Exact Stage-0 SE survives 2e20 scale without float catastrophic cancellation to 0.0!
    from gateaudit.selector import _sample_se_exact
    huge_base = Fr(2 * 10**20)
    vals_2e20 = [huge_base + Fr(k, 10) for k in range(5)]
    se_exact = _sample_se_exact([huge_base - v for v in vals_2e20])
    assert se_exact is not None and abs(se_exact - 0.07071067811865475) < 1e-12

    #    b) cheap_prior_total_mass=5e-324 underflowing unseen cheap pattern support MUST raise ValueError!
    with pytest.raises(ValueError, match="cheap_prior_total_mass"):
        fit_transition_model_from_dev([(1, 0)] * 4, [(1, 0)] * 4, cheap_prior_total_mass=5e-324)

    # 5. S1-R15 M6 regressions:
    #    a) Positive final bin (~1.1324e-16) unreachable in [0, 1) after prefix rounds to 1.0 MUST be rejected
    #       under EVERY input permutation!
    from gateaudit.selector import ConditionalBitTransitionModel
    pats2 = ((0, 0), (0, 1), (1, 0), (1, 1))
    probs_edge = (0.14171996159608174, 0.5479120445985904, 0.3103679938053276, 1.13242748511766e-16)
    for perm in ((0, 1, 2, 3), (3, 0, 2, 1), (0, 3, 1, 2)):
        bad_dist = tuple((pats2[i], probs_edge[i]) for i in perm)
        with pytest.raises(ValueError, match="unsampleable|zero reachable"):
            ConditionalBitTransitionModel(
                M=2, n_dev_tasks=4,
                transitions={u: bad_dist for u in pats2},
                cheap_pattern_probs=bad_dist,
                dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
            )
    #    b) Reordering identical (pattern, prob) inputs MUST yield IDENTICAL normalized law & canonical_law_sha256!
    dist_a = ((pats2[0], 0.1), (pats2[1], 0.2), (pats2[2], 0.3), (pats2[3], 0.4))
    dist_b = tuple(reversed(dist_a))
    tm_a = ConditionalBitTransitionModel(
        M=2, n_dev_tasks=4, transitions={u: dist_a for u in pats2},
        cheap_pattern_probs=dist_a, dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
    )
    tm_b = ConditionalBitTransitionModel(
        M=2, n_dev_tasks=4, transitions={u: dist_b for u in pats2},
        cheap_pattern_probs=dist_b, dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
    )
    assert tm_a.canonical_law_sha256 == tm_b.canonical_law_sha256
    assert tm_a.cheap_pattern_probs == tm_b.cheap_pattern_probs

    # 6. S1-R16 M6 regressions:
    #    a) Direct ConditionalBitTransitionModel rejects exact positive Fr(1, 10**400) underflowing to 0.0!
    tiny_fr = Fr(1, 10**400)
    dist_tiny_fr = ((pats2[0], tiny_fr), (pats2[1], Fr(1, 3)), (pats2[2], Fr(1, 3)), (pats2[3], Fr(1, 3) - tiny_fr))
    with pytest.raises(ValueError, match="underflows to 0.0"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=4, transitions={u: dist_a for u in pats2},
            cheap_pattern_probs=dist_tiny_fr, dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )
    with pytest.raises(ValueError, match="underflows to 0.0"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=4, transitions={u: dist_tiny_fr for u in pats2},
            cheap_pattern_probs=dist_a, dev_family_blocks=(), dev_fingerprint_sha256="a" * 64,
        )
    #    b) Direct ConditionalBitTransitionModel rejects non-64-hex dev_fingerprint_sha256 AND
    #       dev_family_blocks row count contradicting n_dev_tasks!
    with pytest.raises(ValueError, match="64-hex"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=3, transitions={u: dist_a for u in pats2},
            cheap_pattern_probs=dist_a, dev_family_blocks=(), dev_fingerprint_sha256="not-a-sha256",
        )
    blk3 = (((0, 0), (1, 1)), ((0, 0), (1, 1)), ((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="Contradictory dev_family_blocks"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=1, transitions={u: dist_a for u in pats2},
            cheap_pattern_probs=dist_a, dev_family_blocks=(blk3, blk3), dev_fingerprint_sha256="a" * 64,
        )

    # 7. S1-R18 M6 regressions:
    #    a) Tiny family hyperparameters (Fr(1,10**400), 5e-324, 1e-300) rounding empirical weight to 1.0 MUST be rejected!
    from dataclasses import replace
    tm_fam1 = fit_transition_model_from_dev([(0, 0)] * 3, [(0, 0)] * 3, dev_family_ids=["A"] * 3)
    for field_name in ("prior_strength", "cheap_prior_total_mass"):
        for tiny_val in (Fr(1, 10**400), 5e-324, 1e-300):
            with pytest.raises(ValueError):
                replace(tm_fam1, **{field_name: tiny_val})
    #    b) Permuting dev_family_blocks multiset yields IDENTICAL canonical blocks & canonical_law_sha256!
    tm_2f = fit_transition_model_from_dev(
        [(0, 0)] * 3 + [(1, 1)] * 3, [(0, 0)] * 3 + [(1, 1)] * 3,
        dev_family_ids=["A", "A", "A", "B", "B", "B"],
    )
    tm_2f_rev = replace(tm_2f, dev_family_blocks=tuple(reversed(tm_2f.dev_family_blocks)))
    assert tm_2f.canonical_law_sha256 == tm_2f_rev.canonical_law_sha256
    assert tm_2f.dev_family_blocks == tm_2f_rev.dev_family_blocks

    # 8. S1-R23 M6 nit regression: reject negative, duplicate, out-of-bounds, or length-mismatched opened_task_indices!
    cm = ServingCostModel(
        p1_proxy_ms_per_task=5.0, cold_task_setup_ms=100.0, private_reset_ms=2.0,
        marginal_cell_ms=10.0, wave_barrier_ms=0.0, batch_concurrency_factor=2.0,
        expected_post_p1_residency=0.5,
    )
    for bad_idxs in ((-1,), (0, 0), (0,), (5,)):
        with pytest.raises(ValueError):
            cm.predict_wave_sequence_wall_exact(
                (2,), 2 if bad_idxs == (0,) else len(bad_idxs), 0.5,
                opened_task_indices=bad_idxs, per_task_cold_setup_ms=(10.0, 20.0, 30.0),
            )
    # 9. S1-R24 M6 nit regression: strictly positive rational SE below binary64 range never displays false 0.0!
    from gateaudit.selector import _sample_se_exact
    se_sub = _sample_se_exact([Fr(0), Fr(1, 10**400)])
    assert se_sub is not None and se_sub > 0.0
    # 10. S1-R25 M6 nit regression: non-str / mutable model_version rejected on direct ConditionalBitTransitionModel!
    with pytest.raises(ValueError, match="model_version"):
        replace(tm_2f, model_version=["mutable"])
    # 11. S1-R36 M6 nit regression: predict_full_forked_wall_exact rejects surplus per_task_cold_setup_ms / residency!
    with pytest.raises(ValueError, match="must equal N"):
        cm.predict_full_forked_wall_exact(1, 2, 2, 0.5, per_task_cold_setup_ms=(10.0, 20.0))
    with pytest.raises(ValueError, match="must equal N"):
        cm.predict_full_forked_wall_exact(1, 2, 2, 0.5, per_task_residency=(0.5, 0.5))
    # 12. S1-R37 M6 nit regression: predict_wave_sequence_wall_exact requires opened_task_indices whenever
    #     per_task_* vectors are supplied AND validates ALL entries of both vectors (including unselected slots)!
    with pytest.raises(ValueError, match="opened_task_indices is required"):
        cm.predict_wave_sequence_wall_exact((1,), 1, 0.0, per_task_cold_setup_ms=(30.0, 20.0), per_task_residency=(0.0,))
    with pytest.raises(ValueError, match="per_task_cold_setup_ms"):
        cm.predict_wave_sequence_wall_exact(
            (1,), 1, 0.0, opened_task_indices=(0,), per_task_cold_setup_ms=(30.0, float("nan")),
        )
    with pytest.raises(ValueError, match="per_task_residency"):
        cm.predict_wave_sequence_wall_exact(
            (1,), 1, 0.0, opened_task_indices=(0,), per_task_residency=(0.5, 1.5),
        )
    # 13. S1-R38 M6 nit regression: changing model_version updates canonical_law_sha256 & model_fingerprint_sha256!
    tm_v99 = replace(tm_2f, model_version="cond_bit_v99")
    assert tm_v99.canonical_law_sha256 != tm_2f.canonical_law_sha256
    assert ProspectiveSelectorModel(tm_v99, cm).model_fingerprint_sha256 != ProspectiveSelectorModel(tm_2f, cm).model_fingerprint_sha256
    # 14. S1-R40 M6 nit regressions:
    #     a) cell_count_only Stage1Decision computes its OWN cell-ranked best-vs-runner-up wall SE;
    #     b) extreme finite costs (full=1e-300, P1=1e300) return clean finite Stage0Decision without OverflowError!
    ch40 = tuple(
        tuple(int(((i * 37 + c * 11) % 32) < round(r * 32)) for c, r in enumerate((0.75, 0.45, 0.4, 0.35)))
        for i in range(32)
    )
    tm40 = fit_transition_model_from_dev(ch40, ch40, prior_strength=0.5)
    m40_se = ProspectiveSelectorModel(tm40, ServingCostModel(0.0, 0.0, 0.0, 1000.0, 0.0, Fr(1, 100)))
    w40, c40 = compare_stage1_selectors_paired(ch40, (3, 0, 1, 2), m40_se, 1.0, 0.0, n_mc=8, selector_seed=15)
    assert w40.action != c40.action and w40.best_vs_runner_up_se_ms != c40.best_vs_runner_up_se_ms
    assert abs(c40.best_vs_runner_up_se_ms - 1936.4916731037085) < 1e-6
    m40_ext = ProspectiveSelectorModel(
        fit_transition_model_from_dev([(0, 0)], [(0, 0)]),
        ServingCostModel(Fr(10**300), Fr(1, 10**300), 0, 0, 0, expected_post_p1_residency=1),
    )
    d40_ext = select_stage0_pre_proxy(1, 2, (0, 1), m40_ext, 0.0, b_cells=2, n_outer_mc=1, n_inner_select=1, n_inner_eval=1)
    assert d40_ext.action == "full_forked_no_proxy" and math.isfinite(d40_ext.predicted_relative_saving)
    # 15. S1-R41 M6 nit regression: huge b_cells=10**400 reports exact mean_waves['complete_full'] == 1.0 (no float underflow)!
    m41_huge_b = ProspectiveSelectorModel(
        fit_transition_model_from_dev([(1, 0)], [(1, 0)]),
        ServingCostModel(1.0, 1.0, 1.0, 1.0, 1.0, expected_post_p1_residency=0.0),
    )
    d41_huge_b = select_stage1_post_proxy(
        [(1, 0)], (0, 1), m41_huge_b, 0.0, 0.0, b_cells=10**400, n_mc=1, selector_seed=0
    )
    assert d41_huge_b.predicted_mean_waves["complete_full"] == 1.0
    # 16. S1-R43 M6 nit regression: selector_elapsed_ms includes model_fingerprint_sha256 & Stage-1 ranking/SE work!
    import time as _t43s
    from unittest.mock import patch as _patch43
    _orig_fp43 = ProspectiveSelectorModel.model_fingerprint_sha256.fget
    def _slow_fp43(self):
        t_p = _t43s.process_time()
        while _t43s.process_time() - t_p < 0.015:
            pass
        return _orig_fp43(self)
    with _patch43.object(ProspectiveSelectorModel, "model_fingerprint_sha256", property(_slow_fp43)):
        d43_s0 = select_stage0_pre_proxy(3, 2, (0, 1), m41_huge_b, 0.0, b_cells=2, n_outer_mc=1, n_inner_select=1, n_inner_eval=1)
        d43_s1 = select_stage1_post_proxy([(1, 0)] * 3, (0, 1), m41_huge_b, 0.0, 0.0, b_cells=2, n_mc=1, selector_seed=0)
    assert d43_s0.selector_elapsed_ms >= 14.0 and d43_s1.selector_elapsed_ms >= 14.0

    # S1-R45 M6 closure regressions:
    #   a) Canonical-law normalization is strictly idempotent under dataclasses.replace() and block reversal
    #      even for weights (1, 1, 15, 18)/35 and fitted 57x4 models;
    #   b) High-precision rational residency (1 - 2^-16000) hashes cleanly via hex fallback (no 4300-digit error)!
    from dataclasses import replace as _rep45s
    import itertools as _it45s
    _pats45 = tuple(_it45s.product((0, 1), repeat=2))
    _blA45 = (((0, 0), (0, 1)), ((0, 0), (1, 1)), ((0, 0), (0, 0)))
    _blB45 = (((1, 1), (1, 1)),) * 3
    _w45 = (1, 1, 15, 18)
    _raw45 = tuple(zip(_pats45, [Fr(k, sum(_w45)) for k in _w45]))
    _tm45 = ConditionalBitTransitionModel(2, 6, dict.fromkeys(_pats45, _raw45), _raw45, (_blA45, _blB45), "a" * 64)
    _tm45_rev = _rep45s(_tm45, dev_family_blocks=_tm45.dev_family_blocks[::-1])
    assert _tm45.canonical_law_sha256 == _tm45_rev.canonical_law_sha256 == _rep45s(_tm45).canonical_law_sha256
    _big45 = 1 << 16000
    _cm45_hi = _rep45s(cm, expected_post_p1_residency=Fr(_big45 - 1, _big45))
    _d45_hi = select_stage0_pre_proxy(3, 2, (0, 1), ProspectiveSelectorModel(_tm45, _cm45_hi), 0.0, n_outer_mc=1, n_inner_select=1, n_inner_eval=1)
    assert len(_d45_hi.model_fingerprint_sha256) == 64

    # S1-R51 M6 closure regression: direct ConditionalBitTransitionModel rejects zero-mass [1,0,0,0] bins
    # under positive smoothing hyperparameters (matching fit_transition_model_from_dev positive-support contract)!
    _sparse51 = ((_pats45[0], 1.0), (_pats45[1], 0.0), (_pats45[2], 0.0), (_pats45[3], 0.0))
    with pytest.raises(ValueError, match="zero-mass CDF bin"):
        _rep45s(_tm45, transitions=dict.fromkeys(_pats45, _sparse51), dev_family_blocks=())
    with pytest.raises(ValueError, match="zero-mass CDF bin"):
        _rep45s(_tm45, cheap_pattern_probs=_sparse51, dev_family_blocks=())

    # S1-R53 M6 closure regression: exact-Fraction wave pricing matches full-cohort exact pricing at N=2^2000!
    _cm53 = ServingCostModel(0, 1, 0, 1, 0)
    _n53_big = 1 << 2000
    assert _cm53.predict_wave_sequence_wall_exact((2 * _n53_big,), _n53_big, 0) == _cm53.predict_full_forked_wall_exact(_n53_big, 2, 2 * _n53_big, 0) == 3 * _n53_big

    # S1-R61 M6 polish: joint family-block runtime/outcome coupling distinguishes hot vs cold families with
    # identical cheap signatures, is strictly scale-invariant and permutation-invariant, and feeds Stage 0 & Stage 1!
    import random as _rnd61
    _ch61 = ((1, 0),) * 6
    _fu61 = ((0, 1),) * 3 + ((1, 0),) * 3
    _rt61 = (1000,) * 3 + (0,) * 3
    _m61 = fit_transition_model_from_dev(_ch61, _fu61, dev_family_ids=("hot",) * 3 + ("cold",) * 3, dev_task_cold_setup_ms=_rt61)
    _m61_sc = fit_transition_model_from_dev(_ch61, _fu61, dev_family_ids=("hot",) * 3 + ("cold",) * 3, dev_task_cold_setup_ms=tuple(x * 1000 for x in _rt61))
    _m61_pm = fit_transition_model_from_dev(_ch61, _fu61[3:] + _fu61[:3], dev_family_ids=("cold",) * 3 + ("hot",) * 3, dev_task_cold_setup_ms=_rt61[3:] + _rt61[:3])
    assert _m61.canonical_law_sha256 == _m61_pm.canonical_law_sha256
    _hot61 = sum(_m61.sample_full_matrix(_ch61[:3], _rnd61.Random(k), ("f",) * 3, per_task_cold_setup_ms=(1000,) * 3) == ((0, 1),) * 3 for k in range(200))
    _cold61 = sum(_m61.sample_full_matrix(_ch61[:3], _rnd61.Random(k), ("f",) * 3, per_task_cold_setup_ms=(0,) * 3) == ((0, 1),) * 3 for k in range(200))
    assert _hot61 > 60 and _cold61 < 30
    assert all(
        _m61.sample_full_matrix(_ch61[:3], _rnd61.Random(k), ("f",) * 3, per_task_cold_setup_ms=(1000,) * 3)
        == _m61_sc.sample_full_matrix(_ch61[:3], _rnd61.Random(k), ("f",) * 3, per_task_cold_setup_ms=(1_000_000,) * 3)
        for k in range(50)
    )
    _pm61 = ProspectiveSelectorModel(_m61, cm)
    _d61_0 = select_stage0_pre_proxy(6, 2, (0, 1), _pm61, 0.0, n_outer_mc=3, n_inner_select=3, n_inner_eval=2, selector_seed=11, use_family_blocks=True)
    _d61_1t, _d61_1c = compare_stage1_selectors_paired(_ch61, (0, 1), _pm61, 0.5, 10.0, n_mc=4, selector_seed=12, family_ids=("f0",) * 3 + ("f1",) * 3, per_task_cold_setup_ms=_rt61)
    assert _d61_0.sampling_mode == "family_block" and _d61_1t.sampling_mode == "family_block" and _d61_1c.objective == "cell_count_only"
    with pytest.raises(ValueError, match="require dev_family_ids"):
        fit_transition_model_from_dev(_ch61, _fu61, dev_task_cold_setup_ms=_rt61)
    # S1-R62 M6 regression: exact rational comparison preserves strictly positive empirical-mixture probability
    # even at extreme runtime separation (target setup 2^600 vs dev {0, 1}) where float(p_emp) would underflow to 0.0!
    _m62_fl = fit_transition_model_from_dev([(0, 0)] * 6, [(0, 0)] * 3 + [(1, 1)] * 3, prior_strength=1.0, dev_family_ids=["a"] * 3 + ["b"] * 3, dev_task_cold_setup_ms=[0] * 3 + [1] * 3)
    class _ZeroRng62:
        def random(self):
            return 0.0
    _emp_hits62 = [0]
    _orig_dwi62 = ConditionalBitTransitionModel._draw_weighted_index
    def _spy_dwi62(weights, rng):
        _emp_hits62[0] += 1
        return _orig_dwi62(weights, rng)
    with _patch43.object(ConditionalBitTransitionModel, "_draw_weighted_index", staticmethod(_spy_dwi62)):
        _m62_fl.sample_full_matrix([(0, 0)] * 3, _ZeroRng62(), family_ids=["a"] * 3, per_task_cold_setup_ms=[1 << 600] * 3)
    assert _emp_hits62[0] == 1
    # S1-R63 M6 regression: exact arbitrary-precision integer-ticket sampling (`randrange`) realizes exact
    # rational Bernoulli & weighted-index laws with zero 53-bit lattice bias even for den = 2 + 2^1206 and (1, 2^-600)!
    class _TicketRng63:
        def __init__(self, ticket: int):
            self.ticket = ticket
            self.seen_den: list[int] = []
        def randrange(self, n: int) -> int:
            self.seen_den.append(n)
            return self.ticket
        def random(self) -> float:
            return 0.0
    _p63 = Fr(1, 2 + (1 << 1206))
    _t63_hit = _TicketRng63(0)
    _t63_miss = _TicketRng63(1)
    assert ConditionalBitTransitionModel._draw_exact_bernoulli(_p63, _t63_hit) is True
    assert ConditionalBitTransitionModel._draw_exact_bernoulli(_p63, _t63_miss) is False
    assert _t63_hit.seen_den == [2 + (1 << 1206)] and _t63_miss.seen_den == [2 + (1 << 1206)]
    assert ConditionalBitTransitionModel._draw_weighted_index([Fr(1), Fr(1, 1 << 600)], _TicketRng63((1 << 600) - 1)) == 0
    assert ConditionalBitTransitionModel._draw_weighted_index([Fr(1), Fr(1, 1 << 600)], _TicketRng63(1 << 600)) == 1
    _m63_ex = fit_transition_model_from_dev([(0, 0)] * 3 + [(1, 1)] * 3, [(1, 0)] * 3 + [(0, 1)] * 3, prior_strength=1, dev_family_ids=["a"] * 3 + ["b"] * 3, dev_task_cold_setup_ms=[0] * 3 + [1] * 3)
    _hits63 = []
    for _tk in (0, 1):
        _tr = _TicketRng63(_tk)
        _used = [0]
        def _w63(ws, r):
            _used[0] += 1
            return _orig_dwi62(ws, r)
        with _patch43.object(ConditionalBitTransitionModel, "_draw_weighted_index", staticmethod(_w63)):
            _m63_ex.sample_full_matrix([(0, 0)] * 3, _tr, family_ids=["f"] * 3, per_task_cold_setup_ms=[1 << 600] * 3)
        _hits63.append((_used[0], _tr.seen_den[0]))
    assert _hits63 == [(1, 2 + (1 << 1206)), (0, 2 + (1 << 1206))]


def test_theorem2_prospective_selector_over_necessary_and_under_halting():
    from fractions import Fraction as Fr
    from gateaudit.certifier import CausalProxyViolationError
    from gateaudit.selector import post_p1_complete_full_cost_exact

    # 0. Pinned golden SHA-256 hex verifying byte-for-byte two_sided backward compatibility!
    tm_gold = fit_transition_model_from_dev(
        [[0, 1], [1, 0], [1, 1]], [[0, 1], [0, 0], [1, 1]], prior_strength=2.0, cheap_prior_total_mass=1.0
    )
    assert tm_gold.dev_fingerprint_sha256 == "5f1ab6ca3b47d5b02e6ad828dcea874cc9087a1a4051d69adf4df0bcde9c3318"
    assert tm_gold.canonical_law_sha256 == "5766f3e4d42f05878107a80ee5df09ba9fb0806b9ac6f33767c21a5508082391"
    with pytest.raises(ValueError, match="halted_mask"):
        tm_gold.sample_full_matrix([[0, 1]], random.Random(1), halted_mask=[[1, 1]])

    # 1. Fail-closed validation on causal envelope violations during calibration fitting & construction
    with pytest.raises(CausalProxyViolationError):
        fit_transition_model_from_dev(
            [[0, 1], [1, 1]], [[1, 1], [1, 0]], proxy_mode="over_necessary"
        )
    with pytest.raises(CausalProxyViolationError):
        fit_transition_model_from_dev(
            [[1, 0], [0, 0]], [[1, 0], [0, 0]], proxy_mode="under_halting",
            dev_halted_mask=[[0, 1], [1, 1]],
        )
    with pytest.raises(CausalProxyViolationError):
        fit_transition_model_from_dev(
            [[1, 0], [0, 0]], [[0, 0], [0, 0]], proxy_mode="under_halting",
            dev_halted_mask=[[1, 1], [1, 1]],
        )
    with pytest.raises(ValueError, match="dev_halted_mask"):
        fit_transition_model_from_dev([[0, 0], [1, 1]], [[0, 0], [1, 1]], proxy_mode="under_halting")

    # Direct constructor rejection of out-of-envelope positive mass and in-envelope zero mass for OC
    tm_oc_small = fit_transition_model_from_dev([[0, 1], [1, 1]], [[0, 1], [1, 0]], proxy_mode="over_necessary")
    bad_trans_out = dict(tm_oc_small.transitions)
    bad_trans_out[(0, 0)] = (((0, 0), 0.9), ((0, 1), 0.1), ((1, 0), 0.0), ((1, 1), 0.0))
    with pytest.raises(CausalProxyViolationError):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2, transitions=bad_trans_out, cheap_pattern_probs=tm_oc_small.cheap_pattern_probs,
            dev_family_blocks=(), dev_fingerprint_sha256=tm_oc_small.dev_fingerprint_sha256, proxy_mode="over_necessary",
        )
    bad_trans_zero = dict(tm_oc_small.transitions)
    bad_trans_zero[(0, 1)] = (((0, 0), 1.0), ((0, 1), 0.0), ((1, 0), 0.0), ((1, 1), 0.0))
    with pytest.raises(ValueError, match="strictly positive"):
        ConditionalBitTransitionModel(
            M=2, n_dev_tasks=2, transitions=bad_trans_zero, cheap_pattern_probs=tm_oc_small.cheap_pattern_probs,
            dev_family_blocks=(), dev_fingerprint_sha256=tm_oc_small.dev_fingerprint_sha256, proxy_mode="over_necessary",
        )

    # 2. over_necessary (CPPS-OC): causal support S* <= S_hat enforced on EVERY sampled matrix
    #    (both i.i.d. and family-block + runtime kernel), post-P1 complete_full bills ONLY unknown cells,
    #    and Stage 1 dynamically switches from atomic_cell (low p/m) to lazy_row (high p/m)!
    cal_ch_oc = (
        [[1, 1, 1, 1]] * 40
        + [[1, 0, 0, 0]] * 30
        + [[0, 1, 1, 1]] * 15
        + [[0, 0, 0, 0]] * 15
    )
    cal_fu_oc = (
        [[1, 1, 0, 0]] * 36 + [[1, 0, 0, 0]] * 4
        + [[1, 0, 0, 0]] * 28 + [[0, 0, 0, 0]] * 2
        + [[0, 1, 0, 0]] * 12 + [[0, 0, 0, 0]] * 3
        + [[0, 0, 0, 0]] * 15
    )
    tm_oc = fit_transition_model_from_dev(cal_ch_oc, cal_fu_oc, proxy_mode="over_necessary")
    assert tm_oc.proxy_mode == "over_necessary"
    rng = random.Random(7)
    for _ in range(10):
        sf = tm_oc.sample_full_matrix(cal_ch_oc, rng)
        for i in range(len(cal_ch_oc)):
            for c in range(4):
                assert sf[i][c] <= cal_ch_oc[i][c]

    # OC with intact 3-variant family blocks and runtime kernel preserves S* <= S_hat
    oc_fids = [f"f{i // 3}" for i in range(99)]
    oc_setups = [100.0 + (i % 5) * 50.0 for i in range(99)]
    tm_oc_fam = fit_transition_model_from_dev(
        cal_ch_oc[:99], cal_fu_oc[:99], proxy_mode="over_necessary",
        dev_family_ids=oc_fids, dev_task_cold_setup_ms=oc_setups,
    )
    sf_fam = tm_oc_fam.sample_full_matrix(
        cal_ch_oc[:99], random.Random(21), family_ids=oc_fids, per_task_cold_setup_ms=oc_setups
    )
    assert all(sf_fam[i][c] <= cal_ch_oc[i][c] for i in range(99) for c in range(4))

    cm_low = ServingCostModel(
        p1_proxy_ms_per_task=20.0, cold_task_setup_ms=5.0, private_reset_ms=5.0,
        marginal_cell_ms=1000.0, wave_barrier_ms=10.0, fork_discount_factor=0.85, batch_concurrency_factor=8.0,
    )
    cm_high = ServingCostModel(
        p1_proxy_ms_per_task=20.0, cold_task_setup_ms=8000.0, private_reset_ms=8000.0,
        marginal_cell_ms=1000.0, wave_barrier_ms=10.0, fork_discount_factor=0.85, batch_concurrency_factor=8.0,
    )
    # Post-P1 complete_full bills ONLY unknown S_hat==1 cells (235 of 400 cells, 85 of 100 tasks!)
    cf_cost, cf_cells, cf_tasks, _ = post_p1_complete_full_cost_exact(
        tuple(tuple(r) for r in cal_ch_oc), "over_necessary", None, 16, cm_low, 0.0
    )
    assert cf_cells == sum(sum(r) for r in cal_ch_oc) == 235
    assert cf_tasks == 85
    assert cf_cost < cm_low.predict_full_forked_wall_exact(100, 4, 16, 0.0)

    d0_low = select_stage0_pre_proxy(
        100, 4, (0, 1, 2, 3), ProspectiveSelectorModel(tm_oc, cm_low), 0.0,
        delta=Fr(1, 20), b_cells=16, n_outer_mc=6, n_inner_select=6, n_inner_eval=3, selector_seed=11,
    )
    assert d0_low.action == "acquire_p1_proxy"
    d1_low = select_stage1_post_proxy(
        cal_ch_oc, (0, 1, 2, 3), ProspectiveSelectorModel(tm_oc, cm_low), 0.0, 2000.0,
        delta=Fr(1, 20), b_cells=16, n_mc=16, selector_seed=12,
    )
    d1_high = select_stage1_post_proxy(
        cal_ch_oc, (0, 1, 2, 3), ProspectiveSelectorModel(tm_oc, cm_high), 0.0, 2000.0,
        delta=Fr(1, 20), b_cells=16, n_mc=16, selector_seed=12,
    )
    assert d1_low.action == "atomic_cell"
    assert d1_high.action == "lazy_row"

    # 3. under_halting (CPPS-HC): order-invariant canonical_law_sha256 AND same-seed replay,
    #    100% halting invariance, Stage 0 accepts cheap P1 and rejects expensive P1, and guardrails raise!
    cal_hm = [[1, 1, 1, 1]] * 40 + [[0, 0, 1, 1]] * 30 + [[1, 0, 0, 0]] * 30
    cal_ch_hc = [[1, 0, 0, 0]] * 40 + [[0, 0, 0, 0]] * 30 + [[1, 0, 0, 0]] * 30
    cal_fu_hc = [[1, 0, 0, 0]] * 40 + [[1, 0, 0, 0]] * 25 + [[0, 1, 0, 0]] * 5 + [[1, 0, 0, 0]] * 30
    tm_hc_a = fit_transition_model_from_dev(
        cal_ch_hc, cal_fu_hc, proxy_mode="under_halting", dev_halted_mask=cal_hm
    )
    perm_idx = list(reversed(range(len(cal_hm))))
    tm_hc_b = fit_transition_model_from_dev(
        [cal_ch_hc[i] for i in perm_idx],
        [cal_fu_hc[i] for i in perm_idx],
        proxy_mode="under_halting",
        dev_halted_mask=[cal_hm[i] for i in perm_idx],
    )
    assert tm_hc_a.canonical_law_sha256 == tm_hc_b.canonical_law_sha256

    sim_c, sim_h = tm_hc_a.sample_cheap_and_halted_matrix(60, random.Random(99))
    sim_f_a = tm_hc_a.sample_full_matrix(sim_c, random.Random(100), halted_mask=sim_h)
    sim_f_b = tm_hc_b.sample_full_matrix(sim_c, random.Random(100), halted_mask=sim_h)
    assert sim_f_a == sim_f_b  # exact permutation invariance of same-seed RNG replay!
    for i in range(60):
        for c in range(4):
            if sim_h[i][c] == 0:
                assert sim_c[i][c] == 0
            else:
                assert sim_f_a[i][c] == sim_c[i][c]

    # Cheap P1 -> Stage 0 ACCEPTS P1 under under_halting!
    d0_hc_acc = select_stage0_pre_proxy(
        60, 4, (0, 1, 2, 3), ProspectiveSelectorModel(tm_hc_a, cm_low), 0.0,
        delta=Fr(1, 20), b_cells=16, n_outer_mc=6, n_inner_select=6, n_inner_eval=3, selector_seed=14,
    )
    assert d0_hc_acc.action == "acquire_p1_proxy"

    # Expensive P1 -> Stage 0 REFUSES P1 and routes to full_forked_no_proxy!
    cm_exp_p1 = ServingCostModel(
        p1_proxy_ms_per_task=40000.0, cold_task_setup_ms=50.0, private_reset_ms=50.0,
        marginal_cell_ms=1000.0, wave_barrier_ms=10.0, fork_discount_factor=0.82, batch_concurrency_factor=8.0,
    )
    d0_exp = select_stage0_pre_proxy(
        60, 4, (0, 1, 2, 3), ProspectiveSelectorModel(tm_hc_a, cm_exp_p1), 0.0,
        delta=Fr(1, 20), b_cells=16, n_outer_mc=6, n_inner_select=6, n_inner_eval=3, selector_seed=15,
    )
    assert d0_exp.action == "full_forked_no_proxy"
    # Guardrails: use_family_blocks=True with HC raises; Stage 1 without halted_mask or with family_ids raises!
    with pytest.raises(ValueError, match="use_family_blocks"):
        select_stage0_pre_proxy(
            60, 4, (0, 1, 2, 3), ProspectiveSelectorModel(tm_hc_a, cm_low), 0.0,
            delta=Fr(1, 20), b_cells=16, n_outer_mc=2, n_inner_select=2, n_inner_eval=2, selector_seed=15,
            use_family_blocks=True,
        )
    with pytest.raises(ValueError, match="halted_mask"):
        select_stage1_post_proxy(
            cal_ch_hc, (0, 1, 2, 3), ProspectiveSelectorModel(tm_hc_a, cm_low), 0.0, 2000.0,
            delta=Fr(1, 20), b_cells=16, n_mc=4, selector_seed=16,
        )
    with pytest.raises(ValueError, match="family_ids"):
        select_stage1_post_proxy(
            cal_ch_hc[:99], (0, 1, 2, 3), ProspectiveSelectorModel(tm_hc_a, cm_low), 0.0, 2000.0,
            delta=Fr(1, 20), b_cells=16, n_mc=4, selector_seed=16,
            family_ids=oc_fids, halted_mask=cal_hm[:99],
        )

    # 4. V1 exact-pricer conservation invariants (Opus 5.5 Review #2b):
    #    (a) With m=barrier=p1_compute=replay=0 and post_p1_residency=1.0,
    #        P1(N*cold) + post_p1_complete_full(all_unknown) == predict_full_forked_wall_exact(r=0.0).
    #    (b) On an all-unknown HC matrix (H == all 0s) with post_p1_rollout_multiplier=1.0,
    #        post_p1_complete_full_cost_exact == predict_full_forked_wall_exact identically!
    cm_v1a = ServingCostModel(
        p1_proxy_ms_per_task=400.0, cold_task_setup_ms=400.0, private_reset_ms=600.0,
        marginal_cell_ms=0.0, wave_barrier_ms=0.0, fork_discount_factor=0.82,
        fork_replay_ms_per_task=0.0, batch_concurrency_factor=8.0, expected_post_p1_residency=1.0,
    )
    all_zero_20 = tuple((0, 0, 0, 0) for _ in range(20))
    cf_v1a, c_v1a, t_v1a, _ = post_p1_complete_full_cost_exact(
        all_zero_20, "under_halting", all_zero_20, 16, cm_v1a, 1.0
    )
    assert c_v1a == 80 and t_v1a == 20
    assert Fr(20) * Fr(400) + cf_v1a == cm_v1a.predict_full_forked_wall_exact(20, 4, 16, 0.0)

    cm_v1b = ServingCostModel(
        p1_proxy_ms_per_task=100.0, cold_task_setup_ms=400.0, private_reset_ms=600.0,
        marginal_cell_ms=1000.0, wave_barrier_ms=25.0, fork_discount_factor=0.82,
        fork_replay_ms_per_task=50.0, batch_concurrency_factor=8.0,
    )
    cf_v1b, _, _, _ = post_p1_complete_full_cost_exact(
        all_zero_20, "under_halting", all_zero_20, 16, cm_v1b, 0.0
    )
    assert cf_v1b == cm_v1b.predict_full_forked_wall_exact(20, 4, 16, 0.0)

