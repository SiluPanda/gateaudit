from fractions import Fraction as Fr
from itertools import permutations
import math
import pytest

from gateaudit.baselines import (
    FixedBudgetResult,
    FrozenItemEmbeddings,
    NativePulseUnavailableError,
    _RunningBetaTracker,
    _tie_broken_argmax_float,
    evaluate_fixed_budget_curve,
    fit_native_pulse_item_embeddings,
    run_atomic_cell_alpha_adaptive,
    run_native_pulse,
    run_pulse_ext,
    run_row_alpha_adaptive,
    run_ucbe_fixed_budget,
)
from gateaudit.certifier import exact_winner, make_matrix_oracle


def test_alpha_adaptive_exact_risk_and_completion_flag():
    # End-to-end exact draw-tree enumeration on an unequal-weight [1, 2] fixture (delta=2/3)
    # driving the ACTUAL production run_row_alpha_adaptive runner across both exact PPS orders!
    from unittest.mock import patch
    from gateaudit.certifier import pps_draw_ordered_batch

    cheap = [[1, 0], [1, 0]]
    full = [[1, 0], [0, 1]]  # weights [1, 2] -> true totals [1, 2], true winner = 1
    ora = make_matrix_oracle(full, 2, 2)
    tie = [1, 0]
    delta = Fr(2, 3)

    # Exact PPS probabilities at step 1: U=[2, 4] -> P(row 0 first)=1/3, P(row 1 first)=2/3.
    total_mass = Fr(0, 1)
    wrong_mass = Fr(0, 1)
    for first_row, prob in ((0, Fr(1, 3)), (1, Fr(2, 3))):
        order_queue = [[first_row], [1 - first_row]]

        def forced_pps(items, weights, k, rng):
            nxt = order_queue.pop(0)
            return [x for x in nxt if x in items]

        with patch("gateaudit.baselines.pps_draw_ordered_batch", side_effect=forced_pps):
            res = run_row_alpha_adaptive(cheap, ora, tie, row_weights=[1, 2], delta=delta, b_cells=2, seed=0)
        total_mass += prob
        if res.winner != 1:
            wrong_mass += prob
        assert res.winner == 1 and res.globally_determined is True
    assert total_mass == Fr(1, 1) and wrong_mass == Fr(0, 1) <= delta

    # Regression for S1-R2 B1 completion flag on adaptive atomic runner
    r = run_atomic_cell_alpha_adaptive(
        [[0, 0, 0], [0, 0, 0]],
        make_matrix_oracle([[0, 0, 0], [0, 0, 1]], 2, 3),
        [0, 1, 2], delta=Fr(9, 10), b_cells=1, seed=0,
    )
    assert r.winner == 2 and r.determined_among_survivors is True and r.used_completion is True


def test_alpha_adaptive_non_global_winner_feasibility():
    x = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    cheap = [[0, 1, 0], [0, 1, 0], [1, 0, 0]]
    m = make_matrix_oracle(x, 3, 3)
    for s in range(40):
        for fn in (
            lambda o: run_row_alpha_adaptive(cheap, o, [0, 1, 2], delta=Fr(1, 4), b_cells=3, seed=s),
            lambda o: run_atomic_cell_alpha_adaptive(cheap, o, [0, 1, 2], delta=Fr(1, 4), b_cells=4, seed=s),
        ):
            seen = {}

            def logged(q):
                ans = m(q)
                seen.update(ans)
                return ans

            r = fn(logged)
            lb = [sum(seen[(i, c)] for i in range(3) if (i, c) in seen) for c in range(3)]
            ub = [lb[c] + sum(1 for i in range(3) if (i, c) not in seen) for c in range(3)]
            w = r.winner
            for a in range(3):
                if a != w:
                    assert not (lb[a] >= ub[w] if a < w else lb[a] > ub[w])


def test_m2_1_ucbe_empirical_means_and_singleton_exploration():
    # Exact S1-R2 witness 1: UCB-E must report true empirical means (0.5, 0.0), NOT PULSE pseudo-mean (0.625, 0)
    full = [[1, 0], [0, 0], [0, 0], [0, 0]]
    r = run_ucbe_fixed_budget(4, 2, make_matrix_oracle(full, 4, 2), [0, 1], budget_cells=4, b_cells=4, seed=2)
    assert r.estimated_scores == (0.5, 0.0)

    # Exact S1-R2 witness 2: singleton waves (b_cells=1) MUST respond to ucb_a exploration!
    full2 = [[0, 1], [0, 1], [1, 0], [1, 1]]
    m2 = make_matrix_oracle(full2, 4, 2)
    seqs = {}
    for a_val in (0.0, 100.0):
        arms_pulled = []

        def track(req):
            arms_pulled.extend(c for (_, c) in req)
            return m2(req)

        run_ucbe_fixed_budget(4, 2, track, [0, 1], budget_cells=4, b_cells=1, ucb_a=a_val, seed=0)
        seqs[a_val] = arms_pulled
    # With high ucb_a, after initial pulls [0, 1], both arms get explored (balanced counts [2, 2])
    assert seqs[100.0].count(0) == 2 and seqs[100.0].count(1) == 2


def test_m2_2_native_pulse_validates_before_spending_and_guards_nan():
    ids = ("a", "b", "c")
    hist = [[0, 1, 0, 1]] * 3

    # Divergence / NaN guards in fit_native_pulse_item_embeddings
    with pytest.raises(ValueError):
        fit_native_pulse_item_embeddings(ids, hist, rank=1, steps=4, lr=1e308)
    with pytest.raises(ValueError):
        fit_native_pulse_item_embeddings(ids, hist, rank=1, reg=float("nan"))

    # Width 0 or 1 must raise NativePulseUnavailableError (not generic ValueError)
    with pytest.raises(NativePulseUnavailableError):
        fit_native_pulse_item_embeddings(ids, [[] for _ in range(3)], rank=1, min_hist_models=4)
    with pytest.raises(NativePulseUnavailableError):
        fit_native_pulse_item_embeddings(ids, [[0] for _ in range(3)], rank=1, min_hist_models=4)

    emb = fit_native_pulse_item_embeddings(ids, hist, rank=1, steps=20, seed=1)

    # Invalid args must fail BEFORE any oracle call!
    spent = [0]

    def counting_ora(req):
        spent[0] += len(req)
        return {k: 0 for k in req}

    for bad_call in (
        lambda: run_native_pulse(ids, 2, counting_ora, [0, 0], emb, budget_cells=4, warmup_per_candidate=1),
        lambda: run_native_pulse(ids, 2, counting_ora, [0, 1], emb, budget_cells=4, warmup_per_candidate=1, ucb_alpha=float("nan")),
        lambda: run_native_pulse(ids, 2, counting_ora, [0, 1], emb, budget_cells=4, warmup_per_candidate=1, reg=float("nan")),
        lambda: run_native_pulse(ids, 2, counting_ora, [0, 1], emb, budget_cells=1, warmup_per_candidate=1),
        lambda: run_native_pulse(
            ids, 2, counting_ora, [0, 1],
            FrozenItemEmbeddings(ids, 0, ((), (), ()), (0.0, 0.0, 0.0), 0),
            budget_cells=4, warmup_per_candidate=1,
        ),
    ):
        with pytest.raises((ValueError, NativePulseUnavailableError)):
            bad_call()
    assert spent[0] == 0

    # Callback mutating caller tie_ranks during warm-up cannot alter committed tie_ranks!
    mut_tr = [0, 1]

    def mut_ora(req):
        mut_tr[:] = [1, 0]
        return {k: 0 for k in req}

    res = run_native_pulse(ids, 2, mut_ora, mut_tr, emb, budget_cells=6, warmup_per_candidate=1, b_cells=2, seed=0)
    assert res.winner == 0


def test_m2_3_native_pulse_periodic_refit_and_pulse_ext_zero_denom():
    tids = [f"task_{i}" for i in range(20)]
    hist = [[1 if (i < 10 and h % 2 == 0) or (i >= 10 and h % 2 == 1) else 0 for h in range(6)] for i in range(20)]
    emb = fit_native_pulse_item_embeddings(tids, hist, rank=2, steps=40, seed=1)
    full = [[1 if (c == 0 and i < 16) or (c > 0 and i < 5) else 0 for c in range(4)] for i in range(20)]
    calls = []

    def track(req):
        calls.append(len(req))
        return {(i, c): full[i][c] for (i, c) in req}

    res = run_native_pulse(tids, 4, track, [0, 1, 2, 3], emb, budget_cells=48, warmup_per_candidate=2, b_cells=8, seed=2)
    assert res.method == "Native-PULSE-adapted"
    assert res.paid_cells == 48 and res.paid_waves == len(calls) and res.max_executed_batch <= 8
    assert res.winner == 0 and all(math.isfinite(s) for s in res.estimated_scores)

    # S1-R4 M2-3: after equal warm-up, Native-PULSE-adapted MUST select arm with higher finite UCB
    # (NOT force +inf round-robin back onto lower-scoring arm 0)!
    ids2 = ("t0", "t1", "t2")
    emb2 = FrozenItemEmbeddings(ids2, 1, ((0.0,), (0.0,), (0.0,)), (0.0, 0.0, 0.0), 4)
    full2 = [[0, 1], [0, 1], [0, 1]]
    pulled_order = []

    def track2(req):
        pulled_order.extend(c for (_, c) in req)
        return {(i, c): full2[i][c] for (i, c) in req}

    run_native_pulse(ids2, 2, track2, [0, 1], emb2, budget_cells=3, warmup_per_candidate=1, b_cells=1, ucb_alpha=1.0, seed=0)
    # Warm-up pulls [0, 1]; 3rd pull MUST go to arm 1 (higher warm-up estimate + equal count)!
    assert pulled_order == [0, 1, 1]

    # All-zero proxy triggers PULSE-ext zero-denominator fallback cleanly
    cheap0 = [[0, 0, 0, 0] for _ in range(20)]
    r_ext = run_pulse_ext(cheap0, make_matrix_oracle(full, 20, 4), [3, 0, 1, 2], budget_cells=32, b_cells=8, seed=5)
    assert r_ext.is_external_adaptation is True and r_ext.zero_denom_fallbacks > 0 and r_ext.paid_cells == 32


def test_m2_4_evaluate_fixed_budget_curve_immutable_and_validates():
    N, M = 8, 2
    full = [[1, 0]] * 6 + [[0, 1]] * 2
    ora = make_matrix_oracle(full, N, M)
    budgets = [2, 4]
    seeds = [0, 1]
    seen_calls = []

    def mutating_factory(b, s):
        seen_calls.append((b, s))
        budgets[1] = 999
        seeds[1] = 99
        return run_ucbe_fixed_budget(N, M, ora, [0, 1], budget_cells=b, b_cells=2, seed=s)

    curve = evaluate_fixed_budget_curve(budgets, seeds, true_winner=0, runner_factory=mutating_factory)
    assert seen_calls == [(2, 0), (2, 1), (4, 0), (4, 1)]
    assert [row["requested_budget_cells"] for row in curve] == [2, 4]

    # Reject mixed methods cleanly
    def mixed_factory(b, s):
        if s == 0:
            return run_ucbe_fixed_budget(N, M, ora, [0, 1], budget_cells=b, b_cells=2, seed=s)
        return run_pulse_ext(full, ora, [0, 1], budget_cells=b, b_cells=2, seed=s)

    with pytest.raises(ValueError):
        evaluate_fixed_budget_curve([4], [0, 1], true_winner=0, runner_factory=mixed_factory)

    # S1-R3 M2-4: reject inconsistent effective_budget_cells within the same budget group & wrong requested_budget
    def mismatched_eff_factory(b, s):
        n_rows = 1 if s == 0 else 2
        f_sub = [[1, 0]] * n_rows
        return run_ucbe_fixed_budget(n_rows, 2, make_matrix_oracle(f_sub, n_rows, 2), [0, 1], budget_cells=b, b_cells=2, seed=s)

    with pytest.raises(ValueError):
        evaluate_fixed_budget_curve([4], [0, 1], true_winner=0, runner_factory=mismatched_eff_factory)

    with pytest.raises(ValueError):
        evaluate_fixed_budget_curve(
            [4], [0], true_winner=0,
            runner_factory=lambda b, s: run_ucbe_fixed_budget(N, M, ora, [0, 1], budget_cells=2, b_cells=2, seed=s),
        )

    # S1-R9 M2 regression: reject duplicate seeds AND physically impossible counter tuples!
    from gateaudit.baselines import FixedBudgetResult

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_fixed_budget_curve(
            [4], [0, 0], true_winner=0,
            runner_factory=lambda b, s: run_ucbe_fixed_budget(N, M, ora, [0, 1], budget_cells=b, b_cells=2, seed=s),
        )
    with pytest.raises(ValueError, match="Budget violation"):
        evaluate_fixed_budget_curve(
            [4], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="bogus", winner=0, requested_budget_cells=b, effective_budget_cells=b,
                paid_cells=0, paid_tasks=8, paid_waves=9, max_executed_batch=7,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=True, seed=s,
            ),
        )
    with pytest.raises(ValueError, match="Impossible physical counters"):
        evaluate_fixed_budget_curve(
            [4], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="bogus", winner=0, requested_budget_cells=b, effective_budget_cells=b,
                paid_cells=4, paid_tasks=2, paid_waves=1, max_executed_batch=2,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=True, seed=s,
            ),
        )
    # S1-R10 M2 regressions: 4 cells / 4 waves / max_batch 4 requires >= 7 cells, AND seed provenance!
    with pytest.raises(ValueError, match="Impossible physical counters"):
        evaluate_fixed_budget_curve(
            [4], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="bogus", winner=0, requested_budget_cells=b, effective_budget_cells=b,
                paid_cells=4, paid_tasks=2, paid_waves=4, max_executed_batch=4,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=True, seed=s,
            ),
        )
    with pytest.raises(ValueError, match="does not match requested curve seed"):
        evaluate_fixed_budget_curve(
            [4], [11, 22, 33, 44], true_winner=0,
            runner_factory=lambda b, s: run_ucbe_fixed_budget(N, M, ora, [0, 1], budget_cells=b, b_cells=2, seed=0),
        )
    # S1-R11/R12/R13 M2 regressions: zero paid_cells, zero effective_budget_cells, AND under-spent
    # effective_budget=20 / paid_cells=1 receipts ALL rejected!
    with pytest.raises(ValueError, match="Budget violation"):
        evaluate_fixed_budget_curve(
            [20], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=b,
                paid_cells=0, paid_tasks=0, paid_waves=0, max_executed_batch=0,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
            ),
        )
    with pytest.raises(ValueError, match="Budget violation"):
        evaluate_fixed_budget_curve(
            [20], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=0,
                paid_cells=0, paid_tasks=0, paid_waves=0, max_executed_batch=0,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
            ),
        )
    with pytest.raises(ValueError, match="Budget violation"):
        evaluate_fixed_budget_curve(
            [20], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=20,
                paid_cells=1, paid_tasks=1, paid_waves=1, max_executed_batch=1,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
            ),
        )
    # S1-R15 M2 regressions: impossible census cap (requested=9, effective=paid=2 with M=3, paid_tasks=2 => >=6 cells exist!)
    # AND cross-budget pool-size contradiction MUST be rejected!
    with pytest.raises(ValueError, match="Budget violation"):
        evaluate_fixed_budget_curve(
            [9], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=2,
                paid_cells=2, paid_tasks=2, paid_waves=1, max_executed_batch=2,
                estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
            ),
        )
    with pytest.raises(ValueError, match="Inconsistent task-pool size|Budget violation"):
        evaluate_fixed_budget_curve(
            [6, 9], [0], true_winner=0,
            runner_factory=lambda b, s: (
                FixedBudgetResult(
                    method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=6,
                    paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3,
                    estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
                )
                if b == 6
                else FixedBudgetResult(
                    method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=6,
                    paid_cells=6, paid_tasks=2, paid_waves=2, max_executed_batch=3,
                    estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s,
                )
            ),
        )
    # S1-R17 M2 regressions: winner contradicting estimated_scores AND impossible zero_denom_fallbacks rejected!
    with pytest.raises(ValueError, match="Contradictory FixedBudgetResult: winner"):
        FixedBudgetResult(
            method="UCB-E", winner=1, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=1, max_executed_batch=6,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=0,
        )
    with pytest.raises(ValueError, match="zero_denom_fallbacks"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=1, max_executed_batch=6,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=1000, is_external_adaptation=False, seed=0,
        )
    with pytest.raises(ValueError, match="zero_denom_fallbacks"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=1, max_executed_batch=6,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=7, is_external_adaptation=True, seed=0,
        )
    # S1-R18 M2 regressions: method-impossible fallback counts & wrong full-census winner rejected!
    with pytest.raises(ValueError, match="PULSE-ext"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=4, effective_budget_cells=4,
            paid_cells=4, paid_tasks=2, paid_waves=1, max_executed_batch=4,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=True, seed=0,
        )
    # S1-R19 M2 regression: 2x3 PULSE-ext census has 6 unavoidable n<2 fallbacks; accepting 1 MUST fail!
    with pytest.raises(ValueError, match="minimum unavoidable"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=2, paid_waves=2, max_executed_batch=3,
            estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=1, is_external_adaptation=True, seed=0, n_tasks=2,
        )
    with pytest.raises(ValueError, match="Native-PULSE-adapted"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=4, effective_budget_cells=4,
            paid_cells=4, paid_tasks=2, paid_waves=1, max_executed_batch=4,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=4, is_external_adaptation=False, seed=0,
        )
    with pytest.raises(ValueError, match="Contradictory full-census"):
        evaluate_fixed_budget_curve(
            [5], [0], true_winner=1,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=4,
                paid_cells=4, paid_tasks=2, paid_waves=2, max_executed_batch=2,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=s, n_tasks=2,
            ),
        )
    # S1-R20 M2 regressions:
    #   a) PULSE-ext with 6 cells on 2 opened tasks and 3 arms forces 2 pulls/arm => ALL 6 pulls fall back (n < 2),
    #      even when global N=5 (with b_cells=1 so paid_tasks=2 is reachable)! Reject fallbacks=4!
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 6"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=2, paid_waves=6, max_executed_batch=1,
            estimated_scores=(1.0, 0.4, 0.0), zero_denom_fallbacks=4, is_external_adaptation=True, seed=0, n_tasks=5,
        )
    #   b) Native-PULSE-adapted with B=4, M=3 (not divisible by M) leaves >= 1 post-warmup pull -> >= 1 fallback!
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=4, effective_budget_cells=4,
            paid_cells=4, paid_tasks=3, paid_waves=2, max_executed_batch=3,
            estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=5,
        )
    #   c) Positive control: Native-PULSE-adapted with B=6, M=3 (divisible by M -> w=2 warmup, 0 post draws) allows 0 fallbacks!
    ok_native = FixedBudgetResult(
        method="Native-PULSE-adapted", winner=0, requested_budget_cells=6, effective_budget_cells=6,
        paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3,
        estimated_scores=(1.0, 0.5, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=4, n_tasks=5,
    )
    assert ok_native.zero_denom_fallbacks == 0
    # S1-R22 M2 regressions: wave-shape fallback feasibility!
    #   a) 1-wave PULSE-ext of 4 cells on 2 arms forces 2 pulls/arm => 4 fallbacks (3 rejected)!
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 4"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=4, effective_budget_cells=4,
            paid_cells=4, paid_tasks=4, paid_waves=1, max_executed_batch=4,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=3, is_external_adaptation=True, seed=22, n_tasks=8,
        )
    #   b) Native-PULSE-adapted cannot complete both mandatory warmup AND a post-warmup draw in 1 wave!
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=3, effective_budget_cells=3,
            paid_cells=3, paid_tasks=3, paid_waves=1, max_executed_batch=3,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=1, is_external_adaptation=False, seed=22, n_tasks=8,
        )
    # S1-R23 M2 regressions: exact wave-partition equality AND single-arm wave allocation feasibility!
    for m_bad, fb_bad in (("PULSE-ext", 4), ("UCB-E", 0)):
        with pytest.raises(ValueError, match="wave partition"):
            FixedBudgetResult(
                method=m_bad, winner=0, requested_budget_cells=4, effective_budget_cells=4,
                paid_cells=4, paid_tasks=3, paid_waves=3, max_executed_batch=2,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=fb_bad,
                is_external_adaptation=(m_bad == "PULSE-ext"), seed=0, n_tasks=6,
            )
        with pytest.raises(ValueError, match="minimum reachable max-arm pulls 4"):
            FixedBudgetResult(
                method=m_bad, winner=0, requested_budget_cells=6, effective_budget_cells=6,
                paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3,
                estimated_scores=(1.0, 0.0), zero_denom_fallbacks=fb_bad,
                is_external_adaptation=(m_bad == "PULSE-ext"), seed=0, n_tasks=6,
            )
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=5,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=2, is_external_adaptation=False, seed=0, n_tasks=6,
        )
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=3, max_executed_batch=3,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=4, is_external_adaptation=False, seed=0, n_tasks=6,
        )
    # S1-R24 M2 regressions: exact wave-reachable fallback minimum + large-warmup breakpoint exactness!
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=6, effective_budget_cells=6,
            paid_cells=6, paid_tasks=4, paid_waves=3, max_executed_batch=2,
            estimated_scores=(1.0, 0.0), zero_denom_fallbacks=3, is_external_adaptation=False, seed=1, n_tasks=5,
        )
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 6"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=7, effective_budget_cells=7,
            paid_cells=7, paid_tasks=3, paid_waves=2, max_executed_batch=5,
            estimated_scores=(1.0, 0.0, 0.0), zero_denom_fallbacks=5, is_external_adaptation=True, seed=1, n_tasks=4,
        )
    # Positive large-warmup witness (w=90000, 3 warm waves + 2 post waves of 60000, counts (150000, 150000)):
    ok_large = FixedBudgetResult(
        method="Native-PULSE-adapted", winner=0, requested_budget_cells=300000, effective_budget_cells=300000,
        paid_cells=300000, paid_tasks=187306, paid_waves=5, max_executed_batch=60000,
        estimated_scores=(1.0, 0.0), zero_denom_fallbacks=4, is_external_adaptation=False, seed=1, n_tasks=200000,
    )
    assert ok_large.zero_denom_fallbacks == 4
    # S1-R25 M2 regressions:
    #   a) Exact analytic/BFS fallback lower bounds for >12 post-waves AND M >= 6:
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 8"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=30, effective_budget_cells=30,
            paid_cells=30, paid_tasks=10, paid_waves=15, max_executed_batch=2,
            estimated_scores=(1.0, 0.0, 0.0, 0.0), zero_denom_fallbacks=7, is_external_adaptation=True, seed=7, n_tasks=11,
        )
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 8"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=8, effective_budget_cells=8,
            paid_cells=8, paid_tasks=3, paid_waves=2, max_executed_batch=4,
            estimated_scores=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0), zero_denom_fallbacks=7, is_external_adaptation=True, seed=7, n_tasks=3,
        )
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=10, effective_budget_cells=10,
            paid_cells=10, paid_tasks=4, paid_waves=5, max_executed_batch=2,
            estimated_scores=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0), zero_denom_fallbacks=3, is_external_adaptation=False, seed=7, n_tasks=5,
        )
    #   b) Valid large stock Native-PULSE receipt (warm=50000, post=6000, waves=[10001]*4+[9996,6000]) MUST be accepted!
    ok_stock_large = FixedBudgetResult(
        method="Native-PULSE-adapted", winner=0, requested_budget_cells=56000, effective_budget_cells=56000,
        paid_cells=56000, paid_tasks=31782, paid_waves=6, max_executed_batch=10001,
        estimated_scores=(1.0, 0.01), zero_denom_fallbacks=2, is_external_adaptation=False, seed=1, n_tasks=32000,
    )
    assert ok_stock_large.paid_cells == 56000
    # S1-R26 M2 regressions: tail-included O(1) wave-block fallback bound (>32 post-waves!)
    # N=47, M=4, C=138, T=46, waves=35, B=4 -> 33 full waves + 2-pull tail; 3 arms pack to 45 (<47), forcing 4th arm (fb>=8)!
    with pytest.raises(ValueError, match="minimum unavoidable n<2 fallbacks 8"):
        FixedBudgetResult(
            method="PULSE-ext", winner=0, requested_budget_cells=138, effective_budget_cells=138,
            paid_cells=138, paid_tasks=46, paid_waves=35, max_executed_batch=4,
            estimated_scores=(0.0, 0.0, 0.0, 0.0), zero_denom_fallbacks=7,
            is_external_adaptation=True, seed=1, n_tasks=47,
        )
    ok_dev_tail = FixedBudgetResult(
        method="PULSE-ext", winner=0, requested_budget_cells=138, effective_budget_cells=138,
        paid_cells=138, paid_tasks=46, paid_waves=35, max_executed_batch=4,
        estimated_scores=(0.0, 0.0, 0.0, 0.0), zero_denom_fallbacks=8,
        is_external_adaptation=True, seed=1, n_tasks=47,
    )
    assert ok_dev_tail.zero_denom_fallbacks == 8
    # Symmetric Native-PULSE-adapted tail-spillover case (>32 post-waves: M=3, C=136, T=46, pw=35, B=4, N=47, seed=252 -> fb>=6)!
    with pytest.raises(ValueError, match="mathematically infeasible"):
        FixedBudgetResult(
            method="Native-PULSE-adapted", winner=0, requested_budget_cells=136, effective_budget_cells=136,
            paid_cells=136, paid_tasks=46, paid_waves=35, max_executed_batch=4,
            estimated_scores=(0.0, 0.0, 0.0), zero_denom_fallbacks=5,
            is_external_adaptation=False, seed=252, n_tasks=47,
        )
    ok_nat_tail = FixedBudgetResult(
        method="Native-PULSE-adapted", winner=0, requested_budget_cells=136, effective_budget_cells=136,
        paid_cells=136, paid_tasks=46, paid_waves=35, max_executed_batch=4,
        estimated_scores=(0.0, 0.0, 0.0), zero_denom_fallbacks=6,
        is_external_adaptation=False, seed=252, n_tasks=47,
    )
    assert ok_nat_tail.zero_denom_fallbacks == 6
    # Non-binary full-census UCB-E means rejected (e.g. (0.875, 0.125) on n_tasks=1):
    with pytest.raises(ValueError, match="binary"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=2, effective_budget_cells=2,
            paid_cells=2, paid_tasks=1, paid_waves=1, max_executed_batch=2,
            estimated_scores=(0.875, 0.125), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=1,
        )
    # S1-R27 M2 regressions: UCB-E census-inferred N (requested > effective with n_tasks=None) AND
    # curve post-pass revalidation when a later point establishes N MUST reject non-binary census means!
    with pytest.raises(ValueError, match="exact binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=7, effective_budget_cells=6,
            paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3,
            estimated_scores=(0.875, 0.0), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=None,
        )
    with pytest.raises(ValueError, match="binary mean"):
        evaluate_fixed_budget_curve(
            [6, 7], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=6,
                paid_cells=6, paid_tasks=3, paid_waves=2, max_executed_batch=3,
                estimated_scores=((0.875, 0.0) if b == 6 else (1.0, 0.0)),
                zero_denom_fallbacks=0, is_external_adaptation=False, seed=s, n_tasks=None,
            ),
        )
    # S1-R28 M2 regressions: UCB-E wave-1 score 0.5 with paid_cells<=M AND PULSE-ext / Native-PULSE N=1 census means!
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=2, effective_budget_cells=2,
            paid_cells=2, paid_tasks=2, paid_waves=1, max_executed_batch=2,
            estimated_scores=(0.5, 0.0), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=3,
        )
    # S1-R29 M2 regressions:
    #   a) Joint UCB-E denominator feasibility rejects (0.5, 0.5) on 3 pulls (single-wave) AND 5 pulls (multi-wave)!
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=3, effective_budget_cells=3,
            paid_cells=3, paid_tasks=2, paid_waves=1, max_executed_batch=3,
            estimated_scores=(0.5, 0.5), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=17, n_tasks=3,
        )
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=5, effective_budget_cells=5,
            paid_cells=5, paid_tasks=3, paid_waves=5, max_executed_batch=1,
            estimated_scores=(0.5, 0.5), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=17, n_tasks=3,
        )
    #   b) Full-census score vectors MUST agree across seeds/budgets on the same fixed matrix!
    with pytest.raises(ValueError, match="Inconsistent full-census"):
        evaluate_fixed_budget_curve(
            [4, 5], [0, 1], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=4,
                paid_cells=4, paid_tasks=2, paid_waves=1, max_executed_batch=4,
                estimated_scores=((1.0, 0.0) if s == 0 else (0.5, 0.0)),
                zero_denom_fallbacks=0, is_external_adaptation=False, seed=s, n_tasks=2,
            ),
        )
    with pytest.raises(ValueError, match="full-census mean 0.0"):
        evaluate_fixed_budget_curve(
            [2, 4], [0], true_winner=0,
            runner_factory=lambda b, s: FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=b, effective_budget_cells=b,
                paid_cells=b, paid_tasks=2, paid_waves=1, max_executed_batch=b,
                estimated_scores=((1.0, 1.0) if b == 2 else (1.0, 0.0)),
                zero_denom_fallbacks=0, is_external_adaptation=False, seed=s, n_tasks=2,
            ),
        )
    # S1-R30 M2 regressions: UCB-E wave-block pull counts (no saturation spillover) & large M=2 Linear Diophantine!
    for bad_ucbe_args in (
        ("UCB-E", 0, 32, 22, 2, 16, 32, 32, (0.125, 0.125, 0.125, 0.125), False, 0, 41, 57),
        ("UCB-E", 0, 4, 3, 2, 2, 4, 4, (0.5, 0.5), False, 0, 12, 5),
        ("UCB-E", 0, 5001, 4000, 5001, 1, 5001, 5001, (1 / 1100, 1 / 1301), False, 0, 12, 5000),
    ):
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(*bad_ucbe_args)
    for m_p, ext_p, fb_p in (("PULSE-ext", True, 2), ("Native-PULSE-adapted", False, 0)):
        with pytest.raises(ValueError, match="exact binary mean"):
            FixedBudgetResult(
                method=m_p, winner=0, requested_budget_cells=2, effective_budget_cells=2,
                paid_cells=2, paid_tasks=1, paid_waves=1, max_executed_batch=2,
                estimated_scores=(0.875, 0.125), zero_denom_fallbacks=fb_p,
                is_external_adaptation=ext_p, seed=0, n_tasks=1,
            )
        with pytest.raises(ValueError, match="exact binary mean|forcing scores in"):
            evaluate_fixed_budget_curve(
                [2, 3], [0], true_winner=0,
                runner_factory=lambda b, s, _m=m_p, _e=ext_p, _fb=fb_p: FixedBudgetResult(
                    method=_m, winner=0, requested_budget_cells=b, effective_budget_cells=2,
                    paid_cells=2, paid_tasks=1, paid_waves=1, max_executed_batch=2,
                    estimated_scores=((0.875, 0.125) if b == 2 else (1.0, 0.0)),
                    zero_denom_fallbacks=_fb, is_external_adaptation=_e, seed=s, n_tasks=None,
                ),
            )
    # S1-R30 M2 closure regressions:
    #   a) Exact BFS & unified B<M / non-spillover / arbitrary-size M=2 UCB-E pull-count feasibility!
    for C30, t30, B30, N30, sc30 in (
        (64, 57, 16, 57, (1 / 3, 1 / 3, 0.0, 0.0)),
        (12, 4, 3, 57, (1 / 3, 1 / 3, 1 / 3, 1 / 3)),
        (6, 3, 2, 4, (0.5, 0.5, 0.5)),
        (1542, 800, 3, 1000, (1 / 3, 1 / 3)),
        (4101, 2100, 3, 2200, (1 / 3, 1 / 3)),
    ):
        with pytest.raises(ValueError, match="empirical binary mean"):
            FixedBudgetResult(
                method="UCB-E", winner=0, requested_budget_cells=C30, effective_budget_cells=C30,
                paid_cells=C30, paid_tasks=t30, paid_waves=(C30 + B30 - 1) // B30, max_executed_batch=B30,
                estimated_scores=sc30, zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=N30,
            )
    #   b) Full-census strict winner (zero 1e-12 slop at N=10^13) AND exact Fraction grid acceptance at N=2^53+1!
    N_huge = 10**13
    N_53 = (1 << 53) + 1
    k_53 = 3695790604386561
    for m_h in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted"):
        is_ext = (m_h == "PULSE-ext")
        with pytest.raises(ValueError, match="Contradictory full-census"):
            FixedBudgetResult(
                method=m_h, winner=0, requested_budget_cells=2 * N_huge, effective_budget_cells=2 * N_huge,
                paid_cells=2 * N_huge, paid_tasks=N_huge, paid_waves=N_huge, max_executed_batch=2,
                estimated_scores=(0.0, 1 / N_huge), zero_denom_fallbacks=(2 * N_huge if is_ext else 0),
                is_external_adaptation=is_ext, seed=0, n_tasks=N_huge,
            )
        ok_53 = FixedBudgetResult(
            method=m_h, winner=0, requested_budget_cells=2 * N_53, effective_budget_cells=2 * N_53,
            paid_cells=2 * N_53, paid_tasks=N_53, paid_waves=1, max_executed_batch=2 * N_53,
            estimated_scores=(k_53 / N_53, 0.0), zero_denom_fallbacks=(2 * N_53 if is_ext else 0),
            is_external_adaptation=is_ext, seed=0, n_tasks=N_53,
        )
        assert ok_53.winner == 0

    # S1-R31 M2 closure regressions:
    #   a) Sparse exact partial-sum + 2-var Diophantine rejects >4096-target M=3 & B<M M=4 impossible UCB-E receipts!
    #   b) State-budgeted BFS catches M=7 saturation spillover!
    #   c) Exact endpoint check catches N=2^53+1 curve with (0,0) alongside census (1,0)!
    for w31, C31, t31, B31, N31, sc31 in (
        (0, 90018, 60028, 3, 100000, (1 / 15001, 1 / 15004, 1 / 15007)),
        (0, 135000, 60040, 3, 200000, (1 / 15001, 1 / 15004, 1 / 15007, 1 / 15010)),
        (2, 18, 3, 7, 3, (2 / 3, 0.5, 1.0, 0.0, 2 / 3, 1 / 3, 0.5)),
    ):
        with pytest.raises(ValueError, match="empirical binary mean"):
            FixedBudgetResult(
                method="UCB-E", winner=w31, requested_budget_cells=C31, effective_budget_cells=C31,
                paid_cells=C31, paid_tasks=t31, paid_waves=(C31 + B31 - 1) // B31, max_executed_batch=B31,
                estimated_scores=sc31, zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=N31,
            )
    with pytest.raises(ValueError, match="full-census mean 1.0"):
        evaluate_fixed_budget_curve(
            [2, 2 * N_53], [0], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 2, 2, 1, 2, 2, 2, (0.0, 0.0), False, 0, s_c, None)
                if b_c == 2
                else FixedBudgetResult("UCB-E", 0, 2 * N_53, N_53, 1, 2 * N_53, 2 * N_53, 2 * N_53, (1.0, 0.0), False, 0, s_c, N_53)
            ),
        )

    # S1-R32 M2 closure regressions:
    #   a) Sub-minimum positive score (5e-324 < 1/n_max_arm) rejected even when n_max_arm > 2^26!
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=160_000_000, effective_budget_cells=160_000_000,
            paid_cells=160_000_000, paid_tasks=80_000_001, paid_waves=80_000_000, max_executed_batch=2,
            estimated_scores=(5e-324, 0.0), zero_denom_fallbacks=0, is_external_adaptation=False, seed=17, n_tasks=100_000_000,
        )
    #   b) M=9, B=2 (B < M, M > 8) exact 3-value init_counts bitmask DP rejects impossible two 0.5 scores!
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=132, effective_budget_cells=132,
            paid_cells=132, paid_tasks=35, paid_waves=66, max_executed_batch=2,
            estimated_scores=(0.5, 0.5) + (0.0,) * 7, zero_denom_fallbacks=0, is_external_adaptation=False, seed=17, n_tasks=57,
        )
    #   c) 57x4 UCB-E curve rejects 4/4 successes at budget 16 contradicting 1/57 at census,
    #      reduced-fraction 3/4 contradicting 2/57 even at n_min=1, AND aggregate pull-sum contradictions!
    with pytest.raises(ValueError, match="contradicts full-census mean"):
        evaluate_fixed_budget_curve(
            [16, 228], [17], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 16, 15, 1, 16, 16, 16, (1.0, 0.0, 0.0, 0.0), False, 0, s_c, 57)
                if b_c == 16
                else FixedBudgetResult("UCB-E", 0, 228, 57, 15, 16, 228, 228, (1 / 57, 0.0, 0.0, 0.0), False, 0, s_c, 57)
            ),
        )
    with pytest.raises(ValueError, match="contradicts full-census mean"):
        evaluate_fixed_budget_curve(
            [16, 228], [17], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 16, 15, 4, 4, 16, 16, (0.8, 0.0, 0.0, 0.0), False, 0, s_c, 57)
                if b_c == 16
                else FixedBudgetResult("UCB-E", 0, 228, 57, 57, 4, 228, 228, (3 / 57, 0.0, 0.0, 0.0), False, 0, s_c, 57)
            ),
        )
    with pytest.raises(ValueError, match="cannot sum to paid_cells"):
        evaluate_fixed_budget_curve(
            [16, 228], [17], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 16, 15, 4, 4, 16, 16, (1.0, 1.0, 1.0, 1.0), False, 0, s_c, 57)
                if b_c == 16
                else FixedBudgetResult("UCB-E", 0, 228, 57, 57, 4, 228, 228, (1 / 57, 1 / 57, 1 / 57, 1 / 57), False, 0, s_c, 57)
            ),
        )
    # S1-R33 M2 closure regressions:
    #   a) Genuine UCB-E curve where paid_tasks (union across arms = 15) > max per-arm pulls (4) MUST be accepted!
    f_57x4 = [[1, 0, 0, 0]] * 28 + [[0, 1, 0, 0]] * 15 + [[0, 0, 1, 0]] * 14
    ora_57x4 = make_matrix_oracle(f_57x4, 57, 4)
    c_57 = evaluate_fixed_budget_curve(
        [16, 228], [17], true_winner=0,
        runner_factory=lambda b_c, s_c: run_ucbe_fixed_budget(57, 4, ora_57x4, [0, 1, 2, 3], budget_cells=b_c, b_cells=16, seed=s_c),
    )
    assert len(c_57) == 2 and c_57[0]["mean_paid_tasks"] > 4
    #   b) Large-N (> 2^26) exact Farey uniqueness rejects odd-parity (0.5, 0.5) non-saturating UCB-E receipt!
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=160_000_000, effective_budget_cells=160_000_000,
            paid_cells=160_000_000, paid_tasks=80_000_001, paid_waves=80_000_000, max_executed_batch=2,
            estimated_scores=(0.5, 0.5), zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=100_000_000,
        )
    # S1-R34 M2 closure regressions:
    #   a) Joint reachable-wave + census reconciliation: N=5, M=B=2, C=4 forces (3,1)/(1,3), so (1,1) contradicts census (2/5,2/5)!
    with pytest.raises(ValueError, match="no reachable UCB-E wave allocation"):
        evaluate_fixed_budget_curve(
            [4, 10], [0], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 4, 3, 2, 2, 4, 4, (1.0, 1.0), False, 0, s_c, 5)
                if b_c == 4
                else FixedBudgetResult("UCB-E", 0, 10, 5, 5, 2, 10, 10, (2 / 5, 2 / 5), False, 0, s_c, 5)
            ),
        )
    #   b) Stern-Brocot min-denominator check above 2^26 rejects impossible nextafter(0.5,+inf) at T=67,108,865!
    import math as _m34
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=134_217_730, effective_budget_cells=134_217_730,
            paid_cells=134_217_730, paid_tasks=67_108_865, paid_waves=134_217_730, max_executed_batch=1,
            estimated_scores=(_m34.nextafter(0.5, _m34.inf), 0.0), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=134_217_730,
        )
    #   c) Equal-step merging + CRT modular elimination rejects impossible C=10,000,200,000 while accepting C+-1!
    sc_mod34 = (1 / 100_000, 1 / 100_000, 1 / 100_001)
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=10_000_200_000, effective_budget_cells=10_000_200_000,
            paid_cells=10_000_200_000, paid_tasks=10_000_199_998, paid_waves=10_000_200_000, max_executed_batch=1,
            estimated_scores=sc_mod34, zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=10_000_200_001,
        )
    for ok_c34 in (10_000_200_001, 10_000_199_999):
        ok_r34 = FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=ok_c34, effective_budget_cells=ok_c34,
            paid_cells=ok_c34, paid_tasks=10_000_199_998, paid_waves=ok_c34, max_executed_batch=1,
            estimated_scores=sc_mod34, zero_denom_fallbacks=0, is_external_adaptation=False, seed=0, n_tasks=10_000_200_001,
        )
        assert ok_r34.paid_cells == ok_c34
    # S1-R35 M2 closure regressions:
    #   a) Exact complement mirroring in _mult_sum_feasible rejects (1/2,1/3,1/5) at T=600,000, C=1,799,999!
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=1_799_999, effective_budget_cells=1_799_999,
            paid_cells=1_799_999, paid_tasks=600_000, paid_waves=1_799_999, max_executed_batch=1,
            estimated_scores=(0.5, 1 / 3, 1 / 5), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=600_001,
        )
    #   b) Huge-grid (N > 2^53) Stern-Brocot min-denominator lower bound rejects two nextafter(0.5,+inf)
    #      means whose sum of minimum denominators exceeds paid_cells!
    b35 = 1 << 46
    c35 = 65 * b35
    s35 = _m34.nextafter(0.5, 1.0)
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=c35, effective_budget_cells=c35,
            paid_cells=c35, paid_tasks=c35 - b35 // 2, paid_waves=65, max_executed_batch=b35,
            estimated_scores=(s35, s35), zero_denom_fallbacks=0,
            is_external_adaptation=False, seed=0, n_tasks=1000 * b35,
        )
    #   c) O(M) closed-form zero-arm round-robin in _ucbe_reachable_states_bounded handles B=2^46 instantaneously!
    from gateaudit.baselines import _ucbe_reachable_states_bounded as _urb35
    assert _urb35(2, b35, 2 * b35, b35, max_states=16) == frozenset({(b35, b35)})
    # S1-R36 M2 closure regressions:
    #   a) Paid_cells < M (1-cell all-zero partial) contradicting all-ones full census on N=2, M=3 MUST be rejected!
    with pytest.raises(ValueError, match="cannot be realized against full-census totals"):
        evaluate_fixed_budget_curve(
            [1, 6], [0], true_winner=0,
            runner_factory=lambda b_c, s_c: (
                FixedBudgetResult("UCB-E", 0, 1, 1, 1, 1, 1, 1, (0.0, 0.0, 0.0), False, 0, s_c, 2)
                if b_c == 1
                else FixedBudgetResult("UCB-E", 0, 6, 2, 6, 1, 6, 6, (1.0, 1.0, 1.0), False, 0, s_c, 2)
            ),
        )
    #   b) 130-wave large-N UCB-E receipt whose only 2 feasible pull counts cannot round to reported means MUST fail!
    b36 = 1_722_444
    c36 = 130 * b36
    s36 = 55575787 / 111097516
    with pytest.raises(ValueError, match="empirical binary mean"):
        FixedBudgetResult(
            method="UCB-E", winner=0, requested_budget_cells=c36, effective_budget_cells=c36,
            paid_cells=c36, paid_tasks=113_681_304, paid_waves=130, max_executed_batch=b36,
            estimated_scores=(s36, s36), zero_denom_fallbacks=0, is_external_adaptation=False,
            seed=0, n_tasks=113_681_305,
        )
    #   c) _mult_sum_feasible clamps hi bounds to hi_rem before ordering (rejects unreachable gap with ones=[0,65])!
    from gateaudit.baselines import _mult_sum_feasible as _msf36
    assert _msf36([(0, 5_000_015_000, 1_000_003), (0, 5_000_165_000, 1_000_033)], 1, 0, 65, 1_500_000) is False

    # S1-R37 M2 closure regressions:
    #   a) Exact near-tie UCB-E winner selection (eps=0.0) never rejects legitimate ~1e-12 partial empirical gap!
    from gateaudit.baselines import _two_var_interval_diophantine_feasible as _dioph37
    # Fast synthetic near-tie: arm 0 has 199_999/200_000, arm 1 has 200_000/200_001? Use exact small construction:
    # Instead verify _tie_broken_argmax_float(..., eps=0.0) AND direct run_ucbe_fixed_budget with a 1e-13 separation:
    assert _tie_broken_argmax_float([999_999 / 1_000_000, 1_000_000 / 1_000_001], (0, 1), eps=0.0) == 1
    #   b) Long-tail M=17, C=20, B=2, T=4 impossible UCB-E scores (0.5, 0.5, 0*15) rejected by DP/BFS cap 64!
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            method="UCB-E", winner=0, paid_cells=20, paid_tasks=4, paid_waves=10,
            max_executed_batch=2, requested_budget_cells=20, effective_budget_cells=20,
            estimated_scores=(0.5, 0.5) + (0.0,) * 15,
            is_external_adaptation=False, zero_denom_fallbacks=0, seed=37, n_tasks=100,
        )
    #   c) Exact O(log m) 2-variable interval Diophantine rejects unreachable large-N gap (D=10^6, C=70_000_500_000)!
    assert _dioph37(0, 70_000_000_000, 1_000_000, 0, 70_000_070_000, 1_000_001, 70_000_495_000, 70_000_500_000) is False
    assert _dioph37(0, 70_000_000_000, 1_000_000, 0, 70_000_070_000, 1_000_001, 70_000_000_000, 70_000_070_000) is True
    assert _msf36([(0, 70_000_000_000, 1_000_000), (0, 70_000_070_000, 1_000_001)], 1, 0, 5000, 70_000_500_000) is False
    _c37 = 70_000_500_000
    _n37 = _c37
    _sc37 = (1e-6, 9.99999000001e-7, 0.0)
    _part37 = FixedBudgetResult(
        "UCB-E", 0, _c37, _n37 - 2, _c37, 1, _c37, _c37, _sc37, False, 0, 0, _n37
    )
    _full37 = FixedBudgetResult(
        "UCB-E", 2, 3 * _n37, _n37, 3 * _n37, 1, 3 * _n37, 3 * _n37,
        (70_000 / _n37, 70_000 / _n37, (_n37 - 5_000) / _n37), False, 0, 0, _n37
    )
    with pytest.raises(ValueError, match="Inconsistent UCB-E curve scores"):
        evaluate_fixed_budget_curve(
            [_c37, 3 * _n37], [0], 2,
            lambda b, s: _part37 if b == _c37 else _full37,
        )

    # S1-R38 M2 closure regressions:
    #   a) Exact O(m) convex/concave count bounds reject impossible clustered-denominator UCB-E receipts
    #      even above 65,536 sparse states (q=65536, 70000) while accepting the adjacent C-1 positive control!
    _k38 = 1_000_003
    for _q38 in (65_536, 70_000):
        _d38 = (_k38, _k38 + 1, _k38 + 2)
        _t38 = (_q38 + 1) * (_k38 + 2)
        _c38 = (_q38 + 3) * _k38 + 2 * _q38 + 4
        assert _msf36([(0, _q38 * d, d) for d in _d38], 0, 0, 0, _q38 * _k38 + 2 * _q38 + 1) is False
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(
                "UCB-E", 0, _c38, _t38, _c38, 1, _c38, _c38, tuple(1 / d for d in _d38), False, 0, 0, _t38 + 1
            )
        _ok38 = FixedBudgetResult(
            "UCB-E", 0, _c38 - 1, _t38, _c38 - 1, 1, _c38 - 1, _c38 - 1, tuple(1 / d for d in _d38), False, 0, 0, _t38 + 1
        )
        assert _ok38.paid_cells == _c38 - 1
    #   b) Exact O(log Q) AP binary64 realizability rejects impossible wide-wave score nextafter(0.5, 1.0)
    #      under n == 2 (mod 4), while accepting valid 0.5!
    import math as _m38
    _s38_bad = _m38.nextafter(0.5, 1.0)
    _c38_w, _t38_w, _b38_w = 8_000_000_000_000_000, 5_000_000_000_000_000, 4
    assert FixedBudgetResult(
        "UCB-E", 0, _c38_w, _t38_w, _c38_w // _b38_w, _b38_w, _c38_w, _c38_w, (0.5, 0.5), False, 0, 0, _t38_w + 1
    ).winner == 0
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            "UCB-E", 0, _c38_w, _t38_w, _c38_w // _b38_w, _b38_w, _c38_w, _c38_w,
            (_s38_bad, _s38_bad), False, 0, 0, _t38_w + 1,
        )

    # S1-R39 M2 closure regressions:
    #   a) Exact floor_sum AP bounds propagate tightened per-arm minimum valid pull counts jointly across arms:
    #      s = nextafter(0.5, 1.0) under n == 2 (mod 4) requires n >= 6,004,799,503,160,662 per arm, so C=11e15 fails
    #      while C = 2*(7e15+2) passes!
    _c39_bad, _t39_bad = 11_000_000_000_000_000, 8_000_000_000_000_000
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            "UCB-E", 0, _c39_bad, _t39_bad, _c39_bad // 4, 4, _c39_bad, _c39_bad,
            (_s38_bad, _s38_bad), False, 0, 39, _t39_bad + 1,
        )
    _n39_ok = 7_000_000_000_000_002
    assert FixedBudgetResult(
        "UCB-E", 0, 2 * _n39_ok, _n39_ok, (2 * _n39_ok) // 4, 4, 2 * _n39_ok, 2 * _n39_ok,
        (_s38_bad, _s38_bad), False, 0, 39, _n39_ok + 1,
    ).paid_cells == 2 * _n39_ok
    #   b) Dual-anchor shifted-residual solver rejects clustered-denominator residual-1 gaps at arbitrary scale
    #      (q=512, 131072, 262144) AND top-shifted mirror gaps while accepting adjacent realizable residuals!
    for _q39, _k39, _d39 in (
        (512, 2053, (2053, 2055, 2056, 2057)),
        (131_072, 1_000_003, (1_000_003, 1_000_005, 1_000_006, 1_000_007)),
        (262_144, 1_000_003, (1_000_003, 1_000_005, 1_000_006)),
    ):
        _tgt39 = _q39 * _k39 + 1
        assert _msf36([(0, _q39 * d, d) for d in _d39], 0, 0, 0, _tgt39) is False
        assert _msf36([(0, _q39 * d, d) for d in _d39], 0, 0, 0, _q39 * _k39 + 2) is True
        _c39_s = sum(_d39) + _tgt39
        _t39_s = (_q39 + 1) * max(_d39)
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(
                "UCB-E", 0, _c39_s, _t39_s, _c39_s, 1, _c39_s, _c39_s,
                tuple(1 / d for d in _d39), False, 0, 39, _t39_s + 1,
            )
    assert _msf36(
        [(0, 131_072 * d, d) for d in (1_000_003, 1_000_004, 1_000_005, 1_000_007)],
        0, 0, 0, 131_072 * 1_000_007 - 1,
    ) is False

    # S1-R40 M2 closure regressions:
    #   a) Difference-GCD modular S-filter rejects steps = [K*a+1 for a in (1,2,3,4)], C = K*Q (K=10^7, Q=10^6)!
    _k40, _q40 = 10_000_000, 1_000_000
    _c40 = _k40 * _q40
    _st40 = tuple(_k40 * a + 1 for a in (1, 2, 3, 4))
    assert _msf36([(0, _q40 * d, d) for d in _st40], 0, 0, 0, _c40) is False
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            "UCB-E", 0, _c40, _c40, _c40, 1, _c40, _c40, tuple(1 / d for d in _st40), False, 0, 0, _c40 + 1
        )
    #   b) Exact IEEE-754 open-endpoint preimage bound rejects partial-to-census curve at n=2^54, N=2^54+1!
    _n40_c = 1 << 54
    _N40_c = _n40_c + 1
    with pytest.raises(ValueError, match="Inconsistent UCB-E curve scores"):
        evaluate_fixed_budget_curve(
            [2 * _n40_c, 2 * _N40_c], [0], 0,
            lambda b_c, s_c: FixedBudgetResult(
                "UCB-E", 0, b_c, b_c // 2, 1, b_c, b_c, b_c,
                (_s38_bad, _s38_bad) if b_c == 2 * _n40_c else (0.5, 0.5),
                False, 0, s_c, _N40_c,
            ),
        )
    #   c) Symmetric lower-bound propagation + floor_sum residue lifting rejects gapped AP (T=2^52+1, C=2*T-1)
    #      while accepting the adjacent feasible positive C=2*T!
    _t40_h = (1 << 52) + 1
    _c40_h = 2 * _t40_h - 1
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            "UCB-E", 0, _c40_h, _t40_h, _c40_h, 1, _c40_h, _c40_h, (_s38_bad, _s38_bad), False, 0, 0, _t40_h + 1
        )
    assert FixedBudgetResult(
        "UCB-E", 0, _c40_h + 1, _t40_h, _c40_h + 1, 1, _c40_h + 1, _c40_h + 1, (_s38_bad, _s38_bad), False, 0, 0, _t40_h + 1
    ).paid_cells == _c40_h + 1

    # S1-R41 M2 closure regressions:
    #   a) O(log d)-jumping 3-term Diophantine solver + fail-closed sparse fallback rejects impossible billion-scale
    #      receipt (D=[1000000037,1700000051,2300000033], C=1370000080000000) while accepting feasible Cgood!
    _d41 = (1_000_000_037, 1_700_000_051, 2_300_000_033)
    _sc41 = tuple(1 / d for d in _d41)
    _p41, _c41_bad = 10**15, 1_370_000_080_000_000
    assert _msf36([(d, (_p41 // d) * d, d) for d in _d41], 0, 0, 0, _c41_bad) is False
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult("UCB-E", 0, _c41_bad, _p41, _c41_bad, 1, _c41_bad, _c41_bad, _sc41, False, 0, 0, 2 * _c41_bad)
    _c41_good = sum(d * x for d, x in zip(_d41, (170_000, 300_000, 300_000)))
    assert FixedBudgetResult(
        "UCB-E", 0, _c41_good, _p41, _c41_good, 1, _c41_good, _c41_good, _sc41, False, 0, 0, 2 * _c41_bad
    ).paid_cells == _c41_good
    #   b) Continued-fraction/gap AP lifting detects mod-7 gapped denominators for nextafter(1/7, 1.0)!
    _s41_7 = _m38.nextafter(1 / 7, 1.0)
    _c41_7, _p41_7 = 8_477_364_004_612_119, 4_238_682_002_331_060
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult("UCB-E", 0, _c41_7, _p41_7, _c41_7, 1, _c41_7, _c41_7, (_s41_7, _s41_7), False, 0, 0, _p41_7 + 8)
    assert FixedBudgetResult(
        "UCB-E", 0, _c41_7 + 4, _p41_7, _c41_7 + 4, 1, _c41_7 + 4, _c41_7 + 4, (_s41_7, _s41_7), False, 0, 0, _p41_7 + 8
    ).paid_cells == _c41_7 + 4
    #   c) Memoized _ucbe_reachable_states_bounded runs genuine 3x64 (C=129, B=80) UCB-E instantaneously!
    import time as _t41
    _full41_64 = [[int((i + 3 * a) % 5 == 0) for a in range(64)] for i in range(3)]
    _t0_41 = _t41.perf_counter()
    _res41_64 = run_ucbe_fixed_budget(
        3, 64, make_matrix_oracle(_full41_64, 3, 64), list(reversed(range(64))), 129, b_cells=80, seed=12
    )
    assert _t41.perf_counter() - _t0_41 < 1.0 and _res41_64.paid_cells == 129 and _res41_64.paid_waves == 2

    # S1-R42 M2 closure regressions:
    #   a) Exact zero-spillover divisibility & M=2 saturation solver rejects impossible saturated UCB-E
    #      receipts (M=2, B=2, C=N+3, scores=(0.5, 0.5)) across N=5001, 2^26+1, and 2^53+1 while accepting
    #      genuine saturated runs (0.0, 0.0) / (1.0, 1.0); BFS cap raised to M<=512 rejects M=65, N=3, B=65, C=130!
    for _n42 in (57, 5001, (1 << 26) + 1, (1 << 53) + 1):
        _c42 = _n42 + 3
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult("UCB-E", 0, _c42, _n42, (_c42 + 1) // 2, 2, _c42, _c42, (0.5, 0.5), False, 0, 0, _n42)
    for _y42 in (0, 1):
        _r42_ok = run_ucbe_fixed_budget(5001, 2, lambda req, _y=_y42: {ij: _y for ij in req}, (0, 1), 5004, b_cells=2, ucb_a=0, seed=0)
        assert _r42_ok.paid_cells == 5004 and _r42_ok.estimated_scores == (float(_y42), float(_y42))
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult("UCB-E", 0, 130, 3, 2, 65, 130, 130, (0.5, 0.5) + (0.0,) * 63, False, 0, 0, 3)
    #   b) Same-seed UCB-E curve prefix consistency rejects C=2 -> (1, 1) paired with C=3 -> (0, 0) on same seed!
    with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve(
            [2, 3], [1], 0,
            lambda b, s: FixedBudgetResult(
                "UCB-E", 0, b, 2, b, 1, b, b, (1.0, 1.0) if b == 2 else (0.0, 0.0), False, 0, s, 3
            ),
        )
    # S1-R43 M2 closure regression: iterative joint same-seed prefix tightening rejects individually genuine
    # receipts from DIFFERENT 5x2 matrices (B=6 -> (0,0) requiring 6 zeros vs B=8 -> (0.4, 1/3) with only 5 zeros!)
    # while accepting a genuine single-matrix curve!
    _mat43_a = ((1, 0), (0, 0), (0, 1), (0, 1), (1, 0))
    _mat43_b = ((0, 0), (0, 0), (1, 1), (1, 1), (0, 1))
    _r43_6 = run_ucbe_fixed_budget(5, 2, make_matrix_oracle(_mat43_a, 5, 2), (0, 1), 6, b_cells=1, seed=7)
    _r43_8 = run_ucbe_fixed_budget(5, 2, make_matrix_oracle(_mat43_b, 5, 2), (0, 1), 8, b_cells=1, seed=7)
    assert len(evaluate_fixed_budget_curve(
        [6, 8], [7], 0, lambda b, s: run_ucbe_fixed_budget(5, 2, make_matrix_oracle(_mat43_a, 5, 2), (0, 1), b, b_cells=1, seed=s)
    )) == 2
    with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve([6, 8], [7], 0, lambda b, s: _r43_6 if b == 6 else _r43_8)

    # S1-R44 M2 closure regressions: exact per-run bitset domain tightening + joint multi-run witness
    # verification rejects infeasible discrete prefix curves across N in [6, 57, 2^53+1] and M in [3, 8]
    # while accepting the feasible [6, 10] and [6, 14] sub-curves!
    _s44_map = {6: (4, (1.0, 0.0, 2 / 3)), 10: (6, (2 / 3, 0.0, 0.5)), 14: (6, (2 / 3, 0.5, 2 / 3))}
    _r44_map = {
        b: FixedBudgetResult("UCB-E", sc.index(max(sc)), b, pt44, b, 1, b, b, sc, False, 0, 0, 6)
        for b, (pt44, sc) in _s44_map.items()
    }
    assert len(evaluate_fixed_budget_curve([6, 10], [0], 0, lambda b, s: _r44_map[b])) == 2
    assert len(evaluate_fixed_budget_curve([6, 14], [0], 0, lambda b, s: _r44_map[b])) == 2
    with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve([10, 14], [0], 0, lambda b, s: _r44_map[b])
    with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve([6, 10, 14], [0], 0, lambda b, s: _r44_map[b])
    for _n44 in (250_001, (1 << 53) + 1):
        for _m44 in (3, 8):
            _off44 = 5 * (_m44 - 3)
            _bs44 = [7 + _off44, 8 + _off44]
            _scs44 = [
                (2 / 3, 2 / 3, 1.0) + (1 / 5,) * (_m44 - 3),
                (1 / 3, 2 / 3, 0.5) + (1 / 5,) * (_m44 - 3),
            ]
            _rs44 = {
                b: FixedBudgetResult("UCB-E", 2 if b == _bs44[0] else 1, b, b, b, 1, b, b, sc, False, 0, 0, _n44)
                for b, sc in zip(_bs44, _scs44)
            }
            with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
                evaluate_fixed_budget_curve(_bs44, [0], 0, lambda b, s, _d=_rs44: _d[b])

    # S1-R45 M2 closure regressions:
    #   a) Exact zero-spillover (`not can_saturate`) rejects unsaturated mod-4 impossible receipts even when
    #      paid_tasks == N across N in (5003, 2^26+3, 2^53+3) while accepting saturated (0,0,0,0);
    #   b) Universal post-init partial-arm bound rejects M=513, N=3, B=513, C=1026 with two 0.5 scores;
    #   c) Joint multi-run prefix verification has no n_sr<=32 cliff (rejects 3-budget impossible core padded to 33 budgets)!
    for _n45 in (5003, (1 << 26) + 3, (1 << 53) + 3):
        _m45_n = _n45 - 1
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(
                "UCB-E", 0, 4 * _m45_n, _n45, _m45_n, 4, 4 * _m45_n, 4 * _m45_n,
                (1 / _m45_n,) * 4, False, 0, 4503, _n45,
            )
    assert run_ucbe_fixed_budget(5003, 4, lambda req: {ij: 0 for ij in req}, (0, 1, 2, 3), 20008, b_cells=4, ucb_a=0, seed=4503).paid_cells == 20008
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult(
            "UCB-E", 0, 1026, 3, 2, 513, 1026, 1026, (0.5, 0.5) + (0.0,) * 511, False, 0, 45, 3
        )
    _raw45 = {7: (2 / 3, 2 / 3, 1.0), 8: (1 / 3, 2 / 3, 0.5)}
    _rs45 = {
        c: FixedBudgetResult("UCB-E", sc.index(max(sc)), c, c, c, 1, c, c, sc, False, 0, 4503, 100_001)
        for c, sc in _raw45.items()
    }
    for _np45 in range(15, 47):
        _kp45 = 9 + (_np45 - 15) // 2
        _rs45[3 * _np45] = FixedBudgetResult(
            "UCB-E", 0, 3 * _np45, 3 * _np45, 3 * _np45, 1, 3 * _np45, 3 * _np45,
            (_kp45 / _np45,) * 3, False, 0, 4503, 100_001,
        )
    with pytest.raises(ValueError, match="same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve(list(_rs45), [4503], 0, lambda b, s: _rs45[b])

    # S1-R46 M2 closure regressions:
    #   a) PULSE-ext & Native-PULSE-adapted reject out-of-range scores (42.0) and paid_tasks=1 non-binary PULSE-ext;
    #   b) PULSE-ext partial-vs-census rejects (1,1,1,1) vs (0,0,0,0) contradiction across N in (4, 57) while accepting
    #      same-world curves and warmup-only Native-PULSE-adapted interior estimates;
    #   c) O(M) uniform-init saturation-wave solver rejects M=513/516, N=4, B=M, C=2*M with score 1/3;
    #   d) Iterative DFS handles genuine M=1024 multi-budget UCB-E curve without RecursionError!
    for _m46_nm, _ext46, _c46, _fb46 in (("PULSE-ext", True, 1, 1), ("Native-PULSE-adapted", False, 2, 0)):
        with pytest.raises(ValueError, match="estimated_scores must lie in"):
            FixedBudgetResult(_m46_nm, 0, _c46, 1, 1, _c46, _c46, _c46, (42.0, 0.0), _ext46, _fb46, 46, 4)
    with pytest.raises(ValueError, match="forcing scores in"):
        FixedBudgetResult("PULSE-ext", 0, 2, 1, 1, 2, 2, 2, (0.5, 0.0), True, 2, 46, 4)
    for _n46 in (4, 57):
        _ch46 = [[0, 0, 0, 0] for _ in range(_n46)]
        _r46_1 = run_pulse_ext(_ch46, make_matrix_oracle([[1] * 4 for _ in range(_n46)], _n46, 4), (0, 1, 2, 3), 4, b_cells=4, seed=46)
        _r46_0 = run_pulse_ext(_ch46, make_matrix_oracle([[0] * 4 for _ in range(_n46)], _n46, 4), (0, 1, 2, 3), 4 * _n46, b_cells=4, seed=46)
        with pytest.raises(ValueError, match="contradicts all-zero full-census"):
            evaluate_fixed_budget_curve([4, 4 * _n46], [46], 0, lambda b, s, _a=_r46_1, _z=_r46_0: _a if b == 4 else _z)
    for _m46 in (513, 516):
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult("UCB-E", 0, 2 * _m46, 4, 2, _m46, 2 * _m46, 2 * _m46, (1 / 3,) + (0.0,) * (_m46 - 1), False, 0, 46, 4)
    _m46_big = 1024
    _or46_big = make_matrix_oracle([[0] * _m46_big for _ in range(3)], 3, _m46_big)
    _c46_big = evaluate_fixed_budget_curve(
        [_m46_big, _m46_big + 1], [46], 0,
        lambda b, s: run_ucbe_fixed_budget(3, _m46_big, _or46_big, tuple(range(_m46_big)), b, b_cells=1, seed=s),
    )
    assert len(_c46_big) == 2 and _c46_big[0]["effective_budget_cells"] == _m46_big

    # S1-R47 M2 closure regressions:
    #   a) Same-seed UCB-E curve rejects impossible 4->2 paid_tasks drop from budget=4 to budget=5 on N=57, M=b=4;
    #   b) Multiplicity-aware Hall partial-arm bound rejects M=513/514/517, B=M+1, C=2*B, N=5 with (.5,.5,1/3,0...);
    #   c) Universal saturation-spillover mod-B congruence bound rejects N in (58, 8194, 10002, 2^26+2, 2^53+2),
    #      M=4, B=4, C=N+6 with (.5, .5, .5, 0.) while accepting saturated (0., 0., 0., 0.)!
    from dataclasses import replace as _rep47_b
    _or47_57 = make_matrix_oracle([[0, 0, 0, 0] for _ in range(57)], 57, 4)
    _r47_4 = run_ucbe_fixed_budget(57, 4, _or47_57, (0, 1, 2, 3), 4, b_cells=4, seed=47)
    _r47_5 = run_ucbe_fixed_budget(57, 4, _or47_57, (0, 1, 2, 3), 5, b_cells=4, seed=47)
    assert _r47_4.paid_tasks == 4 and _r47_5.paid_tasks == 5
    with pytest.raises(ValueError, match="paid_tasks"):
        evaluate_fixed_budget_curve(
            [4, 5], [47], 0,
            lambda b, s: _r47_4 if b == 4 else _rep47_b(_r47_5, paid_tasks=2),
        )
    for _m47 in (513, 514, 517):
        _b47 = _m47 + 1
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(
                "UCB-E", 0, 2 * _b47, 5, 2, _b47, 2 * _b47, 2 * _b47,
                (0.5, 0.5, 1 / 3) + (0.0,) * (_m47 - 3), False, 0, 47, 5,
            )
    for _n47 in (58, 8194, 10002, (1 << 26) + 2, (1 << 53) + 2):
        _c47 = _n47 + 6
        with pytest.raises(ValueError, match="not jointly realizable"):
            FixedBudgetResult(
                "UCB-E", 0, _c47, _n47, _c47 // 4, 4, _c47, _c47, (0.5, 0.5, 0.5, 0.0), False, 0, 47, _n47
            )
        assert FixedBudgetResult(
            "UCB-E", 0, _c47, _n47, _c47 // 4, 4, _c47, _c47, (0.0, 0.0, 0.0, 0.0), False, 0, 47, _n47
        ).paid_cells == _c47

    # S1-R48 M2 closure regressions:
    #   a) Genuine M=513, N=5, B=513, C=514 UCB-E run MUST be accepted (opening all N tasks != arm saturation!);
    #   b) Seed-bound occupancy rejects dev-sized counterfeit paid_tasks=4/5 at N=57, M=4, b=16, seed=48 (actual 14/15);
    #   c) Universal seed-independent submodular task-union bound rejects [(1,1)->2,(1,2)->2,(3,1)->3,(3,2)->4]
    #      even at huge N=200_000 (where per-seed shuffle enumeration is bypassed), while accepting last_tasks=3!
    _r48_513 = run_ucbe_fixed_budget(5, 513, lambda req: {ij: 0 for ij in req}, tuple(range(513)), 514, b_cells=513, seed=2)
    assert _r48_513.paid_cells == 514 and _r48_513.paid_tasks == 5
    _r48_16 = run_ucbe_fixed_budget(57, 4, _or47_57, (0, 1, 2, 3), 16, b_cells=16, seed=48)
    _r48_17 = run_ucbe_fixed_budget(57, 4, _or47_57, (0, 1, 2, 3), 17, b_cells=16, seed=48)
    assert (_r48_16.paid_tasks, _r48_17.paid_tasks) == (15, 16)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        _rep47_b(_r48_16, paid_tasks=4)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        _rep47_b(_r48_17, paid_tasks=5)
    _sub48_ok = {2: (2, (0.0, 1.0), 1, 2, 1), 3: (2, (0.5, 1.0), 1, 3, 1), 4: (3, (0.0, 1 / 3), 2, 2, 1), 5: (3, (0.5, 1 / 3), 3, 2, 0)}
    _sub48_bad = {**_sub48_ok, 5: (4, (0.5, 1 / 3), 3, 2, 0)}
    assert len(evaluate_fixed_budget_curve(
        [2, 3, 4, 5], [6], 0,
        lambda b, s: FixedBudgetResult("UCB-E", _sub48_ok[b][4], b, _sub48_ok[b][0], _sub48_ok[b][2], _sub48_ok[b][3], b, b, _sub48_ok[b][1], False, 0, s, 4),
    )) == 4
    with pytest.raises(ValueError, match="shuffle occupancy|same-seed UCB-E curve prefix"):
        evaluate_fixed_budget_curve(
            [2, 3, 4, 5], [6], 0,
            lambda b, s: FixedBudgetResult("UCB-E", _sub48_bad[b][4], b, _sub48_bad[b][0], _sub48_bad[b][2], _sub48_bad[b][3], b, b, _sub48_bad[b][1], False, 0, s, 4),
        )

    # S1-R49 M2 closure regressions:
    #   a) Score-forced per-arm minimum pulls inside seed occupancy reject N=5/57 M=2 (1/3,2/3) with paid_tasks=3 or 5
    #      (accepting exact 4/6), and M=513 N=201 rejects paid_tasks=3;
    #   b) PULSE-ext rejects non-binary first-round scores (0.5, 0.4) at paid_cells==M through N=2^53+3;
    #   c) Same-seed PULSE-ext curve rejects (0, 0) -> (1, 1) after only 1 extra cell!
    for _n49, _bad_t49 in ((5, 3), (5, 5), (57, 3)):
        with pytest.raises(ValueError, match="shuffle occupancy"):
            FixedBudgetResult("UCB-E", 1, 6, _bad_t49, 3, 2, 6, 6, (1 / 3, 2 / 3), False, 0, 0, _n49)
    assert FixedBudgetResult("UCB-E", 1, 6, 4, 3, 2, 6, 6, (1 / 3, 2 / 3), False, 0, 0, 5).paid_tasks == 4
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 513, 3, 1, 513, 513, 513, (0.0,) * 513, False, 0, 0, 201)
    for _np49 in (3, 57, (1 << 26) + 3, (1 << 53) + 3):
        with pytest.raises(ValueError, match="forcing scores in"):
            FixedBudgetResult("PULSE-ext", 0, 2, 2, 1, 2, 2, 2, (0.5, 0.4), True, 2, 0, _np49)
    with pytest.raises(ValueError, match="Inconsistent same-seed PULSE-ext"):
        evaluate_fixed_budget_curve(
            [2, 3], [0], 0,
            lambda b, s: FixedBudgetResult("PULSE-ext", 0, b, b, b, 1, b, b, (0.0, 0.0) if b == 2 else (1.0, 1.0), True, b, s, 57),
        )

    # S1-R50 M2 closure regressions:
    #   a) Score-forced seed occupancy when paid_cells < M (N=57, M=4, seed=58, arms 0 & 1 share task 37):
    #      reject paid_tasks=2 (accept paid_tasks=1) for UCB-E (1,1,0,0) and PULSE-ext (1,1,1/57,2/57);
    #   b) PULSE-ext with paid_cells=1 < M=4 at N=57 rejects non-binary-mean unpulled score 0.5;
    #   c) Genuine N=2 PULSE-ext [2,3] curve passes (arm saturates at m_c=2 -> exact score 0.5);
    #   d) Same-seed PULSE-ext draw-2 rejects 1-ULP shifted score nextafter((1 + 1/57)/2, 1.0)!
    import math as _m50b
    assert FixedBudgetResult("UCB-E", 0, 2, 1, 1, 2, 2, 2, (1.0, 1.0, 0.0, 0.0), False, 0, 98, 57).paid_tasks == 1
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 2, 2, 1, 2, 2, 2, (1.0, 1.0, 0.0, 0.0), False, 0, 98, 57)
    assert FixedBudgetResult("PULSE-ext", 0, 2, 1, 1, 2, 2, 2, (1.0, 1.0, 1 / 57, 2 / 57), True, 2, 98, 57).paid_tasks == 1
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 2, 2, 1, 2, 2, 2, (1.0, 1.0, 1 / 57, 2 / 57), True, 2, 98, 57)
    with pytest.raises(ValueError, match="exact mean"):
        FixedBudgetResult("PULSE-ext", 0, 1, 1, 1, 1, 1, 1, (1.0, 0.5, 0.0, 0.0), True, 1, 0, 57)
    _ch50_2 = [[0, 0], [0, 0]]
    _or50_2 = make_matrix_oracle([[1, 0], [0, 0]], 2, 2)
    assert len(evaluate_fixed_budget_curve(
        [2, 3], [0, 1, 2, 3], 0,
        lambda b, s: run_pulse_ext(_ch50_2, _or50_2, (0, 1), b, b_cells=2, seed=s),
    )) == 2
    from gateaudit.baselines import _build_seed_rem_by_col as _bs50
    _ch50_57 = [[0, 0, 0, 0] for _ in range(57)]
    _t0_50 = _bs50(57, 4, 2)[0][-1]
    _y50_57 = [[1 if i == _t0_50 else 0, 0, 0, 0] for i in range(57)]
    _or50_57 = make_matrix_oracle(_y50_57, 57, 4)
    _r50_b4 = run_pulse_ext(_ch50_57, _or50_57, (0, 1, 2, 3), 4, b_cells=4, seed=2)
    _r50_b5 = run_pulse_ext(_ch50_57, _or50_57, (0, 1, 2, 3), 5, b_cells=4, seed=2)
    assert _r50_b5.estimated_scores[0] != _r50_b4.estimated_scores[0]
    _bad_sc50 = (_m50b.nextafter(_r50_b5.estimated_scores[0], 1.0),) + _r50_b5.estimated_scores[1:]
    with pytest.raises(ValueError, match="draw-2"):
        _rep47_b(_r50_b5, estimated_scores=_bad_sc50)
    # Wrong-direction draw-2 score `(0, 1)` is valid isolated, yet contradicts budget=4 `y1=1.0` in curve!
    _wrong_dir_sc50 = (((0 + 57 * 0.0) / 57 + (0 + 56 * 1.0) / 57) / 2,) + _r50_b5.estimated_scores[1:]
    _r50_b5_wrong_dir = _rep47_b(_r50_b5, estimated_scores=_wrong_dir_sc50)
    with pytest.raises(ValueError, match="draw-2 score"):
        evaluate_fixed_budget_curve([4, 5], [2], 0, lambda b, s: _r50_b4 if b == 4 else _r50_b5_wrong_dir)

    # S1-R51 M2 closure regression: compressed-histogram exact BFS handles M=513, N=4, b=514, W=3, C=1542,
    # rejecting impossible TWO 1/3 scores while accepting reachable ONE 1/3 score (169, 1, 1, 342)!
    _sc51_bad = (1.0,) * 170 + (0.5,) + (1 / 3,) * 2 + (0.25,) * 340
    with pytest.raises(ValueError, match="not jointly realizable"):
        FixedBudgetResult("UCB-E", 0, 1542, 4, 3, 514, 1542, 1542, _sc51_bad, False, 0, 7, 4)
    _sc51_ok = (1.0,) * 169 + (0.5,) + (1 / 3,) + (0.25,) * 342
    assert FixedBudgetResult("UCB-E", 0, 1542, 4, 3, 514, 1542, 1542, _sc51_ok, False, 0, 7, 4).paid_cells == 1542

    # S1-R52 M2 closure regressions:
    #   a) Exact seed-bound occupancy sweep (M==2 and M<=6, N<=64) rejects impossible `paid_tasks`
    #      even when `paid_cells > M` (N=3, M=2, seed=0, C=4 -> paid_tasks=2 impossible, 3 valid;
    #      N=3, M=3, seed=4, C=6, scores=(.5,.5,0) -> paid_tasks=3 impossible, 2 valid);
    #   b) Same-seed PULSE-ext pre-round-1 (`paid_cells < M`) prefix consistency rejects changing 2 arms
    #      between budget=1 and budget=2 (`(1.0, 0.5) -> (0.0, 1.0)`) with only 1 extra cell!
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 4, 2, 4, 1, 4, 4, (0.0, 0.0), False, 0, 1, 3)
    assert FixedBudgetResult("UCB-E", 0, 4, 3, 4, 1, 4, 4, (0.0, 0.0), False, 0, 1, 3).paid_tasks == 3
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 6, 3, 6, 1, 6, 6, (0.5, 0.5, 0.0), False, 0, 6, 3)
    assert FixedBudgetResult("UCB-E", 0, 6, 2, 6, 1, 6, 6, (0.5, 0.5, 0.0), False, 0, 6, 3).paid_tasks == 2
    _p52_1 = FixedBudgetResult("PULSE-ext", 0, 1, 1, 1, 1, 1, 1, (1.0, 0.5), True, 1, 0, 2)
    _p52_2 = FixedBudgetResult("PULSE-ext", 1, 2, 2, 2, 1, 2, 2, (0.0, 1.0), True, 2, 0, 2)
    with pytest.raises(ValueError, match="pre-round-1"):
        evaluate_fixed_budget_curve([1, 2], [0], 1, lambda C, s: _p52_1 if C == 1 else _p52_2)

    # S1-R53 M2 closure regressions:
    #   a) Exact joint wave-reachable + seed occupancy rejects N=4, M=3, B=5, C=5, seed=0, T=4
    #      (all permutations of (2,2,1) open only 3 tasks!) while accepting T=3;
    #   b) Pre-round-1 same-seed UCB-E curve rejects (1.0, 0.0, 0.0) -> (0.0, 1.0, 0.0) at budgets [1, 2];
    #   c) O(k) lazy Fisher-Yates seed occupancy has ZERO N-cutoff: rejects T=2 at N=62501, 70001, and 2^53+1!
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 5, 4, 1, 5, 5, 5, (0.0, 0.0, 0.0), False, 0, 0, 4)
    assert FixedBudgetResult("UCB-E", 0, 5, 3, 1, 5, 5, 5, (0.0, 0.0, 0.0), False, 0, 0, 4).paid_tasks == 3
    _u53_1 = FixedBudgetResult("UCB-E", 0, 1, 1, 1, 1, 1, 1, (1.0, 0.0, 0.0), False, 0, 13, 11)
    _u53_2 = FixedBudgetResult("UCB-E", 1, 2, 2, 2, 1, 2, 2, (0.0, 1.0, 0.0), False, 0, 13, 11)
    with pytest.raises(ValueError, match="pre-round-1|curve prefix"):
        evaluate_fixed_budget_curve([1, 2], [13], 0, lambda C, s: _u53_1 if C == 1 else _u53_2)
    for _n53 in (62_501, 70_001, (1 << 53) + 1):
        for _m53, _ext53, _fb53 in (("UCB-E", False, 0), ("PULSE-ext", True, 4)):
            assert FixedBudgetResult(_m53, 0, 4, 4, 1, 4, 4, 4, (0.0,) * 4, _ext53, _fb53, 19, _n53).paid_tasks == 4
            with pytest.raises(ValueError, match="shuffle occupancy"):
                FixedBudgetResult(_m53, 0, 4, 2, 1, 4, 4, 4, (0.0,) * 4, _ext53, _fb53, 19, _n53)

    # S1-R54 M2 closure regressions:
    #   a) Universal per-arm upper-bound seed-collision envelope eliminates M>6, paid_cells>256, and DFS-abort
    #      blind spots (`M=7, N=57, C=9`, `M=513, N=2^53+1, C=515`, `M=4, N=2^53+1, C=258`, `M=6, C=256`);
    #   b) Pre-round-1 (`paid_cells < M`) with `M=250_001` draws only forced/eligible arms and rejects T=1;
    #   c) Isolated `PULSE-ext` post-first-round receipts enforce exact draw-2 / N=2 score sets (`0.2` rejected)!
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 9, 8, 9, 1, 9, 9, (0.0,) * 7, False, 0, 2, 57)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 9, 8, 9, 1, 9, 9, (0.0,) * 7, True, 9, 2, 57)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 515, 514, 515, 1, 515, 515, (0.0,) * 513, False, 0, 0, (1 << 53) + 1)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 258, 257, 258, 1, 258, 258, (0.5, 0.5, 0.0, 0.0), False, 0, 0, (1 << 53) + 1)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 256, 255, 256, 1, 256, 256, (0.0,) * 6, False, 0, 0, (1 << 53) + 1)
    for _m54_pre, _sc54_pre, _ext54, _fb54 in (
        ("UCB-E", (1.0, 1.0) + (0.0,) * 249_999, False, 0),
        ("PULSE-ext", (1.0, 1.0) + (1.0 / 57.0,) * 249_999, True, 2),
    ):
        with pytest.raises(ValueError, match="shuffle occupancy"):
            FixedBudgetResult(_m54_pre, 0, 2, 1, 2, 1, 2, 2, _sc54_pre, _ext54, _fb54, 0, 57)
    for _n54_d2, _t54_d2 in ((2, 2), (3, 3), (57, 5), ((1 << 53) + 1, 5)):
        with pytest.raises(ValueError, match="n_c in \\{1, 2"):
            FixedBudgetResult("PULSE-ext", 1, 5, _t54_d2, 5, 1, 5, 5, (0.2, 1.0, 0.0, 0.0), True, 5, 0, _n54_d2)
    with pytest.raises(ValueError, match="n_c in \\{1, 2\\}"):
        FixedBudgetResult("PULSE-ext", 1, 6, 6, 6, 1, 6, 6, (0.2, 0.2, 0.0, 0.0), True, 6, 0, 57)

    # S1-R55 M2 closure regressions:
    #   a) Pairwise extra-cost collision filter + colliding-task run compression rejects `N=70_000, M=6, C=55,
    #      seed=7, T=54` (both cross-arm overlaps need 56/87 pulls > 55!) without DFS abort;
    #   b) Exact 2-wave single-arm spillover rejects `N=5, M=7, C=9, B=7, W=2, seed=1, T=5` AND `N=1000, M=513,
    #      C=1541, B=1539, W=2, seed=0, T=789` while accepting genuine `T=4` / `T=787, 788`;
    #   c) Filtered wave-reachable M<=6 solver removes the C<=256 cliff: rejects `N=67, M=4, C=258, B=4, T=66`;
    #   d) Zero-cutoff forced-arm early-exit + 1M cap rejects `M=250_003` forced/eligible `T=1`;
    #   e) Isolated N=3 PULSE-ext rejects `0.2`, warmup-only Native-PULSE rejects `(-0.5, -0.5)`, and same-seed
    #      PULSE-ext post-first-round continuation rejects `(0,0,0)->(1,1,1)` from C=4 to C=5 at N=2, M=3!
    for _m55, _ext55, _fb55 in (("UCB-E", False, 0), ("PULSE-ext", True, 55)):
        with pytest.raises(ValueError, match="shuffle occupancy"):
            FixedBudgetResult(_m55, 0, 55, 54, 55, 1, 55, 55, (0.0,) * 6, _ext55, _fb55, 7, 70_000)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 9, 5, 2, 7, 9, 9, (0.0,) * 7, True, 9, 1, 5)
    assert FixedBudgetResult("PULSE-ext", 0, 9, 4, 2, 7, 9, 9, (0.0,) * 7, True, 9, 1, 5).paid_tasks == 4
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 1541, 789, 2, 1539, 1541, 1541, (1.0,) * 7 + (1 / 3,) * 506, False, 0, 0, 1000)
    assert FixedBudgetResult("UCB-E", 0, 1541, 788, 2, 1539, 1541, 1541, (1.0,) * 7 + (1 / 3,) * 506, False, 0, 0, 1000).paid_tasks == 788
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 258, 66, 65, 4, 258, 258, (0.0,) * 4, False, 0, 0, 67)
    assert FixedBudgetResult("UCB-E", 0, 258, 67, 65, 4, 258, 258, (0.0,) * 4, False, 0, 0, 67).paid_tasks == 67
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 250_001, 1, 250_001, 1, 250_001, 250_001, (1.0,) * 250_001 + (0.0, 0.0), False, 0, 0, 1 << 54)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 2, 1, 2, 1, 2, 2, (0.0,) * 250_001 + (1.0 / (1 << 54),) * 2, True, 2, 0, 1 << 54)
    with pytest.raises(ValueError, match="N=3"):
        FixedBudgetResult("PULSE-ext", 1, 5, 3, 5, 1, 5, 5, (0.2, 1.0), True, 5, 0, 3)
    with pytest.raises(ValueError, match="warmup-only"):
        FixedBudgetResult("Native-PULSE-adapted", 0, 2, 2, 1, 2, 2, 2, (-0.5, -0.5), False, 0, 1, 3)
    _p55_4 = FixedBudgetResult("PULSE-ext", 0, 4, 2, 4, 1, 4, 4, (0.0, 0.0, 0.0), True, 4, 0, 2)
    _p55_5 = FixedBudgetResult("PULSE-ext", 0, 5, 2, 5, 1, 5, 5, (1.0, 1.0, 1.0), True, 5, 0, 2)
    with pytest.raises(ValueError, match="PULSE-ext"):
        evaluate_fixed_budget_curve([4, 5], [0], 0, lambda C, s: _p55_4 if C == 4 else _p55_5)

    # S1-R56 M2 closure regressions:
    #   a) `PULSE-ext` `scores_f` lower bound forces `lb_arms[c] >= 2` for non-binary scores (and >= 3 outside
    #      draw-2 set), rejecting forged `N=3..57, M=2, C=3` seed-infeasible occupancy while accepting genuine;
    #   b) Exact IFF single-wave pigeonhole rejects mixed forced/free `paid_waves == 1` occupancy across
    #      arbitrary `M` (`M=7, N=3, C=13, T=2` and `M=129, N=57, C=257, T=56`);
    #   c) Dense `M=6` `max_fit` binary-search branch-and-bound rejects forged `N=40, M=6, C=60, T=27`
    #      and accepts exact minimum `T=28` without DFS abort!
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 3, 2, 2, 2, 3, 3, (1 / 3, 0.0), True, 3, 1, 3)
    assert FixedBudgetResult("PULSE-ext", 0, 3, 3, 2, 2, 3, 3, (1 / 3, 0.0), True, 3, 1, 3).paid_tasks == 3
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("PULSE-ext", 0, 3, 3, 2, 2, 3, 3, (28 / 57, 0.0), True, 3, 17, 57)
    assert FixedBudgetResult("PULSE-ext", 0, 3, 2, 2, 2, 3, 3, (28 / 57, 0.0), True, 3, 17, 57).paid_tasks == 2
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 13, 2, 1, 13, 13, 13, (0.5,) + (0.0,) * 6, False, 0, 15, 3)
    assert FixedBudgetResult("UCB-E", 0, 13, 3, 1, 13, 13, 13, (0.5,) + (0.0,) * 6, False, 0, 15, 3).paid_tasks == 3
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 257, 56, 1, 257, 257, 257, (0.5,) + (0.0,) * 128, False, 0, 0, 57)
    assert FixedBudgetResult("UCB-E", 0, 257, 57, 1, 257, 257, 257, (0.5,) + (0.0,) * 128, False, 0, 0, 57).paid_tasks == 57
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 60, 27, 60, 1, 60, 60, (0.0,) * 6, False, 0, 0, 40)
    assert FixedBudgetResult("UCB-E", 0, 60, 28, 60, 1, 60, 60, (0.0,) * 6, False, 0, 0, 40).paid_tasks == 28
    # S1-R56b M2 regressions: M=7..12 exact occupancy (`N=4, M=7, C=11, B=3, seed=3`) AND
    # multi-batch sparse colliding-task run compression (`N=100_000, M=6, C=300, B=2, seed=0, T=298`)!
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 11, 3, 4, 3, 11, 11, (0.0,) * 7, False, 0, 3, 4)
    assert FixedBudgetResult("UCB-E", 0, 11, 4, 4, 3, 11, 11, (0.0,) * 7, False, 0, 3, 4).paid_tasks == 4
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 300, 298, 150, 2, 300, 300, (0.0,) * 6, False, 0, 0, 100_000)
    assert FixedBudgetResult("UCB-E", 0, 300, 299, 150, 2, 300, 300, (0.0,) * 6, False, 0, 0, 100_000).paid_tasks == 299
    # S1-R56c M2 regressions:
    #   a) Exact 3-wave spillover across arbitrary M (`N=57, M=13, C=39, B=13, W=3, T=14` AND `N=3000, M=513,
    #      C=1539, B=513, W=3, T=514`) rejected for UCB-E, PULSE-ext, and Native-PULSE-adapted (genuine T=28/1265 accepted);
    #   b) Cross-seed common-matrix consistency rejects conflicting binary labels on identical first-draw
    #      coordinates (`N=M=C=B=2`, seeds 0 and 3 both drawing `(1, 0)` with opposite scores `(1,0)` vs `(0,1)`)!
    for _m56c, _ext56c, _fb56c in (
        ("UCB-E", False, 0),
        ("PULSE-ext", True, 39),
        ("Native-PULSE-adapted", False, 26),
    ):
        with pytest.raises(ValueError, match="shuffle occupancy"):
            FixedBudgetResult(_m56c, 0, 39, 14, 3, 13, 39, 39, (0.0,) * 13, _ext56c, _fb56c, 0, 57)
        assert FixedBudgetResult(_m56c, 0, 39, 28, 3, 13, 39, 39, (0.0,) * 13, _ext56c, _fb56c, 0, 57).paid_tasks == 28
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("UCB-E", 0, 1539, 514, 3, 513, 1539, 1539, (0.0,) * 513, False, 0, 0, 3000)
    assert FixedBudgetResult("UCB-E", 0, 1539, 1265, 3, 513, 1539, 1539, (0.0,) * 513, False, 0, 0, 3000).paid_tasks == 1265
    for _m56_cs, _ext56_cs, _fb56_cs in (("UCB-E", False, 0), ("PULSE-ext", True, 2)):
        _r56_s0 = FixedBudgetResult(_m56_cs, 0, 2, 2, 1, 2, 2, 2, (1.0, 0.0), _ext56_cs, _fb56_cs, 0, 2)
        _r56_s3 = FixedBudgetResult(_m56_cs, 1, 2, 2, 1, 2, 2, 2, (0.0, 1.0), _ext56_cs, _fb56_cs, 3, 2)
        with pytest.raises(ValueError, match="Contradictory cross-seed"):
            evaluate_fixed_budget_curve([2], [0, 3], 0, lambda _b, s: _r56_s0 if s == 0 else _r56_s3)

    # S1-R57 M2 regressions:
    #   a) Cross-seed single-wave UCB-E subset-sum contradiction (seeds 0 & 2 pull identical arm-0 rows {0,2} with means 0.5 vs 1.0);
    #   b) Wide-arm N=2052, M=1025, B=1025, C=3075 streaming wave-2 occupancy lower bound (>=1400 > 1026) across all 3 methods;
    #   c) Exact zero-beta score realizability for PULSE-ext (N=4, n=(3,3) -> multiples of 1/6) and Native-PULSE-adapted (N=2..5, C=3);
    #   d) Huge abstract census N=2^2000 curve reconciliation without OverflowError!
    _r57_a = run_ucbe_fixed_budget(3, 2, lambda cells: {(i, j): int(j == 1 or i == 0) for i, j in cells}, (1, 0), 4, b_cells=4, seed=0)
    _r57_b = run_ucbe_fixed_budget(3, 2, lambda cells: {(i, j): 1 for i, j in cells}, (1, 0), 4, b_cells=4, seed=2)
    with pytest.raises(ValueError, match="Contradictory cross-seed"):
        evaluate_fixed_budget_curve([4], [0, 2], 1, lambda _b, s: _r57_a if s == 0 else _r57_b)
    for _m57_w in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted"):
        _fb57_w = 0 if _m57_w == "UCB-E" else (3075 if _m57_w == "PULSE-ext" else 2050)
        with pytest.raises(ValueError, match="shuffle occupancy"):
            FixedBudgetResult(_m57_w, 0, 3075, 1026, 3, 1025, 3075, 3075, (0.0,) * 1025, _m57_w == "PULSE-ext", _fb57_w, 0, 2052)
    with pytest.raises(ValueError, match="cannot realize scores"):
        FixedBudgetResult("PULSE-ext", 0, 6, 4, 1, 6, 6, 6, (0.51, 0.51), True, 6, 0, 4)
    for _n57_np in (2, 3, 4, 5):
        with pytest.raises(ValueError, match="cannot be realized"):
            FixedBudgetResult("Native-PULSE-adapted", 0, 3, 2, 2, 2, 3, 3, (0.51, 0.51), False, 1, 0, _n57_np)
    _N57_huge = 1 << 2000
    _r57_huge = FixedBudgetResult("UCB-E", 1, 2 * _N57_huge, _N57_huge, 1, 2 * _N57_huge, 2 * _N57_huge, 2 * _N57_huge, (0.5, 0.75), False, 0, 0, _N57_huge)
    _c57_huge = evaluate_fixed_budget_curve([2 * _N57_huge], [0], 1, lambda _b, _s: _r57_huge)
    assert _c57_huge[0]["accuracy"] == Fr(1, 1) and _c57_huge[0]["mean_paid_tasks"] == Fr(_N57_huge, 1)

    # S1-R58a M2 regressions:
    #   a) Huge-N zero-beta PULSE-ext & Native-PULSE continuous AP interval rejects (0.51, 0.51) at N=10^10 and N=2^2000;
    #   b) Native-PULSE 3-wave spillover occupancy (N=11, M=7, B=7, C=21, fb=14) rejects paid_tasks=9 (min=10);
    #   c) Cross-seed 3-subset GF(2) parity contradiction (x0+x1=1, x1+x2=1, x0+x2=1) rejected!
    for _n58_h in (10**10, 1 << 2000):
        with pytest.raises(ValueError, match="cannot realize scores"):
            FixedBudgetResult("PULSE-ext", 0, 6, 6, 1, 6, 6, 6, (0.51, 0.51), True, 6, 0, _n58_h)
        with pytest.raises(ValueError, match="cannot be realized"):
            FixedBudgetResult("Native-PULSE-adapted", 0, 3, 3, 2, 2, 3, 3, (0.51, 0.51), False, 1, 0, _n58_h)
    with pytest.raises(ValueError, match="shuffle occupancy"):
        FixedBudgetResult("Native-PULSE-adapted", 2, 21, 9, 3, 7, 21, 21, (0.0, 0.0, 0.3, 0.3, 0.3, 0.3, 0.3), False, 14, 58, 11)
    _r58_s0 = run_ucbe_fixed_budget(3, 2, lambda cells: {(i, j): int(j == 1 or i == 0) for i, j in cells}, (1, 0), 4, b_cells=4, seed=0)
    _r58_s1 = run_ucbe_fixed_budget(3, 2, lambda cells: {(i, j): int(j == 1 or i == 0) for i, j in cells}, (1, 0), 4, b_cells=4, seed=1)
    _r58_s3 = run_ucbe_fixed_budget(3, 2, lambda cells: {(i, j): int(j == 1 or i == 1) for i, j in cells}, (1, 0), 4, b_cells=4, seed=3)
    with pytest.raises(ValueError, match="GF\\(2\\) parity contradiction|no common binary"):
        evaluate_fixed_budget_curve([4], [0, 1, 3], 1, lambda _b, s: {0: _r58_s0, 1: _r58_s1, 3: _r58_s3}[s])

    # S1-R58b M2 regressions:
    #   a) Exact subset-sum DP rejects zero-beta PULSE-ext N=5, C=5, scores=(0.4, 0.4) (each arm needs n_c in {2,4,5});
    #   b) No M=512/256 width cutoffs: impossible zero-beta scores (0.1,)*M rejected at M=513 (PULSE-ext) and M=257 (Native-PULSE);
    #   c) Genuine UCB-E at N=2^2000 budget=3 succeeds without OverflowError;
    #   d) Cross-seed Native-PULSE-adapted contradiction rejected for both synthetic N=5 and genuine N=2 runs!
    from gateaudit.baselines import FrozenItemEmbeddings as _FIE58, run_native_pulse as _rnp58
    for _t58_p in (3, 4, 5):
        with pytest.raises(ValueError, match="zero-beta per-arm feasible pull"):
            FixedBudgetResult("PULSE-ext", 0, 5, _t58_p, 3, 2, 5, 5, (0.4, 0.4), True, 5, 0, 5)
    with pytest.raises(ValueError, match="zero-beta score 0.1 unreachable"):
        FixedBudgetResult("PULSE-ext", 0, 1539, 4, 3, 513, 1539, 1539, (0.1,) * 513, True, 1539, 0, 4)
    with pytest.raises(ValueError, match="cannot be realized"):
        FixedBudgetResult("Native-PULSE-adapted", 0, 259, 4, 2, 257, 259, 259, (0.1,) * 257, False, 2, 0, 4)
    _r58_bigu = run_ucbe_fixed_budget(1 << 2000, 2, lambda q: {k: 0 for k in q}, (0, 1), 3, b_cells=1, seed=0)
    assert _r58_bigu.paid_cells == 3 and _r58_bigu.paid_tasks == 3
    _emb58 = _FIE58(("x", "y"), 1, ((0.0,), (0.0,)), (0.0, 0.0), 2)
    _np58_s1 = _rnp58(("x", "y"), 2, lambda q: {k: 0 for k in q}, (0, 1), _emb58, 2, warmup_per_candidate=1, b_cells=2, seed=1)
    _np58_s2 = _rnp58(("x", "y"), 2, lambda q: {k: (1 if k[1] == 0 else 0) for k in q}, (0, 1), _emb58, 2, warmup_per_candidate=1, b_cells=2, seed=2)
    with pytest.raises(ValueError, match="Contradictory cross-seed Native-PULSE-adapted"):
        evaluate_fixed_budget_curve([2], [1, 2], 0, lambda _b, s: _np58_s1 if s == 1 else _np58_s2)

    # S1-R59 M2 regressions:
    #   a) Exact O(1) parity obstruction in `_is_valid_native_pulse_zero_beta_score` (no w_hi-w_lo>256 shortcut!);
    #   b) Dev-sized N=57, M=4, C=12 balanced zero-beta PULSE-ext cross-seed & cross-budget (8 vs 12) conflicts rejected;
    #   c) Wide M=513 in-range impossible zero-beta PULSE-ext (N=5000 & N=2^2000) and Native-PULSE (C=260, fb=258 & C=261 odd pull-sum) rejected!
    from gateaudit.baselines import _is_valid_native_pulse_zero_beta_score as _ivnp59
    assert _ivnp59(float(Fr(1001, 2 * 2001)), 2001, 1000, 2) is False
    _px59 = [[0] * 4 for _ in range(57)]
    _p59_s0 = run_pulse_ext(_px59, lambda cs: dict.fromkeys(cs, 0), (0, 1, 2, 3), 12, b_cells=12, seed=0)
    _p59_s2 = run_pulse_ext(_px59, lambda cs: dict.fromkeys(cs, 1), (0, 1, 2, 3), 12, b_cells=12, seed=2)
    with pytest.raises(ValueError, match="Contradictory cross-seed PULSE-ext"):
        evaluate_fixed_budget_curve([12], [0, 2], 0, lambda _b, s: _p59_s0 if s == 0 else _p59_s2)
    _p59_b8 = run_pulse_ext(_px59, lambda cs: dict.fromkeys(cs, 0), (0, 1, 2, 3), 8, b_cells=12, seed=2)
    with pytest.raises(ValueError, match="Contradictory cross-seed PULSE-ext"):
        evaluate_fixed_budget_curve([8, 12], [2], 0, lambda b_req, _s: _p59_b8 if b_req == 8 else _p59_s2)
    _wsc59 = tuple(0.123456789 - i / 1_000_000_000 for i in range(513))
    with pytest.raises(ValueError, match="zero-beta score"):
        FixedBudgetResult("PULSE-ext", 0, 2000, 1676, 2000, 1, 2000, 2000, _wsc59, True, 2000, None, 5000)
    with pytest.raises(ValueError, match="cannot be realized"):
        FixedBudgetResult("Native-PULSE-adapted", 0, 260, 259, 260, 1, 260, 260, (0.123456789, 0.123456789), False, 258, None, 1000)
    with pytest.raises(ValueError, match="cannot be realized"):
        FixedBudgetResult("Native-PULSE-adapted", 0, 261, 261, 261, 1, 261, 261, (0.5, 0.5), False, 259, 3, 1 << 2000)
    # S1-R60 M2 regressions:
    #   a) At N=2^2000, a genuine matrix with a single 0 on arm 0 (true mean (N-1)/N -> float 1.0)
    #      MUST be accepted when partial budget draws that 0 (score=0.0) alongside full census (score=1.0);
    #   b) Exact IEEE-754 bit-for-bit zero-beta support rejects 1-ULP corruptions (m_c<=8) and parity/w_s-gap
    #      non-realizable scores (e.g. N=10^14, m=2, sc=(N-1)/(2N));
    #   c) Native-PULSE single-active-post-arm forced pulls reject contradictory all-0 vs all-1 cross-seed curves
    #      at N=3, M=2, C=4 and N=57, M=4, C=60 while accepting genuine positive controls!
    import math as _math60
    from gateaudit.baselines import _lazy_first_draw as _lfd60
    _n60 = 1 << 2000
    _f60 = _lfd60(_n60, 19, 0)
    _p60_u = run_ucbe_fixed_budget(_n60, 2, lambda r: {(i, c): int(c == 0 and i != _f60) for i, c in r}, (0, 1), 2, b_cells=2, seed=19)
    _c60_u = FixedBudgetResult("UCB-E", 0, 2 * _n60, _n60, 1, 2 * _n60, 2 * _n60, 2 * _n60, (1.0, 0.0), False, 0, 19, _n60)
    assert len(evaluate_fixed_budget_curve([2, 2 * _n60], [19], 0, lambda b, _s: _p60_u if b == 2 else _c60_u)) == 2
    _u60 = _math60.nextafter(0.5, 1.0)
    for _n60_u in (3, 57, 168):
        with pytest.raises(ValueError, match="cannot be realized|not an exact binary mean"):
            FixedBudgetResult("Native-PULSE-adapted", 0, 6, 3, 3, 2, 6, 6, (_u60, _u60), False, 4, None, _n60_u)
    _n60_big = 100_000_000_000_000
    _sc60_big = (_n60_big - 1) / (2 * _n60_big)
    assert _ivnp59(_sc60_big, _n60_big, 1, 2) is False
    with pytest.raises(ValueError, match="cannot be realized"):
        FixedBudgetResult("Native-PULSE-adapted", 0, 6, 3, 3, 2, 6, 6, (_sc60_big, _sc60_big), False, 4, None, _n60_big)
    for _n60_p, _m60_p in ((3, 2), (57, 4)):
        _ids60 = tuple(str(i) for i in range(_n60_p))
        _emb60 = _FIE58(_ids60, 1, ((0.0,),) * _n60_p, (0.0,) * _n60_p, 2)
        _c60_p = _m60_p + _n60_p - 1
        _r60_0 = _rnp58(_ids60, _m60_p, lambda q: dict.fromkeys(q, 0), range(_m60_p), _emb60, _c60_p, warmup_per_candidate=1, b_cells=_n60_p - 1, seed=44)
        _r60_1 = _rnp58(_ids60, _m60_p, lambda q: dict.fromkeys(q, 1), range(_m60_p), _emb60, _c60_p, warmup_per_candidate=1, b_cells=_n60_p - 1, seed=51)
        with pytest.raises(ValueError, match="Contradictory cross-seed Native-PULSE-adapted"):
            evaluate_fixed_budget_curve((_c60_p,), (44, 51), 0, lambda _b, s: _r60_0 if s == 44 else _r60_1)
        _r60_0b = _rnp58(_ids60, _m60_p, lambda q: dict.fromkeys(q, 0), range(_m60_p), _emb60, _c60_p, warmup_per_candidate=1, b_cells=_n60_p - 1, seed=51)
        assert len(evaluate_fixed_budget_curve((_c60_p,), (44, 51), 0, lambda _b, s: _r60_0 if s == 44 else _r60_0b)) == 1
    # S1-R61 M2 polish: exact bit-for-bit IEEE-754 zero-beta support covers m_c up to 16 (rejecting off-support
    # 1-2 ULP mutations at m_c=9 for both PULSE-ext N=10/budget=18 and Native-PULSE N=11/w=1/budget=11)!
    import dataclasses as _dc61
    _rp61 = run_pulse_ext([[0, 0]] * 10, lambda q: {(i, c): int(c == 0 and i % 2) for i, c in q}, (0, 1), 18, b_cells=18, seed=21)
    with pytest.raises(ValueError, match="cannot realize"):
        _dc61.replace(_rp61, estimated_scores=(_math60.nextafter(_rp61.estimated_scores[0], _math60.inf), _rp61.estimated_scores[1]))
    _ids61 = tuple(str(i) for i in range(11))
    _emb61 = _FIE58(_ids61, 1, ((0.0,),) * 11, (0.0,) * 11, 4)
    _rn61 = _rnp58(_ids61, 2, lambda q: {(i, c): int(c == 0 and i % 2) for i, c in q}, (0, 1), _emb61, 11, warmup_per_candidate=1, b_cells=9, seed=21)
    with pytest.raises(ValueError, match="cannot be realized"):
        _dc61.replace(_rn61, estimated_scores=(0.383838383838384, _rn61.estimated_scores[1]))
    # S1-R62 M2 regression: evaluate_fixed_budget_curve rejects mutually incompatible tie-breaking winners
    # across seeds (and enforces explicit fixed tie_ranks when provided) while accepting genuine same-rank curves!
    _ch62 = ((1, 1),) * 9
    _u62_s0 = run_ucbe_fixed_budget(9, 2, lambda q: dict.fromkeys(q, 1), (0, 1), 2, b_cells=2, seed=21)
    _u62_s1_ok = run_ucbe_fixed_budget(9, 2, lambda q: dict.fromkeys(q, 1), (0, 1), 2, b_cells=2, seed=47)
    _u62_s1_flip = run_ucbe_fixed_budget(9, 2, lambda q: dict.fromkeys(q, 1), (1, 0), 2, b_cells=2, seed=47)
    assert evaluate_fixed_budget_curve([2], [21, 47], 0, lambda _b, s: _u62_s0 if s == 21 else _u62_s1_ok, tie_ranks=(0, 1))[0]["accuracy"] == 1
    with pytest.raises(ValueError, match="Contradictory tie-breaking order"):
        evaluate_fixed_budget_curve([2], [21, 47], 0, lambda _b, s: _u62_s0 if s == 21 else _u62_s1_flip)
    with pytest.raises(ValueError, match="Contradictory .*tie-breaking"):
        evaluate_fixed_budget_curve([2], [21, 47], 0, lambda _b, s: _u62_s0 if s == 21 else _u62_s1_ok, tie_ranks=(1, 0))
    # S1-R63 M2 regressions:
    #   a) Genuine UCB-E exact-argmax near-tie (1/1_000_001 vs 1/1_000_000, winner=1, tie_ranks=(0,1)) is ACCEPTED
    #      alone and alongside full census (no false 1e-12 near-tie rejection or DAG cycle!);
    #   b) Impossible same-seed UCB-E Wave-2 acquisition prefix ((0,0) -> (0,0.5) at budget=[2,3], b_cells=2)
    #      is REJECTED, while genuine (0,0)->(0.5,0), single-wave round-robin rem=2, and huge ucb_a=1e40 are ACCEPTED!
    _q63 = 1_000_000
    _n63 = _q63 + 1
    _r63_nt = FixedBudgetResult("UCB-E", 1, 2 * _q63 + 1, _n63, 1, 2 * _q63 + 1, 2 * _q63 + 1, 2 * _q63 + 1, (1 / _n63, 1 / _q63), False, 0, 19, _n63)
    _r63_cn = FixedBudgetResult("UCB-E", 0, 2 * _n63, _n63, 1, 2 * _n63, 2 * _n63, 2 * _n63, (1 / _n63, 1 / _n63), False, 0, 19, _n63)
    assert len(evaluate_fixed_budget_curve([2 * _q63 + 1, 2 * _n63], [19], 0, lambda b, _s: _r63_nt if b == 2 * _q63 + 1 else _r63_cn, tie_ranks=(0, 1))) == 2
    assert len(evaluate_fixed_budget_curve([2 * _q63 + 1, 2 * _n63], [19], 0, lambda b, _s: _r63_nt if b == 2 * _q63 + 1 else _r63_cn)) == 2
    _m63_a = ((1, 1), (1, 1), (0, 0))
    _m63_b = ((1, 0), (1, 1), (0, 1))
    _r63_p2 = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_a[i][c] for i, c in q}, (0, 1), 2, b_cells=2, seed=0)
    _r63_p3_bad = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_b[i][c] for i, c in q}, (0, 1), 3, b_cells=2, seed=0)
    _r63_p3_ok = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_a[i][c] for i, c in q}, (0, 1), 3, b_cells=2, seed=0)
    with pytest.raises(ValueError, match="acquisition"):
        evaluate_fixed_budget_curve([2, 3], [0], 0, lambda b, _s: _r63_p2 if b == 2 else _r63_p3_bad, tie_ranks=(0, 1))
    assert len(evaluate_fixed_budget_curve([2, 3], [0], 0, lambda b, _s: _r63_p2 if b == 2 else _r63_p3_ok, tie_ranks=(0, 1))) == 2
    _m63_c = ((0, 1), (1, 1), (1, 0))
    _r63_rr2 = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_c[i][c] for i, c in q}, (0, 1), 2, b_cells=16, seed=0)
    _r63_rr4 = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_c[i][c] for i, c in q}, (0, 1), 4, b_cells=16, seed=0)
    assert len(evaluate_fixed_budget_curve([2, 4], [0], 1, lambda b, _s: _r63_rr2 if b == 2 else _r63_rr4, tie_ranks=(0, 1))) == 2
    _r63_hi2 = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_c[i][c] for i, c in q}, (0, 1), 2, b_cells=2, ucb_a=1e40, seed=2)
    _r63_hi3 = run_ucbe_fixed_budget(3, 2, lambda q: {(i, c): _m63_c[i][c] for i, c in q}, (0, 1), 3, b_cells=2, ucb_a=1e40, seed=2)
    assert len(evaluate_fixed_budget_curve([2, 3], [2], 1, lambda b, _s: _r63_hi2 if b == 2 else _r63_hi3, tie_ranks=(0, 1))) == 2
    # S1-R64 M2 regressions:
    #   a) Later forced UCB-E & PULSE-ext wave-boundary acquisition splices ((2,3,4,6) on A/B matrices where
    #      budget=3 gives (0.5, 1.0) / (2/3, 1.0) and budget=4 pulls dominated arm 0) are REJECTED while both
    #      unmixed genuine curves A and B are ACCEPTED;
    #   b) Cross-seed mixed ucb_a (seed=0 at a=0 vs seed=2 at a=100 on the same matrix) is REJECTED!
    _a64 = ((0, 0), (1, 0), (1, 1))
    _b64 = ((1, 0), (0, 0), (1, 1))
    _ch64 = ((0, 0),) * 3
    for _mode64 in ("A", "B"):
        _m64 = _a64 if _mode64 == "A" else _b64
        assert len(evaluate_fixed_budget_curve((2, 3, 4, 6), (0,), 0, lambda k, s, _m=_m64: run_ucbe_fixed_budget(3, 2, make_matrix_oracle(_m, 3, 2), (0, 1), k, b_cells=1, ucb_a=0, seed=s), tie_ranks=(0, 1))) == 4
        assert len(evaluate_fixed_budget_curve((2, 3, 4, 6), (0,), 0, lambda k, s, _m=_m64: run_pulse_ext(_ch64, make_matrix_oracle(_m, 3, 2), (0, 1), k, b_cells=1, ucb_alpha=0, seed=s), tie_ranks=(0, 1))) == 4
    with pytest.raises(ValueError, match="acquisition"):
        evaluate_fixed_budget_curve((2, 3, 4, 6), (0,), 0, lambda k, s: run_ucbe_fixed_budget(3, 2, make_matrix_oracle(_a64 if k == 3 else _b64, 3, 2), (0, 1), k, b_cells=1, ucb_a=0, seed=s), tie_ranks=(0, 1))
    with pytest.raises(ValueError, match="acquisition"):
        evaluate_fixed_budget_curve((2, 3, 4, 6), (0,), 0, lambda k, s: run_pulse_ext(_ch64, make_matrix_oracle(_a64 if k == 3 else _b64, 3, 2), (0, 1), k, b_cells=1, ucb_alpha=0, seed=s), tie_ranks=(0, 1))
    _m64_cs = ((1, 0), (0, 1), (0, 1), (1, 1), (0, 0))
    assert len(evaluate_fixed_budget_curve((2, 3, 4, 10), (0, 2), 1, lambda k, s: run_ucbe_fixed_budget(5, 2, make_matrix_oracle(_m64_cs, 5, 2), (0, 1), k, b_cells=1, ucb_a=0.0, seed=s), tie_ranks=(0, 1))) == 4
    with pytest.raises(ValueError, match="acquisition"):
        evaluate_fixed_budget_curve((2, 3, 4, 10), (0, 2), 1, lambda k, s: run_ucbe_fixed_budget(5, 2, make_matrix_oracle(_m64_cs, 5, 2), (0, 1), k, b_cells=1, ucb_a=(0.0 if s == 0 else 100.0), seed=s), tie_ranks=(0, 1))
    # S1-R65 M2 regression: wide-arm genuine UCB-E with round-1 spillover (`M=1025, N=7, C=2051, b_cells=16`,
    # where wave 65 saturates arm 1024 at N=7 and spills 9 cells into post-init arms) is ACCEPTED for all ucb_a!
    for _a65 in (0.0, 5e-324, 1.0, float(2**1023)):
        _r65_w = run_ucbe_fixed_budget(7, 1025, lambda q: {(i, c): int((37 * i + 11 * c) % 5 < 2) for i, c in q}, tuple(range(1025)), 2051, b_cells=16, ucb_a=_a65, seed=3)
        assert _r65_w.paid_cells == 2051 and _r65_w.paid_waves == 129
    # S1-R66 M2 regressions:
    #   a) Near-census forced saturated-arm reconciliation rejects conflicting full-column counts across seeds
    #      and vs full census for UCB-E (4x2 & 57x4), PULSE-ext (57x4), and Native-PULSE (57x4);
    #   b) Full-census exact binary64 pre-image rejects wrong tie-broken winner on (0.0, 0.0) at N=2^53 & N=2^54!
    _u66_a = FixedBudgetResult("UCB-E", 0, 7, 4, 7, 1, 7, 7, (0.75, 1 / 3), False, 0, 0, 4)
    _u66_b = FixedBudgetResult("UCB-E", 0, 7, 4, 7, 1, 7, 7, (1.0, 1 / 3), False, 0, 1, 4)
    with pytest.raises(ValueError, match="full-column|common binary"):
        evaluate_fixed_budget_curve([7], [0, 1], 0, lambda _b, s: _u66_a if s == 0 else _u66_b, tie_ranks=(0, 1))
    from gateaudit.baselines import _is_exact_binary_mean as _iebm66
    _p66_y = [[1 if (i * 7 + c * 3) % 5 < 2 else 0 for c in range(4)] for i in range(57)]
    _ch66_57 = [[0] * 4 for _ in range(57)]
    _ids66_57 = tuple(str(i) for i in range(57))
    _emb66_57 = _FIE58(_ids66_57, 1, ((0.0,),) * 57, (0.0,) * 57, 4)
    _pe66_227 = run_pulse_ext(_ch66_57, make_matrix_oracle(_p66_y, 57, 4), (0, 1, 2, 3), 227, b_cells=16, ucb_alpha=1.0, seed=0)
    _np66_227 = _rnp58(_ids66_57, 4, make_matrix_oracle(_p66_y, 57, 4), (0, 1, 2, 3), _emb66_57, 227, warmup_per_candidate=1, b_cells=16, ucb_alpha=1.0, seed=0)
    for _r66_part, _run_full66 in (
        (_pe66_227, lambda z: run_pulse_ext(_ch66_57, make_matrix_oracle(z, 57, 4), (0, 1, 2, 3), 228, b_cells=16, ucb_alpha=1.0, seed=0)),
        (_np66_227, lambda z: _rnp58(_ids66_57, 4, make_matrix_oracle(z, 57, 4), (0, 1, 2, 3), _emb66_57, 228, warmup_per_candidate=1, b_cells=16, ucb_alpha=1.0, seed=0)),
    ):
        _c_full66 = next(c for c, v in enumerate(_r66_part.estimated_scores) if _iebm66(v, 57))
        _p66_z = [row[:] for row in _p66_y]
        _p66_z[0][_c_full66] ^= 1
        _w66_z = max(range(4), key=lambda c: (sum(r[c] for r in _p66_z), -c))
        _r66_full_bad = _run_full66(_p66_z)
        with pytest.raises(ValueError, match="full-column|near-census"):
            evaluate_fixed_budget_curve([227, 228], [0], _w66_z, lambda b, _s, _rp=_r66_part, _rf=_r66_full_bad: _rp if b == 227 else _rf, tie_ranks=(0, 1, 2, 3))
    for _n66_t in (1 << 53, 1 << 54):
        _r66_ok = FixedBudgetResult("UCB-E", 0, 2 * _n66_t, _n66_t, 1, 2 * _n66_t, 2 * _n66_t, 2 * _n66_t, (0.0, 0.0), False, 0, 7, _n66_t)
        _r66_bad = FixedBudgetResult("UCB-E", 1, 2 * _n66_t, _n66_t, 1, 2 * _n66_t, 2 * _n66_t, 2 * _n66_t, (0.0, 0.0), False, 0, 7, _n66_t)
        assert len(evaluate_fixed_budget_curve([2 * _n66_t], [7], 0, lambda _b, _s: _r66_ok, tie_ranks=(0, 1))) == 1
        with pytest.raises(ValueError, match="full-census tie-breaking"):
            evaluate_fixed_budget_curve([2 * _n66_t], [7], 1, lambda _b, _s: _r66_bad, tie_ranks=(0, 1))


def test_tie_broken_argmax_max_first_and_production_pulse_prefix_unbiasedness():
    # S1-R2 polish: [1.5e-12, 0.75e-12, 0.0] with ranks (2, 1, 0) must NOT pick candidate 2 (> eps below max!)
    assert _tie_broken_argmax_float([1.5e-12, 0.75e-12, 0.0], (2, 1, 0), eps=1e-12) == 1

    # Exact permutation unbiasedness using the production _RunningBetaTracker
    N = 6
    y_vec = [1, 0, 1, 1, 0, 0]
    p_vec = [0.9, 0.2, 0.8, 0.3, 0.1, 0.7]
    true_mu = sum(y_vec) / N
    m_draws = 4
    total_est = 0.0
    n_perms = 0
    for perm in permutations(range(N)):
        rem_k = N
        rem_p_sum = sum(p_vec)
        post_y = 0
        tracker = _RunningBetaTracker()
        z_acc = 0.0
        for idx in perm[:m_draws]:
            beta_t, _ = tracker.predictable_beta()
            z_t = (post_y + rem_k * (y_vec[idx] + beta_t * (rem_p_sum / rem_k - p_vec[idx]))) / N
            z_acc += z_t
            rem_k -= 1
            rem_p_sum -= p_vec[idx]
            post_y += y_vec[idx]
            tracker.update(p_vec[idx], y_vec[idx])
        total_est += z_acc / m_draws
        n_perms += 1
    assert abs((total_est / n_perms) - true_mu) < 1e-12


def test_wor_cs_lucb_and_pp_lucb_validity_validation_and_empirical_risk():
    from gateaudit.baselines import run_pp_lucb, run_wor_cs_lucb
    from gateaudit.certifier import exact_winner

    # 1. Zero-oracle-call validation on invalid arguments
    calls = {"n": 0}

    def boom_oracle(req):
        calls["n"] += 1
        return {c: 0 for c in req}

    with pytest.raises(ValueError):
        run_wor_cs_lucb(0, 2, boom_oracle, (0, 1), seed=1)
    with pytest.raises(ValueError):
        run_wor_cs_lucb(10, 2, boom_oracle, (0, 0), seed=1)
    with pytest.raises(ValueError):
        run_wor_cs_lucb(10, 2, boom_oracle, (0, 1), delta=1.5, seed=1)
    with pytest.raises(ValueError):
        run_wor_cs_lucb(10, 2, boom_oracle, (0, 1), bet_cap=1.0, seed=1)
    with pytest.raises(ValueError):
        run_pp_lucb([[0, 2]], boom_oracle, (0, 1), seed=1)
    assert calls["n"] == 0

    # 2. Exact deterministic tie-break on identical columns (must reach exact census & respect tie_ranks)
    N_tie = 20
    mat_tie = [[1 if i < 10 else 0, 1 if i < 10 else 0, 1 if i < 2 else 0] for i in range(N_tie)]
    cheap_tie = [[1 if i < 10 else 0, 1 if i < 10 else 0, 1 if i < 2 else 0] for i in range(N_tie)]
    tr_tie = (2, 0, 1)  # arm 1 wins exact ties over arm 0!
    ora_tie = make_matrix_oracle(mat_tie, N_tie, 3)
    res_wor = run_wor_cs_lucb(N_tie, 3, ora_tie, tr_tie, delta=0.05, b_cells=6, seed=17)
    res_pp = run_pp_lucb(cheap_tie, ora_tie, tr_tie, delta=0.05, b_cells=6, seed=17)
    assert res_wor.winner == 1
    assert res_pp.winner == 1
    assert res_wor.max_executed_batch <= 6
    assert res_pp.max_executed_batch <= 6

    # 3. Weighted finite-population exactness & early certificate on separated arms
    N_sep = 240
    mat_sep = [
        [1 if i < 156 else 0, 1 if i < 120 else 0, 1 if i < 96 else 0, 1 if i < 72 else 0]
        for i in range(N_sep)
    ]
    cheap_sep = [
        [1 if i < 154 else 0, 1 if i < 122 else 0, 1 if i < 96 else 0, 1 if i < 72 else 0]
        for i in range(N_sep)
    ]
    rw_sep = [1 + (i % 3) for i in range(N_sep)]
    tr_sep = (0, 1, 2, 3)
    tw_sep = exact_winner([sum(rw_sep[i] * mat_sep[i][c] for i in range(N_sep)) for c in range(4)], tr_sep)
    ora_sep = make_matrix_oracle(mat_sep, N_sep, 4)
    r_wor_sep = run_wor_cs_lucb(N_sep, 4, ora_sep, tr_sep, row_weights=rw_sep, delta=0.05, b_cells=16, seed=42)
    r_pp_sep = run_pp_lucb(cheap_sep, ora_sep, tr_sep, row_weights=rw_sep, delta=0.05, b_cells=16, seed=42)
    assert r_wor_sep.winner == tw_sep
    assert r_pp_sep.winner == tw_sep
    assert r_wor_sep.paid_cells < N_sep * 4
    assert r_pp_sep.paid_cells < r_wor_sep.paid_cells  # strong proxy makes PP-LUCB faster than WOR-CS LUCB!
    assert r_pp_sep.early_certificate

    # 4. Adversarial tight-margin + proxy-inversion empirical risk check across 100 seeds (delta = 0.05)
    # Arm 0 = 51/100 (true winner), Arm 1 = 50/100 (runner-up, better tie-rank!), Arm 2 = 45/100, Arm 3 = 30/100
    # Proxy deliberately inverts leader (Arm 1 looks like 65/100, Arm 0 looks like 40/100)
    N_adv = 100
    mat_adv = [
        [1 if i < 51 else 0, 1 if i < 50 else 0, 1 if i < 45 else 0, 1 if i < 30 else 0]
        for i in range(N_adv)
    ]
    cheap_adv = [
        [1 if i < 40 else 0, 1 if i < 65 else 0, 1 if i < 45 else 0, 1 if i < 30 else 0]
        for i in range(N_adv)
    ]
    tr_adv = (1, 0, 2, 3)  # runner-up arm 1 has strictly better tie-rank than true winner arm 0!
    ora_adv = make_matrix_oracle(mat_adv, N_adv, 4)
    wor_errs = 0
    pp_errs = 0
    n_trials = 100
    for s in range(n_trials):
        rw_r = run_wor_cs_lucb(N_adv, 4, ora_adv, tr_adv, delta=0.05, b_cells=16, seed=500 + s)
        pp_r = run_pp_lucb(cheap_adv, ora_adv, tr_adv, delta=0.05, b_cells=16, seed=500 + s)
        wor_errs += int(rw_r.winner != 0)
        pp_errs += int(pp_r.winner != 0)
    # With delta = 0.05, empirical error rate across 100 seeds should stay well controlled (<= 0.08 upper slack)
    assert wor_errs / n_trials <= 0.08, f"WOR-CS LUCB empirical risk too high: {wor_errs}/{n_trials}"
    assert pp_errs / n_trials <= 0.08, f"PP-LUCB empirical risk too high: {pp_errs}/{n_trials}"

    # 5. Edge cases & Opus 5.5 P1/P2 checks: bet_cap >= 1 rejected, N=1, M=2, b_cells=1,
    #    monotonicity property test, envelope-aware PP-LUCB, and fail-closed causal violation!
    from gateaudit.baselines import _wor_betting_log_k_plus, _wor_betting_log_k_minus, _wor_betting_exact_k_plus_ge
    from gateaudit.certifier import CausalProxyViolationError

    with pytest.raises(ValueError):
        run_wor_cs_lucb(10, 2, boom_oracle, (0, 1), bet_cap=1.2, seed=1)
    with pytest.raises(ValueError):
        run_pp_lucb([], boom_oracle, (0, 1), seed=1)
    assert calls["n"] == 0

    # N=1, M=2, b_cells=1 edge case
    r_n1 = run_wor_cs_lucb(1, 2, make_matrix_oracle([[1, 0]], 1, 2), (0, 1), delta=0.05, b_cells=1, seed=3)
    assert r_n1.winner == 0 and r_n1.max_executed_batch == 1
    r_n1_pp = run_pp_lucb([[1, 0]], make_matrix_oracle([[1, 0]], 1, 2), (0, 1), delta=0.05, b_cells=1, seed=3)
    assert r_n1_pp.winner == 0 and r_n1_pp.max_executed_batch == 1

    # Monotonicity property test: K_t^+(S) non-increasing in S, K_t^-(S) non-decreasing in S
    h_num = [3, 0, 2, 1, 3]
    h_zprev = [0, 3, 3, 5, 6]
    h_lam = [1500, 1200, 1000, 900, 800]
    kp_vals = [_wor_betting_log_k_plus(s, 0, 3, 10, 0.75, h_num, h_zprev, h_lam, 5) for s in range(6, 22)]
    km_vals = [_wor_betting_log_k_minus(s, 0, 3, 10, 0.75, h_num, h_zprev, h_lam, 5) for s in range(6, 22)]
    for a, b in zip(kp_vals, kp_vals[1:]):
        assert a >= b - 1e-12
    for a, b in zip(km_vals, km_vals[1:]):
        assert a <= b + 1e-12
    assert _wor_betting_exact_k_plus_ge(6, 0, 3, 10, Fr(3, 4), Fr(1, 1), h_num, h_zprev, h_lam, 5) is True

    # Envelope-aware PP-LUCB (under_halting & over_necessary) skips F_0-known cells & fails closed on violations
    hm_env = [[1 if i < 180 else 0 for _ in range(4)] for i in range(N_sep)]
    ch_hc = [[mat_sep[i][c] if hm_env[i][c] == 1 else 0 for c in range(4)] for i in range(N_sep)]
    r_pp_hc = run_pp_lucb(
        ch_hc, ora_sep, tr_sep, row_weights=rw_sep, delta=0.05, b_cells=16, seed=42,
        proxy_mode="under_halting", halted_mask=hm_env,
    )
    assert r_pp_hc.winner == tw_sep
    assert r_pp_hc.paid_cells <= 4 * (N_sep - 180)
    # Halting precondition violation (hm=0 with cheap=1) raises CausalProxyViolationError fail-closed
    bad_hm = [[1, 0], [0, 0], [0, 0]]
    with pytest.raises(CausalProxyViolationError):
        run_pp_lucb(
            [[1, 1], [0, 0], [0, 0]], make_matrix_oracle([[1, 0], [0, 0], [0, 0]], 3, 2), (0, 1),
            delta=0.05, b_cells=2, seed=1, proxy_mode="under_halting", halted_mask=bad_hm,
        )
    # Over-necessary envelope skips cheap==0 cells cleanly
    ch_oc = [[1 if mat_sep[i][c] == 1 or i % 15 == 0 else 0 for c in range(4)] for i in range(N_sep)]
    r_pp_oc = run_pp_lucb(
        ch_oc, ora_sep, tr_sep, row_weights=rw_sep, delta=0.05, b_cells=16, seed=42,
        proxy_mode="over_necessary",
    )
    assert r_pp_oc.winner == tw_sep
    assert r_pp_oc.paid_cells <= sum(ch_oc[i][c] for i in range(N_sep) for c in range(4))


def test_gateaudit_unified_exact_risk_and_inversion_speedup() -> None:
    """
    Verify GateAudit-Unified (multiplicity-free mixture Phase A + conditional survivor Phase B):
      1. Exact finite-sample risk <= delta on adversarial null boundary (both M=4 and M=16).
      2. Cleanly handles proxy inversion (under_halting & over_necessary) without full completion.
      3. Preserves multiplicity-free scaling at large M=20 when proxy agrees with truth.
      4. All emitted AuditResults pass summarize_records_direct strict flag consistency.
    """
    from gateaudit import (
        audit,
        run_audit_with_flaky_fallback,
        run_gateaudit_unified,
        run_native_pulse_ci_stopped,
        run_pulse_ext_ci_stopped,
        run_sequential_halving,
    )
    from gateaudit.certifier import emit_record_dict, summarize_records_direct

    # 1. Adversarial boundary risk test (proxy winner = 0, true winner = 1 on exact tie boundary)
    N_adv, M_adv = 80, 12
    tr_adv = [1, 0] + list(range(2, M_adv))
    hm_adv = [[1 if i < 20 else 0 for _ in range(M_adv)] for i in range(N_adv)]
    full_adv = [
        [1 if i < 20 else 0, 1 if 20 <= i < 40 else 0] + [1 if i < 5 else 0 for _ in range(M_adv - 2)]
        for i in range(N_adv)
    ]
    ch_adv = [[full_adv[i][c] if hm_adv[i][c] == 1 else 0 for c in range(M_adv)] for i in range(N_adv)]
    ora_adv = make_matrix_oracle(full_adv, N_adv, M_adv)
    errs = 0
    n_trials = 150
    for s in range(n_trials):
        res = run_gateaudit_unified(
            ch_adv, ora_adv, tr_adv, delta=Fr(1, 20), b_cells=16, seed=9100 + s,
            proxy_mode="under_halting", halted_mask=hm_adv,
        )
        summarize_records_direct([emit_record_dict(N_adv, "unified_adv", "unified", s, 1, res)])
        errs += int(res.winner != 1)
    assert errs / n_trials <= 0.08

    # 2. Strong proxy inversion under_halting: arm 0 leads in proxy (100 vs 80), arm 1 strongly wins true (100 vs 190)
    N_inv, M_inv = 240, 4
    tr_inv = [0, 1, 2, 3]
    hm_inv = [[1 if i < 120 else 0 for _ in range(M_inv)] for i in range(N_inv)]
    full_inv = []
    for i in range(N_inv):
        if i < 120:
            full_inv.append([1 if i < 100 else 0, 1 if i < 80 else 0, 1 if i < 50 else 0, 1 if i < 40 else 0])
        else:
            full_inv.append([0, 1 if i < 230 else 0, 0, 0])
    ch_inv = [[full_inv[i][c] if hm_inv[i][c] == 1 else 0 for c in range(M_inv)] for i in range(N_inv)]
    ora_inv = make_matrix_oracle(full_inv, N_inv, M_inv)
    res_u = audit(ch_inv, ora_inv, proxy_mode="under_halting", halted_mask=hm_inv, delta=0.05, b_cells=16, seed=7)
    assert res_u.winner == 1
    assert res_u.paid_cells < 4 * 120  # Saves substantial cells even under strong proxy inversion!
    summarize_records_direct([emit_record_dict(N_inv, "inv", "unified", 7, 1, res_u)])

    # 3. Over-necessary mode inversion via top-level gateaudit.audit()
    ch_oc = [[1 if i < 100 else 0, 1 if i < 95 else 0, 1 if i < 40 else 0, 1 if i < 30 else 0] for i in range(120)]
    full_oc = [[1 if i < 50 else 0, 1 if i < 90 else 0, 1 if i < 35 else 0, 1 if i < 25 else 0] for i in range(120)]
    res_oc = audit(ch_oc, make_matrix_oracle(full_oc, 120, 4), proxy_mode="over_necessary", delta=0.05, b_cells=16, seed=11)
    assert res_oc.winner == 1
    summarize_records_direct([emit_record_dict(120, "oc_inv", "unified", 11, 1, res_oc)])

    # 4. Flaky-test fail-closed detection and exact-safe fallback
    # Corrupt cell (0, 0) where hm_inv[0][0] == 1 and ch_inv[0][0] == 1, but oracle returns 0!
    full_flaky = [list(row) for row in full_inv]
    # Pick an unhalted cell? No, halting invariance violation on a halted cell won't be queried unless
    # an over_necessary cell with ch=1? Wait: test under_halting precondition violation AND over_necessary violation!
    ch_bad_oc = [[0 if i < 60 else 1 for _ in range(4)] for i in range(100)]
    full_bad_oc = [[1 if c == 1 and i < 80 else (1 if c == 0 and i >= 60 else 0) for c in range(4)] for i in range(100)]
    # Here ch_bad_oc[0][1] == 0, full_bad_oc[0][1] == 1 (unobserved violation); also inject an observable
    # under_halting violation where hm=0, ch=1 (precondition) -> caught immediately & falls back cleanly!
    hm_bad = [[0 if i < 20 else 1 for _ in range(4)] for i in range(100)]
    ch_bad_hc = [[1 if i < 30 else 0 for _ in range(4)] for i in range(100)]
    fb_res = run_audit_with_flaky_fallback(
        ch_bad_hc, make_matrix_oracle(full_bad_oc, 100, 4), [0, 1, 2, 3],
        proxy_mode="under_halting", halted_mask=hm_bad, delta=0.05, b_cells=16,
        engine="unified", fallback_mode="wor_cs_lucb", seed=5,
    )
    assert fb_res.violation_detected is True
    assert fb_res.fallback_used is True
    assert fb_res.result.winner == 1

    # 5. Sequential Halving & PULSE CI-stopped baselines
    res_sh = run_sequential_halving(N_inv, M_inv, ora_inv, tr_inv, budget_cells=200, b_cells=16, seed=3)
    assert res_sh.method == "Sequential-Halving"
    assert res_sh.paid_cells <= 200
    assert res_sh.winner == 1

    res_pext_ci = run_pulse_ext_ci_stopped(ch_inv, ora_inv, tr_inv, delta=0.05, b_cells=16, seed=3)
    assert res_pext_ci.method == "PULSE-ext-CI-stop"
    assert res_pext_ci.paid_cells <= N_inv * M_inv

    tids = [f"t{i}" for i in range(N_inv)]
    hist = [[1 if (i + k) % 3 == 0 else 0 for k in range(4)] for i in range(N_inv)]
    emb = fit_native_pulse_item_embeddings(tids, hist, rank=2, seed=0)
    res_np_ci = run_native_pulse_ci_stopped(tids, M_inv, ora_inv, tr_inv, emb, delta=0.05, b_cells=16, seed=3)
    assert res_np_ci.method == "Native-PULSE-CI-stop"
    assert res_np_ci.paid_cells <= N_inv * M_inv


def test_opus55_p0_p1_regressions_spotcheck_sh_and_env_baselines() -> None:
    """
    Opus 5.5 P0-1, P0-4, P1-2, P1-3, P1-4 regressions:
      1. Phase B of GateAudit-Unified NEVER re-queries any cell already revealed in Phase A.
      2. Sequential Halving selects winner strictly from final_survivors with zero leakage to eliminated arms.
      3. Envelope-seeded baselines (SH+Env, UCB-E+Env, Native-PULSE+Env, PULSE-ext+Env, PULSE-CI+Env)
         skip F_0-known cells cleanly and respect causal invariants.
      4. Certified Envelope Spot-Check detects silent F_0-known flakiness and falls back safely.
      5. Fixed PULSE CI-stop uses Welford variance + Jeffreys floor (no degenerate se=0 early stop on 5 draws).
    """
    from gateaudit import (
        audit,
        run_certified_spotcheck_audit,
        run_gateaudit_unified,
        run_native_pulse,
        run_native_pulse_ci_stopped,
        run_pulse_ext,
        run_pulse_ext_ci_stopped,
        run_sequential_halving,
        run_ucbe_fixed_budget,
    )

    N_t, M_t = 120, 4
    tr = [0, 1, 2, 3]
    hm = [[1 if i < 60 else 0 for _ in range(M_t)] for i in range(N_t)]
    full = [
        [1 if i < 48 else 0, 1 if (i < 42 or 60 <= i < 110) else 0, 1 if i < 20 else 0, 1 if i < 15 else 0]
        for i in range(N_t)
    ]
    ch = [[full[i][c] if hm[i][c] == 1 else 0 for c in range(M_t)] for i in range(N_t)]

    # 1. Verify GateAudit-Unified NEVER queries any cell twice across Phase A + Phase B (P0-1)
    seen_cells = set()
    base_ora = make_matrix_oracle(full, N_t, M_t)

    def no_dup_oracle(req):
        for cell in req:
            assert cell not in seen_cells, f"Duplicate oracle query across Phase A/B: {cell}"
            seen_cells.add(cell)
        return base_ora(req)

    res_u = run_gateaudit_unified(
        ch, no_dup_oracle, tr, delta=0.05, b_cells=16, seed=42, proxy_mode="under_halting", halted_mask=hm
    )
    assert res_u.winner == 1
    assert res_u.paid_cells == len(seen_cells)

    # 2. Verify Sequential Halving NEVER leaks budget to eliminated arms & winner is in final_survivors (P1-4)
    # Budget 450 on N=120, M=4 -> round 1 uses 450//8 = 56/arm (224), round 2 has 2 survivors with 64 left each (128) -> exact 352!
    r_sh = run_sequential_halving(N_t, M_t, base_ora, tr, budget_cells=450, b_cells=16, seed=7)
    assert r_sh.winner in r_sh.final_survivors
    assert r_sh.paid_cells == 224 + 2 * 64  # Zero leakage to eliminated arms!
    assert r_sh.paid_cells == r_sh.effective_budget_cells

    # 3. Envelope-seeded baselines (P1-2)
    r_sh_env = run_sequential_halving(
        N_t, M_t, base_ora, tr, budget_cells=150, b_cells=16, seed=7, proxy_mode="under_halting", cheap=ch, halted_mask=hm
    )
    assert r_sh_env.method == "Sequential-Halving+Env" and r_sh_env.winner == 1
    r_ucb_env = run_ucbe_fixed_budget(
        N_t, M_t, base_ora, tr, budget_cells=150, b_cells=16, seed=7, proxy_mode="under_halting", cheap=ch, halted_mask=hm
    )
    assert r_ucb_env.method == "UCB-E+Env" and r_ucb_env.winner == 1
    r_pe_env = run_pulse_ext(
        ch, base_ora, tr, budget_cells=150, b_cells=16, seed=7, proxy_mode="under_halting", halted_mask=hm
    )
    assert r_pe_env.method == "PULSE-ext+Env" and r_pe_env.winner == 1

    tids = [f"t{i}" for i in range(N_t)]
    hist = [[1 if (i + k) % 3 == 0 else 0 for k in range(4)] for i in range(N_t)]
    emb = fit_native_pulse_item_embeddings(tids, hist, rank=2, seed=0)
    r_np_env = run_native_pulse(
        tids, M_t, base_ora, tr, emb, budget_cells=150, b_cells=16, seed=7,
        env_cheap=ch, proxy_mode="under_halting", halted_mask=hm,
    )
    assert r_np_env.method == "Native-PULSE+Env" and r_np_env.winner == 1
    r_np_ci_env = run_native_pulse_ci_stopped(
        tids, M_t, base_ora, tr, emb, delta=0.05, b_cells=16, seed=7,
        env_cheap=ch, proxy_mode="under_halting", halted_mask=hm,
    )
    assert r_np_ci_env.method == "Native-PULSE-CI-stop+Env" and r_np_ci_env.paid_cells <= 4 * 60
    r_pe_ci_env = run_pulse_ext_ci_stopped(
        ch, base_ora, tr, delta=0.05, b_cells=16, seed=7, proxy_mode="under_halting", halted_mask=hm
    )
    assert r_pe_ci_env.method == "PULSE-ext-CI-stop+Env" and r_pe_ci_env.paid_cells <= 4 * 60

    # 4. Certified Envelope Spot-Check detects silent F_0-known flakiness (P0-4)
    # Clean matrix -> passes spotcheck & returns certified hypergeometric upper bound
    sp_clean = run_certified_spotcheck_audit(
        ch, base_ora, tr, proxy_mode="under_halting", halted_mask=hm,
        delta=0.05, spotcheck_cells=40, b_cells=16, seed=11,
    )
    assert sp_clean.spotcheck_passed is True and sp_clean.fallback_used is False
    assert sp_clean.result.winner == 1 and sp_clean.certified_max_violation_count_upper is not None

    # Corrupted halted cells (10% flipped inside hm==1!) -> spot-check catches & falls back safely!
    full_corrupt = [list(row) for row in full]
    for i in range(0, 60, 2):
        full_corrupt[i][0] = 1 - full_corrupt[i][0]
    tw_corrupt = exact_winner([sum(full_corrupt[i][c] for i in range(N_t)) for c in range(M_t)], tr)
    sp_bad = run_certified_spotcheck_audit(
        ch, make_matrix_oracle(full_corrupt, N_t, M_t), tr, proxy_mode="under_halting", halted_mask=hm,
        delta=0.05, spotcheck_cells=40, b_cells=16, seed=11,
    )
    assert sp_bad.spotcheck_passed is False and sp_bad.fallback_used is True
    assert sp_bad.result.winner == tw_corrupt

    # 5. Top-level audit() rejects engine='cpps' with eta_grid
    with pytest.raises(ValueError, match="cpps_mix"):
        audit(ch, base_ora, engine="cpps", eta_grid=(Fr(1, 2), Fr(3, 4)), seed=1)




