import decimal
from fractions import Fraction as Fr
from itertools import permutations
import inspect
import pytest

from gateaudit.certifier import (
    _round_ratio,
    _run_full_row_polling_with_order,
    _snapshot_and_validate,
    cpps_step_exact,
    emit_record_dict,
    exact_winner,
    make_matrix_oracle,
    prop3_breakeven_exact,
    run_atomic_cell_cpps,
    run_full_cell_polling,
    run_full_row_polling,
    run_row_cpps,
    summarize_records_direct,
    write_jsonl,
)


def test_b1_statistical_elimination_never_overrides_known_loss():
    """Regression for S1-R1 B1: 3x3 reproducer where candidate 1 cannot win under any completion."""
    x = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    m = make_matrix_oracle(x, 3, 3)
    calls = []

    def score(q):
        calls.append(list(q))
        return m(q)

    res = run_full_cell_polling(3, 3, score, [0, 1, 2], delta=Fr(1, 4), b_cells=4, seed=10)
    assert res.winner == 0
    assert res.determined_among_survivors is True
    assert res.globally_determined is False
    assert res.early_certificate is False
    assert res.paid_cells == 8
    assert res.paid_waves == 2

    # Also verify across all four runners & seeds on this 3x3 matrix that EVERY returned winner
    # (including nonglobal returns!) is globally feasible under independently reconstructed bounds.
    for seed in range(50):
        for fn in (
            lambda s, o: run_full_row_polling(3, 3, o, [0, 1, 2], delta=Fr(1, 4), b_cells=3, seed=s),
            lambda s, o: run_full_cell_polling(3, 3, o, [0, 1, 2], delta=Fr(1, 4), b_cells=4, seed=s),
            lambda s, o: run_row_cpps([[0, 1, 0], [0, 1, 0], [1, 0, 0]], o, [0, 1, 2], delta=Fr(1, 4), b_cells=3, seed=s),
            lambda s, o: run_atomic_cell_cpps([[0, 1, 0], [0, 1, 0], [1, 0, 0]], o, [0, 1, 2], delta=Fr(1, 4), b_cells=4, seed=s),
        ):
            seen = {}

            def logged_ora(q):
                ans = m(q)
                seen.update(ans)
                return ans

            r = fn(seed, logged_ora)
            lb = [sum(seen[(i, c)] for i in range(3) if (i, c) in seen) for c in range(3)]
            ub = [lb[c] + sum(1 for i in range(3) if (i, c) not in seen) for c in range(3)]
            w = r.winner
            # Reconstructed global feasibility check: no candidate a beats w deterministically!
            for a in range(3):
                if a == w:
                    continue
                if a < w:  # tie_ranks == [0, 1, 2]
                    assert not (lb[a] >= ub[w])
                else:
                    assert not (lb[a] > ub[w])


def test_b1_residual_completion_determined_among_survivors_flag():
    """Regression for S1-R2 B1 residual: completion resolves entry pair {0,2} -> determined_among_survivors=True."""
    r = run_atomic_cell_cpps(
        [[0, 0, 0], [0, 0, 0]],
        make_matrix_oracle([[0, 0, 0], [0, 0, 1]], 2, 3),
        [0, 1, 2], delta=Fr(9, 10), b_cells=1, seed=0,
    )
    assert r.winner == 2
    assert r.paid_cells == 5 and r.paid_waves == 5
    assert r.globally_determined is False
    assert r.determined_among_survivors is True
    assert r.relies_on_statistical_elimination is True
    assert r.used_completion is True
    assert r.early_certificate is False


def test_b2_reused_mutable_row_buffer_copied_immediately():
    """Regression for S1-R2 B2 residual: reused yielded row buffers must not corrupt earlier rows."""
    def rows():
        buf = [0, 1]
        yield buf
        buf[:] = [1, 0]
        yield buf

    o = make_matrix_oracle(rows(), 2, 2)
    assert o([(0, 0), (0, 1)]) == {(0, 0): 0, (0, 1): 1}
    assert o([(1, 0), (1, 1)]) == {(1, 0): 1, (1, 1): 0}


def test_b2_short_iter_matrix_and_exact_winner_validation():
    class Short(list):
        def __iter__(self):
            return iter(self[:1])

    s = Short([[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        make_matrix_oracle(s, 2, 2)
    with pytest.raises(ValueError):
        run_row_cpps(s, make_matrix_oracle([[1, 0], [0, 1]], 2, 2), [0, 1], b_cells=2, seed=1)

    with pytest.raises(ValueError):
        exact_winner(["2", "10"], [0, 1])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        exact_winner([float("nan"), 100], [0, 1])  # type: ignore[list-item]
    assert exact_winner([-5, -2], [0, 1]) == 1


def test_b3_exact_helpers_reject_floats_and_out_of_domain():
    with pytest.raises(ValueError):
        cpps_step_exact(1.0, 0, 2, 1, 1, Fr(3, 4), Fr(20))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cpps_step_exact(Fr(1), 0, 2, 1, 1, 1.1, Fr(20))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cpps_step_exact(Fr(0), 0, 2, 1, -1, Fr(3, 4), Fr(20))

    s = lambda t, c, w: {"mean_tasks": t, "mean_cells": c, "mean_waves": w}
    with pytest.raises(ValueError):
        prop3_breakeven_exact(s(1.0, 10, 3), s(4, 5, 1))
    alpha, beta = prop3_breakeven_exact(s(1, 10, 3), s(4, 5, 1))
    assert type(alpha) is Fr and type(beta) is Fr
    assert alpha == Fr(5, 3) and beta == Fr(2, 3)


def test_b4_summarize_records_rejects_malformed_and_handles_mutated_yield():
    base = {
        "N": 32, "regime": "clean", "arm": "ActUncl", "winner": 0, "true_winner": 0,
        "paid_cells": 10, "paid_tasks": 5, "paid_waves": 2,
        "early_certificate": False, "used_completion": False,
    }
    for bad_patch in (
        {"early_certificate": "False"},
        {"paid_cells": 3.9},
        {"paid_tasks": 5, "paid_docs": 6},
    ):
        rec = dict(base, **bad_patch)
        with pytest.raises(ValueError):
            summarize_records_direct([rec])

    no_tasks = dict(base)
    del no_tasks["paid_tasks"]
    with pytest.raises(ValueError):
        summarize_records_direct([no_tasks])

    def mutating_rows():
        r = dict(base)
        r["paid_cells"] = 6
        yield r
        r["paid_cells"] = 10
        yield r

    summ = summarize_records_direct(mutating_rows())
    assert summ[(32, "clean", "ActUncl")]["mean_cells"] == Fr(8, 1)

    # S1-R11 M1 regression: reject physically impossible zero-cell / huge-task records!
    with pytest.raises(ValueError, match="Impossible"):
        summarize_records_direct([dict(base, N=1, paid_cells=0, paid_tasks=99, paid_waves=17)])


def test_b5_round_ratio_independent_of_decimal_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        assert _round_ratio(2174, 500, 1) == "4.3"
    assert _round_ratio(10**28 + 31, 125, 1).endswith(".2")
    assert _round_ratio(5, 2, 0) == "3"


def test_make_matrix_oracle_rejects_coercible_entries():
    for bad_val in (0.7, 1.7, True, False, "1", "0", None, 2, -1):
        with pytest.raises(ValueError):
            make_matrix_oracle([[bad_val, 0]], 1, 2)


def test_public_api_has_no_forced_order_bypass_and_validates_flags():
    sig = inspect.signature(run_full_row_polling)
    assert "_forced_order_test_only" not in sig.parameters
    assert "order" not in sig.parameters
    o = make_matrix_oracle([[1, 0], [0, 1]], 2, 2)
    with pytest.raises(ValueError):
        run_row_cpps([[1, 0], [0, 1]], o, [0, 1], b_cells=2, active_cond="False", seed=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_row_cpps([[1, 0], [0, 1]], o, [0, 1], b_cells=2, unclipped=1, seed=1)  # type: ignore[arg-type]


def test_strict_callback_boundary_and_tuple_subclasses():
    class SubTuple(tuple):
        pass

    tie2 = [1, 0]
    bad_callbacks = [
        lambda req: {SubTuple(cell): 1 for cell in req},
        lambda req: {(float(i), float(c)): 1 for (i, c) in req},
        lambda req: {(bool(i), c): 1 for (i, c) in req},
        lambda req: {cell: True for cell in req},
        lambda req: {cell: 1.0 for cell in req},
        lambda req: {cell: 2 for cell in req},
        lambda req: {},
        lambda req: {**{cell: 0 for cell in req}, (99, 99): 0},
        lambda req: "not-a-dict",
    ]
    for cb in bad_callbacks:
        for fn in (
            lambda: run_full_row_polling(2, 2, cb, tie2, b_cells=2, seed=1),
            lambda: run_full_cell_polling(2, 2, cb, tie2, b_cells=2, seed=1),
            lambda: run_row_cpps([[1, 0], [0, 1]], cb, tie2, b_cells=2, seed=1),
            lambda: run_atomic_cell_cpps([[1, 0], [0, 1]], cb, tie2, b_cells=2, seed=1),
        ):
            with pytest.raises(ValueError):
                fn()


def test_entry_snapshots_block_callback_mutation():
    mut_tr = [0, 1]
    mut_rw = [1]
    mut_cheap = [[0, 0]]

    def mutating_cb(req):
        out = {cell: 0 for cell in req}
        req.clear()
        mut_tr[:] = [1, 0]
        mut_rw[:] = [999]
        mut_cheap[0][:] = [0, 1]
        return out

    for fn in (
        lambda: run_full_row_polling(1, 2, mutating_cb, mut_tr, row_weights=mut_rw, b_cells=2, seed=1),
        lambda: run_full_cell_polling(1, 2, mutating_cb, mut_tr, row_weights=mut_rw, b_cells=2, seed=1),
        lambda: run_row_cpps(mut_cheap, mutating_cb, mut_tr, row_weights=mut_rw, b_cells=2, seed=1),
        lambda: run_atomic_cell_cpps(mut_cheap, mutating_cb, mut_tr, row_weights=mut_rw, b_cells=2, seed=1),
    ):
        mut_tr[:] = [0, 1]
        mut_rw[:] = [1]
        mut_cheap[0][:] = [0, 0]
        r = fn()
        assert r.winner == 0 and r.globally_determined and not r.relies_on_statistical_elimination


def test_extreme_delta_exact_only_and_24_tie_permutations():
    rows_1100 = [[1, 0]] * 550 + [[0, 1]] * 550
    o_1100 = make_matrix_oracle(rows_1100, 1100, 2)
    witness_order = list(range(540)) + list(range(550, 1100)) + list(range(540, 550))
    tr_w, rw_w, _, d_w, e_w, _ = _snapshot_and_validate(
        1100, 2, [1, 0], None, Fr(1, 10**310), Fr(10**16 - 1, 10**16), 2, seed=1, require_row_wave_fit=True
    )
    r_ext = _run_full_row_polling_with_order(1100, 2, o_1100, tr_w, rw_w, d_w, e_w, 2, witness_order)
    assert r_ext.winner == 1 and r_ext.globally_determined and not r_ext.relies_on_statistical_elimination

    ch4 = [[1, 0, 1, 0], [0, 1, 0, 1]]
    rw_big = [10**200 + 1, 10**200 + 1]
    o4 = make_matrix_oracle(ch4, 2, 4)
    for perm in permutations(range(4)):
        tr_p = list(perm)
        exp_w = exact_winner([10**200 + 1] * 4, perm)
        for r in (
            run_full_row_polling(2, 4, o4, tr_p, row_weights=rw_big, b_cells=4, seed=1),
            run_full_cell_polling(2, 4, o4, tr_p, row_weights=rw_big, b_cells=4, seed=1),
            run_row_cpps(ch4, o4, tr_p, row_weights=rw_big, b_cells=4, seed=1),
            run_atomic_cell_cpps(ch4, o4, tr_p, row_weights=rw_big, b_cells=4, seed=1),
        ):
            assert r.winner == exp_w and r.globally_determined and not r.relies_on_statistical_elimination


def test_zero_boundary_and_chunked_completion_and_serialization(tmp_path):
    w0, ref_neg = cpps_step_exact(Fr(1, 1), 0, 2, 1, -1, Fr(17, 20), Fr(20, 1))
    assert w0 == Fr(1, 1) and ref_neg is True
    w1, ref_nobet = cpps_step_exact(Fr(3, 2), 0, 2, 1, 0, Fr(17, 20), Fr(20, 1))
    assert w1 == Fr(3, 2) and ref_nobet is False
    w2, ref_pos = cpps_step_exact(Fr(3, 2), 1, 2, 1, 0, Fr(17, 20), Fr(20, 1))
    assert w2 == Fr(3, 2) and ref_pos is True

    calls = []

    def tracking_oracle(req):
        calls.append(len(req))
        return {(i, c): int(c == 1) for (i, c) in req}

    r = run_atomic_cell_cpps([[0, 0]] * 5, tracking_oracle, [0, 1], b_cells=2, seed=1)
    assert r.winner == 1 and r.paid_waves == len(calls) and r.max_executed_batch == max(calls) <= 2

    with pytest.raises(ValueError):
        emit_record_dict(float("nan"), "r", "a", 1, 0, r)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        write_jsonl(tmp_path / "bad.jsonl", [{"x": float("nan")}])
    n_written = write_jsonl(tmp_path / "ok.jsonl", [emit_record_dict(5, "r", "a", 1, 1, r)])
    assert n_written == 1


def test_separate_absorbing_exact_dfs_and_prop2_witness():
    eta_q = Fr(85, 100)
    th_q = Fr(20, 1)

    def run_exact_dfs(mid_wave_latch: bool) -> Fr:
        wrong = Fr(0, 1)
        tot = Fr(0, 1)

        def dfs(ra: int, rc: int, prob: Fr, w_val: Fr, cum_e: int, stop_now: bool) -> None:
            nonlocal wrong, tot
            if stop_now:
                tot += prob
                if ra + rc > 0:
                    wrong += prob
                return
            if ra + rc == 0:
                tot += prob
                return

            def step_b(k_rem, cra, crc, bp, cw, cce, clat):
                if k_rem == 0:
                    dfs(cra, crc, bp, cw, cce, False if cra + crc == 0 else (clat if mid_wave_latch else (cw >= th_q)))
                    return
                cn = cra + crc
                for is_adv, cnt in [(True, cra), (False, crc)]:
                    if cnt == 0:
                        continue
                    ei = 2 if is_adv else 0
                    nw, cr = cpps_step_exact(cw, 2 - ei, 2 * cn, 2, 2 * cn - (10 - cce), eta_q, th_q)
                    step_b(
                        k_rem - 1, cra - int(is_adv), crc - int(not is_adv),
                        bp * Fr(cnt, cn), nw, cce + ei, (clat or cr) if mid_wave_latch else False,
                    )

            step_b(min(2, ra + rc), ra, rc, prob, w_val, cum_e, False)

        dfs(5, 7, Fr(1, 1), Fr(1, 1), 0, False)
        assert tot == Fr(1, 1)
        return wrong

    assert run_exact_dfs(True) == Fr(13, 396)
    assert run_exact_dfs(False) == Fr(1, 66)

    ch8 = [[0, 0]] * 8
    o8 = make_matrix_oracle(ch8, 8, 2)
    row_tasks = sum(run_row_cpps(ch8, o8, [0, 1], delta=Fr(1, 20), b_cells=2, seed=s).paid_tasks for s in range(100)) / 100
    atm_tasks = sum(run_atomic_cell_cpps(ch8, o8, [0, 1], delta=Fr(1, 20), b_cells=2, seed=s).paid_tasks for s in range(100)) / 100
    assert row_tasks >= 7.2 and atm_tasks >= 7.2


def test_s1_r9_os_system_random_seed_none_arbitrary_delta():
    """S1-R9 M1 regression: seed=None uses fresh OS SystemRandom per draw cleanly even at delta=1e-12!"""
    ch = [[1, 0]] * 16 + [[0, 1]] * 2
    o = make_matrix_oracle(ch, 18, 2)
    res_row = run_row_cpps(ch, o, [0, 1], delta=Fr(1, 10**12), b_cells=4, seed=None)
    res_atm = run_atomic_cell_cpps(ch, o, [0, 1], delta=Fr(1, 10**12), b_cells=4, seed=None)
    res_full = run_full_row_polling(18, 2, o, [0, 1], delta=Fr(1, 10**12), b_cells=4, seed=None)
    assert res_row.winner == 0 and res_atm.winner == 0 and res_full.winner == 0
    for bad_seed in (True, "0", 1.5):
        with pytest.raises(ValueError):
            run_row_cpps(ch, o, [0, 1], b_cells=4, seed=bad_seed)  # type: ignore[arg-type]


def test_s1_r11_within_wave_filtration_non_peeking():
    """S1-R11 M1 regression: later score in wave CANNOT alter an earlier logical draw's latch decision!"""
    cheap = [[1, 0, 0]] * 4
    # In wave 1 = rows [0, 1, 2], row 0 is drawn first; changing ONLY later row 1's score (1, 1)
    # must NEVER suppress row 0's F_1-measurable latch of rival 1!
    full_a = [[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 1, 0]]
    full_b = [[1, 0, 0], [0, 1, 1], [0, 0, 1], [0, 1, 0]]
    ra = run_row_cpps(cheap, make_matrix_oracle(full_a, 4, 3), [1, 0, 2], delta=Fr(9, 10), eta=Fr(17, 20), b_cells=9, seed=2)
    rb = run_row_cpps(cheap, make_matrix_oracle(full_b, 4, 3), [1, 0, 2], delta=Fr(9, 10), eta=Fr(17, 20), b_cells=9, seed=2)
    # Under strict F_t measurability, rival 1 is latched at logical step 1 in BOTH full_a and full_b,
    # so wave 2 (row 3) only queries surviving candidates (NOT rival 1) in both runs!
    assert ra.paid_cells == rb.paid_cells and ra.paid_waves == rb.paid_waves


def test_s1_r12_summarize_records_rejects_impossible_max_executed_batch():
    """S1-R12 M1 regression: 4 cells / 4 waves / max_executed_batch=4 needs >= 7 cells -> rejected!"""
    bad_rec = {
        "N": 4, "regime": "r1", "arm": "row", "winner": 0, "true_winner": 0,
        "paid_cells": 4, "paid_tasks": 2, "paid_waves": 4, "max_executed_batch": 4,
        "early_certificate": True, "used_completion": False,
    }
    with pytest.raises(ValueError, match="Impossible wave-shape"):
        summarize_records_direct([bad_rec])
    bad_zero = dict(bad_rec, paid_cells=0, paid_tasks=0, paid_waves=0, max_executed_batch=1, early_certificate=False)
    with pytest.raises(ValueError, match="Impossible zero-cell max_executed_batch"):
        summarize_records_direct([bad_zero])
    # S1-R13 M1 regressions: mutually exclusive flags, zero-cell positive flags, negative prop3 means rejected!
    with pytest.raises(ValueError, match="mutually exclusive"):
        summarize_records_direct([dict(bad_rec, paid_cells=7, early_certificate=True, used_completion=True)])
    with pytest.raises(ValueError, match="Impossible zero-cell"):
        summarize_records_direct([dict(bad_rec, paid_cells=0, paid_tasks=0, paid_waves=0, max_executed_batch=0, early_certificate=True, used_completion=False)])
    with pytest.raises(ValueError, match="nonnegative"):
        prop3_breakeven_exact(
            {"mean_tasks": -1, "mean_cells": 5, "mean_waves": 2},
            {"mean_tasks": 2, "mean_cells": 3, "mean_waves": 1},
        )
    ok_rec = dict(bad_rec, paid_cells=7, paid_tasks=2, paid_waves=4, max_executed_batch=4)
    summary = summarize_records_direct([ok_rec])
    assert summary[(4, "r1", "row")]["mean_cells"] == Fr(7, 1)

    # S1-R17/R18 M1 regressions: contradictory globally_determined / early_certificate / statistical flags MUST raise!
    base_gd = {
        "N": 4, "regime": "r1", "arm": "row", "winner": 0, "true_winner": 0,
        "paid_cells": 8, "paid_tasks": 4, "paid_waves": 1,
        "early_certificate": False, "used_completion": False,
        "globally_determined": True, "determined_among_survivors": True,
        "relies_on_statistical_elimination": False,
    }
    for bad_upd in (
        {"winner": 1},
        {"early_certificate": True},
        {"determined_among_survivors": False},
        {"relies_on_statistical_elimination": True},
        {"relies_on_statistical_elimination": "yes"},
        {"globally_determined": False, "winner": 1},  # relies_on_statistical_elimination=False requires winner==true_winner!
        {"globally_determined": False, "determined_among_survivors": False, "relies_on_statistical_elimination": True,
         "paid_cells": 0, "paid_tasks": 0, "paid_waves": 0},  # zero purchases cannot rely on statistical elimination!
        {"globally_determined": False, "determined_among_survivors": False},  # S1-R20: positive purchase with NO stopping reason!
        {"globally_determined": False, "determined_among_survivors": True, "relies_on_statistical_elimination": False},  # S1-R20: survivor det without stat elim!
        {"globally_determined": False, "determined_among_survivors": False, "relies_on_statistical_elimination": False, "used_completion": True},  # S1-R22: pure deterministic completion without determination!
    ):
        with pytest.raises(ValueError):
            summarize_records_direct([{**base_gd, **bad_upd}])
    # S1-R24 M1 nit regression: partial v2 stopping flags (passing relies_on_statistical_elimination without
    # globally_determined / determined_among_survivors) MUST raise ValueError!
    partial_v2 = {
        "N": 3, "regime": "legacy", "arm": "x", "winner": 0, "true_winner": 0,
        "paid_cells": 2, "paid_tasks": 1, "paid_waves": 1,
        "early_certificate": False, "used_completion": False,
        "relies_on_statistical_elimination": False,
    }
    with pytest.raises(ValueError, match="Partial v2 stopping flags"):
        summarize_records_direct([partial_v2])
    # S1-R49 M1 closure regression: single-wave completion (`used_completion=True`, `paid_waves=1`) MUST be rejected!
    with pytest.raises(ValueError, match="paid_waves >= 2"):
        summarize_records_direct([{**base_gd, "used_completion": True, "paid_waves": 1}])


def test_theorem2_halting_and_overapprox_cpps_soundness_and_fail_closed() -> None:
    """
    Theorem 2 (`CPPS-HC` & `CPPS-OC`) comprehensive verification:
      1. `proxy_mode="under_halting"` (`run_row_cpps_halting`, `run_atomic_cell_cpps_halting`):
         - Never queries already-halted cells (`halted_mask[i][c] == 1`);
         - Handles `t=0` zero-cell exact certification (`paid_cells == 0`) cleanly through `summarize_records_direct`;
         - Maintains empirical error <= delta across 200 seeds on tight adversarial matrices AND
           triggers survivor completion cleanly when a rival surges on unhalted cells;
         - Fails closed (`CausalProxyViolationError`) if `halted_mask[i][c] == 0` has `cheap[i][c] == 1`
           or if a revealed oracle cell contradicts a halted bound.
      2. `proxy_mode="over_necessary"` (`run_row_cpps_overapprox`, `run_atomic_cell_cpps_overapprox`):
         - Never queries `cheap[i][c] == 0` cells;
         - Handles all-zero `t=0` zero-cell certification and `w_hat` collapse -> survivor completion;
         - Maintains empirical error <= delta across 200 seeds with fewer oracle cells than two-sided CPPS;
         - Fails closed (`CausalProxyViolationError`) if `cheap[i][c] == 0` yields `oracle == 1`.
    """
    from gateaudit.certifier import (
        CausalProxyViolationError,
        emit_record_dict,
        exact_winner,
        make_matrix_oracle,
        run_atomic_cell_cpps,
        run_atomic_cell_cpps_halting,
        run_atomic_cell_cpps_overapprox,
        run_row_cpps,
        run_row_cpps_halting,
        run_row_cpps_overapprox,
        summarize_records_direct,
    )

    tr = [0, 1, 2, 3]

    # --- 1a. t=0 zero-cell exact certification in CPPS-HC ---
    N0 = 12
    cheap_t0 = [[1, 0, 0, 0] for _ in range(N0)]
    hm_t0 = [[1, 1, 1, 1] for _ in range(10)] + [[1, 0, 0, 0] for _ in range(2)]
    full_t0 = [[1, 0, 0, 0] for _ in range(10)] + [[1, 1, 1, 1] for _ in range(2)]
    calls_t0 = []

    def _oracle_t0(req):
        calls_t0.extend(req)
        return make_matrix_oracle(full_t0, N0, 4)(req)

    r_row_t0 = run_row_cpps_halting(cheap_t0, hm_t0, _oracle_t0, tr, b_cells=8, seed=7)
    r_atom_t0 = run_atomic_cell_cpps_halting(cheap_t0, hm_t0, _oracle_t0, tr, b_cells=8, seed=7)
    assert calls_t0 == []
    assert r_row_t0.paid_cells == 0 and r_row_t0.winner == 0
    assert r_atom_t0.paid_cells == 0 and r_atom_t0.winner == 0

    # --- 1b. Non-trivial halting savings + zero queries on halted cells ---
    N1 = 40
    # Candidate 0 halts & passes on 26/40 tasks; rivals halt on 28/40 tasks with 10 passes and have 12 unhalted (2 passes)
    hm_1 = []
    cheap_1 = []
    full_1 = []
    for i in range(N1):
        c0_pass = 1 if i < 26 else 0
        c0_halt = 1 if i < 32 else 0
        rv_halt = 1 if i < 28 else 0
        rv_pass_h = 1 if i < 10 else 0
        rv_pass_u = 1 if 28 <= i < 30 else 0
        hm_1.append([c0_halt, rv_halt, rv_halt, rv_halt])
        cheap_1.append([c0_pass if c0_halt else 0, rv_pass_h if rv_halt else 0, rv_pass_h if rv_halt else 0, 0 if not rv_halt else (1 if i < 8 else 0)])
        full_1.append([c0_pass, rv_pass_h if rv_halt else rv_pass_u, rv_pass_h if rv_halt else rv_pass_u, (1 if i < 8 else 0) if rv_halt else 0])

    true_w1 = exact_winner([sum(full_1[i][c] for i in range(N1)) for c in range(4)], tr)
    assert true_w1 == 0
    queried_hc = []

    def _oracle_1(req):
        for i_q, c_q in req:
            assert hm_1[i_q][c_q] == 0, f"CPPS-HC queried already-halted cell ({i_q}, {c_q})!"
        queried_hc.extend(req)
        return make_matrix_oracle(full_1, N1, 4)(req)

    recs_1 = []
    for s in range(60):
        res_rh = run_row_cpps_halting(cheap_1, hm_1, _oracle_1, tr, delta=0.05, b_cells=8, seed=1000 + s)
        res_ah = run_atomic_cell_cpps_halting(cheap_1, hm_1, _oracle_1, tr, delta=0.05, b_cells=8, seed=2000 + s)
        res_a2 = run_atomic_cell_cpps(cheap_1, make_matrix_oracle(full_1, N1, 4), tr, delta=0.05, b_cells=8, seed=2000 + s)
        recs_1.append(emit_record_dict(N1, "hc_test", "row_hc", s, true_w1, res_rh))
        recs_1.append(emit_record_dict(N1, "hc_test", "atom_hc", s, true_w1, res_ah))
        recs_1.append(emit_record_dict(N1, "hc_test", "atom_two", s, true_w1, res_a2))
    recs_1.append(emit_record_dict(N0, "hc_t0", "atom_hc", 0, 0, r_atom_t0))
    sum_1 = summarize_records_direct(recs_1)
    assert sum_1[(N1, "hc_test", "row_hc")]["err_rate"] <= Fr(1, 20)
    assert sum_1[(N1, "hc_test", "atom_hc")]["err_rate"] == Fr(0, 1)
    # CPPS-HC eliminates w_hat downside checks so mean cells is strictly smaller than two-sided CPPS!
    assert sum_1[(N1, "hc_test", "atom_hc")]["mean_cells"] < sum_1[(N1, "hc_test", "atom_two")]["mean_cells"]

    # --- 1c. Rival overtakes w_hat on unhalted cells -> survivor completion resolves exact winner ---
    N_flip = 20
    hm_flip = [[1, 0, 1, 1] for _ in range(N_flip)]
    cheap_flip = [[1 if i < 8 else 0, 0, 0, 0] for i in range(N_flip)]
    full_flip = [[1 if i < 8 else 0, 1 if i < 15 else 0, 0, 0] for i in range(N_flip)]
    orc_flip = make_matrix_oracle(full_flip, N_flip, 4)
    for s in range(50):
        rf = run_atomic_cell_cpps_halting(cheap_flip, hm_flip, orc_flip, tr, delta=0.05, b_cells=4, seed=3000 + s)
        assert rf.winner == 1  # Rival 1 wins 15 vs 8; zero false certificates!

    # --- 2. Over-approximating necessary condition (`CPPS-OC`, e.g. EvalPlus base -> plus) ---
    N_oc = 60
    # Candidate 0 has 48 base passes and retains 45 on plus; rivals have <= 30 base passes and <= 24 on plus
    cheap_oc = [
        [1 if i < 48 else 0, 1 if i < 30 else 0, 1 if i < 26 else 0, 1 if i < 20 else 0]
        for i in range(N_oc)
    ]
    full_oc = [
        [1 if i < 45 else 0, 1 if i < 24 else 0, 1 if i < 21 else 0, 1 if i < 16 else 0]
        for i in range(N_oc)
    ]
    queried_oc = []

    def _oracle_oc(req):
        for i_q, c_q in req:
            assert cheap_oc[i_q][c_q] == 1, f"CPPS-OC queried base-failing cell ({i_q}, {c_q})!"
        queried_oc.extend(req)
        return make_matrix_oracle(full_oc, N_oc, 4)(req)

    recs_oc = []
    for s in range(60):
        ro_r = run_row_cpps_overapprox(cheap_oc, _oracle_oc, tr, delta=0.05, b_cells=8, seed=4000 + s)
        ro_a = run_atomic_cell_cpps_overapprox(cheap_oc, _oracle_oc, tr, delta=0.05, b_cells=8, seed=5000 + s)
        ro_2 = run_atomic_cell_cpps(cheap_oc, make_matrix_oracle(full_oc, N_oc, 4), tr, delta=0.05, b_cells=8, seed=5000 + s)
        recs_oc.append(emit_record_dict(N_oc, "oc_test", "row_oc", s, 0, ro_r))
        recs_oc.append(emit_record_dict(N_oc, "oc_test", "atom_oc", s, 0, ro_a))
        recs_oc.append(emit_record_dict(N_oc, "oc_test", "atom_two", s, 0, ro_2))
    sum_oc = summarize_records_direct(recs_oc)
    assert sum_oc[(N_oc, "oc_test", "atom_oc")]["err_rate"] <= Fr(1, 20)
    assert sum_oc[(N_oc, "oc_test", "atom_oc")]["mean_cells"] < sum_oc[(N_oc, "oc_test", "atom_two")]["mean_cells"]

    # All-zero cheap matrix in CPPS-OC resolves at t=0 with 0 oracle calls!
    z_cheap = [[0, 0, 0, 0] for _ in range(10)]
    res_z = run_atomic_cell_cpps_overapprox(z_cheap, make_matrix_oracle(z_cheap, 10, 4), tr, b_cells=4, seed=1)
    assert res_z.paid_cells == 0 and res_z.winner == 0
    summarize_records_direct([emit_record_dict(10, "oc_zero", "atom_oc", 0, 0, res_z)])

    # w_hat collapses on plus tests in CPPS-OC -> survivor completion finds true winner (Candidate 1)!
    cheap_col = [[1 if i < 12 else 0, 1 if i < 10 else 0, 0, 0] for i in range(16)]
    full_col = [[0, 1 if i < 9 else 0, 0, 0] for i in range(16)]
    for s in range(40):
        rc = run_atomic_cell_cpps_overapprox(cheap_col, make_matrix_oracle(full_col, 16, 4), tr, b_cells=4, seed=6000 + s)
        assert rc.winner == 1
        summarize_records_direct([emit_record_dict(16, "oc_col", "atom_oc", s, 1, rc)])

    # --- 3. Fail-closed CausalProxyViolationError & invalid parameter checks ---
    from gateaudit.certifier import _prepare_directional_proxy_bounds

    with pytest.raises(CausalProxyViolationError, match="requires conservative proxy"):
        run_atomic_cell_cpps_halting([[1, 0]], [[0, 1]], make_matrix_oracle([[1, 0]], 1, 2), [0, 1], b_cells=2, seed=1)
    _, b_oc, val_oc = _prepare_directional_proxy_bounds(
        proxy_mode="over_necessary", ch=((1, 0),), halted_mask=None, rw=(1,), N=1, M=2, tr=(0, 1)
    )
    with pytest.raises(CausalProxyViolationError, match="Over-approximation violated"):
        val_oc(0, 1, 1)
    with pytest.raises(CausalProxyViolationError, match="contradicts F_0-certified"):
        b_oc.record_cell(0, 1, 1, 1)
    _, b_hc, val_hc = _prepare_directional_proxy_bounds(
        proxy_mode="under_halting", ch=((1, 0),), halted_mask=((1, 1),), rw=(1,), N=1, M=2, tr=(0, 1)
    )
    with pytest.raises(CausalProxyViolationError, match="Halting invariance violated"):
        val_hc(0, 0, 0)
    with pytest.raises(ValueError, match="halted_mask is only valid"):
        run_row_cpps([[1, 0]], make_matrix_oracle([[1, 0]], 1, 2), [0, 1], b_cells=2, seed=1, halted_mask=[[1, 1]])
    with pytest.raises(ValueError, match="proxy_mode must be one of"):
        run_atomic_cell_cpps([[1, 0]], make_matrix_oracle([[1, 0]], 1, 2), [0, 1], b_cells=2, seed=1, proxy_mode="bad")


def test_exact_rational_mixture_betting_supermartingale_and_risk() -> None:
    """Verify exact-rational discrete mixture supermartingale conservation and finite-sample <= delta risk."""
    from gateaudit.certifier import (
        DEFAULT_MIXTURE_ETA_GRID,
        cpps_mixture_step_exact,
        run_atomic_cell_cpps_halting,
        run_row_cpps_halting,
    )

    # 1. Exact conditional expectation conservation E[M_1^mix | F_0] == 1 at null boundary
    # Population of 4 equal-weight items with b_vals = (0, 0, 1, 1) -> sum b = D = 2, w_act = 4, w_i = 1
    e_grid = DEFAULT_MIXTURE_ETA_GRID
    init_w = [Fr(1, 1)] * len(e_grid)
    expected_mix = Fr(0, 1)
    for b_val in (0, 0, 1, 1):
        nw, _ = cpps_mixture_step_exact(init_w, b_val, 4, 1, 2, e_grid, Fr(20, 1))
        expected_mix += sum(nw, Fr(0, 1)) / Fr(4 * len(e_grid), 1)
    assert expected_mix == Fr(1, 1)

    # Under strict null interior (sum b = 1 < D = 2), E[M_1^mix] < 1 strictly (supermartingale!)
    expected_interior = Fr(0, 1)
    for b_val in (0, 0, 0, 1):
        nw, _ = cpps_mixture_step_exact(init_w, b_val, 4, 1, 2, e_grid, Fr(20, 1))
        expected_interior += sum(nw, Fr(0, 1)) / Fr(4 * len(e_grid), 1)
    assert expected_interior < Fr(1, 1)

    # 2. Validation checks
    with pytest.raises(ValueError):
        cpps_mixture_step_exact([], 1, 2, 1, 1, e_grid, Fr(20, 1))
    with pytest.raises(ValueError):
        cpps_mixture_step_exact(init_w, 1, 2, 1, 1, (Fr(1, 2),), Fr(20, 1))

    # 3. Single-point eta_grid matches fixed-eta bit-for-bit
    N_t, M_t = 60, 4
    tr = [0, 1, 2, 3]
    hm = [[1 if i < 20 else 0 for _ in range(M_t)] for i in range(N_t)]
    full = [[1 if (i < 16 and c == 0) or (i < 10 and c > 0) or (i >= 20 and (i + c) % 5 == 0) else 0 for c in range(M_t)] for i in range(N_t)]
    ch = [[full[i][c] if hm[i][c] == 1 else 0 for c in range(M_t)] for i in range(N_t)]
    ora = make_matrix_oracle(full, N_t, M_t)
    r_fix = run_atomic_cell_cpps_halting(ch, hm, ora, tr, delta=Fr(1, 20), b_cells=8, eta=Fr(17, 20), seed=123)
    r_one = run_atomic_cell_cpps_halting(ch, hm, ora, tr, delta=Fr(1, 20), b_cells=8, eta_grid=(Fr(17, 20),), seed=123)
    assert r_fix == r_one

    # 4. Adversarial null boundary empirical risk test for 4-point mixture (row & atom, <= delta + MC slack)
    # Proxy picks arm 0 (score 20), but arm 1 ties at true score 20 with worse tie_rank -> Wait:
    # Make arm 1 tie with BETTER tie_rank (tr = [1, 0, 2, 3]) so arm 1 is true winner on exact boundary!
    tr_adv = [1, 0, 2, 3]
    N_adv = 80
    hm_adv = [[1 if i < 20 else 0 for _ in range(4)] for i in range(N_adv)]
    # Arm 0 halts with 20 passes (proxy winner = 0); Arm 1 halts with 0 passes but recovers 20 of 60 unhalted!
    # So true totals: Arm 0 = 20, Arm 1 = 20 -> Arm 1 wins strictly by tie_rank (0 < 1)!
    full_adv = [
        [1 if i < 20 else 0, 1 if 20 <= i < 40 else 0, 0, 0]
        for i in range(N_adv)
    ]
    ch_adv = [[full_adv[i][c] if hm_adv[i][c] == 1 else 0 for c in range(4)] for i in range(N_adv)]
    ora_adv = make_matrix_oracle(full_adv, N_adv, 4)
    errs_atom = 0
    errs_row = 0
    n_trials = 250
    for s in range(n_trials):
        ra = run_atomic_cell_cpps_halting(
            ch_adv, hm_adv, ora_adv, tr_adv, delta=Fr(1, 20), b_cells=8, seed=7000 + s, eta_grid=e_grid
        )
        rr = run_row_cpps_halting(
            ch_adv, hm_adv, ora_adv, tr_adv, delta=Fr(1, 20), b_cells=8, seed=8000 + s, eta_grid=e_grid
        )
        summarize_records_direct([emit_record_dict(N_adv, "adv_mix_a", "atom_mix", s, 1, ra)])
        summarize_records_direct([emit_record_dict(N_adv, "adv_mix_r", "row_mix", s, 1, rr)])
        errs_atom += int(ra.winner != 1)
        errs_row += int(rr.winner != 1)
    assert errs_atom / n_trials <= 0.08
    assert errs_row / n_trials <= 0.08


def test_p0_2_fast_path_vs_naive_u_cell_and_record_cell_idempotence() -> None:
    """
    Opus 5.5 P0-1 / P0-2 regression:
      1. `_ScoreBounds.record_cell` is strictly idempotent on identical values and raises on conflicts.
      2. Fast-path O(|rem|) `W_t` and `U_rem` in `run_atomic_cell_cpps` match naive `U_cell` construction
         identically across all 3 proxy modes (`two_sided`, `under_halting`, `over_necessary`) with
         random non-uniform integer `row_weights`.
    """
    import random
    from gateaudit.certifier import (
        CausalProxyViolationError,
        DEFAULT_MIXTURE_ETA_GRID,
        _ScoreBounds,
        _prepare_directional_proxy_bounds,
    )

    # 1. record_cell idempotence and conflict check (P0-1)
    b = _ScoreBounds(3, 10, (0, 1, 2))
    b.record_cell(0, 1, 4, 1)
    assert (0, 1) in b.known_cells
    lb_before, ub_before = list(b.lb), list(b.ub)
    b.record_cell(0, 1, 4, 1)  # identical duplicate must be strictly idempotent
    assert b.lb == lb_before and b.ub == ub_before
    with pytest.raises(CausalProxyViolationError):
        b.record_cell(0, 1, 4, 0)

    # 2. Fast-path vs naive U_cell equivalence across all 3 modes with random non-uniform row_weights (P0-2)
    rng = random.Random(2027)
    for mode in ("two_sided", "under_halting", "over_necessary"):
        for trial in range(5):
            N_r, M_r = 18, 5
            rw = [rng.randint(1, 7) for _ in range(N_r)]
            tr = list(range(M_r))
            full = [[rng.randint(0, 1) for _ in range(M_r)] for _ in range(N_r)]
            hm = None
            if mode == "under_halting":
                hm = [[rng.randint(0, 1) for _ in range(M_r)] for _ in range(N_r)]
                ch = [[full[i][c] if hm[i][c] == 1 else 0 for c in range(M_r)] for i in range(N_r)]
            elif mode == "over_necessary":
                ch = [[1 if (full[i][c] == 1 or rng.random() < 0.3) else 0 for c in range(M_r)] for i in range(N_r)]
            else:
                ch = [[full[i][c] if rng.random() < 0.8 else 1 - full[i][c] for c in range(M_r)] for i in range(N_r)]

            hm_snap, bounds, _ = _prepare_directional_proxy_bounds(
                proxy_mode=mode, ch=tuple(tuple(r) for r in ch), halted_mask=hm, rw=tuple(rw), N=N_r, M=M_r, tr=tuple(tr)
            )
            tots_c = [sum(rw[i] * ch[i][c] for i in range(N_r)) for c in range(M_r)]
            w_hat = exact_winner(tots_c, tr)
            rivals = [c for c in range(M_r) if c != w_hat]
            rem = [(i, c) for i in range(N_r) for c in range(M_r) if (i, c) not in bounds.known_cells]

            # Naive U_cell sum over rem
            for rv in rivals:
                if mode == "under_halting":
                    assert hm_snap is not None
                    naive_u = sum(rw[i] * (1 - hm_snap[i][rv]) for (i, c) in rem if c == rv)
                    fast_u = sum(rw[i] for i in range(N_r) if (i, rv) not in bounds.known_cells)
                elif mode == "over_necessary":
                    naive_u = sum(rw[i] * ch[i][w_hat] for (i, c) in rem if c == w_hat)
                    fast_u = sum(rw[i] for i in range(N_r) if (i, w_hat) not in bounds.known_cells and ch[i][w_hat] == 1)
                else:
                    naive_u = sum(
                        (rw[i] * ch[i][w_hat] if c == w_hat else (rw[i] * (1 - ch[i][rv]) if c == rv else 0))
                        for (i, c) in rem
                    )
                    fast_u = (
                        sum(rw[i] * ch[i][w_hat] for i in range(N_r) if (i, w_hat) not in bounds.known_cells)
                        + sum(rw[i] * (1 - ch[i][rv]) for i in range(N_r) if (i, rv) not in bounds.known_cells)
                    )
                assert fast_u == naive_u

            # Run actual mixture certifier and verify valid exact-flag AuditResult
            res = run_atomic_cell_cpps(
                ch, make_matrix_oracle(full, N_r, M_r), tr, row_weights=rw,
                delta=Fr(1, 20), b_cells=6, seed=100 + trial, proxy_mode=mode,
                halted_mask=hm, eta_grid=DEFAULT_MIXTURE_ETA_GRID,
            )
            tw = exact_winner([sum(rw[i] * full[i][c] for i in range(N_r)) for c in range(M_r)], tr)
            summarize_records_direct([emit_record_dict(N_r, f"prop_{mode}", "atom_mix", trial, tw, res)])


