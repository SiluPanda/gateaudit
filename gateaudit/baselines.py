"""
Competitive statistical comparators for GateAudit:
  1. Adaptive-betting weighted-WOR (Stark ALPHA / Shekhar-style predictable null-slack eta_t,
     exact rational wealth, sequential draw updates with paid-wave deterministic precedence).
  2. PULSE-ext (arXiv:2605.10405 Lemma 1 exact finite-population predictable residual correction
     on external S_hat with O(1) running sufficient stats, max-UCB acquisition, zero-denom fallback).
  3. UCB-E (Audibert et al. COLT 2010 / PULSE §4 empirical-mean without-replacement fixed-budget
     baseline; completely separate from PULSE pseudo-observations).
  4. Native PULSE (arXiv:2605.10405 Algorithm 1: frozen low-rank logit item embeddings learned
     strictly from historical checkpoints on the SAME task IDs, equal charged warm-up, and
     periodic wave-start candidate-factor refitting preserving Lemma-1 predictability).
  5. Sequential anytime-valid delta-PAC LUCB comparators with exact-rational stopping verification:
     - WOR-CS LUCB (Waudby-Smith & Ramdas without-replacement betting CS inside batched LUCB,
       M-arm union bound alpha = delta / M).
     - PP-LUCB (Prediction-Powered anytime-valid WOR betting LUCB adapted from Ao et al. 2026 /
       arXiv:2601.21471 using two-sided bounded residuals s* - s_hat in [-1, 1], alpha = delta / M).
"""
from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, fields as dataclass_fields
from fractions import Fraction as Fr
import functools
import hashlib
import math
import random
import secrets
import statistics
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from gateaudit.certifier import (
    AuditResult,
    CausalProxyViolationError,
    DEFAULT_MIXTURE_ETA_GRID,
    OracleFn,
    VALID_PROXY_MODES,
    _ScoreBounds,
    _call_oracle_strict,
    _chunked_survivor_completion,
    _count_tasks,
    _cpps_mixture_step_fast,
    _cpps_step_fast,
    _is_strict_binary,
    _is_strict_bool,
    _is_strict_int,
    _materialize_binary_matrix,
    _prepare_directional_proxy_bounds,
    _snapshot_and_validate,
    _to_strict_unit_fraction,
    _validate_eta_grid,
    exact_winner,
    pps_draw_ordered_batch,
    tie_better,
)


class NativePulseUnavailableError(RuntimeError):
    """Raised when qualifying same-task-ID historical checkpoints are unavailable for Native PULSE."""


def _min_single_loop_max_arm(paid_cells: int, m_cur: int, max_batch: int, n_tasks: int) -> int:
    """
    Exact O(1) minimum possible max per-arm pull count for UCB-E / PULSE-ext across all possible UCB
    trajectories given (paid_cells, M, wave_cap=max_batch, N=n_tasks).
    Wave-loop mechanics:
      1) While unpulled arms remain, each wave round-robins exclusively across unpulled arms.
      2) Once all M arms have >= 1 pull, each wave of size ws concentrates on ONE UCB-winning arm
         (spilling over only if that arm reaches N).
    Since max(counts) - min(counts) < max_batch after phase (1), placing the k_full full waves of size
    max_batch + optional partial wave rem via sorted round-robin (LPT) is 100% exact in O(1) time & memory!
    """
    if paid_cells <= 0 or m_cur <= 0:
        return 0
    if paid_cells <= m_cur:
        return 1
    n_pre = (m_cur - 1) // max_batch if max_batch < m_cur else 0
    ones_cnt = n_pre * max_batch
    unpulled = m_cur - ones_cnt
    paid = ones_cnt
    ws = min(max_batch, paid_cells - paid)
    if ws >= unpulled * n_tasks:
        return n_tasks
    q, r = divmod(ws, unpulled)
    paid += ws
    rem_cells = paid_cells - paid
    if rem_cells == 0:
        return min(n_tasks, q + (1 if r > 0 else 0))
    groups: List[List[int]] = []
    if ones_cnt > 0:
        groups.append([1, ones_cnt])
    if unpulled - r > 0:
        if groups and groups[-1][0] == q:
            groups[-1][1] += unpulled - r
        else:
            groups.append([q, unpulled - r])
    if r > 0:
        if groups and groups[-1][0] == q + 1:
            groups[-1][1] += r
        else:
            groups.append([q + 1, r])
    k_full, rem = divmod(rem_cells, max_batch)
    q_k, r_k = divmod(k_full, m_cur)
    new_groups: List[Tuple[int, int]] = []
    rem_rk = r_k
    for val, cnt in groups:
        take = min(cnt, rem_rk)
        if take > 0:
            new_groups.append((val + max_batch * (q_k + 1), take))
            rem_rk -= take
        left = cnt - take
        if left > 0:
            new_groups.append((val + max_batch * q_k, left))
    min_val = min(v for v, _ in new_groups)
    max_val = max(v for v, _ in new_groups)
    if rem > 0:
        max_val = max(max_val, min_val + rem)
    return min(n_tasks, max_val)


def _spill_wave_sorted_states(
    counts: Tuple[int, ...], ws: int, n_tasks: int, paid_tasks: int
) -> Set[Tuple[int, ...]]:
    """Exact sorted reachable arm-count tuples after assigning one single-arm wave of size `ws`."""
    m_cur = len(counts)
    out: Set[Tuple[int, ...]] = set()
    seen_vals: Set[int] = set()
    for i, v in enumerate(counts):
        if v == n_tasks or v in seen_vals:
            continue
        seen_vals.add(v)
        cap = n_tasks - v
        if ws <= cap:
            nv = v + ws
            if nv <= paid_tasks:
                nxt = list(counts)
                nxt[i] = nv
                out.add(tuple(sorted(nxt)))
        else:
            # Arm i reaches n_tasks; only possible under paid_tasks cap if paid_tasks == n_tasks!
            if n_tasks <= paid_tasks:
                nxt = list(counts)
                nxt[i] = n_tasks
                out.update(_spill_wave_sorted_states(tuple(sorted(nxt)), ws - cap, n_tasks, paid_tasks))
    return out


def _exact_wave_min_fb(
    m_cur: int,
    n_tasks: int,
    paid_cells: int,
    max_batch: int,
    paid_tasks: int,
    w_cand: int,
) -> Optional[int]:
    """
    Exact minimum unavoidable n < 2 fallback count over all structurally reachable wave allocations
    with max(counts) <= paid_tasks. Returns:
      - int >= 0: exact minimum unavoidable fallbacks across reachable allocations <= paid_tasks,
      - -1: NO allocation is reachable with max(counts) <= paid_tasks (infeasible!),
      - None: problem size exceeded exact BFS cap (caller falls back to analytic lower bound).
    """
    if m_cur > 8:
        return None
    if w_cand == 0:
        counts = [0] * m_cur
        unpulled = m_cur
        paid = 0
        while paid < paid_cells and unpulled > 0:
            ws = min(max_batch, paid_cells - paid)
            if ws >= unpulled * n_tasks:
                if n_tasks > paid_tasks:
                    return -1
                s0 = m_cur - unpulled
                for j in range(unpulled):
                    counts[s0 + j] = n_tasks
                rem_ws = ws - unpulled * n_tasks
                unpulled = 0
                paid += ws
                if rem_ws > 0:
                    st_set = _spill_wave_sorted_states(tuple(sorted(counts)), rem_ws, n_tasks, paid_tasks)
                    if not st_set:
                        return -1
                    init_states = st_set
                    break
            else:
                q, r = divmod(ws, unpulled)
                s0 = m_cur - unpulled
                for j in range(unpulled):
                    counts[s0 + j] = q + (1 if j < r else 0)
                unpulled -= min(unpulled, ws)
                paid += ws
        else:
            if max(counts) > paid_tasks:
                return -1
            init_states = {tuple(sorted(counts))}
        rem_cells = paid_cells - paid
    else:
        if w_cand > paid_tasks:
            return -1
        init_states = {(w_cand,) * m_cur}
        rem_cells = paid_cells - w_cand * m_cur

    if rem_cells == 0:
        return min(sum(min(v - w_cand, 2) for v in s) for s in init_states)

    n_post_waves = (rem_cells + max_batch - 1) // max_batch
    if n_post_waves > 32:
        return None

    states = init_states
    rem_left = rem_cells
    while rem_left > 0:
        ws = min(max_batch, rem_left)
        rem_left -= ws
        nxt_states: Set[Tuple[int, ...]] = set()
        for s in states:
            nxt_states.update(_spill_wave_sorted_states(s, ws, n_tasks, paid_tasks))
            if len(nxt_states) > 4096:
                return None
        if not nxt_states:
            return -1
        states = nxt_states
    return min(sum(min(v - w_cand, 2) for v in s) for s in states)


def _pulse_ext_min_unavoidable_fallbacks(
    paid_cells: int, m_cur: int, paid_tasks: int, max_batch: int, n_tasks: Optional[int]
) -> int:
    if paid_cells <= m_cur:
        base_min = paid_cells
    else:
        extra_pulls = paid_cells - m_cur
        min_second = (extra_pulls + (paid_tasks - 2)) // (paid_tasks - 1)
        base_min = max(m_cur + min_second, min(max_batch, 2 * m_cur))
    # Simulate exact O(M) unpulled-phase round-robin waves + analytic post-wave block bound (valid for ANY M!):
    eff_n = n_tasks if n_tasks is not None else paid_tasks
    counts = [0] * m_cur
    unpulled = m_cur
    paid = 0
    while paid < paid_cells and unpulled > 0:
        ws = min(max_batch, paid_cells - paid)
        if ws >= unpulled * eff_n:
            if n_tasks is not None and eff_n > paid_tasks:
                return paid_cells + 1
            unpulled_fb = sum(min(c, 2) for c in counts[: m_cur - unpulled]) + unpulled * min(eff_n, 2)
            base_min = max(base_min, unpulled_fb)
            paid = paid_cells
            unpulled = 0
            break
        q, r = divmod(ws, unpulled)
        s0 = m_cur - unpulled
        for j in range(unpulled):
            counts[s0 + j] = q + (1 if j < r else 0)
        unpulled -= min(unpulled, ws)
        paid += ws
    if n_tasks is not None and max(counts) > paid_tasks:
        return paid_cells + 1
    unpulled_fb = sum(min(c, 2) for c in counts)
    base_min = max(base_min, unpulled_fb)
    rem_cells = paid_cells - paid
    if rem_cells > 0 and n_tasks is not None:
        already2 = [c for c in counts if c >= 2]
        n_one = sum(1 for c in counts if c == 1)
        if paid_tasks < n_tasks:
            # When paid_tasks < n_tasks, post-waves NEVER spill across arms!
            # Exact O(M) necessary-and-sufficient wave-block + tail feasibility over arms starting at c==1:
            # subset S absorbs k_full waves of size max_batch and one tail of size rem_tail > 0 iff
            # sum_{i in S} q_i >= k_full + 1, OR (any(r_i >= rem_tail) and sum_{i in S} q_i >= k_full).
            k_full, rem_tail = divmod(rem_cells, max_batch)
            q_a2 = sum((paid_tasks - c) // max_batch for c in already2)
            slack_a2 = any((paid_tasks - c) % max_batch >= rem_tail for c in already2)
            cap_one = paid_tasks - 1
            q_one = cap_one // max_batch
            r_one = cap_one % max_batch
            min_h: Optional[int] = None
            for h in range(n_one + 1):
                q_tot = q_a2 + h * q_one
                if rem_tail == 0:
                    ok_h = q_tot >= k_full
                else:
                    has_slack = slack_a2 or (h > 0 and r_one >= rem_tail)
                    ok_h = (q_tot >= k_full + 1) or (has_slack and q_tot >= k_full)
                if ok_h:
                    min_h = h
                    break
            if min_h is None:
                return paid_cells + 1
            base_min = max(base_min, unpulled_fb + min_h)
        else:
            # paid_tasks == n_tasks (spilling allowed): check minimum count==1 arms required by total capacity
            rem_need_one = max(0, rem_cells - sum(paid_tasks - c for c in already2))
            if rem_need_one > 0:
                if paid_tasks <= 1:
                    return paid_cells + 1
                h_spill = (rem_need_one + (paid_tasks - 2)) // (paid_tasks - 1)
                if h_spill > n_one:
                    return paid_cells + 1
                base_min = max(base_min, unpulled_fb + h_spill)
    if n_tasks is not None:
        exact_min = _exact_wave_min_fb(m_cur, n_tasks, paid_cells, max_batch, paid_tasks, w_cand=0)
        if exact_min == -1:
            return paid_cells + 1  # infeasible allocation
        if exact_min is not None:
            return max(base_min, exact_min)
    return base_min


def _native_pulse_jointly_feasible(
    paid_cells: int,
    m_cur: int,
    paid_tasks: int,
    paid_waves: int,
    max_batch: int,
    fallbacks: int,
    n_tasks: Optional[int],
) -> bool:
    """
    Exact joint feasibility check for Native-PULSE-adapted across equal warmups w >= 1:
      - Separate warmup chunked loop (`w * M`) and post-warmup chunked loop (`post = paid_cells - w * M`)
        sharing one fixed wave cap `b_cells`, which attains `(paid_waves, max_batch)` iff
        `max_batch <= max(w * M, post)` and `paid_waves == ceil(w*M/max_batch) + ceil(post/max_batch)`.
      - Exact reachable single-arm wave allocation + unavoidable post-warmup `n < 2` fallback lower bound.
      - O(M) exact sub-interval endpoint search across ALL warm/post/residue breakpoints for huge warmups!
    """
    w_hi = min(paid_tasks, (paid_cells - fallbacks) // m_cur)
    if w_hi < 1:
        return False
    w_tot = (paid_cells + max_batch - 1) // max_batch
    if paid_waves not in (w_tot, w_tot + 1):
        return False

    def _w_ok(w_cand: int) -> bool:
        if w_cand < 1 or w_cand > w_hi:
            return False
        warm = w_cand * m_cur
        post = paid_cells - warm
        if fallbacks > post:
            return False
        if max_batch > max(warm, post):
            return False
        w_waves = (warm + max_batch - 1) // max_batch
        p_waves = 0 if post == 0 else (post + max_batch - 1) // max_batch
        if paid_waves != (w_waves + p_waves):
            return False
        if post == 0:
            min_fb = 0
        else:
            cap_post = paid_tasks - w_cand
            if cap_post <= 1:
                min_fb = post
            else:
                min_fb = 2 * (post // cap_post) + min(post % cap_post, 2)
            # Analytic non-spilling post-wave + tail block bound (exact for ANY M & any n_post_waves!):
            if n_tasks is not None and paid_tasks < n_tasks and max_batch >= 2:
                k_f, rem_t = divmod(post, max_batch)
                w_cap_arm = cap_post // max_batch
                r_cap_arm = cap_post % max_batch
                if k_f == 0:
                    if cap_post < rem_t:
                        return False
                    min_fb = max(min_fb, min(rem_t, 2))
                else:
                    if w_cap_arm == 0:
                        return False
                    h_full = (k_f + w_cap_arm - 1) // w_cap_arm
                    if h_full > m_cur:
                        return False
                    if rem_t == 0 or (h_full * w_cap_arm >= k_f + 1) or (r_cap_arm >= rem_t):
                        min_fb = max(min_fb, 2 * h_full)
                    else:
                        if h_full + 1 > m_cur:
                            return False
                        min_fb = max(min_fb, 2 * h_full + min(rem_t, 2))
        if fallbacks < min_fb:
            return False
        if n_tasks is not None and post > 0:
            k_full, rem = divmod(post, max_batch)
            q_k, r_k = divmod(k_full, m_cur)
            if rem == 0:
                max_arm = w_cand + max_batch * (q_k + (1 if r_k > 0 else 0))
            elif r_k == 0:
                max_arm = w_cand + q_k * max_batch + rem
            else:
                max_arm = w_cand + (q_k + 1) * max_batch
            if min(n_tasks, max_arm) > paid_tasks:
                return False
            exact_fb = _exact_wave_min_fb(m_cur, n_tasks, paid_cells, max_batch, paid_tasks, w_cand=w_cand)
            if exact_fb == -1 or (exact_fb is not None and fallbacks < exact_fb):
                return False
        return True

    if w_hi <= 16384:
        return any(_w_ok(w_c) for w_c in range(w_hi, 0, -1))
    # For arbitrarily large w_hi: between consecutive warm/post/residue breakpoints (q*B, q*B + r_p, C - j*B),
    # (w_waves + p_waves) is constant, max_arm(w) is monotone, and min_fb(w) is non-increasing in w!
    # Therefore EVERY feasible period-B class attains feasibility at an exact O(M) sub-interval endpoint!
    step = max_batch // math.gcd(max_batch, m_cur)
    r_p = paid_cells % max_batch
    cands: Set[int] = {1, w_hi}

    def _add_nbhd(w_val: int) -> None:
        for off in (-1, 0, 1):
            wc = w_val + off
            if 1 <= wc <= w_hi:
                cands.add(wc)

    # 1) Step-aligned multiples near w_hi and 1:
    w_zero_top = (w_hi // step) * step
    for k in range(0, m_cur + 3):
        _add_nbhd(w_zero_top - k * step)
        _add_nbhd((k + 1) * step)
    # 2) Warm-block boundaries: warm = q*B and warm = q*B + r_p near w_hi and 1:
    q_hi = (w_hi * m_cur) // max_batch
    for q in list(range(max(0, q_hi - 2 * m_cur - 3), q_hi + 2)) + list(range(0, 2 * m_cur + 3)):
        _add_nbhd((q * max_batch) // m_cur)
        if r_p > 0:
            _add_nbhd((q * max_batch + r_p) // m_cur)
    # 3) Post-block boundaries: post = j*B near w_hi and 1:
    j_hi = (paid_cells - w_hi * m_cur) // max_batch
    j_lo = (paid_cells - m_cur) // max_batch
    for j in list(range(max(0, j_hi - 1), j_hi + 2 * m_cur + 4)) + list(
        range(max(0, j_lo - 2 * m_cur - 3), j_lo + 2)
    ):
        _add_nbhd((paid_cells - j * max_batch) // m_cur)
    # 4) max(warm, post) == B boundaries:
    _add_nbhd((max_batch + m_cur - 1) // m_cur)
    _add_nbhd((paid_cells - max_batch) // m_cur)

    if any(_w_ok(w_c) for w_c in sorted(cands, reverse=True)):
        return True
    span = min(w_hi, step, 2048)
    if any(_w_ok(w_c) for w_c in range(w_hi - 1, max(1, w_hi - span) - 1, -1)):
        return True
    return any(_w_ok(w_c) for w_c in range(2, min(w_hi, 1 + span)))


def _two_var_diophantine_feasible(
    lo0: int, hi0: int, d0: int, lo1: int, hi1: int, d1: int, target: int
) -> bool:
    """Exact O(log d) check: exists n0 in [lo0, hi0] (d0 | n0), n1 in [lo1, hi1] (d1 | n1) with n0 + n1 == target."""
    g = math.gcd(d0, d1)
    if target % g != 0:
        return False
    d0p = d0 // g
    d1p = d1 // g
    tp = target // g
    a0 = (tp * pow(d0p, -1, d1p)) % d1p
    base_n0 = a0 * d0
    lcm_d = d0p * d1
    L = max(lo0, target - hi1)
    R = min(hi0, target - lo1)
    if L > R:
        return False
    first_n0 = L + ((base_n0 - L) % lcm_d)
    return first_n0 <= R


def _min_k_mod_interval(a: int, m: int, l: int, r: int) -> Optional[int]:
    """Exact O(log m) smallest integer k >= 0 with l <= (k * a) % m <= r, for 0 <= l <= r < m."""
    if l == 0:
        return 0
    a %= m
    if a == 0:
        return None
    k_direct = (l + a - 1) // a
    if k_direct * a <= r:
        return k_direct
    q_min = _min_k_mod_interval(m % a, a, (-r) % a, (-l) % a)
    if q_min is None:
        return None
    return (q_min * m + l + a - 1) // a


def _two_var_interval_diophantine_feasible(
    lo0: int, hi0: int, d0: int, lo1: int, hi1: int, d1: int, L: int, R: int
) -> bool:
    """
    Exact O(log min(d0, d1)) check: exists n0 in [lo0, hi0] (d0 | n0), n1 in [lo1, hi1] (d1 | n1)
    with L <= n0 + n1 <= R (for arbitrary integer magnitudes and interval widths!).
    """
    if L > R or lo0 > hi0 or lo1 > hi1:
        return False
    A = (hi0 - lo0) // d0
    B = (hi1 - lo1) // d1
    L_s = L - lo0 - lo1
    R_s = R - lo0 - lo1
    if R_s < 0 or L_s > A * d0 + B * d1:
        return False
    L_s = max(0, L_s)
    R_s = min(A * d0 + B * d1, R_s)
    g = math.gcd(d0, d1)
    L_g = (L_s + g - 1) // g
    R_g = R_s // g
    if L_g > R_g:
        return False
    s0 = d0 // g
    s1 = d1 // g
    if s0 > s1:
        s0, s1, A, B = s1, s0, B, A
    # Now 1 <= s0 <= s1 and gcd(s0, s1) == 1. Bound b in [b_min, b_max]:
    b_min = max(0, (L_g - A * s0 + s1 - 1) // s1)
    b_max = min(B, R_g // s1)
    if b_min > b_max:
        return False
    width = R_g - L_g
    if width >= s0 - 1:
        return True
    L_p = L_g - b_min * s1
    s_lo = L_p % s0
    s_hi = (L_p + width) % s0
    if s_lo == 0 or s_lo > s_hi:
        return True
    k_min = _min_k_mod_interval(s1 % s0, s0, s_lo, s_hi)
    return k_min is not None and k_min <= (b_max - b_min)


def _mult_sum_feasible(
    steps: Sequence[Tuple[int, int, int]],
    ones_count: int,
    one_lo: int,
    one_hi: int,
    target: int,
    _depth: int = 0,
) -> bool:
    """
    Check if there exist integers x_i in [lo_i, hi_i] (x_i % step_i == 0) for each (lo_i, hi_i, step_i)
    in `steps`, plus `ones_count` integers in [one_lo, one_hi], summing to `target`.
    Performs exact equal-step merging + iterative CRT modular elimination, O(log d) exact 2-variable
    Linear Diophantine solving, exact bitmask DP for target <= 65536, and sparse partial-sum + 2-var leaf.
    """
    min_ones = ones_count * one_lo
    max_ones = ones_count * one_hi
    if not steps:
        return min_ones <= target <= max_ones
    # Exact equal-step merging: sums of multiples of the same step `st` form an exact contiguous progression.
    by_step: Dict[int, List[int]] = {}
    for lo, hi, st in steps:
        if lo > hi:
            return False
        hi_aligned = lo + ((hi - lo) // st) * st
        if st in by_step:
            by_step[st][0] += lo
            by_step[st][1] += hi_aligned
        else:
            by_step[st] = [lo, hi_aligned]
    merged: List[Tuple[int, int, int]] = [(lh[0], lh[1], st) for st, lh in by_step.items()]
    shift = sum(lo for lo, _, _ in merged)
    adj_target = target - shift
    cur_terms: List[Tuple[int, int]] = [(hi - lo, st) for lo, hi, st in merged]  # x'_i in [0, ub_i], st | x'_i, st | ub_i
    max_sum = sum(ub for ub, _ in cur_terms)
    if adj_target < min_ones or max_sum + max_ones < adj_target:
        return False

    # Iterative CRT modular elimination & exact gcd scaling when ones_count == 0: for each term j,
    # g_other = gcd(other steps) forces x'_j ≡ adj_target (mod g_other) and st_j | x'_j.
    if ones_count == 0:
        changed = True
        while changed and len(cur_terms) >= 2:
            changed = False
            g_all = math.gcd(*(st for _, st in cur_terms))
            if adj_target % g_all != 0:
                return False
            if g_all > 1:
                adj_target //= g_all
                cur_terms = [(ub // g_all, st // g_all) for ub, st in cur_terms]
                changed = True
            next_terms: List[Tuple[int, int]] = []
            for idx_j, (ub_j, st_j) in enumerate(cur_terms):
                g_other = math.gcd(*(cur_terms[idx_k][1] for idx_k in range(len(cur_terms)) if idx_k != idx_j))
                if g_other > 1:
                    g_j = math.gcd(st_j, g_other)
                    if adj_target % g_j != 0:
                        return False
                    mod_q = g_other // g_j
                    if mod_q > 1:
                        st_red = st_j // g_j
                        t_red = (adj_target // g_j) % mod_q
                        k0 = (t_red * pow(st_red, -1, mod_q)) % mod_q
                        x0 = k0 * st_j
                        new_st = st_j * mod_q
                        if x0 > ub_j:
                            return False
                        new_ub = ((ub_j - x0) // new_st) * new_st
                        adj_target -= x0
                        if adj_target < 0:
                            return False
                        changed = True
                        if new_ub > 0:
                            next_terms.append((new_ub, new_st))
                        continue
                if ub_j > 0:
                    next_terms.append((ub_j, st_j))
            # Re-merge any equal steps produced by CRT lifting
            if changed:
                re_by: Dict[int, int] = {}
                for ub_m, st_m in next_terms:
                    re_by[st_m] = re_by.get(st_m, 0) + ub_m
                cur_terms = [(ub_m, st_m) for st_m, ub_m in re_by.items() if ub_m > 0]
                if adj_target < 0 or sum(ub_m for ub_m, _ in cur_terms) < adj_target:
                    return False

    cur_terms = [(ub, st) for ub, st in cur_terms if ub > 0]
    if not cur_terms:
        return min_ones <= adj_target <= max_ones
    max_sum = sum(ub for ub, _ in cur_terms)
    min_st = min(st for _, st in cur_terms)
    if ones_count == 0:
        g_all = math.gcd(*(st for _, st in cur_terms))
        if adj_target % g_all != 0:
            return False
        if g_all > 1:
            adj_target //= g_all
            cur_terms = [(ub // g_all, st // g_all) for ub, st in cur_terms]
            max_sum //= g_all
            min_st //= g_all
        # Exact complement symmetry: y_i = ub_i - x'_i (st_i | ub_i) preserves [0, ub_i] & divisibility!
        if max_sum - adj_target < adj_target:
            adj_target = max_sum - adj_target
        if adj_target == 0:
            return True
        if adj_target < min_st:
            return False
    norm_steps: List[Tuple[int, int, int]] = [(0, ub, st) for ub, st in cur_terms]
    if len(norm_steps) == 1:
        lo0, hi0, st0 = norm_steps[0]
        L = max(lo0, adj_target - max_ones)
        R = min(hi0, adj_target - min_ones)
        if L > R:
            return False
        first_x = ((L + st0 - 1) // st0) * st0
        return first_x <= R
    if len(norm_steps) == 2 and ones_count == 0:
        (lo0, hi0, st0), (lo1, hi1, st1) = norm_steps
        return _two_var_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, adj_target)
    lo_rem = max(0, adj_target - max_ones)
    hi_rem = min(max_sum, adj_target - min_ones)
    if hi_rem < lo_rem:
        return False
    if lo_rem == 0 or hi_rem == max_sum:
        return True
    # Mirror interval [lo_rem, hi_rem] -> [max_sum - hi_rem, max_sum - lo_rem] when smaller upper bound!
    if (max_sum - lo_rem) < hi_rem:
        lo_rem, hi_rem = max_sum - hi_rem, max_sum - lo_rem
    if hi_rem < min_st:
        return False
    if hi_rem <= 65536:
        # Exact O(log(ub/st)) binary-splitting bounded-knapsack bitmask DP!
        mask = (1 << (hi_rem + 1)) - 1
        reach = 1
        for lo, hi, st in norm_steps:
            cnt = min(hi, hi_rem) // st
            pw = 1
            while cnt > 0:
                take = min(pw, cnt)
                reach |= (reach << (take * st)) & mask
                cnt -= take
                pw <<= 1
        window = ((1 << (hi_rem - lo_rem + 1)) - 1) << lo_rem
        return (reach & window) != 0
    # Exact O(m) convex/concave total-count bounds S = sum(x_i) where n_i = x_i * st_i, 0 <= x_i <= U_i:
    # f_max(S) (greedy descending st_i) is concave and f_min(S) (greedy ascending st_i) is convex.
    # A solution exists ONLY IF S_low_exact <= S_high_exact, and if either greedy boundary hits [lo_rem, hi_rem]
    # we immediately have an explicit feasible integer allocation!
    clamped_steps: List[Tuple[int, int, int]] = [
        (lo, lo + ((min(hi, hi_rem) - lo) // st) * st, st) for lo, hi, st in norm_steps
    ]
    caps_desc = sorted(((st, (hi - lo) // st) for lo, hi, st in clamped_steps), reverse=True)
    caps_asc = list(reversed(caps_desc))
    # Minimum S such that f_max(S) >= lo_rem:
    rem_need_lo = lo_rem
    s_low_exact = 0
    f_max_at_s_low = 0
    for st_v, u_v in caps_desc:
        if rem_need_lo <= 0:
            break
        take_u = min(u_v, (rem_need_lo + st_v - 1) // st_v)
        s_low_exact += take_u
        f_max_at_s_low += take_u * st_v
        rem_need_lo -= take_u * st_v
    if rem_need_lo > 0:
        return False
    if lo_rem <= f_max_at_s_low <= hi_rem:
        return True
    # Maximum S such that f_min(S) <= hi_rem:
    rem_allow_hi = hi_rem
    s_high_exact = 0
    f_min_at_s_high = 0
    for st_v, u_v in caps_asc:
        if rem_allow_hi < st_v:
            break
        take_u = min(u_v, rem_allow_hi // st_v)
        s_high_exact += take_u
        f_min_at_s_high += take_u * st_v
        rem_allow_hi -= take_u * st_v
    if lo_rem <= f_min_at_s_high <= hi_rem:
        return True
    if s_low_exact > s_high_exact:
        return False
    # Exact universal difference-GCD modular S-filter:
    # Let g_diff = gcd(st_i - st_0). Every sum x_i*st_i == S*st_0 (mod g_diff), so S in [s_low_exact, s_high_exact]
    # must satisfy (S*st_0 - lo_rem) % g_diff <= hi_rem - lo_rem (checked in O(log g_diff) via _floor_sum!).
    forced_s_cands: Optional[List[int]] = None
    if len(caps_asc) >= 2:
        st_0_g = caps_asc[0][0]
        g_diff = math.gcd(*(st_v - st_0_g for st_v, _ in caps_asc[1:]))
        if g_diff > 1:
            w_int = hi_rem - lo_rem
            if w_int < g_diff - 1:
                a_g = st_0_g % g_diff
                b0_g = (s_low_exact * a_g - lo_rem) % g_diff
                n_s_g = s_high_exact - s_low_exact + 1
                hits_g = (
                    _floor_sum(n_s_g, g_diff, a_g, b0_g + g_diff)
                    - _floor_sum(n_s_g, g_diff, a_g, b0_g + g_diff - w_int - 1)
                )
                if hits_g <= 0:
                    return False
                if w_int == 0:
                    gg_d = math.gcd(a_g, g_diff)
                    if (lo_rem % gg_d) != 0:
                        return False
                    mod_s = g_diff // gg_d
                    r_s = ((lo_rem // gg_d) * pow((a_g // gg_d) % mod_s, -1, mod_s)) % mod_s
                    s_first_g = s_low_exact + ((r_s - s_low_exact) % mod_s)
                    if s_first_g > s_high_exact:
                        return False
                    if (s_high_exact - s_first_g) // mod_s + 1 <= 64:
                        forced_s_cands = list(range(s_first_g, s_high_exact + 1, mod_s))
    # Exact dual-anchor shifted-residual solver when S = sum(x_i) is tightly constrained
    # (either small span <= 64 OR <= 64 congruence-forced S candidates!):
    if ((s_high_exact - s_low_exact) <= 64 or forced_s_cands is not None) and len(caps_asc) >= 2:
        s_iter = forced_s_cands if forced_s_cands is not None else range(s_low_exact, s_high_exact + 1)
        st_min_c, u_min_c = caps_asc[0]
        st_max_c, u_max_c = caps_asc[-1]
        bot_caps = [(st_v - st_min_c, u_v) for st_v, u_v in caps_asc[1:]]
        top_caps = sorted(((st_max_c - st_v, u_v) for st_v, u_v in caps_asc[:-1]))
        allow_rec = _depth < 8 and len(s_iter) <= 5

        def _check_shifted_side(
            anchor_u: int,
            other_caps: List[Tuple[int, int]],
            r_lo_s: int,
            r_hi_s: int,
            s_cand: int,
        ) -> Optional[bool]:
            if r_hi_s < 0:
                return False
            c_min = max(0, s_cand - anchor_u)
            c_max = min(s_cand, sum(u_v for _, u_v in other_caps))
            if c_min > c_max:
                return False
            d_min_p = other_caps[0][0]
            d_max_p = other_caps[-1][0]
            if r_hi_s < c_min * d_min_p or r_lo_s > c_max * d_max_p:
                return False
            if r_lo_s == 0 and c_min == 0:
                return True
            r_lo_eff = max(r_lo_s, c_min * d_min_p)
            if r_lo_eff > r_hi_s or r_hi_s < d_min_p:
                return False
            g_s = math.gcd(*(dp for dp, _ in other_caps))
            if ((r_lo_eff + g_s - 1) // g_s) * g_s > r_hi_s:
                return False
            if c_min == 0 and (r_hi_s // d_min_p) <= c_max:
                if r_hi_s <= 65536:
                    mask_s = (1 << (r_hi_s + 1)) - 1
                    reach_s = 1
                    for dp, up in other_caps:
                        cnt = min(up, r_hi_s // dp)
                        pw = 1
                        while cnt > 0:
                            take = min(pw, cnt)
                            reach_s |= (reach_s << (take * dp)) & mask_s
                            cnt -= take
                            pw <<= 1
                    win_s = ((1 << (r_hi_s - r_lo_eff + 1)) - 1) << r_lo_eff
                    return (reach_s & win_s) != 0
                if allow_rec:
                    one_slack = r_hi_s - r_lo_eff
                    sub_steps: List[Tuple[int, int, int]] = []
                    for dp, up in other_caps:
                        if up <= 0 or dp > r_hi_s:
                            continue
                        if dp == 1:
                            one_slack += min(up, r_hi_s)
                        else:
                            sub_steps.append((0, min(up, r_hi_s // dp) * dp, dp))
                    if one_slack == 0:
                        if not sub_steps:
                            return False
                        return _mult_sum_feasible(sub_steps, 0, 0, 0, r_hi_s, _depth + 1)
                    return _mult_sum_feasible(sub_steps, 1, 0, one_slack, r_hi_s, _depth + 1)
            elif c_min == 0 and r_hi_s <= 8192:
                inf_c = c_max + 1
                min_cnt = [inf_c] * (r_hi_s + 1)
                min_cnt[0] = 0
                for dp, up in other_caps:
                    cnt = min(up, c_max, r_hi_s // dp)
                    pw = 1
                    while cnt > 0:
                        take = min(pw, cnt)
                        step_v = take * dp
                        for vv in range(r_hi_s, step_v - 1, -1):
                            cand_c = min_cnt[vv - step_v] + take
                            if cand_c < min_cnt[vv]:
                                min_cnt[vv] = cand_c
                        cnt -= take
                        pw <<= 1
                return any(min_cnt[vv] <= c_max for vv in range(r_lo_eff, r_hi_s + 1))
            return None

        any_s_possible = False
        for s_cand in s_iter:
            res_bot = _check_shifted_side(
                u_min_c, bot_caps, max(0, lo_rem - s_cand * st_min_c), hi_rem - s_cand * st_min_c, s_cand
            )
            if res_bot is True:
                return True
            if res_bot is False:
                continue
            res_top = _check_shifted_side(
                u_max_c, top_caps, max(0, s_cand * st_max_c - hi_rem), s_cand * st_max_c - lo_rem, s_cand
            )
            if res_top is True:
                return True
            if res_top is False:
                continue
            any_s_possible = True
        if not any_s_possible:
            return False
    # Sparse exact partial-sum with exact suffix-capacity pruning + O(log d) 2-variable linear Diophantine leaf.
    ordered = sorted(clamped_steps, key=lambda item: (item[1] - item[0]) // item[2])
    prefix = ordered[:-2]
    (lo0, hi0, st0), (lo1, hi1, st1) = ordered[-2], ordered[-1]
    min_last2 = lo0 + lo1
    max_last2 = hi0 + hi1
    # Fast exact streaming & O(log d)-jumping solver for m == 3 terms (len(prefix) == 1):
    if len(prefix) == 1:
        p_lo, p_hi, p_st = prefix[0]
        val_lo = max(p_lo, lo_rem - max_last2)
        val_lo = ((val_lo + p_st - 1) // p_st) * p_st
        val_hi = min(p_hi, hi_rem - min_last2)
        if val_lo > val_hi:
            return False
        n_stream = (val_hi - val_lo) // p_st + 1
        if n_stream <= 262_144:
            if ones_count == 0:
                for val in range(val_lo, val_hi + 1, p_st):
                    if _two_var_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lo_rem - val):
                        return True
                return False
            for val in range(val_lo, val_hi + 1, p_st):
                lp = max(lo0 + lo1, lo_rem - val)
                rp = min(hi0 + hi1, hi_rem - val)
                if lp <= rp and _two_var_interval_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lp, rp):
                    return True
            return False
        if ones_count == 0 and lo0 == 0 and lo1 == 0:
            # Exact O(log d)-jumping 3-term linear Diophantine solver: x*p_st + y*st0 + z*st1 == lo_rem
            x_lo = val_lo // p_st
            x_hi = val_hi // p_st
            u0 = hi0 // st0
            u1 = hi1 // st1
            g01 = math.gcd(st0, st1)
            if g01 > 1:
                x_mod = (lo_rem * pow(p_st, -1, g01)) % g01
                x_start = x_lo + ((x_mod - x_lo) % g01)
                if x_start > x_hi:
                    return False
                t_max = (x_hi - x_start) // g01
            else:
                x_start = x_lo
                t_max = x_hi - x_lo
            d1 = st0 // g01
            d2 = st1 // g01
            r0_full = (lo_rem - x_start * p_st) // g01
            max_r2 = u0 * d1 + u1 * d2
            t_lo = max(0, (r0_full - max_r2 + p_st - 1) // p_st)
            t_hi = min(t_max, r0_full // p_st)
            if t_lo > t_hi:
                return False
            r0 = r0_full - t_lo * p_st
            n_t = t_hi - t_lo
            # Orient so u0 / d2 <= u1 / d1 (tightest residue window mod d2):
            if u1 * d2 < u0 * d1:
                d1, d2 = d2, d1
                u0, u1 = u1, u0
            if u0 >= d2 - 1 and u1 >= d1 - 1:
                frob = (d1 - 1) * (d2 - 1)
                t_f_lo = max(0, (r0 - (max_r2 - frob) + p_st - 1) // p_st)
                t_f_hi = min(n_t, (r0 - frob) // p_st)
                if t_f_lo <= t_f_hi:
                    if _two_var_diophantine_feasible(0, u0 * d1, d1, 0, u1 * d2, d2, r0 - t_f_lo * p_st):
                        return True
            if u0 < d2 - 1:
                inv_d1 = pow(d1, -1, d2)
                y_cur = (r0 * inv_d1) % d2
                step_y = ((-p_st) * inv_d1) % d2
                t_cur = 0
                jumps = 0
                while t_cur <= n_t and jumps < 500_000:
                    jumps += 1
                    if y_cur <= u0:
                        rem_z = (r0 - t_cur * p_st) - d1 * y_cur
                        if 0 <= rem_z <= u1 * d2:
                            return True
                        t_cur += 1
                        y_cur = (y_cur + step_y) % d2
                    else:
                        dt = _min_k_mod_interval(step_y, d2, d2 - y_cur, d2 - y_cur + u0)
                        if dt is None:
                            return False
                        t_cur += dt
                        y_cur = (y_cur + dt * step_y) % d2
                if t_cur > n_t:
                    return False
    # Suffix capacities for exact pruning of unreachable partial sums in prefix:
    suf_max: List[int] = [0] * (len(prefix) + 1)
    suf_max[len(prefix)] = max_last2
    for idx_p in range(len(prefix) - 1, -1, -1):
        suf_max[idx_p] = suf_max[idx_p + 1] + prefix[idx_p][1]
    partial: Set[int] = {0}
    sparse_exact = True
    for idx_p, (lo, hi, st) in enumerate(prefix):
        nxt_p: Set[int] = set()
        rem_cap_after = suf_max[idx_p + 1]
        limit_p = hi_rem - min_last2
        for base_s in partial:
            val_lo = max(lo, lo_rem - rem_cap_after - base_s)
            val_lo = ((val_lo + st - 1) // st) * st
            val_hi = min(hi, limit_p - base_s)
            if val_lo > val_hi:
                continue
            for val in range(val_lo, val_hi + 1, st):
                nxt_p.add(base_s + val)
                if len(nxt_p) > 131_072:
                    sparse_exact = False
                    break
            if not sparse_exact:
                break
        if not sparse_exact:
            break
        partial = nxt_p
        if not partial:
            return False
    if sparse_exact:
        if ones_count == 0:
            for p_sum in partial:
                if _two_var_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lo_rem - p_sum):
                    return True
            return False
        # ones_count > 0: exact O(log min(st0, st1)) 2-variable interval Diophantine leaf!
        for p_sum in partial:
            lp = max(lo0 + lo1, lo_rem - p_sum)
            rp = min(hi0 + hi1, hi_rem - p_sum)
            if lp <= rp and _two_var_interval_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lp, rp):
                return True
        return False
    # Constructive witness probes before failing closed (NEVER certify an unverified receipt on cap hit!):
    if prefix:
        cand_psums: Set[int] = set()
        for frac_num, frac_den in ((0, 1), (1, 1), (1, 2), (1, 3), (2, 3), (1, 4), (3, 4)):
            acc = 0
            for lo_p, hi_p, st_p in prefix:
                u_p = (hi_p - lo_p) // st_p
                k_p = (u_p * frac_num) // frac_den
                acc += lo_p + k_p * st_p
            cand_psums.add(acc)
        # Proportional-to-target greedy prefix sums:
        tot_cap = sum(hi_p for _, hi_p, _ in ordered)
        if tot_cap > 0:
            for tgt_c in (lo_rem, (lo_rem + hi_rem) // 2, hi_rem):
                acc = 0
                for lo_p, hi_p, st_p in prefix:
                    want = (hi_p * tgt_c) // tot_cap
                    want = max(lo_p, min(hi_p, ((want // st_p) * st_p)))
                    acc += want
                cand_psums.add(acc)
                # Neighbor steps around proportional prefix sum:
                for _, hi_p, st_p in prefix[:4]:
                    if acc + st_p <= hi_rem - min_last2:
                        cand_psums.add(acc + st_p)
                    if acc - st_p >= 0:
                        cand_psums.add(acc - st_p)
        for p_sum in cand_psums:
            if ones_count == 0:
                if _two_var_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lo_rem - p_sum):
                    return True
            else:
                lp = max(lo0 + lo1, lo_rem - p_sum)
                rp = min(hi0 + hi1, hi_rem - p_sum)
                if lp <= rp and _two_var_interval_diophantine_feasible(lo0, hi0, st0, lo1, hi1, st1, lp, rp):
                    return True
    return False


def _floor_sum(n: int, m: int, a: int, b: int) -> int:
    """Exact O(log m) sum_{i=0}^{n-1} floor((a * i + b) / m) for n >= 0, m > 0, a >= 0, b >= 0."""
    ans = 0
    while True:
        if a >= m:
            ans += (n - 1) * n // 2 * (a // m)
            a %= m
        if b >= m:
            ans += n * (b // m)
            b %= m
        y_max = a * n + b
        if y_max < m:
            return ans
        n, b = divmod(y_max, m)
        m, a = a, m


def _exact_binary_mean_ap_bounds(
    score: float, bv: int, step: int, k_min: int, k_max: int
) -> Optional[Tuple[int, int]]:
    """
    Exact O(log(k_max - k_min) * log Q) computation of `(first_k, last_k)` in `[k_min, k_max]`
    such that `score` is an exact binary64-rounded mean `m / (bv + k * step)` for some integer
    `0 <= m <= n`, or `None` if no such `k` exists.
    Uses exact `floor_sum` lattice-point counting over IEEE-754 round-to-nearest-even pre-images
    with zero iteration caps and exact handling of normal, subnormal, and power-of-two floats.
    """
    if k_min > k_max or step <= 0:
        return None
    n_lo = bv + k_min * step
    if n_lo < 1:
        k_min += (1 - n_lo + step - 1) // step
        if k_min > k_max:
            return None
        n_lo = bv + k_min * step
    if score == 0.0 or score == 1.0:
        return (k_min, k_max)
    s_fr = Fr(score)
    lo_I = (Fr(math.nextafter(score, 0.0)) + s_fr) / 2
    hi_I = (s_fr + Fr(math.nextafter(score, 1.0))) / 2
    raw_bits = struct.unpack(">Q", struct.pack(">d", score))[0]
    eps = 0 if (raw_bits & 1) == 0 else 1
    Q = max(lo_I.denominator, hi_I.denominator)
    L_num = int(lo_I * Q)
    H_num = int(hi_I * Q)
    a_hi = step * H_num
    a_lo = step * L_num

    def _count_in_range(ka: int, kb: int) -> int:
        cnt_n = kb - ka + 1
        na = bv + ka * step
        return _floor_sum(cnt_n, Q, a_hi, na * H_num - eps) - _floor_sum(
            cnt_n, Q, a_lo, na * L_num + eps - 1
        )

    if _count_in_range(k_min, k_max) <= 0:
        return None

    if _is_exact_binary_mean(score, n_lo):
        first_k = k_min
    else:
        lo_s, hi_s = k_min, k_max
        while lo_s < hi_s:
            mid = (lo_s + hi_s) // 2
            if _count_in_range(k_min, mid) > 0:
                hi_s = mid
            else:
                lo_s = mid + 1
        first_k = lo_s

    if _is_exact_binary_mean(score, bv + k_max * step):
        last_k = k_max
    else:
        lo_s, hi_s = first_k, k_max
        while lo_s < hi_s:
            mid = (lo_s + hi_s + 1) // 2
            if _count_in_range(mid, k_max) > 0:
                lo_s = mid
            else:
                hi_s = mid - 1
        last_k = lo_s

    return (first_k, last_k)


def _count_exact_binary_mean_in_ap(score: float, bv: int, step: int, k_min: int, k_max: int) -> int:
    """
    Exact O(log Q) count of integers k in [k_min, k_max] such that `score` is an exact
    binary64-rounded mean `m / (bv + k * step)` for some integer `0 <= m <= n`.
    """
    if k_min > k_max or step <= 0:
        return 0
    n_lo = bv + k_min * step
    if n_lo < 1:
        k_min += (1 - n_lo + step - 1) // step
        if k_min > k_max:
            return 0
        n_lo = bv + k_min * step
    if score == 0.0 or score == 1.0:
        return k_max - k_min + 1
    s_fr = Fr(score)
    lo_I = (Fr(math.nextafter(score, 0.0)) + s_fr) / 2
    hi_I = (s_fr + Fr(math.nextafter(score, 1.0))) / 2
    raw_bits = struct.unpack(">Q", struct.pack(">d", score))[0]
    eps = 0 if (raw_bits & 1) == 0 else 1
    Q = max(lo_I.denominator, hi_I.denominator)
    L_num = int(lo_I * Q)
    H_num = int(hi_I * Q)
    cnt_n = k_max - k_min + 1
    return (
        _floor_sum(cnt_n, Q, step * H_num, n_lo * H_num - eps)
        - _floor_sum(cnt_n, Q, step * L_num, n_lo * L_num + eps - 1)
    )


def _has_exact_binary_mean_in_ap(score: float, bv: int, step: int, k_min: int, k_max: int) -> bool:
    """
    Exact O(log Q) check whether there exists k in [k_min, k_max] such that
    `score` is an exact binary64-rounded mean `m / (bv + k * step)` for some integer `0 <= m <= n`.
    Handles arbitrarily wide wave-count spans (e.g. k_max - k_min ~ 10^15) with zero iteration caps.
    """
    return _count_exact_binary_mean_in_ap(score, bv, step, k_min, k_max) > 0


def _cf_convergent_denominators(fr: Fr) -> Tuple[int, ...]:
    """Exact continued-fraction convergent denominators q >= 2 of rational `fr` (O(log denom))."""
    num, den = fr.numerator, fr.denominator
    if den <= 1:
        return ()
    q_prev2, q_prev1 = 0, 1
    out: List[int] = []
    while den > 0:
        a, rem = divmod(num, den)
        q_cur = a * q_prev1 + q_prev2
        if q_cur >= 2:
            out.append(q_cur)
        q_prev2, q_prev1 = q_prev1, q_cur
        num, den = den, rem
    return tuple(out)


def _ucbe_wave_k_prog(
    base_val: int, B: int, d_c: int, k_cap: int, k_min: int = 0
) -> Optional[Tuple[int, int, int]]:
    """Return (k0, k_hi, step_k) for valid k in [k_min, k_cap] with (base_val + k*B) % d_c == 0, or None."""
    if k_cap < k_min:
        return None
    g = math.gcd(B, d_c)
    if base_val % g != 0:
        return None
    step_k = d_c // g
    k0 = ((-base_val // g) * pow(B // g, -1, step_k)) % step_k
    if k0 < k_min:
        k0 += ((k_min - k0 + step_k - 1) // step_k) * step_k
    if k0 > k_cap:
        return None
    k_hi = k0 + ((k_cap - k0) // step_k) * step_k
    return k0, k_hi, step_k


def _min_denom_fraction_in_interval(
    lo: Fr, lo_closed: bool, hi: Fr, hi_closed: bool
) -> Optional[Tuple[int, int]]:
    """
    Exact O(log denom) Stern-Brocot / continued-fraction simplest fraction (p, q) with minimum
    possible denominator `q >= 1` inside interval `I` defined by `(lo, lo_closed, hi, hi_closed)` (`0 <= lo <= hi`).
    """
    if lo > hi:
        return None
    if lo == hi:
        return (lo.numerator, lo.denominator) if (lo_closed and hi_closed) else None
    # Exact simplest fraction strictly inside open interval (a, b) with 0 <= a < b:
    n1, d1 = lo.numerator, lo.denominator
    n2, d2 = hi.numerator, hi.denominator
    cf_digits: List[int] = []
    while True:
        q = n1 // d1
        r1 = n1 - q * d1
        r2 = n2 - q * d2
        if r2 > d2:
            # Strict integer q + 1 lies inside (n1/d1, n2/d2)
            p_open, q_open = q + 1, 1
            break
        if r1 == 0:
            # 0 == r1/d1 < r2/d2 <= 1 -> simplest strictly in (0, r2/d2) is 1 / (d2 // r2 + 1)
            m = (d2 // r2) + 1
            p_open, q_open = q * m + 1, m
            break
        cf_digits.append(q)
        # Invert (r1/d1, r2/d2) -> (d2/r2, d1/r1)
        n1, d1, n2, d2 = d2, r2, d1, r1
    for dig in reversed(cf_digits):
        p_open, q_open = dig * p_open + q_open, p_open
    best_p, best_q = p_open, q_open
    if lo_closed and lo.denominator < best_q:
        best_p, best_q = lo.numerator, lo.denominator
    if hi_closed and hi.denominator < best_q:
        best_p, best_q = hi.numerator, hi.denominator
    return best_p, best_q


def _ap_step2_achievable(K: int, n: int, a: int, b: int) -> bool:
    """
    Exact O(1) decision procedure: is integer `K` representable as a subset sum of `k in [0, n]`
    distinct elements from the step-2 arithmetic progression `{a, a+2, ..., b}` (`b = a + 2*(n-1)`)?
    """
    if n < 0 or K < 0 or K > n * (a + b) // 2:
        return False
    if n == 0:
        return K == 0
    disc1 = (a - 1) * (a - 1) + 4 * K
    s1 = math.isqrt(disc1)
    k_hi = min(n, (-(a - 1) + s1) // 2)
    disc2 = (b + 1) * (b + 1) - 4 * K
    if disc2 < 0:
        return False
    s2 = math.isqrt(disc2)
    k_lo = max(0, ((b + 1) - s2) // 2)
    while k_lo * (b + 1) - k_lo * k_lo < K:
        k_lo += 1
    while k_lo > 0 and (k_lo - 1) * (b + 1) - (k_lo - 1) * (k_lo - 1) >= K:
        k_lo -= 1
    while k_hi < n and (k_hi + 1) * a + (k_hi + 1) * k_hi <= K:
        k_hi += 1
    while k_hi >= 0 and k_hi * a + k_hi * (k_hi - 1) > K:
        k_hi -= 1
    if k_lo > k_hi:
        return False
    if a % 2 == 0:
        return K % 2 == 0
    if k_lo < k_hi:
        return True
    return (K - k_lo) % 2 == 0


def _ap_step2_interval_feasible(lo_k: int, hi_k: int, n: int, a: int, b: int) -> bool:
    """
    Exact O(1) continuous-interval feasibility check: does there exist `k in [0, n]` whose
    achievable AP sum range `[L(k), U(k)]` intersects `[lo_k, hi_k]` with valid parity?
    """
    if n < 0 or hi_k < 0 or lo_k > n * (a + b) // 2 or lo_k > hi_k:
        return False
    if n == 0:
        return lo_k <= 0 <= hi_k
    max_sum = n * (a + b) // 2
    hi_clamped = min(hi_k, max_sum)
    lo_clamped = max(lo_k, 0)
    if (a & 1) == 0:
        if lo_clamped & 1:
            lo_clamped += 1
        if hi_clamped & 1:
            hi_clamped -= 1
    if lo_clamped > hi_clamped:
        return False
    if hi_clamped - lo_clamped <= 2:
        return any(_ap_step2_achievable(kv, n, a, b) for kv in range(lo_clamped, hi_clamped + 1))
    disc1 = (a - 1) * (a - 1) + 4 * hi_clamped
    s1 = math.isqrt(disc1)
    k_hi = min(n, (-(a - 1) + s1) // 2)
    while k_hi < n and (k_hi + 1) * a + (k_hi + 1) * k_hi <= hi_clamped:
        k_hi += 1
    while k_hi >= 0 and k_hi * a + k_hi * (k_hi - 1) > hi_clamped:
        k_hi -= 1
    disc2 = (b + 1) * (b + 1) - 4 * lo_clamped
    if disc2 < 0:
        return False
    s2 = math.isqrt(disc2)
    k_lo = max(0, ((b + 1) - s2) // 2)
    while k_lo * (b + 1) - k_lo * k_lo < lo_clamped:
        k_lo += 1
    while k_lo > 0 and (k_lo - 1) * (b + 1) - (k_lo - 1) * (k_lo - 1) >= lo_clamped:
        k_lo -= 1
    return k_lo <= k_hi


_EXACT_ZERO_BETA_IEEE_MAX_PULLS = 16


@functools.lru_cache(maxsize=512)
def _pulse_zero_beta_mu_hats(r_tot: int, m_c: int) -> Tuple[float, ...]:
    """
    Exact bit-for-bit IEEE-754 set of `mu_r_hat = z_sum / m_c` values realizable in `_run_pulse_core`
    over all `2^{m_c}` ordered binary post-warmup sequences `(y_0, ..., y_{m_c-1})` when `beta_t == 0`.
    """
    states: Dict[int, Set[float]] = {0: {0.0}}
    for t in range(m_c):
        k_prev = r_tot - t
        k_f1 = k_prev * 1.0
        next_states: Dict[int, Set[float]] = {}
        for prior, z_set in states.items():
            zt0 = (prior + 0.0) / r_tot
            zt1 = (prior + k_f1) / r_tot
            s0 = next_states.setdefault(prior, set())
            s1 = next_states.setdefault(prior + 1, set())
            for zs in z_set:
                s0.add(zs + zt0)
                s1.add(zs + zt1)
        states = next_states
    mu_set: Set[float] = set()
    for z_set in states.values():
        for zs in z_set:
            mu_set.add(zs / m_c)
    return tuple(sorted(mu_set))


@functools.lru_cache(maxsize=512)
def _pulse_zero_beta_exact_scores(N: int, w_cand: int, m_c: int) -> frozenset[float]:
    """Exact bit-for-bit IEEE-754 score support for `w_cand <= 8` (`w_cand == 0` for PULSE-ext)."""
    r_tot = N - w_cand
    mu_hats = _pulse_zero_beta_mu_hats(r_tot, m_c)
    out: Set[float] = set()
    for mu in mu_hats:
        rm = r_tot * mu
        for w_s in range(w_cand + 1):
            out.add((w_s + rm) / N)
    return frozenset(out)


def _is_valid_pulse_zero_beta_score(score_f: float, n_c: int, N: int) -> bool:
    """
    Zero-beta feasibility check for a PULSE-ext arm score with `n_c` pulls (`1 <= n_c <= N`) when
    every pull on that arm fell back to `beta_t == 0`:
      - `n_c == N` (full census): exact binary mean `k / N`.
      - `n_c == 1`: exact `{0.0, 1.0}`.
      - `2 <= n_c <= 16` and `N < 2^1020`: exact bit-for-bit IEEE-754 finite score support matching `_run_pulse_core`.
      - `n_c > 16` or astronomical `N`: sound necessary-condition rational/parity AP band within
        conservative sequential float64 rounding tolerance (does not exhaustively enumerate all `2^{n_c}` sequences).
    """
    if not (0.0 <= score_f <= 1.0) or n_c < 1 or n_c > N:
        return False
    if score_f == 0.0 or score_f == 1.0:
        return True
    if n_c == 1:
        return False
    if n_c == N:
        return _is_exact_binary_mean(score_f, N)
    if n_c <= _EXACT_ZERO_BETA_IEEE_MAX_PULLS and N < (1 << 1020):
        return score_f in _pulse_zero_beta_exact_scores(N, 0, n_c)
    eps_rel = (2 * n_c + 8) * math.ldexp(1.0, -52)
    if N >= (1 << 60) and n_c <= (N >> 55) and n_c <= 1_000_000:
        _sc_f = score_f * n_c
        if abs(_sc_f - round(_sc_f)) > n_c * (eps_rel + 1e-14) + 1e-12:
            return False
    denom = n_c * N
    eps_k_fr = Fr(eps_rel) * denom
    scaled = Fr(score_f) * denom
    a = N - n_c + 1
    b = N + n_c - 1
    if eps_k_fr >= Fr(1, 4):
        lo_k = math.ceil(scaled - eps_k_fr)
        hi_k = math.floor(scaled + eps_k_fr)
        return _ap_step2_interval_feasible(lo_k, hi_k, n_c, a, b)
    k_near = round(scaled)
    if abs(scaled - k_near) > eps_k_fr:
        return False
    return _ap_step2_achievable(k_near, n_c, a, b)


def _is_valid_native_pulse_zero_beta_score(score_f: float, N: int, w_cand: int, m_c: int) -> bool:
    """
    Zero-beta feasibility check for a Native-PULSE-adapted arm score with `w_cand >= 1` warmup pulls
    and `m_c >= 1` post-warmup pulls (`w_cand + m_c <= N`) when every post-warmup pull had `beta_t == 0`:
      - `w_cand + m_c == N` (full census): exact binary mean `k / N`.
      - `1 <= m_c <= 16` and `N < 2^1020`: exact bit-for-bit IEEE-754 finite score support matching `_run_pulse_core`.
      - `m_c > 16` or astronomical `N`: sound necessary-condition rational/parity AP band within
        conservative sequential float64 rounding tolerance (does not exhaustively enumerate all `2^{m_c}` sequences).
    """
    r_tot = N - w_cand
    if not (0.0 <= score_f <= 1.0) or w_cand < 1 or m_c < 1 or m_c > r_tot:
        return False
    if score_f == 0.0 or score_f == 1.0:
        return True
    if m_c == r_tot:
        return _is_exact_binary_mean(score_f, N)
    if m_c <= _EXACT_ZERO_BETA_IEEE_MAX_PULLS and N < (1 << 1020):
        if w_cand <= 8:
            return score_f in _pulse_zero_beta_exact_scores(N, w_cand, m_c)
        mu_hats = _pulse_zero_beta_mu_hats(r_tot, m_c)
        n_mu = len(mu_hats)
        # Exact IEEE-754 monotone windowing on sorted `mu_hats`: only indices in `[idx_lo, idx_hi)`
        # satisfy `(0 + r_tot * mu) / N <= score_f <= (w_cand + r_tot * mu) / N`.
        lo_i, hi_i = 0, n_mu
        while lo_i < hi_i:
            mid_i = (lo_i + hi_i) // 2
            if (w_cand + r_tot * mu_hats[mid_i]) / N < score_f:
                lo_i = mid_i + 1
            else:
                hi_i = mid_i
        idx_lo = lo_i
        lo_i, hi_i = idx_lo, n_mu
        while lo_i < hi_i:
            mid_i = (lo_i + hi_i) // 2
            if (0 + r_tot * mu_hats[mid_i]) / N <= score_f:
                lo_i = mid_i + 1
            else:
                hi_i = mid_i
        idx_hi = lo_i
        for idx_m in range(idx_lo, idx_hi):
            rm = r_tot * mu_hats[idx_m]
            lo_w, hi_w = 0, w_cand
            while lo_w < hi_w:
                mid_w = (lo_w + hi_w) // 2
                if (mid_w + rm) / N < score_f:
                    lo_w = mid_w + 1
                else:
                    hi_w = mid_w
            if (lo_w + rm) / N == score_f:
                return True
        return False
    eps_rel = (2 * m_c + 10) * math.ldexp(1.0, -52)
    if N >= (1 << 60) and (w_cand + m_c) <= (N >> 55) and m_c <= 1_000_000:
        _sc_f = score_f * m_c
        if abs(_sc_f - round(_sc_f)) > m_c * (eps_rel + 1e-14) + 1e-12:
            return False
    denom = m_c * N
    eps_k_fr = Fr(eps_rel) * denom
    scaled = Fr(score_f) * denom
    a_p = r_tot - m_c + 1
    b_p = r_tot + m_c - 1
    if eps_k_fr >= Fr(1, 4):
        lo_tot = math.ceil(scaled - eps_k_fr)
        hi_tot = math.floor(scaled + eps_k_fr)
        if lo_tot > hi_tot:
            return False
        max_kp_iv = m_c * r_tot
        w_lo_iv = max(0, (lo_tot - max_kp_iv + m_c - 1) // m_c)
        w_hi_iv = min(w_cand, hi_tot // m_c)
        if w_lo_iv > w_hi_iv:
            return False
        if w_hi_iv - w_lo_iv <= 256:
            return any(
                _ap_step2_interval_feasible(lo_tot - m_c * w_s, hi_tot - m_c * w_s, m_c, a_p, b_p)
                for w_s in range(w_lo_iv, w_hi_iv + 1)
            )
        lo_kp = lo_tot - m_c * w_hi_iv
        hi_kp = hi_tot - m_c * w_lo_iv
        return _ap_step2_interval_feasible(lo_kp, hi_kp, m_c, a_p, b_p)
    k_tot = round(scaled)
    if abs(scaled - k_tot) > eps_k_fr:
        return False
    max_kp = m_c * r_tot
    w_lo = max(0, (k_tot - max_kp + m_c - 1) // m_c)
    w_hi = min(w_cand, k_tot // m_c)
    if w_lo > w_hi:
        return False
    # Exact O(1) parity obstruction: when both `a_p` and `m_c` are even, EVERY achievable
    # `k_tot = m_c * w_s + K_post` is even, so any odd `k_tot` is strictly impossible!
    if (a_p & 1) == 0 and (m_c & 1) == 0 and (k_tot & 1) != 0:
        return False
    if w_hi - w_lo <= 256:
        for w_s in range(w_lo, w_hi + 1):
            if _ap_step2_achievable(k_tot - m_c * w_s, m_c, a_p, b_p):
                return True
        return False

    def _k_hits_w_range(k_val: int) -> bool:
        if not (0 <= k_val <= m_c):
            return False
        lk = k_val * a_p + k_val * (k_val - 1)
        uk = k_val * (b_p + 1) - k_val * k_val
        wl = max(w_lo, (k_tot - uk + m_c - 1) // m_c)
        wh = min(w_hi, (k_tot - lk) // m_c)
        if wl > wh:
            return False
        need_par = (k_val * a_p) & 1
        if (m_c & 1) == 0:
            return (k_tot & 1) == need_par
        want_w_par = (k_tot ^ need_par) & 1
        if (wl & 1) != want_w_par:
            wl += 1
        return wl <= wh

    k_lo_lim = k_tot - m_c * w_hi
    k_hi_lim = k_tot - m_c * w_lo
    max_sum_p = m_c * (a_p + b_p) // 2
    if k_hi_lim < 0 or k_lo_lim > max_sum_p:
        return False
    hi_cl = min(k_hi_lim, max_sum_p)
    lo_cl = max(k_lo_lim, 0)
    disc1 = (a_p - 1) * (a_p - 1) + 4 * hi_cl
    s1 = math.isqrt(disc1)
    k_hi_i = min(m_c, (-(a_p - 1) + s1) // 2)
    while k_hi_i < m_c and (k_hi_i + 1) * a_p + (k_hi_i + 1) * k_hi_i <= hi_cl:
        k_hi_i += 1
    while k_hi_i >= 0 and k_hi_i * a_p + k_hi_i * (k_hi_i - 1) > hi_cl:
        k_hi_i -= 1
    disc2 = (b_p + 1) * (b_p + 1) - 4 * lo_cl
    if disc2 < 0:
        return False
    s2 = math.isqrt(disc2)
    k_lo_i = max(0, ((b_p + 1) - s2) // 2)
    while k_lo_i * (b_p + 1) - k_lo_i * k_lo_i < lo_cl:
        k_lo_i += 1
    while k_lo_i > 0 and (k_lo_i - 1) * (b_p + 1) - (k_lo_i - 1) * (k_lo_i - 1) >= lo_cl:
        k_lo_i -= 1
    if k_lo_i > k_hi_i:
        return False
    if k_hi_i - k_lo_i <= 64:
        return any(_k_hits_w_range(kv) for kv in range(k_lo_i, k_hi_i + 1))
    # For >64 intersecting cardinalities (m_c >= 64), check endpoint w_s values plus boundary & midpoint k's:
    for w_end in (w_lo, w_lo + 1, w_hi - 1, w_hi):
        if w_lo <= w_end <= w_hi and _ap_step2_achievable(k_tot - m_c * w_end, m_c, a_p, b_p):
            return True
    k_mid_i = (k_lo_i + k_hi_i) // 2
    cand_ks = (
        k_lo_i, k_lo_i + 1, k_lo_i + 2, k_lo_i + 3,
        k_mid_i, k_mid_i + 1,
        k_hi_i - 3, k_hi_i - 2, k_hi_i - 1, k_hi_i,
    )
    return any(_k_hits_w_range(kv) for kv in cand_ks)


def _is_exact_binary_mean(s: float, denom: int) -> bool:
    """Exact IEEE-754 binary64 check: does there exist integer 0 <= k <= denom with (k / denom) == s?"""
    if not (0.0 <= s <= 1.0) or denom < 1:
        return False
    if s == 0.0 or s == 1.0:
        return True
    k_est = round(Fr(s) * denom)
    for kc in (k_est - 1, k_est, k_est + 1):
        if 0 <= kc <= denom:
            try:
                if (kc / denom) == s:
                    return True
            except OverflowError:
                continue
    return False


def _bipartite_divisible_matching(
    counts: Tuple[int, ...],
    d_mins: Sequence[int],
    min_pulls: Optional[Sequence[int]] = None,
    max_pulls: Optional[Sequence[int]] = None,
    scores_f: Optional[Sequence[float]] = None,
) -> bool:
    """
    Exact Kuhn augmenting-path matching: can `counts` be permuted so for every arm i,
    counts[p[i]] > 0, counts[p[i]] % d_mins[i] == 0, (when provided)
    min_pulls[i] <= counts[p[i]] <= max_pulls[i], and (when `scores_f` provided)
    `_is_exact_binary_mean(scores_f[i], counts[p[i]])` holds?
    """
    m_cur = len(d_mins)
    if any(n <= 0 for n in counts):
        return False
    adj: List[List[int]] = [
        [
            j
            for j, n in enumerate(counts)
            if n % d_c == 0
            and (min_pulls is None or n >= min_pulls[i_arm])
            and (max_pulls is None or n <= max_pulls[i_arm])
            and (scores_f is None or _is_exact_binary_mean(scores_f[i_arm], n))
        ]
        for i_arm, d_c in enumerate(d_mins)
    ]
    if any(not edges for edges in adj):
        return False
    match_right: List[int] = [-1] * m_cur

    def _dfs(u: int, visited: List[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _dfs(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    for u in range(m_cur):
        if not _dfs(u, [False] * m_cur):
            return False
    return True


def _ucbe_reachable_states_bounded(
    m_cur: int,
    n_tasks: int,
    paid_cells: int,
    max_batch: int,
    max_states: int = 4096,
) -> Optional[frozenset[Tuple[int, ...]]]:
    """
    Exact sorted-count reachable state enumeration of `run_ucbe_fixed_budget`'s unpulled round-robin
    + single-arm fill (with saturation spillover) across all waves, bounded by `max_states`.
    Returns None if the state space exceeds `max_states` so callers fall back to analytic feasibility.
    """
    def _fill_single_arm_wave(
        st: Tuple[int, ...],
        cells_left: int,
        out: Set[Tuple[int, ...]],
        visited_fill: Set[Tuple[Tuple[int, ...], int]],
    ) -> bool:
        key_f = (st, cells_left)
        if key_f in visited_fill:
            return True
        visited_fill.add(key_f)
        if len(visited_fill) > max_states * 64:
            return False
        if cells_left == 0:
            out.add(st)
            return len(out) <= max_states
        seen_vals: Set[int] = set()
        for idx_a, cnt_a in enumerate(st):
            if cnt_a >= n_tasks or cnt_a in seen_vals:
                continue
            seen_vals.add(cnt_a)
            take = min(cells_left, n_tasks - cnt_a)
            nxt = list(st)
            nxt[idx_a] = cnt_a + take
            nxt.sort()
            if not _fill_single_arm_wave(tuple(nxt), cells_left - take, out, visited_fill):
                return False
        return True

    states: Set[Tuple[int, ...]] = {(0,) * m_cur}
    rem_cells = paid_cells
    while rem_cells > 0:
        w_sz = min(rem_cells, max_batch)
        rem_cells -= w_sz
        nxt_states: Set[Tuple[int, ...]] = set()
        visited_fill: Set[Tuple[Tuple[int, ...], int]] = set()
        for st in states:
            cur = list(st)
            left = w_sz
            zeros = [j for j, v in enumerate(cur) if v == 0]
            if zeros and left > 0:
                n_z = len(zeros)
                use = min(left, n_z * n_tasks)
                q_z, r_z = divmod(use, n_z)
                for pos_z, arm_z in enumerate(zeros):
                    cur[arm_z] = q_z + (1 if pos_z < r_z else 0)
                left -= use
            cur.sort()
            if not _fill_single_arm_wave(tuple(cur), left, nxt_states, visited_fill):
                return None
        states = nxt_states
        if not states:
            return frozenset()
    return frozenset(states)


def _ucbe_reachable_histograms_bounded(
    m_cur: int,
    n_tasks: int,
    paid_cells: int,
    max_batch: int,
    max_states: int = 4096,
    max_work: int = 262_144,
) -> Optional[frozenset[Tuple[Tuple[int, int], ...]]]:
    """
    Exact compressed-histogram reachable-state enumeration of `run_ucbe_fixed_budget`'s
    unpulled round-robin + single-arm fill (with saturation spillover) across all waves for
    ARBITRARY candidate count `M` (including `M > 512`).
    Each state is a canonical sorted tuple `((count, multiplicity), ...)` independent of `M`,
    with O(1) leaps across pure-unpulled round-robin waves and bulk-saturation counts.
    Returns None if state count or work budget is exceeded so callers fall back to analytic bounds.
    """
    work = [0]

    def _canonical_hist(d: Dict[int, int]) -> Tuple[Tuple[int, int], ...]:
        return tuple(sorted((k, v) for k, v in d.items() if v > 0))

    def _fill_wave_hist(
        cur_map: Dict[int, int],
        left: int,
        out: Set[Tuple[Tuple[int, int], ...]],
    ) -> bool:
        if left == 0:
            out.add(_canonical_hist(cur_map))
            return len(out) <= max_states
        unsat = sorted(((v, m) for v, m in cur_map.items() if v < n_tasks and m > 0), key=lambda kv: (kv[1], kv[0]))
        if not unsat:
            return True
        u_len = len(unsat)
        costs = [n_tasks - v for v, _ in unsat]
        base_sat = cur_map.get(n_tasks, 0)
        chosen = [0] * u_len

        def _rec(idx: int, rem_left: int, sat_added: int) -> bool:
            work[0] += 1
            if work[0] > max_work:
                return False
            if idx == u_len - 1:
                v_b, m_b = unsat[idx]
                c_b = costs[idx]
                max_gap = c_b
                for j in range(u_len - 1):
                    if unsat[j][1] - chosen[j] > 0 and costs[j] > max_gap:
                        max_gap = costs[j]
                k_hi = min(m_b, rem_left // c_b)
                if rem_left <= max_gap - 1:
                    k_lo = 0
                else:
                    k_lo = max(0, (rem_left - (max_gap - 1) + c_b - 1) // c_b)
                for k_b in range(k_lo, k_hi + 1):
                    work[0] += 1
                    if work[0] > max_work:
                        return False
                    chosen[idx] = k_b
                    rem_fin = rem_left - k_b * c_b
                    if rem_fin == 0:
                        nxt_d: Dict[int, int] = {}
                        tot_sat = base_sat + sat_added + k_b
                        if tot_sat > 0:
                            nxt_d[n_tasks] = tot_sat
                        for j in range(u_len):
                            rem_m = unsat[j][1] - chosen[j]
                            if rem_m > 0:
                                nxt_d[unsat[j][0]] = rem_m
                        out.add(_canonical_hist(nxt_d))
                        if len(out) > max_states:
                            return False
                    else:
                        for j_p in range(u_len):
                            if unsat[j_p][1] - chosen[j_p] > 0 and rem_fin < costs[j_p]:
                                nxt_d = {}
                                tot_sat = base_sat + sat_added + k_b
                                if tot_sat > 0:
                                    nxt_d[n_tasks] = tot_sat
                                for j in range(u_len):
                                    rem_m = unsat[j][1] - chosen[j] - (1 if j == j_p else 0)
                                    if rem_m > 0:
                                        nxt_d[unsat[j][0]] = nxt_d.get(unsat[j][0], 0) + rem_m
                                new_v = unsat[j_p][0] + rem_fin
                                nxt_d[new_v] = nxt_d.get(new_v, 0) + 1
                                out.add(_canonical_hist(nxt_d))
                                if len(out) > max_states:
                                    return False
                return True
            v_i, m_i = unsat[idx]
            c_i = costs[idx]
            lim_i = min(m_i, rem_left // c_i)
            for k_i in range(lim_i + 1):
                chosen[idx] = k_i
                if not _rec(idx + 1, rem_left - k_i * c_i, sat_added + k_i):
                    return False
            return True

        return _rec(0, left, 0)

    # Fast-forward pure unpulled round-robin waves (each full wave of size max_batch <= remaining zeros
    # simply converts max_batch zeros -> ones in O(1) without iterating M times!).
    cur_init: Dict[int, int] = {0: m_cur}
    rem_cells = paid_cells
    if max_batch <= m_cur:
        pure_init_waves = min(rem_cells, m_cur) // max_batch
        if pure_init_waves > 0:
            converted = pure_init_waves * max_batch
            rem_cells -= converted
            cur_init[0] -= converted
            if cur_init[0] == 0:
                del cur_init[0]
            cur_init[1] = cur_init.get(1, 0) + converted

    states: Set[Tuple[Tuple[int, int], ...]] = {_canonical_hist(cur_init)}
    while rem_cells > 0:
        w_sz = min(rem_cells, max_batch)
        rem_cells -= w_sz
        nxt_states: Set[Tuple[Tuple[int, int], ...]] = set()
        for hist in states:
            cur = dict(hist)
            left = w_sz
            if 0 in cur and left > 0:
                n_z = cur.pop(0)
                use = min(left, n_z * n_tasks)
                q_z, r_z = divmod(use, n_z)
                if n_z - r_z > 0:
                    cur[q_z] = cur.get(q_z, 0) + (n_z - r_z)
                if r_z > 0:
                    cur[q_z + 1] = cur.get(q_z + 1, 0) + r_z
                left -= use
            if not _fill_wave_hist(cur, left, nxt_states):
                return None
        states = nxt_states
        if not states:
            return frozenset()
    return frozenset(states)


def _histogram_matches_scores(
    hist: Tuple[Tuple[int, int], ...],
    d_mins: Sequence[int],
    arm_lo: Sequence[int],
    arm_hi: Sequence[int],
    scores_f: Sequence[float],
) -> bool:
    """
    Exact iff matching between a compressed count histogram `((v_j, mult_j), ...)` and `M` arms via
    compressed-mask Edmonds-Karp max-flow (independent of `M`; runs in microseconds for `M > 512`).
    """
    m_cur = len(scores_f)
    k_bins = len(hist)
    vals = [v for v, _ in hist]
    mults = [m for _, m in hist]
    mask_cache: Dict[Tuple[float, int, int, int], int] = {}
    mask_counts: Dict[int, int] = {}
    for i in range(m_cur):
        key = (scores_f[i], d_mins[i], arm_lo[i], arm_hi[i])
        mk = mask_cache.get(key)
        if mk is None:
            sc_i, dm_i, lo_i, hi_i = key
            mk_val = 0
            for j, v_j in enumerate(vals):
                if lo_i <= v_j <= hi_i and (v_j % dm_i == 0) and _is_exact_binary_mean(sc_i, v_j):
                    mk_val |= 1 << j
            mask_cache[key] = mk_val
            mk = mk_val
        if mk == 0:
            return False
        mask_counts[mk] = mask_counts.get(mk, 0) + 1

    # Single-bin fast path
    if k_bins == 1:
        return len(mask_counts) == 1 and next(iter(mask_counts.keys())) == 1 and mults[0] == m_cur

    masks = list(mask_counts.items())
    l_cnt = len(masks)
    src = 0
    r_off = 1 + l_cnt
    snk = r_off + k_bins
    n_nodes = snk + 1
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    cap: Dict[Tuple[int, int], int] = {}

    def _add_edge(u: int, v: int, c: int) -> None:
        if (u, v) not in cap:
            adj[u].append(v)
            adj[v].append(u)
            cap[(u, v)] = c
            cap[(v, u)] = 0
        else:
            cap[(u, v)] += c

    for l_idx, (mk, cnt) in enumerate(masks):
        u_node = 1 + l_idx
        _add_edge(src, u_node, cnt)
        for j in range(k_bins):
            if (mk >> j) & 1:
                _add_edge(u_node, r_off + j, min(cnt, mults[j]))
    for j in range(k_bins):
        _add_edge(r_off + j, snk, mults[j])

    flow = 0
    while True:
        parent = [-1] * n_nodes
        parent[src] = src
        q_bfs: collections.deque[int] = collections.deque([src])
        while q_bfs and parent[snk] == -1:
            u = q_bfs.popleft()
            for v in adj[u]:
                if parent[v] == -1 and cap[(u, v)] > 0:
                    parent[v] = u
                    if v == snk:
                        break
                    q_bfs.append(v)
        if parent[snk] == -1:
            break
        aug = m_cur
        cur_v = snk
        while cur_v != src:
            p_v = parent[cur_v]
            c_e = cap[(p_v, cur_v)]
            if c_e < aug:
                aug = c_e
            cur_v = p_v
        cur_v = snk
        while cur_v != src:
            p_v = parent[cur_v]
            cap[(p_v, cur_v)] -= aug
            cap[(cur_v, p_v)] += aug
            cur_v = p_v
        flow += aug
    return flow == m_cur


def _lift_binary_mean_ap(
    score: float,
    bv: int,
    step_b: int,
    prog: Tuple[int, int, int],
) -> Optional[Tuple[Tuple[int, int, int], Optional[Tuple[int, ...]], bool]]:
    """
    Exact IEEE-754 binary64 realizability refinement for an arithmetic progression `prog = (k0, k_hi, st_k)`
    of wave counts (denominators `bv + k * step_b`):
      - Computes exact `(first_k, last_k)` endpoints and exact count `valid_cnt` via O(log Q) `floor_sum`.
      - When interior holes exist (`valid_cnt < ap_len`), lifts `st_k` by any exact modulus `q`
        (from first-gap `second_k - first_k`, continued-fraction convergents of `score`/`lo_I`/`hi_I`,
        and small primes) in a SINGLE O(log Q) `floor_sum` call per candidate `q`.
      - If non-AP holes still remain and `ap_len <= 65536`, enumerates exact `valid_ks`.
      - Returns `(lifted_prog, exact_k_set_or_None, has_unresolved_holes)`, or `None` if empty.
    """
    k0, k_hi, st_k = prog
    span = (k_hi - k0) // st_k
    ap_b = _exact_binary_mean_ap_bounds(score, bv + k0 * step_b, st_k * step_b, 0, span)
    if ap_b is None:
        return None
    k0 = k0 + ap_b[0] * st_k
    k_hi = k0 + (ap_b[1] - ap_b[0]) * st_k
    ap_len = (k_hi - k0) // st_k + 1
    if ap_len == 1:
        return ((k0, k0, st_k), None, False)
    valid_cnt = _count_exact_binary_mean_in_ap(score, bv + k0 * step_b, st_k * step_b, 0, ap_len - 1)
    if valid_cnt <= 0:
        return None
    if valid_cnt == ap_len:
        return ((k0, k_hi, st_k), None, False)

    s_fr = Fr(score)
    lo_I = (Fr(math.nextafter(score, 0.0)) + s_fr) / 2
    hi_I = (s_fr + Fr(math.nextafter(score, 1.0))) / 2
    cf_denoms: List[int] = [2, 3, 5, 7]
    for fr_c in (s_fr, lo_I, hi_I):
        cf_denoms.extend(_cf_convergent_denominators(fr_c))

    for _round in range(6):
        if valid_cnt == ap_len:
            return ((k0, k_hi, st_k), None, False)
        cands: List[int] = []
        if valid_cnt >= 2 and ap_len >= 3:
            ap2 = _exact_binary_mean_ap_bounds(
                score, bv + (k0 + st_k) * step_b, st_k * step_b, 0, ap_len - 2
            )
            if ap2 is not None:
                d_gap = 1 + ap2[0]
                if d_gap >= 2:
                    cands.append(d_gap)
                    g_end = math.gcd(d_gap, ap_len - 1)
                    if g_end >= 2 and g_end != d_gap:
                        cands.append(g_end)
        cands.extend(cf_denoms)
        seen_q: Set[int] = set()
        lifted = False
        span_cur = ap_len - 1
        for q in cands:
            if q < 2 or q > span_cur or q in seen_q:
                continue
            seen_q.add(q)
            if span_cur % q != 0:
                continue
            sub_cnt = _count_exact_binary_mean_in_ap(
                score, bv + k0 * step_b, (st_k * q) * step_b, 0, span_cur // q
            )
            if sub_cnt == valid_cnt:
                st_k *= q
                ap_len = (k_hi - k0) // st_k + 1
                lifted = True
                break
        if not lifted:
            break

    if valid_cnt == ap_len:
        return ((k0, k_hi, st_k), None, False)
    if ap_len <= 65536:
        valid_ks = tuple(
            kc for kc in range(k0, k_hi + 1, st_k)
            if _is_exact_binary_mean(score, bv + kc * step_b)
        )
        if not valid_ks:
            return None
        if len(valid_ks) == 1:
            return ((valid_ks[0], valid_ks[0], st_k), None, False)
        g0 = valid_ks[1] - valid_ks[0]
        if all(valid_ks[j + 1] - valid_ks[j] == g0 for j in range(len(valid_ks) - 1)):
            return ((valid_ks[0], valid_ks[-1], g0), None, False)
        return ((valid_ks[0], valid_ks[-1], st_k), valid_ks, False)
    return ((k0, k_hi, st_k), None, True)


def _intersect_two_aps(
    a0: int, a1: int, sa: int, b0: int, b1: int, sb: int
) -> Optional[Tuple[int, int, int]]:
    """Exact intersection of two integer APs `a0 + i*sa in [a0, a1]` and `b0 + j*sb in [b0, b1]`."""
    lo = max(a0, b0)
    hi = min(a1, b1)
    if lo > hi:
        return None
    g = math.gcd(sa, sb)
    if (b0 - a0) % g != 0:
        return None
    lcm_s = (sa // g) * sb
    t0 = (((b0 - a0) // g) * pow(sa // g, -1, sb // g)) % (sb // g)
    x0 = a0 + t0 * sa
    first = lo + ((x0 - lo) % lcm_s)
    if first > hi:
        return None
    last = first + ((hi - first) // lcm_s) * lcm_s
    return (first, last, lcm_s)


def _ucbe_scores_jointly_feasible(
    scores_f: Tuple[float, ...],
    paid_cells: int,
    paid_tasks: int,
    paid_waves: int,
    max_batch: int,
    eff_n_tasks: Optional[int] = None,
    per_arm_min_pulls: Optional[Sequence[int]] = None,
    per_arm_max_pulls: Optional[Sequence[int]] = None,
) -> bool:
    """
    Exact joint empirical-mean realizability check for UCB-E receipts (optionally intersected with
    per-arm census pull bounds `[per_arm_min_pulls[i], per_arm_max_pulls[i]]` on the EXACT SAME allocation):
      1. Every score must lie in [0, 1] and equal exact k_a / n_a for an integer pull count n_a
         with max(1, max_batch // M) <= n_a <= paid_tasks (exact Stern-Brocot min-denominator test
         for ANY N including N > 2^26 and N > 2^53!).
      2. For paid_waves == 1, wave-1 round-robin forces counts in {floor(C/M), ceil(C/M)}.
      3. When `eff_n_tasks` is known and exact reachable-state BFS fits within `max_states=4096`
         (covering ALL small/moderate/dev-wave cases, INCLUDING full saturation spillover!), verify
         exact bipartite divisibility + per-arm bounds against the exact reachable pull-count states.
      4. Whenever saturation spillover is impossible (`paid_tasks < N` OR `max_init + rem_post <= N`),
         apply the unified exact analytic wave-block allocation solver for BOTH `B >= M` and `B < M`
         across arbitrary `paid_cells` / `n_full` (with equal-step merging + CRT elimination + O(log d) Diophantine).
      5. Otherwise fall back to general integer-sum feasibility.
    """
    m_cur = len(scores_f)
    if any(not (0.0 <= s <= 1.0) for s in scores_f):
        return False
    if paid_cells < m_cur:
        return all(s in (0.0, 1.0) for s in scores_f) and sum(1 for s in scores_f if s == 1.0) <= paid_cells
    n_min_arm = max(1, max_batch // m_cur)
    n_max_arm = min(paid_tasks, paid_cells - (m_cur - 1) * n_min_arm)
    if n_max_arm < n_min_arm:
        return False
    arm_lo: Tuple[int, ...] = tuple(
        max(n_min_arm, per_arm_min_pulls[i]) if per_arm_min_pulls is not None else n_min_arm
        for i in range(m_cur)
    )
    arm_hi: Tuple[int, ...] = tuple(
        min(n_max_arm, per_arm_max_pulls[i]) if per_arm_max_pulls is not None else n_max_arm
        for i in range(m_cur)
    )
    if any(arm_lo[i] > arm_hi[i] for i in range(m_cur)):
        return False
    if sum(arm_lo) > paid_cells or sum(arm_hi) < paid_cells:
        return False

    if eff_n_tasks is not None and paid_cells == eff_n_tasks * m_cur:
        return all(
            arm_lo[i] <= eff_n_tasks <= arm_hi[i] and _is_exact_binary_mean(s, eff_n_tasks)
            for i, s in enumerate(scores_f)
        )

    if paid_waves == 1:
        q_w, r_w = divmod(paid_cells, m_cur)
        if r_w == 0:
            return all(
                arm_lo[i] <= q_w <= arm_hi[i] and _is_exact_binary_mean(s, q_w)
                for i, s in enumerate(scores_f)
            )
        must_q1 = 0
        can_q1_cnt = 0
        for i, s in enumerate(scores_f):
            can_q = (arm_lo[i] <= q_w <= arm_hi[i]) and _is_exact_binary_mean(s, q_w)
            can_q1 = (arm_lo[i] <= q_w + 1 <= arm_hi[i]) and _is_exact_binary_mean(s, q_w + 1)
            if not (can_q or can_q1):
                return False
            if not can_q:
                must_q1 += 1
            if can_q1:
                can_q1_cnt += 1
        return must_q1 <= r_w <= can_q1_cnt

    # Exact IEEE-754 binary64 fraction realizability & uniqueness:
    # - For denominators n <= 2^26 (67,108,864), any two distinct reduced rationals differ by >= 1/2^52 > ulp(s)/2,
    #   so `d_min | n_a` is always exact and mathematically necessary.
    # - Above 2^26, compute the EXACT Stern-Brocot minimum-denominator fraction `(p_min, q_min)` inside `s`'s
    #   binary64 pre-image interval `[lo_s, hi_s]`: if `q_min > arm_hi[i]`, NO integer fraction with
    #   denominator <= arm_hi[i] can round to `s` (rejects impossible floats like nextafter(0.5,+inf) at 2^26+1!).
    #   Furthermore, if `arm_lo[i] == arm_hi[i]`, verify exact `_is_exact_binary_mean(s, arm_hi[i])` directly;
    #   and if `1 / (arm_hi[i] * q_min) > (hi_s - lo_s)`, `q_min | n_a` STILL holds strictly by Farey separation!
    d_mins: List[int] = []
    arm_lo_mut: List[int] = list(arm_lo)
    arm_hi_mut: List[int] = list(arm_hi)
    large_meta: Dict[int, Tuple[int, Fr]] = {}
    for i_sc, s in enumerate(scores_f):
        hi_i = arm_hi_mut[i_sc]
        lo_i = arm_lo_mut[i_sc]
        if lo_i == hi_i and not _is_exact_binary_mean(s, hi_i):
            return False
        if s == 0.0 or s == 1.0:
            d_mins.append(1)
            continue
        if hi_i <= 67_108_864:
            q = Fr(s).limit_denominator(hi_i)
            d = q.denominator
            if d < 1 or d > hi_i or not _is_exact_binary_mean(s, d):
                return False
            d_mins.append(d)
            if d > arm_lo_mut[i_sc]:
                arm_lo_mut[i_sc] = d
        else:
            lo_s = (Fr(math.nextafter(s, 0.0)) + Fr(s)) / 2
            hi_s = (Fr(s) + Fr(math.nextafter(s, 1.0))) / 2
            lo_cl = float(lo_s) == s
            hi_cl = float(hi_s) == s
            min_pos_f = Fr(1, hi_i)
            max_lt1_f = Fr(hi_i - 1, hi_i)
            if (min_pos_f > hi_s) or (min_pos_f == hi_s and not hi_cl):
                return False
            if (max_lt1_f < lo_s) or (max_lt1_f == lo_s and not lo_cl):
                return False
            simp = _min_denom_fraction_in_interval(lo_s, lo_cl, hi_s, hi_cl)
            if simp is None or simp[1] > hi_i:
                return False
            d_cand = simp[1]
            # Even when multiple denominators above 2^26 can round to `s`, NO denominator < d_cand
            # can ever land in `I(s)`! Preserve this exact per-arm lower bound unconditionally.
            if d_cand > arm_lo_mut[i_sc]:
                arm_lo_mut[i_sc] = d_cand
            if Fr(1, hi_i * d_cand) > (hi_s - lo_s):
                d_mins.append(d_cand)
            else:
                d_mins.append(1)
                large_meta[i_sc] = (d_cand, hi_s - lo_s)

    # Propagate tightened per-arm minimum-denominator lower & upper bounds jointly across total paid_cells!
    for _ in range(2):
        sum_lo = sum(arm_lo_mut)
        sum_hi = sum(arm_hi_mut)
        if sum_lo > paid_cells or sum_hi < paid_cells or any(arm_lo_mut[i] > arm_hi_mut[i] for i in range(m_cur)):
            return False
        changed_b = False
        for i_sc in range(m_cur):
            hi_cap = paid_cells - (sum_lo - arm_lo_mut[i_sc])
            lo_cap = paid_cells - (sum_hi - arm_hi_mut[i_sc])
            if hi_cap < arm_hi_mut[i_sc]:
                arm_hi_mut[i_sc] = hi_cap
                changed_b = True
            if lo_cap > arm_lo_mut[i_sc]:
                arm_lo_mut[i_sc] = lo_cap
                changed_b = True
            if arm_lo_mut[i_sc] > arm_hi_mut[i_sc]:
                return False
            if arm_lo_mut[i_sc] == arm_hi_mut[i_sc] and not _is_exact_binary_mean(scores_f[i_sc], arm_hi_mut[i_sc]):
                return False
            if i_sc in large_meta:
                d_cand, width_s = large_meta[i_sc]
                if Fr(1, arm_hi_mut[i_sc] * d_cand) > width_s:
                    d_mins[i_sc] = d_cand
        if not changed_b:
            break
    if sum(arm_lo_mut) > paid_cells or sum(arm_hi_mut) < paid_cells:
        return False
    arm_lo = tuple(arm_lo_mut)
    arm_hi = tuple(arm_hi_mut)

    # 3. Exact compressed-histogram reachable-state BFS whenever N is known and post-init waves are
    #    bounded (covers arbitrary candidate count M including M > 512, governed by `max_states=4096`).
    if eff_n_tasks is not None:
        w_init_fast = (m_cur + max_batch - 1) // max_batch
        w_post_est = max(0, paid_waves - w_init_fast)
        if w_post_est <= 2048:
            reach_h = _ucbe_reachable_histograms_bounded(m_cur, eff_n_tasks, paid_cells, max_batch, max_states=4096)
            if reach_h is not None:
                for hist in reach_h:
                    if hist[-1][0] <= paid_tasks and _histogram_matches_scores(hist, d_mins, arm_lo, arm_hi, scores_f):
                        return True
                return False

    # 4. Unified exact analytic wave-block allocation solver for BOTH `B >= M` and `B < M`:
    #    - Whenever saturation spillover is mathematically impossible (`paid_tasks < N`,
    #      `max_init + rem_post <= N`, OR every initial arm residual `N - init_a` is divisible by `B`),
    #      every post-init wave stays within a single arm with zero spillover for arbitrary `M, N, B, C`!
    #    - For `M == 2`, any spillover immediately saturates the spilling arm at `N` permanently, so
    #      every reachable count pair is EITHER a saturated pair `(N, C - N)`/`(C - N, N)` (when
    #      `paid_tasks == N` and `N + min(init_counts) <= C <= 2*N`) OR a non-spillover wave-block pair!
    if eff_n_tasks is not None:
        B = max_batch
        w_tr = (m_cur + B - 1) // B
        n_ones = (w_tr - 1) * B
        u_last = m_cur - n_ones
        w_last = min(B, paid_cells - n_ones)
        # On the final round-1 wave `w_tr`, the `unpulled` round-robin stops as soon as all `u_last`
        # unpulled arms exhaust `eff_n_tasks` (`init_u_cells <= u_last * eff_n_tasks`); any remaining
        # `wave_tr_spill = w_last - init_u_cells` slots in wave `w_tr` immediately spill over into the
        # `best_arm` loop (so up to `w_post + 1` waves run the post-init arm-selection loop!).
        init_u_cells = min(w_last, u_last * eff_n_tasks)
        wave_tr_spill = w_last - init_u_cells
        qu, ru = divmod(init_u_cells, u_last)
        init_counts = tuple([1] * n_ones + [qu] * (u_last - ru) + [qu + 1] * ru)
        max_init = max(init_counts)
        rem_post = max(0, paid_cells - (n_ones + init_u_cells))
        rem_after_tr = max(0, paid_cells - w_tr * B)
        n_full, tail = divmod(rem_after_tr, B)
        w_post = max(0, paid_waves - w_tr)
        has_tr_spill = 1 if wave_tr_spill > 0 else 0
        w_post_eff = w_post + has_tr_spill

        # Universal multiplicity-aware Hall partial-arm bound (exact for ALL M, N, B, C — including M > 512!):
        # Every post-init arm-selection wave (including a wave-`w_tr` spillover when `wave_tr_spill > 0`)
        # leaves AT MOST ONE arm strictly between its initial count and N when that wave ends
        # (`|partial| <= w_post_eff`). For every subset S of distinct initial counts (at most 2^3 = 8
        # subsets!), arms that cannot realize N or any init value outside S must either stay at some v in S
        # (<= sum_{v in S} init_mult[v]) or end partial (<= w_post_eff)!
        init_mult: Dict[int, int] = {}
        for _iv in init_counts:
            init_mult[_iv] = init_mult.get(_iv, 0) + 1
        sorted_init_vals = tuple(sorted(init_mult.keys()))
        n_init_vals = len(sorted_init_vals)
        all_init_mask = (1 << n_init_vals) - 1
        can_sat_univ = [
            arm_lo[c] <= eff_n_tasks <= arm_hi[c]
            and eff_n_tasks % d_mins[c] == 0
            and _is_exact_binary_mean(scores_f[c], eff_n_tasks)
            for c in range(m_cur)
        ]
        can_init_mask = [0] * m_cur
        for c in range(m_cur):
            lo_p, hi_p, d_p, sc_p = arm_lo[c], arm_hi[c], d_mins[c], scores_f[c]
            mk = 0
            for bit_i, v_i in enumerate(sorted_init_vals):
                if lo_p <= v_i <= hi_p and v_i % d_p == 0 and _is_exact_binary_mean(sc_p, v_i):
                    mk |= 1 << bit_i
            can_init_mask[c] = mk
        for s_mask in range(1 << n_init_vals):
            comp_mask = all_init_mask ^ s_mask
            cap_s = w_post_eff
            for bit_i, v_i in enumerate(sorted_init_vals):
                if (s_mask >> bit_i) & 1:
                    cap_s += init_mult[v_i]
            need_s = sum(
                1 for c in range(m_cur) if not can_sat_univ[c] and (can_init_mask[c] & comp_mask) == 0
            )
            if need_s > cap_s:
                return False

        # Exact universal saturation-spillover mod-B congruence bound (O(M log B), exact for ALL M, N, B, C!):
        # Every non-saturating full post-init wave adds +B to a single arm, preserving `n_c == init_c (mod B)`.
        # Only a wave saturating >= 1 arm (at most `k_sat` waves total), a partial wave-`w_tr` spillover
        # (`has_tr_spill`), or the final tail wave (`tail > 0`) can shift a non-saturated arm out of its
        # initial congruence class mod B. Hence at most `k_sat + has_tail_u` non-saturated arms can escape
        # `{init_c (mod B)}`, and at most `2*k_sat + has_tail_u` arms total can escape (saturated or shifted)!
        has_tail_u = (1 if tail > 0 else 0) + has_tr_spill
        if B >= 2 and w_post_eff >= 1:
            if paid_tasks < eff_n_tasks:
                max_sat_u = 0
            else:
                rem_cap_s = rem_post
                sat_by_budget = 0
                for _iv_desc in sorted(init_counts, reverse=True):
                    need_sat = eff_n_tasks - _iv_desc
                    if need_sat <= 0:
                        sat_by_budget += 1
                    elif rem_cap_s >= need_sat:
                        rem_cap_s -= need_sat
                        sat_by_budget += 1
                    else:
                        break
                max_sat_u = min(sat_by_budget, sum(1 for fl in can_sat_univ if fl))
            # True Pigeonhole lower bound on saturated arms (n_c == eff_n_tasks):
            # opening all eff_n_tasks across M arms does NOT imply any single arm saturated!
            min_sat_u = max(0, paid_cells - m_cur * (eff_n_tasks - 1))
            if min_sat_u > max_sat_u:
                return False
            init_sorted_asc = sorted(init_counts)
            sum_min_other = sum(init_sorted_asc[: max(0, m_cur - 1 - min_sat_u)])
            non_sat_global_hi = (
                eff_n_tasks - 1
                if min_sat_u == 0
                else min(eff_n_tasks - 1, paid_cells - min_sat_u * eff_n_tasks - sum_min_other)
            )
            must_escape_modB = 0
            must_shift_only_modB = 0
            for c in range(m_cur):
                lo_c, hi_c, d_c = arm_lo[c], min(arm_hi[c], non_sat_global_hi), d_mins[c]
                can_stay_modB = False
                if lo_c <= hi_c:
                    g_bd = math.gcd(B, d_c)
                    lcm_bd = (B // g_bd) * d_c
                    b_red = B // g_bd
                    inv_d = pow(d_c // g_bd, -1, b_red) if b_red > 1 else 0
                    for v_i in sorted_init_vals:
                        if v_i % g_bd != 0:
                            continue
                        k_res = ((v_i // g_bd) * inv_d) % b_red if b_red > 1 else 0
                        n0 = k_res * d_c
                        low_req = max(lo_c, v_i)
                        if n0 < low_req:
                            n0 += ((low_req - n0 + lcm_bd - 1) // lcm_bd) * lcm_bd
                        if n0 <= hi_c and (n0 < hi_c or _is_exact_binary_mean(scores_f[c], n0)):
                            can_stay_modB = True
                            break
                if not can_stay_modB:
                    must_escape_modB += 1
                    if not can_sat_univ[c]:
                        must_shift_only_modB += 1
            if must_escape_modB > 2 * max_sat_u + has_tail_u or must_shift_only_modB > max_sat_u + has_tail_u:
                return False

        init_set = frozenset(init_counts)

        # Exact O(M) uniform-init saturation-wave multiset solver (catches M=513/516/100000 when
        # w_post == 1 or B is divisible by span = N - init_v): every full saturation step consumes
        # exact `span` cells, fixing the exact final count multiset `{N x n_sat, init+rem x 1, init x rest}`!
        if wave_tr_spill == 0 and len(init_set) == 1 and w_post >= 1:
            init_v = init_counts[0]
            span = eff_n_tasks - init_v
            if span >= 1 and (w_post == 1 or B % span == 0):
                n_sat_ex, part_rem = divmod(rem_post, span)
                if n_sat_ex > m_cur or (part_rem > 0 and n_sat_ex + 1 > m_cur):
                    return False
                can_init_flags = [
                    arm_lo[c] <= init_v <= arm_hi[c]
                    and init_v % d_mins[c] == 0
                    and _is_exact_binary_mean(scores_f[c], init_v)
                    for c in range(m_cur)
                ]
                can_sat_flags = [
                    arm_lo[c] <= eff_n_tasks <= arm_hi[c]
                    and eff_n_tasks % d_mins[c] == 0
                    and _is_exact_binary_mean(scores_f[c], eff_n_tasks)
                    for c in range(m_cur)
                ]
                if part_rem == 0:
                    if any(not (ci or cs) for ci, cs in zip(can_init_flags, can_sat_flags)):
                        return False
                    must_sat = sum(1 for ci, cs in zip(can_init_flags, can_sat_flags) if cs and not ci)
                    can_sat_cnt = sum(1 for cs in can_sat_flags if cs)
                    if not (must_sat <= n_sat_ex <= can_sat_cnt):
                        return False
                else:
                    part_v = init_v + part_rem
                    can_part_flags = [
                        arm_lo[c] <= part_v <= arm_hi[c]
                        and part_v % d_mins[c] == 0
                        and _is_exact_binary_mean(scores_f[c], part_v)
                        for c in range(m_cur)
                    ]
                    neither_is = [c for c in range(m_cur) if not (can_init_flags[c] or can_sat_flags[c])]
                    if len(neither_is) > 1:
                        return False
                    part_cands = neither_is if len(neither_is) == 1 else [c for c in range(m_cur) if can_part_flags[c]]
                    if not part_cands or not any(can_part_flags[c] for c in part_cands):
                        return False
                    tot_must_sat = sum(1 for ci, cs in zip(can_init_flags, can_sat_flags) if cs and not ci)
                    tot_can_sat = sum(1 for cs in can_sat_flags if cs)
                    feasible_p = False
                    for p_c in part_cands:
                        if not can_part_flags[p_c]:
                            continue
                        ms_o = tot_must_sat - (1 if (can_sat_flags[p_c] and not can_init_flags[p_c]) else 0)
                        cs_o = tot_can_sat - (1 if can_sat_flags[p_c] else 0)
                        if ms_o <= n_sat_ex <= cs_o:
                            feasible_p = True
                            break
                    if not feasible_p:
                        return False

        # Exact zero-spillover characterization: spillover into another arm can ONLY occur if at least
        # one arm reaches N (`can_saturate == True`). When no arm can realize its reported score at N,
        # saturation spillover is mathematically impossible even when `paid_tasks == N`!
        can_saturate = any(
            arm_hi[c] == eff_n_tasks
            and eff_n_tasks % d_mins[c] == 0
            and _is_exact_binary_mean(scores_f[c], eff_n_tasks)
            for c in range(m_cur)
        )
        zero_spill_div = all((eff_n_tasks - v) % B == 0 for v in init_set)
        if wave_tr_spill == 0 and max_init <= eff_n_tasks and (
            paid_tasks < eff_n_tasks
            or (max_init + rem_post) <= eff_n_tasks
            or not can_saturate
            or zero_spill_div
            or m_cur == 2
        ):
            if (
                m_cur == 2
                and not zero_spill_div
                and paid_tasks == eff_n_tasks
                and eff_n_tasks + min(init_counts) <= paid_cells <= 2 * eff_n_tasks
            ):
                other_c = paid_cells - eff_n_tasks
                for c0, c1 in ((eff_n_tasks, other_c), (other_c, eff_n_tasks)):
                    if (
                        arm_lo[0] <= c0 <= arm_hi[0]
                        and arm_lo[1] <= c1 <= arm_hi[1]
                        and c0 % d_mins[0] == 0
                        and c1 % d_mins[1] == 0
                        and _is_exact_binary_mean(scores_f[0], c0)
                        and _is_exact_binary_mean(scores_f[1], c1)
                    ):
                        return True
            def _check_bv_tuple(bvs: Tuple[int, ...]) -> bool:
                arm_progs: List[Tuple[int, int, int]] = []
                exact_k_sets: List[Optional[Tuple[int, ...]]] = []
                arm_has_holes: List[bool] = []
                for idx_a, (bv, d_c) in enumerate(zip(bvs, d_mins)):
                    hi_a = arm_hi[idx_a]
                    lo_a = arm_lo[idx_a]
                    if bv > hi_a:
                        return False
                    k_cap = min(n_full, (hi_a - bv) // B)
                    k_min_a = max(0, (lo_a - bv + B - 1) // B)
                    prog = _ucbe_wave_k_prog(bv, B, d_c, k_cap, k_min=k_min_a)
                    if prog is None:
                        return False
                    # When hi_a > 2^26 fell back to d_c == 1 for a non-extremal score, refine with exact
                    # floor_sum bounds + exact hole-count check + convergent/gap modulus lifting!
                    if d_c == 1 and scores_f[idx_a] not in (0.0, 1.0):
                        lifted = _lift_binary_mean_ap(scores_f[idx_a], bv, B, prog)
                        if lifted is None:
                            return False
                        prog, ks_opt, has_h = lifted
                        exact_k_sets.append(ks_opt)
                        arm_has_holes.append(has_h)
                    else:
                        exact_k_sets.append(None)
                        arm_has_holes.append(False)
                    arm_progs.append(prog)

                if any(arm_has_holes):
                    # Exact M == 2 intersection when one arm is hole-free AP and the other has non-AP holes:
                    if m_cur == 2 and sum(1 for h in arm_has_holes if h) == 1 and all(ks is None for ks in exact_k_sets):
                        idx_h = 0 if arm_has_holes[0] else 1
                        idx_d = 1 - idx_h
                        k0_h, kh_h, st_h = arm_progs[idx_h]
                        k0_d, kh_d, st_d = arm_progs[idx_d]
                        inter = _intersect_two_aps(k0_h, kh_h, st_h, n_full - kh_d, n_full - k0_d, st_d)
                        if inter is None:
                            return False
                        i0, i1, ist = inter
                        return _has_exact_binary_mean_in_ap(
                            scores_f[idx_h], bvs[idx_h] + i0 * B, ist * B, 0, (i1 - i0) // ist
                        )
                    # Constructive verified witness check before failing closed (NEVER treat gapped AP as dense!)
                    if m_cur == 2:
                        k0_0, kh_0, st_0 = arm_progs[0]
                        k0_1, kh_1, st_1 = arm_progs[1]
                        for kc in (k0_0, kh_0, k0_0 + (((kh_0 - k0_0) // st_0) // 2) * st_0):
                            other = n_full - kc
                            if (
                                k0_1 <= other <= kh_1
                                and (other - k0_1) % st_1 == 0
                                and _is_exact_binary_mean(scores_f[0], bvs[0] + kc * B)
                                and _is_exact_binary_mean(scores_f[1], bvs[1] + other * B)
                            ):
                                return True
                    return False

                if any(ks is not None for ks in exact_k_sets):
                    base_sum = sum(p[0] for p in arm_progs)
                    rem_exact = n_full - base_sum
                    if rem_exact < 0:
                        return False
                    if rem_exact <= 262_144:
                        mask_e = (1 << (rem_exact + 1)) - 1
                        bits_e = 1
                        for ks, (k0, kh, st_k) in zip(exact_k_sets, arm_progs):
                            if ks is not None:
                                nxt_b = 0
                                for kv in ks:
                                    sh = kv - k0
                                    if sh <= rem_exact:
                                        nxt_b |= (bits_e << sh) & mask_e
                                bits_e = nxt_b
                            else:
                                cnt_s = min((kh - k0) // st_k, rem_exact // st_k)
                                pw = 1
                                while cnt_s > 0:
                                    take = min(pw, cnt_s)
                                    bits_e |= (bits_e << (take * st_k)) & mask_e
                                    cnt_s -= take
                                    pw <<= 1
                            if not bits_e:
                                return False
                        return bool((bits_e >> rem_exact) & 1)
                    if m_cur == 2:
                        idx_set = 0 if exact_k_sets[0] is not None else 1
                        idx_oth = 1 - idx_set
                        ks_s = exact_k_sets[idx_set]
                        assert ks_s is not None
                        oth_ks = exact_k_sets[idx_oth]
                        if oth_ks is not None:
                            oth_lookup = set(oth_ks)
                            return any((n_full - kv) in oth_lookup for kv in ks_s)
                        k0_o, kh_o, st_o = arm_progs[idx_oth]
                        return any(k0_o <= n_full - kv <= kh_o and (n_full - kv - k0_o) % st_o == 0 for kv in ks_s)
                    # General M >= 3 with huge rem_exact and a gapped finite set: bounded exact sparse DP (fail closed!)
                    reach_k: Set[int] = {0}
                    for ks, (k0, kh, st_k) in zip(exact_k_sets, arm_progs):
                        vals_a = ks if ks is not None else range(k0, kh + 1, st_k)
                        nxt_rk: Set[int] = set()
                        for acc_k in reach_k:
                            for kv in vals_a:
                                nv = acc_k + kv
                                if nv <= n_full:
                                    nxt_rk.add(nv)
                                    if len(nxt_rk) > 65536:
                                        return False
                        reach_k = nxt_rk
                        if not reach_k:
                            return False
                    return n_full in reach_k

                rem_k = n_full - sum(p[0] for p in arm_progs)
                if rem_k < 0:
                    return False
                non_unit = [(0, hi - lo, st) for lo, hi, st in arm_progs if st > 1]
                unit_caps = [hi - lo for lo, hi, st in arm_progs if st == 1]
                if not unit_caps:
                    return _mult_sum_feasible(non_unit, 0, 0, 0, rem_k)
                if len(set(unit_caps)) == 1:
                    return _mult_sum_feasible(non_unit, len(unit_caps), 0, unit_caps[0], rem_k)
                return _mult_sum_feasible(non_unit, 1, 0, sum(unit_caps), rem_k)

            # Fast exact multiset assignment enumeration (handles arbitrary n_full including M=2..8!)
            distinct_init_vals = sorted(set(init_counts))
            if len(distinct_init_vals) == 1:
                base_val = distinct_init_vals[0]
                if tail == 0:
                    return _check_bv_tuple((base_val,) * m_cur)
                tried_sig: Set[Tuple[int, int, int, float]] = set()
                for idx_t, d_t in enumerate(d_mins):
                    sig_t = (d_t, arm_lo[idx_t], arm_hi[idx_t], scores_f[idx_t])
                    if sig_t in tried_sig:
                        continue
                    tried_sig.add(sig_t)
                    bvs_t = tuple(base_val + (tail if j == idx_t else 0) for j in range(m_cur))
                    if _check_bv_tuple(bvs_t):
                        return True
                return False
            elif m_cur <= 8:
                init_mult = sorted(init_counts)
                seen_sigs: Set[Tuple[Tuple[int, int, int, int, float], ...]] = set()

                def _gen_unique_perms(rem_counts: Tuple[int, ...]) -> List[Tuple[int, ...]]:
                    if not rem_counts:
                        return [()]
                    out_p: List[Tuple[int, ...]] = []
                    prev_v: Optional[int] = None
                    for i_p, v_p in enumerate(rem_counts):
                        if v_p == prev_v:
                            continue
                        prev_v = v_p
                        rest = rem_counts[:i_p] + rem_counts[i_p + 1 :]
                        for tail_p in _gen_unique_perms(rest):
                            out_p.append((v_p,) + tail_p)
                    return out_p

                for perm in _gen_unique_perms(tuple(init_mult)):
                    tail_targets = range(m_cur) if tail > 0 else (-1,)
                    for idx_t in tail_targets:
                        bvs_cand = tuple(
                            perm[j] + (tail if j == idx_t else 0) for j in range(m_cur)
                        )
                        sig = tuple(sorted(zip(bvs_cand, d_mins, arm_lo, arm_hi, scores_f)))
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                        if _check_bv_tuple(bvs_cand):
                            return True
                return False
            elif m_cur <= 64 and n_full <= 512:
                # Unified exact bitmask DP over the exact 2- or 3-value `init_counts` multiset
                # (handles BOTH B >= M and B < M for M <= 64!).
                val_cnts = collections.Counter(init_counts)
                sorted_vs = sorted(val_cnts.keys())
                base_v0 = sorted_vs[0]
                other_vs = sorted_vs[1:]  # length 1 or 2
                need_other = tuple(val_cnts[v] for v in other_vs)
                need_t = 1 if tail > 0 else 0
                mask_k = (1 << (n_full + 1)) - 1
                if len(other_vs) == 1:
                    v1 = other_vs[0]
                    c1 = need_other[0]
                    dp2: Dict[Tuple[int, int], int] = {(0, 0): 1}
                    for idx_a, d_c in enumerate(d_mins):
                        hi_a = arm_hi[idx_a]
                        lo_a = arm_lo[idx_a]
                        need_exact_flt = d_c == 1 and scores_f[idx_a] not in (0.0, 1.0)
                        nxt2: Dict[Tuple[int, int], int] = {}
                        for (u1, ut), bits in dp2.items():
                            for d1, bv_base in ((0, base_v0), (1, v1)):
                                if u1 + d1 > c1:
                                    continue
                                for dt in ((0, 1) if need_t else (0,)):
                                    if ut + dt > need_t:
                                        continue
                                    bv = bv_base + (tail if dt else 0)
                                    if bv > hi_a:
                                        continue
                                    k_cap = min(n_full, (hi_a - bv) // B)
                                    k_min_a = max(0, (lo_a - bv + B - 1) // B)
                                    prog = _ucbe_wave_k_prog(bv, B, d_c, k_cap, k_min=k_min_a)
                                    if prog is None:
                                        continue
                                    k0, k_hi, st = prog
                                    shifted = 0
                                    for kv in range(k0, k_hi + 1, st):
                                        if need_exact_flt and not _is_exact_binary_mean(scores_f[idx_a], bv + kv * B):
                                            continue
                                        shifted |= (bits << kv) & mask_k
                                    if shifted:
                                        key_st = (u1 + d1, ut + dt)
                                        nxt2[key_st] = nxt2.get(key_st, 0) | shifted
                        dp2 = nxt2
                        if not dp2:
                            return False
                    return bool((dp2.get((c1, need_t), 0) >> n_full) & 1)
                else:
                    v1, v2 = other_vs[0], other_vs[1]
                    c1, c2 = need_other[0], need_other[1]
                    dp3: Dict[Tuple[int, int, int], int] = {(0, 0, 0): 1}
                    for idx_a, d_c in enumerate(d_mins):
                        hi_a = arm_hi[idx_a]
                        lo_a = arm_lo[idx_a]
                        need_exact_flt = d_c == 1 and scores_f[idx_a] not in (0.0, 1.0)
                        nxt3: Dict[Tuple[int, int, int], int] = {}
                        for (u1, u2, ut), bits in dp3.items():
                            for d1, d2, bv_base in ((0, 0, base_v0), (1, 0, v1), (0, 1, v2)):
                                if u1 + d1 > c1 or u2 + d2 > c2:
                                    continue
                                for dt in ((0, 1) if need_t else (0,)):
                                    if ut + dt > need_t:
                                        continue
                                    bv = bv_base + (tail if dt else 0)
                                    if bv > hi_a:
                                        continue
                                    k_cap = min(n_full, (hi_a - bv) // B)
                                    k_min_a = max(0, (lo_a - bv + B - 1) // B)
                                    prog = _ucbe_wave_k_prog(bv, B, d_c, k_cap, k_min=k_min_a)
                                    if prog is None:
                                        continue
                                    k0, k_hi, st = prog
                                    shifted = 0
                                    for kv in range(k0, k_hi + 1, st):
                                        if need_exact_flt and not _is_exact_binary_mean(scores_f[idx_a], bv + kv * B):
                                            continue
                                        shifted |= (bits << kv) & mask_k
                                    if shifted:
                                        key_st3 = (u1 + d1, u2 + d2, ut + dt)
                                        nxt3[key_st3] = nxt3.get(key_st3, 0) | shifted
                        dp3 = nxt3
                        if not dp3:
                            return False
                    return bool((dp3.get((c1, c2, need_t), 0) >> n_full) & 1)

    fb_progs: List[Tuple[int, int, int]] = []
    fb_exact_sets: List[Optional[Tuple[int, ...]]] = []
    fb_holes: List[bool] = []
    for idx_a, d in enumerate(d_mins):
        lo = ((arm_lo[idx_a] + d - 1) // d) * d
        hi = (arm_hi[idx_a] // d) * d
        if lo > hi:
            return False
        if d == 1 and scores_f[idx_a] not in (0.0, 1.0):
            lifted_fb = _lift_binary_mean_ap(scores_f[idx_a], 0, 1, (lo, hi, 1))
            if lifted_fb is None:
                return False
            p_fb, ks_fb, h_fb = lifted_fb
            fb_progs.append(p_fb)
            fb_exact_sets.append(ks_fb)
            fb_holes.append(h_fb)
        else:
            fb_progs.append((lo, hi, d))
            fb_exact_sets.append(None)
            fb_holes.append(False)
    if any(fb_holes):
        if m_cur == 2 and sum(1 for h in fb_holes if h) == 1 and all(ks is None for ks in fb_exact_sets):
            idx_h = 0 if fb_holes[0] else 1
            idx_d = 1 - idx_h
            k0_h, kh_h, st_h = fb_progs[idx_h]
            k0_d, kh_d, st_d = fb_progs[idx_d]
            inter_fb = _intersect_two_aps(k0_h, kh_h, st_h, paid_cells - kh_d, paid_cells - k0_d, st_d)
            if inter_fb is None:
                return False
            i0, i1, ist = inter_fb
            return _has_exact_binary_mean_in_ap(scores_f[idx_h], i0, ist, 0, (i1 - i0) // ist)
        if m_cur == 2:
            k0_0, kh_0, st_0 = fb_progs[0]
            k0_1, kh_1, st_1 = fb_progs[1]
            for nc in (k0_0, kh_0, k0_0 + (((kh_0 - k0_0) // st_0) // 2) * st_0):
                other = paid_cells - nc
                if (
                    k0_1 <= other <= kh_1
                    and (other - k0_1) % st_1 == 0
                    and _is_exact_binary_mean(scores_f[0], nc)
                    and _is_exact_binary_mean(scores_f[1], other)
                ):
                    return True
        return False
    if any(ks is not None for ks in fb_exact_sets):
        rem_fb = paid_cells - sum(p[0] for p in fb_progs)
        if rem_fb < 0:
            return False
        if rem_fb <= 262_144:
            mask_fb = (1 << (rem_fb + 1)) - 1
            bits_fb = 1
            for ks, (k0, kh, st_k) in zip(fb_exact_sets, fb_progs):
                if ks is not None:
                    nxt_fb = 0
                    for nv in ks:
                        sh = nv - k0
                        if sh <= rem_fb:
                            nxt_fb |= (bits_fb << sh) & mask_fb
                    bits_fb = nxt_fb
                else:
                    cnt_s = min((kh - k0) // st_k, rem_fb // st_k)
                    pw = 1
                    while cnt_s > 0:
                        take = min(pw, cnt_s)
                        bits_fb |= (bits_fb << (take * st_k)) & mask_fb
                        cnt_s -= take
                        pw <<= 1
                if not bits_fb:
                    return False
            return bool((bits_fb >> rem_fb) & 1)
        if m_cur == 2:
            idx_set = 0 if fb_exact_sets[0] is not None else 1
            idx_oth = 1 - idx_set
            ks_s = fb_exact_sets[idx_set]
            assert ks_s is not None
            oth_ks = fb_exact_sets[idx_oth]
            if oth_ks is not None:
                oth_lookup = set(oth_ks)
                return any((paid_cells - nv) in oth_lookup for nv in ks_s)
            k0_o, kh_o, st_o = fb_progs[idx_oth]
            return any(k0_o <= paid_cells - nv <= kh_o and (paid_cells - nv - k0_o) % st_o == 0 for nv in ks_s)
        return False
    rem_c = paid_cells - sum(p[0] for p in fb_progs)
    if rem_c < 0:
        return False
    non_ones = [(0, hi - lo, st) for lo, hi, st in fb_progs if st > 1]
    unit_caps_fb = [hi - lo for lo, hi, st in fb_progs if st == 1]
    if not unit_caps_fb:
        return _mult_sum_feasible(non_ones, 0, 0, 0, rem_c)
    return _mult_sum_feasible(non_ones, 1, 0, sum(unit_caps_fb), rem_c)


class _LazyArmPool:
    """
    Exact uniform without-replacement per-arm task pool over `0..N-1` using lazy sparse
    Fisher-Yates seeded independently per `(seed, arm, N)` via SHA-256.
    Drawing `k` tasks takes O(k) time and O(k) memory regardless of `N` (even at `N = 2^53+1`),
    with an identical uniform distribution over all `N! / (N - k)!` ordered `k`-tuples.
    """
    __slots__ = ("_rng", "_rem", "_swaps")

    def __init__(self, N: int, seed: int, arm: int) -> None:
        key = hashlib.sha256(f"gateaudit_arm_pool_v1:{seed}:{arm}:{N}".encode("ascii")).digest()
        self._rng = random.Random(key)
        self._rem = N
        self._swaps: Dict[int, int] = {}

    @property
    def remaining(self) -> int:
        return self._rem

    def __len__(self) -> int:
        return self._rem

    def __bool__(self) -> bool:
        return self._rem > 0

    def pop(self) -> int:
        i = self._rem - 1
        j = self._rng.randrange(i + 1)
        val = self._swaps.get(j, j)
        self._swaps[j] = self._swaps.pop(i, i)
        self._rem = i
        return val


def _build_seed_draws_by_col(N: int, M: int, seed: int, counts: Sequence[int]) -> Tuple[Tuple[int, ...], ...]:
    """
    Reconstruct the exact first `counts[c]` popped task indices for each arm `c in 0..M-1`
    in O(sum(counts)) time & memory — valid for arbitrary `N` with ZERO `N`-cutoff!
    """
    out: List[Tuple[int, ...]] = []
    for c in range(M):
        k = min(N, max(0, counts[c]))
        pool = _LazyArmPool(N, seed, c)
        out.append(tuple(pool.pop() for _ in range(k)))
    return tuple(out)


def _build_seed_rem_by_col(N: int, M: int, seed: int) -> Tuple[Tuple[int, ...], ...]:
    """Reconstruct the full per-arm without-replacement stack (`col[-1]` = 1st pop) for small/dev `N`."""
    draws = _build_seed_draws_by_col(N, M, seed, (N,) * M)
    return tuple(tuple(reversed(d)) for d in draws)


def _lazy_first_draw(N: int, seed: int, col: int) -> int:
    """Bit-for-bit identical first pop of `_LazyArmPool(N, seed, col)` without dict allocation."""
    key = hashlib.sha256(f"gateaudit_arm_pool_v1:{seed}:{col}:{N}".encode("ascii")).digest()
    return random.Random(key).randrange(N)


def _seed_task_occupancy_feasible(
    method: str,
    N: int,
    M: int,
    seed: int,
    paid_cells: int,
    paid_tasks: int,
    max_executed_batch: int,
    paid_waves: int = 1,
    scores_f: Optional[Tuple[float, ...]] = None,
    zero_denom_fallbacks: Optional[int] = None,
) -> bool:
    """
    Exact seed-bound task-union occupancy check for UCB-E, PULSE-ext, and Native-PULSE-adapted
    using O(k) lazy sparse Fisher-Yates draws (ZERO `N`-cutoff — exact even at `N = 2^53+1`!).
    Jointly enforces wave-reachable per-arm pull counts, UCB-E score denominators, pairwise
    extra-cost collision feasibility, 2-wave single-arm spillover, colliding-task equivalence-class
    compression, and exact seeded task-union cardinality.
    """
    _MAX_SEED_DRAWS = 1_000_000
    _MAX_SINGLE_DRAW_ARMS = 4_000_000
    if paid_cells < M:
        if method == "UCB-E" and scores_f is not None:
            forced_arms = [c for c in range(M) if scores_f[c] > 0.0]
            if len(forced_arms) > paid_cells:
                return False
            # Zero-cutoff early-exit lower bound on forced arms (O(paid_tasks) even at M = 10^8!):
            forced_tasks: Set[int] = set()
            drew_all_forced = True
            for idx_fa, c in enumerate(forced_arms):
                forced_tasks.add(_lazy_first_draw(N, seed, c))
                if len(forced_tasks) > paid_tasks:
                    return False
                if idx_fa + 1 >= _MAX_SINGLE_DRAW_ARMS and idx_fa + 1 < len(forced_arms):
                    drew_all_forced = False
                    break
            if not drew_all_forced:
                return True
            rem_pick = paid_cells - len(forced_arms)
            if rem_pick == 0:
                return paid_tasks == len(forced_tasks)
            need_t = paid_tasks - len(forced_tasks)
            if need_t < 0 or need_t > rem_pick or paid_tasks > N:
                return False
            if M <= _MAX_SINGLE_DRAW_ARMS:
                forced_set = set(forced_arms)
                if need_t == 0:
                    n_in_0 = 0
                    for c in range(M):
                        if c not in forced_set and _lazy_first_draw(N, seed, c) in forced_tasks:
                            n_in_0 += 1
                            if n_in_0 >= rem_pick:
                                return True
                    return False
                if need_t == rem_pick:
                    fresh_seen: Set[int] = set()
                    for c in range(M):
                        if c not in forced_set:
                            v_u = _lazy_first_draw(N, seed, c)
                            if v_u not in forced_tasks:
                                fresh_seen.add(v_u)
                                if len(fresh_seen) >= rem_pick:
                                    return True
                    return False
                n_in = 0
                fresh_counts: Dict[int, int] = {}
                for c in range(M):
                    if c not in forced_set:
                        v_u = _lazy_first_draw(N, seed, c)
                        if v_u in forced_tasks:
                            n_in += 1
                        else:
                            fresh_counts[v_u] = fresh_counts.get(v_u, 0) + 1
                        if n_in >= rem_pick - need_t and len(fresh_counts) >= need_t:
                            return True
                max_u = len(forced_tasks) + min(rem_pick, len(fresh_counts))
                need_fresh = max(0, rem_pick - n_in)
                min_new = 0
                if need_fresh > 0:
                    freqs = sorted(fresh_counts.values(), reverse=True)
                    rem_k = need_fresh
                    for f_cnt in freqs:
                        if rem_k <= 0:
                            break
                        rem_k -= f_cnt
                        min_new += 1
                return len(forced_tasks) + min_new <= paid_tasks <= max_u
            return True
        if method in ("PULSE-ext", "Native PULSE") and scores_f is not None:
            eligible_arms: Sequence[int] = [c for c in range(M) if scores_f[c] in (0.0, 1.0)]
            if len(eligible_arms) < paid_cells:
                return False
        else:
            eligible_arms = range(M)
        if len(eligible_arms) > _MAX_SINGLE_DRAW_ARMS:
            return True
        if paid_tasks == 1:
            seen_c1: Dict[int, int] = {}
            for c in eligible_arms:
                v_e = _lazy_first_draw(N, seed, c)
                cnt_e = seen_c1.get(v_e, 0) + 1
                if cnt_e >= paid_cells:
                    return True
                seen_c1[v_e] = cnt_e
            return False
        if paid_tasks == paid_cells:
            seen_sp: Set[int] = set()
            for c in eligible_arms:
                seen_sp.add(_lazy_first_draw(N, seed, c))
                if len(seen_sp) >= paid_cells:
                    return True
            return False
        counts_el: Dict[int, int] = {}
        for c in eligible_arms:
            v_e = _lazy_first_draw(N, seed, c)
            counts_el[v_e] = counts_el.get(v_e, 0) + 1
        max_u = min(paid_cells, len(counts_el))
        freqs = sorted(counts_el.values(), reverse=True)
        rem_k = paid_cells
        min_u = 0
        for f_cnt in freqs:
            if rem_k <= 0:
                break
            rem_k -= f_cnt
            min_u += 1
        return min_u <= paid_tasks <= max_u

    if method == "Native-PULSE-adapted":
        wave1_sz = min(paid_cells, M)
        q_base = 1
        r1 = 0
    else:
        wave1_sz = min(paid_cells, max_executed_batch)
        q_base = max(1, min(N, wave1_sz // M))
        r1 = (wave1_sz % M) if (wave1_sz >= M and q_base < N) else 0

    lb_arms = [q_base] * M
    d_arms = [1] * M
    ub_arm_global = min(N, paid_tasks)
    if paid_waves == 1 and method != "Native-PULSE-adapted":
        q_w, r_w = divmod(paid_cells, M)
        ub_arm_global = min(ub_arm_global, q_w + (1 if r_w > 0 else 0))
    if method == "UCB-E" and scores_f is not None:
        if ub_arm_global <= 67_108_864:
            for c in range(M):
                sc = scores_f[c]
                if sc == 0.0 or sc == 1.0:
                    d_c = 1
                else:
                    d_c = Fr(sc).limit_denominator(ub_arm_global).denominator
                    if d_c < 1 or d_c > ub_arm_global or not _is_exact_binary_mean(sc, d_c):
                        return False
                d_arms[c] = d_c
                lb_c = ((q_base + d_c - 1) // d_c) * d_c
                if lb_c > ub_arm_global:
                    return False
                lb_arms[c] = lb_c
            if sum(lb_arms) > paid_cells:
                return False
    elif method == "PULSE-ext" and scores_f is not None:
        # In PULSE-ext with paid_cells >= M, every arm with n_c == 1 has beta_1 = 0 -> score in {0.0, 1.0},
        # and (for exact IEEE-754 integers 2 <= N <= 2^53) every arm with n_c == 2 has beta_1 = beta_2 = 0 ->
        # score in the exact 4-value draw-2 set. Any arm outside these sets forces n_c >= 2 (or >= 3).
        d2_set_p: Optional[frozenset[float]] = None
        if 2 <= N <= (1 << 53):
            if N == 2:
                d2_set_p = frozenset({0.0, 0.5, 1.0})
            else:
                vals_p2: Set[float] = set()
                for y1_d in (0, 1):
                    for y2_d in (0, 1):
                        z1_d = (0 + N * float(y1_d)) / N
                        z2_d = (y1_d + (N - 1) * float(y2_d)) / N
                        mu_d = (z1_d + z2_d) / 2
                        vals_p2.add((0 + N * mu_d) / N)
                d2_set_p = frozenset(vals_p2)
        for c in range(M):
            sc = scores_f[c]
            if sc not in (0.0, 1.0):
                req_lb_p = 3 if (d2_set_p is not None and sc not in d2_set_p) else 2
                if req_lb_p > ub_arm_global:
                    return False
                if req_lb_p > lb_arms[c]:
                    lb_arms[c] = req_lb_p
        if sum(lb_arms) > paid_cells:
            return False

    sum_lb = sum(lb_arms)
    extra = paid_cells - sum_lb
    if extra < 0:
        return False

    # Zero-cutoff early-exit lower bound on mandatory first draws (catches e.g. M=250_001, T=1 in 0.01ms!):
    if sum_lb > _MAX_SEED_DRAWS:
        seen_early: Set[int] = set()
        scan_lim = min(M, max(paid_tasks + 1, 2048))
        for c in range(scan_lim):
            seen_early.add(_lazy_first_draw(N, seed, c))
            if len(seen_early) > paid_tasks:
                return False

    if sum_lb <= _MAX_SEED_DRAWS:
        if extra == 0:
            draws_0 = _build_seed_draws_by_col(N, M, seed, lb_arms)
            base_union_0: Set[int] = set()
            for d_c_tup in draws_0:
                base_union_0.update(d_c_tup)
            return paid_tasks == len(base_union_0)
        if extra == 1 and sum_lb + M <= _MAX_SEED_DRAWS:
            req_1 = [min(N, lb_arms[c] + 1) for c in range(M)]
            draws_1 = _build_seed_draws_by_col(N, M, seed, req_1)
            base_union_1: Set[int] = set()
            for c in range(M):
                base_union_1.update(draws_1[c][: lb_arms[c]])
            base_sz_1 = len(base_union_1)
            possible_1 = {
                base_sz_1 + (0 if draws_1[c][lb_arms[c]] in base_union_1 else 1)
                for c in range(M)
                if lb_arms[c] < ub_arm_global and (method != "UCB-E" or d_arms[c] == 1)
            }
            return paid_tasks in possible_1

    # Exact 2-wave & 3-wave spillover checks plus universal W>=4 Wave-2 lower bound across ARBITRARY M
    # (covering UCB-E, PULSE-ext, AND Native-PULSE-adapted across all feasible equal warmups `w_cand`!).
    def _check_one_post_wave(q_b: int, w2_sz: int, enforce_scores: bool) -> Optional[bool]:
        if not (1 <= w2_sz <= max_executed_batch and q_b + w2_sz <= N):
            return None
        target_n = q_b + w2_sz
        if enforce_scores:
            forced_w = [c for c in range(M) if lb_arms[c] > q_b]
            if len(forced_w) > 1:
                return False
            cand_w = forced_w if forced_w else list(range(M))
            elig_w = [
                c
                for c in cand_w
                if target_n <= ub_arm_global
                and target_n >= lb_arms[c]
                and (method != "UCB-E" or target_n % d_arms[c] == 0)
            ]
        else:
            if target_n > ub_arm_global:
                return False
            elig_w = list(range(M))
        if not elig_w:
            return False
        if M * q_b + len(elig_w) * w2_sz > _MAX_SEED_DRAWS:
            return None
        elig_set = set(elig_w)
        base_u: Set[int] = set()
        ex_by_arm: Dict[int, List[int]] = {}
        for c in range(M):
            pool_c = _LazyArmPool(N, seed, c)
            for _ in range(q_b):
                base_u.add(pool_c.pop())
            if c in elig_set:
                ex_by_arm[c] = [pool_c.pop() for _ in range(w2_sz)]
        base_sz_w = len(base_u)
        possible_w = {
            base_sz_w + sum(1 for tid in ex_l if tid not in base_u)
            for ex_l in ex_by_arm.values()
        }
        return paid_tasks in possible_w

    def _check_two_post_waves(q_b: int, w2_sz: int, w3_sz: int, enforce_scores: bool) -> Optional[bool]:
        if not (1 <= w3_sz <= w2_sz <= max_executed_batch and q_b + w2_sz <= N and q_b + w3_sz <= N):
            return None
        n_same = q_b + w2_sz + w3_sz
        n_w2 = q_b + w2_sz
        n_w3 = q_b + w3_sz
        same_spills = n_same > N
        if enforce_scores:
            forced_gt = [c for c in range(M) if lb_arms[c] > q_b]
            if len(forced_gt) > 2:
                return False
            if same_spills:
                # Any same-arm spillover saturates arm i to ALL N tasks, forcing paid_tasks == N!
                if paid_tasks == N and N <= ub_arm_global:
                    return True
                elig_same = []
            else:
                same_cands = forced_gt if len(forced_gt) == 1 else ([] if len(forced_gt) == 2 else list(range(M)))
                elig_same = [
                    c for c in same_cands
                    if n_same <= ub_arm_global and n_same >= lb_arms[c] and (method != "UCB-E" or n_same % d_arms[c] == 0)
                ]
            elig_w2 = [
                c for c in range(M)
                if n_w2 <= ub_arm_global and n_w2 >= lb_arms[c] and (method != "UCB-E" or n_w2 % d_arms[c] == 0)
            ]
            elig_w3 = [
                c for c in range(M)
                if n_w3 <= ub_arm_global and n_w3 >= lb_arms[c] and (method != "UCB-E" or n_w3 % d_arms[c] == 0)
            ]
        else:
            forced_gt = []
            if same_spills:
                # Same-arm spillover fills all N rows of arm i -> paid_tasks == N identically!
                if paid_tasks == N and N <= ub_arm_global:
                    return True
                elig_same = []
            else:
                elig_same = list(range(M)) if n_same <= ub_arm_global else []
            elig_w2 = list(range(M)) if n_w2 <= ub_arm_global else []
            elig_w3 = list(range(M)) if n_w3 <= ub_arm_global else []
        if not elig_same and (not elig_w2 or not elig_w3):
            return False
        need_per_arm = [q_b] * M
        for c in elig_w3:
            if n_w3 > need_per_arm[c]:
                need_per_arm[c] = n_w3
        for c in elig_w2:
            if n_w2 > need_per_arm[c]:
                need_per_arm[c] = n_w2
        for c in elig_same:
            if n_same > need_per_arm[c]:
                need_per_arm[c] = n_same
        if sum(need_per_arm) > _MAX_SEED_DRAWS:
            return None
        draws_3 = _build_seed_draws_by_col(N, M, seed, need_per_arm)
        base_u3: Set[int] = set()
        for c in range(M):
            base_u3.update(draws_3[c][:q_b])
        base_sz3 = len(base_u3)
        if paid_tasks < base_sz3:
            return False
        # Coordinate-compress non-base task IDs into compact bitmasks (works even at N = 2^60!):
        tid_bit3: Dict[int, int] = {}
        m_w2: Dict[int, int] = {}
        m_w3: Dict[int, int] = {}
        m_same: Dict[int, int] = {}
        elig_w2_set = set(elig_w2)
        elig_w3_set = set(elig_w3)
        elig_same_set = set(elig_same)
        for c in range(M):
            if c not in elig_w2_set and c not in elig_w3_set and c not in elig_same_set:
                continue
            dc = draws_3[c]
            lim_c = len(dc)
            cur_m = 0
            for k_p in range(q_b, lim_c):
                tid_p = dc[k_p]
                if tid_p not in base_u3:
                    bi = tid_bit3.get(tid_p)
                    if bi is None:
                        bi = len(tid_bit3)
                        tid_bit3[tid_p] = bi
                    cur_m |= (1 << bi)
                cnt_p = k_p + 1
                if cnt_p == n_w3 and c in elig_w3_set:
                    m_w3[c] = cur_m
                if cnt_p == n_w2 and c in elig_w2_set:
                    m_w2[c] = cur_m
                if cnt_p == n_same and c in elig_same_set:
                    m_same[c] = cur_m
        # Check same-arm (i == j) allocations first (O(M)):
        for c in elig_same:
            if base_sz3 + m_same[c].bit_count() == paid_tasks:
                return True
        if not elig_w2 or not elig_w3:
            return False
        # Check distinct-arm (i != j) allocations:
        if len(forced_gt) == 2:
            f0, f1 = forced_gt[0], forced_gt[1]
            for i_a, j_a in ((f0, f1), (f1, f0)):
                if i_a in m_w2 and j_a in m_w3:
                    if base_sz3 + (m_w2[i_a] | m_w3[j_a]).bit_count() == paid_tasks:
                        return True
            return False
        if len(forced_gt) == 1:
            f0 = forced_gt[0]
            if f0 in m_w2:
                mf = m_w2[f0]
                for j_a in elig_w3:
                    if j_a != f0 and base_sz3 + (mf | m_w3[j_a]).bit_count() == paid_tasks:
                        return True
            if f0 in m_w3:
                mf = m_w3[f0]
                for i_a in elig_w2:
                    if i_a != f0 and base_sz3 + (m_w2[i_a] | mf).bit_count() == paid_tasks:
                        return True
            return False
        if M <= 1024:
            if w2_sz == w3_sz:
                # Symmetric case: only check unordered pairs i < j (e.g. 131k bit-ORs = 0.017s at M=513!):
                n_e = len(elig_w2)
                for idx_i in range(n_e):
                    ci = elig_w2[idx_i]
                    mi = m_w2[ci]
                    for idx_j in range(idx_i + 1, n_e):
                        if base_sz3 + (mi | m_w2[elig_w2[idx_j]]).bit_count() == paid_tasks:
                            return True
            else:
                for ci in elig_w2:
                    mi = m_w2[ci]
                    for cj in elig_w3:
                        if ci != cj and base_sz3 + (mi | m_w3[cj]).bit_count() == paid_tasks:
                            return True
            return False
        # For M > 1024, O(M) sound lower bound: every distinct pair covers at least `min_i |base ∪ m_w2[i]|`!
        min_pair_lb = base_sz3 + min(m_w2[ci].bit_count() for ci in elig_w2)
        if paid_tasks < min_pair_lb:
            return False
        return None

    def _check_wave2_single_arm_lb(q_b: int, w2_sz: int, enforce_scores: bool) -> bool:
        """
        Streaming O(1)-pool-memory, early-exit sound lower bound for ANY post-wave-1 regime (`W >= 2`):
        Wave 2 places `w2_sz` pulls onto ONE arm `i`, forcing `paid_tasks >= min_i |base ∪ draws[i][:q_b+w2_sz]|`.
        Stops scanning each arm `i` immediately once its new task count exceeds `paid_tasks - |base|`!
        """
        if not (1 <= w2_sz <= max_executed_batch and q_b + w2_sz <= N):
            return True
        target_n = q_b + w2_sz
        if target_n > ub_arm_global:
            return False
        _MAX_STREAM_LB_DRAWS = 4_000_000
        if M * q_b > _MAX_STREAM_LB_DRAWS:
            return True
        base_lb: Set[int] = set()
        if q_b == 1:
            for c in range(M):
                base_lb.add(_lazy_first_draw(N, seed, c))
        else:
            for c in range(M):
                pool_b = _LazyArmPool(N, seed, c)
                for _ in range(q_b):
                    base_lb.add(pool_b.pop())
        base_sz_lb = len(base_lb)
        if base_sz_lb > paid_tasks:
            return False
        max_new_allowed = paid_tasks - base_sz_lb
        draws_spent = M * q_b
        for c in range(M):
            pool_c = _LazyArmPool(N, seed, c)
            for _ in range(q_b):
                pool_c.pop()
            draws_spent += q_b
            add_c = 0
            exceeded = False
            for _ in range(w2_sz):
                if pool_c.pop() not in base_lb:
                    add_c += 1
                    if add_c > max_new_allowed:
                        exceeded = True
                        break
                draws_spent += 1
                if draws_spent > _MAX_STREAM_LB_DRAWS:
                    return True
            if not exceeded:
                # Found a valid arm c whose Wave-2 union stays <= paid_tasks!
                return True
        return False

    if (
        method in ("UCB-E", "PULSE-ext")
        and r1 == 0
        and q_base < N
        and wave1_sz == M * q_base
    ):
        rem_post = paid_cells - wave1_sz
        if paid_waves == 2:
            res_w2 = _check_one_post_wave(q_base, rem_post, True)
            if res_w2 is not None:
                return res_w2
            if not _check_wave2_single_arm_lb(q_base, rem_post, True):
                return False
        elif paid_waves == 3:
            w2_sz = min(max_executed_batch, rem_post)
            w3_sz = rem_post - w2_sz
            res_w3 = _check_two_post_waves(q_base, w2_sz, w3_sz, True)
            if res_w3 is not None:
                return res_w3
            if not _check_wave2_single_arm_lb(q_base, w2_sz, True):
                return False
        elif paid_waves >= 4 and rem_post > 0:
            if not _check_wave2_single_arm_lb(q_base, min(max_executed_batch, rem_post), True):
                return False
    elif method == "Native-PULSE-adapted" and paid_cells >= M:
        # Native-PULSE runs equal warmup `w_cand >= 1` per arm in its own wave loop (`w_warm` waves),
        # followed by `rem_post = paid_cells - w_cand * M` post-warmup cells in `w_post` waves!
        max_wc = min(N, paid_cells // M)
        if max_wc <= 128 and paid_cells <= _MAX_SEED_DRAWS:
            valid_wc_list: List[int] = []
            for wc in range(1, max_wc + 1):
                w_cells = wc * M
                rem_p = paid_cells - w_cells
                if zero_denom_fallbacks is not None:
                    if rem_p == 0 and zero_denom_fallbacks != 0:
                        continue
                    if zero_denom_fallbacks > rem_p:
                        continue
                w_warm = (w_cells + max_executed_batch - 1) // max_executed_batch
                w_post = (rem_p + max_executed_batch - 1) // max_executed_batch if rem_p > 0 else 0
                if w_warm + w_post != paid_waves:
                    continue
                valid_wc_list.append(wc)
            if not valid_wc_list:
                return False
            any_wc_possible = False
            all_wc_decided = True
            for wc in valid_wc_list:
                rem_p = paid_cells - wc * M
                w_post = (rem_p + max_executed_batch - 1) // max_executed_batch if rem_p > 0 else 0
                if rem_p == 0:
                    if wc * M <= _MAX_SEED_DRAWS:
                        dr_wc = _build_seed_draws_by_col(N, M, seed, [wc] * M)
                        u_wc: Set[int] = set()
                        for dt_wc in dr_wc:
                            u_wc.update(dt_wc)
                        if paid_tasks == len(u_wc):
                            any_wc_possible = True
                            break
                    else:
                        all_wc_decided = False
                elif w_post == 1 and wc + rem_p <= N:
                    res_np1 = _check_one_post_wave(wc, rem_p, False)
                    if res_np1 is True:
                        any_wc_possible = True
                        break
                    if res_np1 is None and _check_wave2_single_arm_lb(wc, rem_p, False):
                        all_wc_decided = False
                elif w_post == 2 and wc + min(max_executed_batch, rem_p) <= N:
                    w2_np = min(max_executed_batch, rem_p)
                    w3_np = rem_p - w2_np
                    res_np2 = _check_two_post_waves(wc, w2_np, w3_np, False)
                    if res_np2 is True:
                        any_wc_possible = True
                        break
                    if res_np2 is None and _check_wave2_single_arm_lb(wc, w2_np, False):
                        all_wc_decided = False
                elif w_post >= 3 and wc + max_executed_batch <= N:
                    if _check_wave2_single_arm_lb(wc, max_executed_batch, False):
                        all_wc_decided = False
                else:
                    all_wc_decided = False
            if not any_wc_possible and all_wc_decided:
                return False

    # Universal O(sum(ub_c)) sound pairwise-extra-cost-filtered seed-collision envelope across ALL M, N,
    # paid_cells, and methods (runs BEFORE M<=6 exact solver and catches budget-infeasible collisions!):
    ub_arms: List[int] = []
    for c in range(M):
        ub_c = min(N, ub_arm_global, lb_arms[c] + extra)
        if method == "UCB-E" and d_arms[c] > 1:
            ub_c = (ub_c // d_arms[c]) * d_arms[c]
        if ub_c < lb_arms[c]:
            return False
        ub_arms.append(ub_c)
    if sum(ub_arms) < paid_cells:
        return False
    total_ub = sum(ub_arms)
    draws_ub: Optional[Tuple[Tuple[int, ...], ...]] = None
    if total_ub <= _MAX_SEED_DRAWS:
        draws_ub = _build_seed_draws_by_col(N, M, seed, ub_arms)
        base_union_ub: Set[int] = set()
        for c in range(M):
            base_union_ub.update(draws_ub[c][: lb_arms[c]])
        base_sz_ub = len(base_union_ub)
        if paid_tasks < base_sz_ub or paid_tasks > min(N, base_sz_ub + extra):
            return False
        # Exact IFF single-wave pigeonhole check across ARBITRARY M (handles mixed forced/free arms!):
        # When `paid_waves == 1`, `method != "Native-PULSE-adapted"`, `q_base < N`, and `r1 > 0`,
        # Wave 1 is strictly round-robin in arbitrary `tie_rank` order, so EVERY arm has `n_c in {q_base, q_base+1}`,
        # forced arms already have `lb_arms[c] == q_base + 1`, and ANY `extra` subset of `unused_arms` is realizable.
        # By discrete IVT on single-element swaps, achievable occupancies form the exact interval [min_u, max_u]!
        if paid_waves == 1 and method != "Native-PULSE-adapted" and q_base < N and r1 > 0:
            unused_w1 = [
                c for c in range(M) if lb_arms[c] == q_base and ub_arms[c] >= q_base + 1
            ]
            if len(unused_w1) < extra:
                return False
            n_free_w1 = 0
            fresh_w1: List[int] = []
            for c in unused_w1:
                tid_next = draws_ub[c][q_base]
                if tid_next in base_union_ub:
                    n_free_w1 += 1
                else:
                    fresh_w1.append(tid_next)
            max_new_w1 = min(extra, len(set(fresh_w1)))
            need_fresh_w1 = max(0, extra - n_free_w1)
            min_new_w1 = 0
            if need_fresh_w1 > 0:
                freqs_w1 = sorted(collections.Counter(fresh_w1).values(), reverse=True)
                rem_fw1 = need_fresh_w1
                for fc_w1 in freqs_w1:
                    if rem_fw1 <= 0:
                        break
                    rem_fw1 -= fc_w1
                    min_new_w1 += 1
            return (base_sz_ub + min_new_w1) <= paid_tasks <= (base_sz_ub + max_new_w1)
        extra_costs: Dict[int, List[int]] = {}
        for c in range(M):
            lb_c_i = lb_arms[c]
            dc_u = draws_ub[c]
            for pos_off, tid in enumerate(dc_u[lb_c_i : ub_arms[c]], 1):
                extra_costs.setdefault(tid, []).append(pos_off)
        max_extra_collisions = 0
        n_fresh_avail = 0
        for tid, costs in extra_costs.items():
            if len(costs) > 1:
                costs.sort()
            # Max simultaneous copies of `tid` reachable within total extra pull budget `extra`:
            acc_c = 0
            m_sim = 0
            for c_val in costs:
                if acc_c + c_val <= extra:
                    acc_c += c_val
                    m_sim += 1
                else:
                    break
            if tid in base_union_ub:
                max_extra_collisions += m_sim
            else:
                if m_sim >= 1:
                    n_fresh_avail += 1
                if m_sim > 1:
                    max_extra_collisions += m_sim - 1
        if max_extra_collisions > extra:
            max_extra_collisions = extra
        min_tasks_env = base_sz_ub + (extra - max_extra_collisions)
        max_tasks_env = min(N, base_sz_ub + min(extra, n_fresh_avail))
        if not (min_tasks_env <= paid_tasks <= max_tasks_env):
            return False

    # Exact joint `(wave_reachable_counts, seed_occupancy, score_constraints)` verification:
    # - For M == 2 (paid_cells <= 1_000_000, ANY N!): exact O(paid_cells) incremental counter sweep!
    # - For M <= 6 (total_ub <= 1_000_000, ANY N & ANY paid_cells!): exact colliding-task run compression
    #   for singleton waves (`max_executed_batch == 1`) and filtered wave-reachable bitmask DFS otherwise!
    ub_arm = ub_arm_global
    if M == 2 and paid_cells <= _MAX_SEED_DRAWS:
        n0_lo = max(lb_arms[0], paid_cells - ub_arm)
        n0_hi = min(ub_arm, paid_cells - lb_arms[1])
        if n0_lo > n0_hi:
            return False
        reach_2: Optional[frozenset[Tuple[int, ...]]] = None
        if method in ("UCB-E", "PULSE-ext") and paid_waves <= 2048:
            reach_2 = _ucbe_reachable_states_bounded(2, N, paid_cells, max_executed_batch, max_states=2048)
        n1_hi = paid_cells - n0_lo
        draws_2 = _build_seed_draws_by_col(N, 2, seed, (n0_hi, n1_hi))
        d0, d1 = draws_2[0], draws_2[1]
        cnt_t: Dict[int, int] = {}
        uniq_t = 0
        for v in d0[:n0_lo]:
            prev = cnt_t.get(v, 0)
            cnt_t[v] = prev + 1
            if prev == 0:
                uniq_t += 1
        for v in d1[:n1_hi]:
            prev = cnt_t.get(v, 0)
            cnt_t[v] = prev + 1
            if prev == 0:
                uniq_t += 1
        for n0 in range(n0_lo, n0_hi + 1):
            n1 = paid_cells - n0
            if (
                uniq_t == paid_tasks
                and (method != "UCB-E" or (n0 % d_arms[0] == 0 and n1 % d_arms[1] == 0))
                and (reach_2 is None or ((n0, n1) if n0 <= n1 else (n1, n0)) in reach_2)
            ):
                return True
            if n0 < n0_hi:
                v_add = d0[n0]
                p_add = cnt_t.get(v_add, 0)
                cnt_t[v_add] = p_add + 1
                if p_add == 0:
                    uniq_t += 1
                v_rem = d1[n1 - 1]
                p_rem = cnt_t[v_rem] - 1
                if p_rem == 0:
                    del cnt_t[v_rem]
                    uniq_t -= 1
                else:
                    cnt_t[v_rem] = p_rem
        return False

    if (M <= 6 or (M <= 12 and total_ub <= 4096)) and total_ub <= _MAX_SEED_DRAWS:
        reach_m: Optional[frozenset[Tuple[int, ...]]] = None
        allowed_vals_set: Optional[Set[int]] = None
        if method in ("UCB-E", "PULSE-ext") and max_executed_batch > 1 and paid_waves <= 2048:
            raw_reach_m = _ucbe_reachable_states_bounded(M, N, paid_cells, max_executed_batch, max_states=2048)
            if raw_reach_m is not None:
                min_lb_all = min(lb_arms)
                reach_m = frozenset(st for st in raw_reach_m if st[-1] <= ub_arm and st[0] >= min_lb_all)
                if not reach_m:
                    return False
                allowed_vals_set = {v for st in reach_m for v in st}
        cands_per_arm: List[List[int]] = []
        for c in range(M):
            step_c = d_arms[c] if method == "UCB-E" else 1
            if allowed_vals_set is not None:
                c_list = sorted(
                    v for v in allowed_vals_set
                    if lb_arms[c] <= v <= ub_arms[c] and (v % step_c == 0)
                )
            else:
                c_list = list(range(lb_arms[c], ub_arms[c] + 1, step_c))
            if not c_list:
                return False
            cands_per_arm.append(c_list)
        max_need_per_arm = [c_list[-1] for c_list in cands_per_arm]
        draws_m = (
            tuple(draws_ub[c][: max_need_per_arm[c]] for c in range(M))
            if draws_ub is not None
            else _build_seed_draws_by_col(N, M, seed, max_need_per_arm)
        )
        # Colliding-task run compression: collapses sparse high-N regimes (like N=70_000..800_000, M=6,
        # C=55..300) from ~10^6 nodes to <100 nodes! Exact IFF for BOTH `reach_m is None` and
        # `reach_m is not None` (matching candidate sorted states in `reach_m` against each run's values).
        tid_arm_freq: Dict[int, int] = {}
        for c in range(M):
            for tid in draws_m[c]:
                tid_arm_freq[tid] = tid_arm_freq.get(tid, 0) + 1
        coll_tid_to_bit: Dict[int, int] = {}
        for tid, cnt in tid_arm_freq.items():
            if cnt >= 2:
                coll_tid_to_bit[tid] = len(coll_tid_to_bit)
        runs_per_arm: List[List[Tuple[int, int, int, int, frozenset[int]]]] = []
        for c in range(M):
            dc = draws_m[c]
            cm = [0] * (len(dc) + 1)
            for k_i, tid in enumerate(dc, 1):
                b_i = coll_tid_to_bit.get(tid)
                cm[k_i] = cm[k_i - 1] | (1 << b_i) if b_i is not None else cm[k_i - 1]
            arm_runs_raw: List[Tuple[int, int, int, int, List[int]]] = []
            step_c = d_arms[c] if method == "UCB-E" else 1
            for nc in cands_per_arm[c]:
                msk = cm[nc]
                if arm_runs_raw and arm_runs_raw[-1][0] == msk:
                    pm_old, lo_old, _, st_old, vs_old = arm_runs_raw[-1]
                    vs_old.append(nc)
                    arm_runs_raw[-1] = (pm_old, lo_old, nc, st_old, vs_old)
                else:
                    arm_runs_raw.append((msk, nc, nc, step_c, [nc]))
            runs_per_arm.append(
                [(msk, lo_v, hi_v, st_v, frozenset(vs_v)) for msk, lo_v, hi_v, st_v, vs_v in arm_runs_raw]
            )
        if max(len(r) for r in runs_per_arm) <= 12:
            rsuf_min = [0] * (M + 1)
            rsuf_max = [0] * (M + 1)
            for c in range(M - 1, -1, -1):
                rsuf_min[c] = rsuf_min[c + 1] + runs_per_arm[c][0][1]
                rsuf_max[c] = rsuf_max[c + 1] + runs_per_arm[c][-1][2]
            max_coll_allowed = paid_cells - paid_tasks
            run_nodes = [0]
            run_aborted = [False]
            chosen_runs: List[Tuple[int, int, int, int, frozenset[int]]] = [(0, 0, 0, 1, frozenset())] * M

            def _reach_matches_chosen() -> bool:
                assert reach_m is not None
                min_lo_ch = min(r[1] for r in chosen_runs)
                max_hi_ch = max(r[2] for r in chosen_runs)
                r_sets = [r[4] for r in chosen_runs]
                for st in reach_m:
                    if st[0] < min_lo_ch or st[-1] > max_hi_ch:
                        continue
                    uniq_v: List[int] = []
                    uniq_cnt: List[int] = []
                    for v_s in st:
                        if uniq_v and uniq_v[-1] == v_s:
                            uniq_cnt[-1] += 1
                        else:
                            uniq_v.append(v_s)
                            uniq_cnt.append(1)
                    compat: List[List[int]] = []
                    possible_st = True
                    for c_i in range(M):
                        rs_c = r_sets[c_i]
                        c_opts = [u_i for u_i, v_s in enumerate(uniq_v) if v_s in rs_c]
                        if not c_opts:
                            possible_st = False
                            break
                        compat.append(c_opts)
                    if not possible_st:
                        continue
                    compat.sort(key=len)

                    def _bt_st(idx_a: int) -> bool:
                        if idx_a == M:
                            return True
                        for u_i in compat[idx_a]:
                            if uniq_cnt[u_i] > 0:
                                uniq_cnt[u_i] -= 1
                                if _bt_st(idx_a + 1):
                                    return True
                                uniq_cnt[u_i] += 1
                        return False

                    if _bt_st(0):
                        return True
                return False

            def _dfs_runs(c_idx: int, min_sum: int, max_sum: int, u_mask: int, sum_bits: int) -> bool:
                if min_sum + rsuf_min[c_idx] > paid_cells or max_sum + rsuf_max[c_idx] < paid_cells:
                    return False
                if sum_bits - u_mask.bit_count() > max_coll_allowed:
                    return False
                if c_idx == M:
                    if paid_cells - sum_bits + u_mask.bit_count() != paid_tasks:
                        return False
                    if reach_m is not None:
                        return _reach_matches_chosen()
                    rem_target = paid_cells - min_sum
                    if rem_target == 0:
                        return True
                    non_unit = [(0, hi - lo, st) for _, lo, hi, st, _ in chosen_runs if st > 1 and hi > lo]
                    unit_slack = sum(hi - lo for _, lo, hi, st, _ in chosen_runs if st == 1)
                    if not non_unit:
                        return 0 <= rem_target <= unit_slack
                    return _mult_sum_feasible(non_unit, 1 if unit_slack > 0 else 0, 0, unit_slack, rem_target)
                run_nodes[0] += 1
                if run_nodes[0] > 65_536:
                    run_aborted[0] = True
                    return False
                for r_tup in runs_per_arm[c_idx]:
                    r_msk, r_lo, r_hi, _, _ = r_tup
                    chosen_runs[c_idx] = r_tup
                    if _dfs_runs(
                        c_idx + 1,
                        min_sum + r_lo,
                        max_sum + r_hi,
                        u_mask | r_msk,
                        sum_bits + r_msk.bit_count(),
                    ):
                        return True
                return False

            found_runs = _dfs_runs(0, 0, 0, 0, 0)
            if not run_aborted[0]:
                return found_runs

        # Coordinate-compress drawn task IDs so bitmasks stay tiny even at N = 2^53+1,
        # and order arms by fewest candidates first (MRV heuristic; `reach_m` is permutation-invariant).
        tid_to_bit: Dict[int, int] = {}
        raw_pmasks: List[List[int]] = []
        for c in range(M):
            dc = draws_m[c]
            pm = [0] * (len(dc) + 1)
            for k, tid in enumerate(dc, 1):
                bit_idx = tid_to_bit.get(tid)
                if bit_idx is None:
                    bit_idx = len(tid_to_bit)
                    tid_to_bit[tid] = bit_idx
                pm[k] = pm[k - 1] | (1 << bit_idx)
            raw_pmasks.append(pm)
        arm_ord = sorted(range(M), key=lambda c: len(cands_per_arm[c]))
        ord_cands = [cands_per_arm[c] for c in arm_ord]
        ord_pmasks = [raw_pmasks[c] for c in arm_ord]
        ord_last_set = frozenset(ord_cands[M - 1])
        base_mand_mask = 0
        for j in range(M):
            base_mand_mask |= ord_pmasks[j][ord_cands[j][0]]
        if base_mand_mask.bit_count() > paid_tasks:
            return False
        suf_min = [0] * (M + 1)
        for j in range(M - 1, -1, -1):
            suf_min[j] = suf_min[j + 1] + ord_cands[j][0]
        if base_mand_mask.bit_count() + (paid_cells - suf_min[0]) < paid_tasks:
            return False

        def _max_fit_idx(j: int, cm: int) -> int:
            cj = ord_cands[j]
            pmj = ord_pmasks[j]
            if (cm | pmj[cj[-1]]).bit_count() <= paid_tasks:
                return len(cj) - 1
            if (cm | pmj[cj[0]]).bit_count() > paid_tasks:
                return -1
            lo_b = 0
            hi_b = len(cj) - 1
            while lo_b < hi_b:
                mid_b = (lo_b + hi_b + 1) >> 1
                if (cm | pmj[cj[mid_b]]).bit_count() <= paid_tasks:
                    lo_b = mid_b
                else:
                    hi_b = mid_b - 1
            return lo_b

        dfs_nodes = [0]
        dfs_aborted = [False]
        cur_counts = [0] * M
        a_idx = M - 2
        b_idx = M - 1
        cands_a = ord_cands[a_idx]
        cands_b = ord_cands[b_idx]
        pm_a = ord_pmasks[a_idx]
        pm_b = ord_pmasks[b_idx]
        min_a = cands_a[0]
        min_b = cands_b[0]

        def _dfs_occ(c_idx: int, rem_c: int, cur_mask: int) -> bool:
            cur_bits = cur_mask.bit_count()
            if cur_bits > paid_tasks or cur_bits + (rem_c - suf_min[c_idx]) < paid_tasks:
                return False
            if c_idx == a_idx:
                fa_i = _max_fit_idx(a_idx, cur_mask)
                if fa_i < 0:
                    return False
                fb_i = _max_fit_idx(b_idx, cur_mask)
                if fb_i < 0:
                    return False
                lo_a = max(min_a, rem_c - cands_b[fb_i])
                hi_a = min(cands_a[fa_i], rem_c - min_b)
                if lo_a > hi_a:
                    return False
                i_lo_a = bisect.bisect_left(cands_a, lo_a)
                i_hi_a = bisect.bisect_right(cands_a, hi_a)
                for idx_a in range(i_hi_a - 1, i_lo_a - 1, -1):
                    na = cands_a[idx_a]
                    nb = rem_c - na
                    if nb not in ord_last_set:
                        continue
                    if (cur_mask | pm_a[na] | pm_b[nb]).bit_count() == paid_tasks:
                        if reach_m is not None:
                            cur_counts[a_idx] = na
                            cur_counts[b_idx] = nb
                            if tuple(sorted(cur_counts)) not in reach_m:
                                continue
                        return True
                return False
            dfs_nodes[0] += 1
            if dfs_nodes[0] > 2_500_000:
                dfs_aborted[0] = True
                return True
            fc_i = _max_fit_idx(c_idx, cur_mask)
            if fc_i < 0:
                return False
            cands_c = ord_cands[c_idx]
            fit_c = cands_c[fc_i]
            rest_fit = 0
            for j in range(c_idx + 1, M):
                fj_i = _max_fit_idx(j, cur_mask)
                if fj_i < 0:
                    return False
                rest_fit += ord_cands[j][fj_i]
            if fit_c + rest_fit < rem_c:
                return False
            lo_need = max(cands_c[0], rem_c - rest_fit)
            hi_need = min(fit_c, rem_c - suf_min[c_idx + 1])
            if lo_need > hi_need:
                return False
            i_lo = bisect.bisect_left(cands_c, lo_need)
            i_hi = bisect.bisect_right(cands_c, hi_need)
            pm_c = ord_pmasks[c_idx]
            for idx_c in range(i_hi - 1, i_lo - 1, -1):
                nc = cands_c[idx_c]
                cur_counts[c_idx] = nc
                if _dfs_occ(c_idx + 1, rem_c - nc, cur_mask | pm_c[nc]):
                    return True
            return False

        found_occ = _dfs_occ(0, paid_cells, base_mand_mask)
        if not dfs_aborted[0]:
            return found_occ

    # General fallback when M > 6 or total_ub > _MAX_SEED_DRAWS:
    if sum_lb + (M if r1 > 0 and q_base < N else 0) <= _MAX_SEED_DRAWS:
        req_g = [min(N, lb_arms[c] + (1 if (r1 > 0 and q_base < N and lb_arms[c] == q_base) else 0)) for c in range(M)]
        draws_g = _build_seed_draws_by_col(N, M, seed, req_g)
        base_union: Set[int] = set()
        for c in range(M):
            base_union.update(draws_g[c][: lb_arms[c]])
        base_sz = len(base_union)
        if paid_tasks < base_sz or paid_tasks > min(N, base_sz + extra):
            return False
        if r1 > 0 and q_base < N and all(lb == q_base for lb in lb_arms):
            next_elems = [draws_g[c][q_base] for c in range(M)]
            n_already_in = sum(1 for x in next_elems if x in base_union)
            fresh_vals = [x for x in next_elems if x not in base_union]
            need_fresh = max(0, r1 - n_already_in)
            if need_fresh > 0:
                f_freqs = sorted(collections.Counter(fresh_vals).values(), reverse=True)
                rem_f = need_fresh
                min_new = 0
                for fc in f_freqs:
                    if rem_f <= 0:
                        break
                    rem_f -= fc
                    min_new += 1
                if paid_tasks < base_sz + min_new:
                    return False
            if extra == r1:
                max_new = min(r1, len(set(fresh_vals)))
                if paid_tasks > base_sz + max_new:
                    return False
    return True


@dataclass(frozen=True)
class FixedBudgetResult:
    method: str
    winner: int
    paid_cells: int
    paid_tasks: int
    paid_waves: int
    max_executed_batch: int
    requested_budget_cells: int
    effective_budget_cells: int
    estimated_scores: Tuple[float, ...]
    is_external_adaptation: bool
    zero_denom_fallbacks: int
    seed: Optional[int] = None
    n_tasks: Optional[int] = None

    def __post_init__(self) -> None:
        if type(self) is not FixedBudgetResult:
            raise TypeError("FixedBudgetResult subclasses are not permitted.")
        if type(self.method) is not str or not self.method:
            raise ValueError(f"method must be non-empty str, got {self.method!r}.")
        if not isinstance(self.estimated_scores, tuple) or len(self.estimated_scores) < 2:
            raise ValueError("estimated_scores must be a tuple of length >= 2.")
        m_cur = len(self.estimated_scores)
        if any(_is_strict_bool(x) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in self.estimated_scores):
            raise ValueError(f"Non-finite estimated_scores in result: {self.estimated_scores!r}.")
        if not _is_strict_int(self.winner) or not (0 <= self.winner < m_cur):
            raise ValueError(f"Out-of-range winner={self.winner!r} for M={m_cur}.")
        scores_f = tuple(float(x) for x in self.estimated_scores)
        max_score = max(scores_f)
        if max_score - scores_f[self.winner] > 1e-12:
            raise ValueError(
                f"Contradictory FixedBudgetResult: winner={self.winner} has estimated_score={scores_f[self.winner]} "
                f"< max(estimated_scores)={max_score}."
            )
        if not _is_strict_bool(self.is_external_adaptation):
            raise ValueError("is_external_adaptation must be strict bool.")
        if self.seed is not None and not _is_strict_int(self.seed):
            raise ValueError(f"seed must be None or strict int, got {self.seed!r}.")
        for fname, fval in (
            ("paid_cells", self.paid_cells),
            ("paid_tasks", self.paid_tasks),
            ("paid_waves", self.paid_waves),
            ("max_executed_batch", self.max_executed_batch),
            ("requested_budget_cells", self.requested_budget_cells),
            ("effective_budget_cells", self.effective_budget_cells),
            ("zero_denom_fallbacks", self.zero_denom_fallbacks),
        ):
            if not _is_strict_int(fval) or fval < 0:
                raise ValueError(f"Result field {fname} must be nonnegative strict int, got {fval!r}.")
        if self.zero_denom_fallbacks > self.paid_cells:
            raise ValueError(
                f"Impossible FixedBudgetResult: zero_denom_fallbacks={self.zero_denom_fallbacks} "
                f"> paid_cells={self.paid_cells}."
            )
        if self.requested_budget_cells < 1:
            raise ValueError(f"Budget violation: requested_budget_cells must be >= 1, got {self.requested_budget_cells}.")
        if (
            self.effective_budget_cells < 1
            or self.effective_budget_cells > self.requested_budget_cells
            or self.paid_cells != self.effective_budget_cells
        ):
            raise ValueError(
                f"Budget violation: fixed-budget run must spend exact effective_budget_cells "
                f"(paid={self.paid_cells}, effective={self.effective_budget_cells}, requested={self.requested_budget_cells})."
            )
        if (
            self.paid_tasks < 1
            or self.paid_tasks > self.paid_cells
            or self.paid_tasks * m_cur < self.paid_cells
            or self.paid_waves < 1
            or self.paid_waves > self.paid_cells
            or self.max_executed_batch < 1
            or self.max_executed_batch > self.paid_cells
            or self.paid_cells < self.max_executed_batch + (self.paid_waves - 1)
            or self.paid_waves * self.max_executed_batch < self.paid_cells
        ):
            raise ValueError(
                f"Impossible physical counters: cells={self.paid_cells}, tasks={self.paid_tasks}, "
                f"waves={self.paid_waves}, max_batch={self.max_executed_batch}."
            )
        # Census-cap identity: effective_budget_cells = min(requested_budget_cells, N * M).
        # Whenever effective < requested, the run MUST have hit the full N*M census cap, which
        # purchases every cell of every task => effective_budget_cells == paid_tasks * M and N == paid_tasks!
        eff_n_tasks: Optional[int] = self.n_tasks
        if self.effective_budget_cells < self.requested_budget_cells:
            if self.effective_budget_cells != self.paid_tasks * m_cur:
                raise ValueError(
                    f"Budget violation: effective_budget_cells={self.effective_budget_cells} < "
                    f"requested_budget_cells={self.requested_budget_cells} is only possible at the full "
                    f"census cap paid_tasks*M={self.paid_tasks * m_cur} (paid_tasks={self.paid_tasks}, M={m_cur})."
                )
            if eff_n_tasks is None:
                eff_n_tasks = self.paid_tasks
        if self.n_tasks is not None:
            if not _is_strict_int(self.n_tasks) or self.n_tasks < 1:
                raise ValueError(f"n_tasks must be positive strict int or None, got {self.n_tasks!r}.")
            if self.paid_tasks > self.n_tasks:
                raise ValueError(f"Impossible physical counters: paid_tasks={self.paid_tasks} > n_tasks={self.n_tasks}.")
            exp_eff = min(self.requested_budget_cells, self.n_tasks * m_cur)
            if self.effective_budget_cells != exp_eff:
                raise ValueError(
                    f"Budget violation: effective_budget_cells={self.effective_budget_cells} != "
                    f"min(requested={self.requested_budget_cells}, N*M={self.n_tasks * m_cur})."
                )
        # Universal full-census binary mean check across ALL THREE implemented fixed-budget comparators
        # (UCB-E, PULSE-ext, Native-PULSE-adapted): at full census (paid_cells == N * M), every arm has
        # observed all N binary tasks, so every score in estimated_scores MUST equal exact k / N (checked
        # via exact Fraction arithmetic so N > 2^53 is never distorted!) AND winner MUST achieve exact max!
        if (
            self.method in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted")
            and eff_n_tasks is not None
            and self.paid_cells == eff_n_tasks * m_cur
        ):
            if scores_f[self.winner] < max_score:
                raise ValueError(
                    f"Contradictory full-census {self.method} FixedBudgetResult: winner={self.winner} "
                    f"has exact census score {scores_f[self.winner]!r} < max(estimated_scores)={max_score!r}."
                )
            for s in scores_f:
                if not _is_exact_binary_mean(s, eff_n_tasks):
                    raise ValueError(
                        f"Contradictory full-census {self.method} FixedBudgetResult: score {s!r} is not an exact "
                        f"binary mean k/{eff_n_tasks}."
                    )
        if self.method == "UCB-E":
            if scores_f[self.winner] < max_score:
                raise ValueError(
                    f"Contradictory UCB-E FixedBudgetResult: winner={self.winner} has empirical score "
                    f"{scores_f[self.winner]!r} < max(estimated_scores)={max_score!r}."
                )
            if self.zero_denom_fallbacks != 0:
                raise ValueError(
                    f"Contradictory UCB-E FixedBudgetResult: zero_denom_fallbacks must be 0, "
                    f"got {self.zero_denom_fallbacks}."
                )
            if self.is_external_adaptation:
                raise ValueError("Contradictory UCB-E FixedBudgetResult: is_external_adaptation must be False.")
            if any(not (0.0 <= s <= 1.0) for s in scores_f):
                raise ValueError(
                    f"Contradictory UCB-E FixedBudgetResult: empirical scores must lie in [0, 1], got {scores_f!r}."
                )
            exp_waves = (self.paid_cells + self.max_executed_batch - 1) // self.max_executed_batch
            if self.paid_waves != exp_waves:
                raise ValueError(
                    f"Contradictory UCB-E FixedBudgetResult wave partition: paid_waves={self.paid_waves} != "
                    f"ceil(paid_cells={self.paid_cells} / max_batch={self.max_executed_batch})={exp_waves}."
                )
            if eff_n_tasks is not None:
                min_tasks = _min_single_loop_max_arm(self.paid_cells, m_cur, self.max_executed_batch, eff_n_tasks)
                if self.paid_tasks < min_tasks:
                    raise ValueError(
                        f"Contradictory UCB-E FixedBudgetResult allocation: paid_tasks={self.paid_tasks} < "
                        f"minimum reachable max-arm pulls {min_tasks} for paid_cells={self.paid_cells}, "
                        f"M={m_cur}, max_batch={self.max_executed_batch}, N={eff_n_tasks}."
                    )
            if not _ucbe_scores_jointly_feasible(
                scores_f, self.paid_cells, self.paid_tasks, self.paid_waves, self.max_executed_batch, eff_n_tasks
            ):
                raise ValueError(
                    f"Contradictory UCB-E FixedBudgetResult: empirical binary mean scores {scores_f!r} are not jointly "
                    f"realizable by any valid integer per-arm pull counts summing to paid_cells={self.paid_cells} "
                    f"(M={m_cur}, paid_tasks={self.paid_tasks}, paid_waves={self.paid_waves}, "
                    f"max_batch={self.max_executed_batch})."
                )
        elif self.method == "PULSE-ext":
            if not self.is_external_adaptation:
                raise ValueError("Contradictory PULSE-ext FixedBudgetResult: is_external_adaptation must be True.")
            # Sequential finite-population residual estimator with y, p in [0, 1] and beta in [0, 1]
            # satisfies z_t in [-1.0, 2.0] for all t; when paid_cells <= M (or paid_tasks == 1), every
            # pulled arm has n_obs == 1 so beta == 0 and pulled arms have exact binary scores in {0.0, 1.0}
            # (unpulled arms have proxy mean in [0.0, 1.0]) regardless of paid_tasks or N!
            if any(not (-1.0 <= s <= 2.0) for s in scores_f):
                raise ValueError(
                    f"Contradictory PULSE-ext FixedBudgetResult: estimated_scores must lie in [-1.0, 2.0], got {scores_f!r}."
                )
            if self.paid_cells == m_cur and any(s not in (0.0, 1.0) for s in scores_f):
                raise ValueError(
                    f"Contradictory PULSE-ext FixedBudgetResult: paid_cells==M pulls every arm once "
                    f"with beta=0, forcing scores in {{0.0, 1.0}}, got {scores_f!r}."
                )
            if self.paid_cells < m_cur:
                if any(not (0.0 <= s <= 1.0) for s in scores_f) or sum(1 for s in scores_f if s in (0.0, 1.0)) < self.paid_cells:
                    raise ValueError(
                        f"Contradictory PULSE-ext FixedBudgetResult: paid_cells={self.paid_cells} < M={m_cur} "
                        f"requires scores in [0, 1] with >= {self.paid_cells} binary first-round scores, got {scores_f!r}."
                    )
                if eff_n_tasks is not None and any(not _is_exact_binary_mean(s, eff_n_tasks) for s in scores_f):
                    raise ValueError(
                        f"Contradictory PULSE-ext FixedBudgetResult: paid_cells={self.paid_cells} < M={m_cur} "
                        f"implies every unpulled arm score is the exact mean k/{eff_n_tasks} of its binary proxy column "
                        f"and every pulled arm score is in {{0, 1}}, got {scores_f!r}."
                    )
            if self.paid_tasks == 1:
                if any(not (0.0 <= s <= 1.0) for s in scores_f):
                    raise ValueError(
                        f"Contradictory PULSE-ext FixedBudgetResult: paid_tasks=1 forces beta=0 and scores in [0, 1], got {scores_f!r}."
                    )
            if self.paid_cells > m_cur:
                def _pulse_draw2_scores(n_val: int) -> Optional[frozenset[float]]:
                    if n_val < 2:
                        return None
                    if n_val == 2:
                        return frozenset({0.0, 0.5, 1.0})
                    vals_d2: Set[float] = set()
                    for y1_d in (0, 1):
                        for y2_d in (0, 1):
                            try:
                                z1_d = (0 + n_val * float(y1_d)) / n_val
                                z2_d = (y1_d + (n_val - 1) * float(y2_d)) / n_val
                                mu_d = (z1_d + z2_d) / 2
                                est_d = (0 + n_val * mu_d) / n_val
                            except OverflowError:
                                return None
                            vals_d2.add(est_d)
                    return frozenset(vals_d2)

                k_extra_p = self.paid_cells - m_cur
                n_bin_scores = sum(1 for s in scores_f if s in (0.0, 1.0))
                n_nonbin_scores = m_cur - n_bin_scores
                if k_extra_p < m_cur:
                    min_single_arms = m_cur - k_extra_p
                    if n_bin_scores < min_single_arms:
                        raise ValueError(
                            f"Contradictory PULSE-ext FixedBudgetResult: paid_cells={self.paid_cells} with M={m_cur} "
                            f"leaves >= {min_single_arms} single-pull arm(s) (scores in {{0.0, 1.0}}), "
                            f"got only {n_bin_scores} binary score(s) in {scores_f!r}."
                        )
                if eff_n_tasks == 2:
                    if any(s not in (0.0, 0.5, 1.0) for s in scores_f):
                        raise ValueError(
                            f"Contradictory PULSE-ext FixedBudgetResult for N=2: every arm has n_c in {{1, 2}}, "
                            f"forcing scores in {{0.0, 0.5, 1.0}}, got {scores_f!r}."
                        )
                    n_half_scores = sum(1 for s in scores_f if s == 0.5)
                    if n_half_scores > k_extra_p:
                        raise ValueError(
                            f"Contradictory PULSE-ext FixedBudgetResult for N=2: at most {k_extra_p} arm(s) can have "
                            f"2 pulls (score 0.5), got {n_half_scores} in {scores_f!r}."
                        )
                elif eff_n_tasks == 3:
                    # For N=3, n_c in {1, 2, 3}: n_c==1 gives {0, 1}, n_c==2 gives exact draw-2 {0, 1/3, 2/3, 1},
                    # and n_c==3 saturates to exact sample mean {0, 1/3, 2/3, 1}!
                    _n3_pulse_allowed = frozenset({0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0})
                    if any(s not in _n3_pulse_allowed for s in scores_f):
                        raise ValueError(
                            f"Contradictory PULSE-ext FixedBudgetResult for N=3: every arm has n_c in {{1, 2, 3}}, "
                            f"forcing scores in {{0.0, 1/3, 2/3, 1.0}}, got {scores_f!r}."
                        )
                all_arms_le_2 = (
                    k_extra_p == 1
                    or self.paid_tasks <= 2
                    or (self.paid_waves == 1 and self.paid_cells <= 2 * m_cur)
                    or (n_nonbin_scores == k_extra_p)
                )
                if all_arms_le_2:
                    if eff_n_tasks is not None:
                        d2_allowed = _pulse_draw2_scores(eff_n_tasks)
                        if d2_allowed is not None and any(s not in d2_allowed for s in scores_f):
                            raise ValueError(
                                f"Contradictory PULSE-ext FixedBudgetResult: every arm has n_c in {{1, 2}} (beta=0), "
                                f"forcing scores in exact draw-2 set {sorted(d2_allowed)!r} for N={eff_n_tasks}, got {scores_f!r}."
                            )
                    else:
                        if any(
                            s not in (0.0, 1.0) and not ((1.0 / 3.0) - 1e-12 <= s <= (2.0 / 3.0) + 1e-12)
                            for s in scores_f
                        ):
                            raise ValueError(
                                f"Contradictory PULSE-ext FixedBudgetResult: every arm has n_c in {{1, 2}} (beta=0), "
                                f"forcing non-binary scores into [1/3, 2/3], got {scores_f!r}."
                            )
                # General exact zero-beta PULSE-ext score realizability when EVERY pull fell back to beta=0
                # (`zero_denom_fallbacks == paid_cells`, e.g. N=4, n=(3,3) -> multiples of 1/6!):
                if (
                    self.zero_denom_fallbacks == self.paid_cells
                    and eff_n_tasks is not None
                    and not all_arms_le_2
                    and self.paid_cells >= m_cur
                ):
                    if self.paid_waves == 1:
                        q_p1 = self.paid_cells // m_cur
                        r_p1 = self.paid_cells % m_cur
                        if r_p1 == 0:
                            if any(not _is_valid_pulse_zero_beta_score(s, q_p1, eff_n_tasks) for s in scores_f):
                                raise ValueError(
                                    f"Contradictory PULSE-ext FixedBudgetResult: single-wave zero-beta run "
                                    f"(N={eff_n_tasks}, n_c={q_p1}) cannot realize scores {scores_f!r}."
                                )
                        else:
                            cnt_only_q = 0
                            cnt_only_q1 = 0
                            for s in scores_f:
                                ok_q = _is_valid_pulse_zero_beta_score(s, q_p1, eff_n_tasks)
                                ok_q1 = _is_valid_pulse_zero_beta_score(s, q_p1 + 1, eff_n_tasks)
                                if not ok_q and not ok_q1:
                                    raise ValueError(
                                        f"Contradictory PULSE-ext FixedBudgetResult: single-wave zero-beta run "
                                        f"(N={eff_n_tasks}, n_c in {{{q_p1}, {q_p1 + 1}}}) cannot realize score {s!r}."
                                    )
                                if ok_q and not ok_q1:
                                    cnt_only_q += 1
                                elif ok_q1 and not ok_q:
                                    cnt_only_q1 += 1
                            if cnt_only_q > m_cur - r_p1 or cnt_only_q1 > r_p1:
                                raise ValueError(
                                    f"Contradictory PULSE-ext FixedBudgetResult: single-wave zero-beta arm-count "
                                    f"partition ({m_cur - r_p1}x{q_p1}, {r_p1}x{q_p1 + 1}) cannot realize {scores_f!r}."
                                )
                    else:
                        w1_p = min(self.paid_cells, self.max_executed_batch)
                        q_base_p = max(1, min(eff_n_tasks, w1_p // m_cur))
                        ub_p = min(eff_n_tasks, self.paid_tasks, self.paid_cells - (m_cur - 1) * q_base_p)
                        score_counts_p: Dict[float, int] = {}
                        for s in scores_f:
                            score_counts_p[s] = score_counts_p.get(s, 0) + 1
                        width_p = ub_p - q_base_p + 1
                        if width_p >= 1:
                            # Stage 1: Exact per-arm minimum feasible pull count (stops at FIRST valid nc_p per
                            # distinct score, so wide runs reject any individually impossible score immediately
                            # without a coarse `distinct_scores * width <= 250k` skip!).
                            lo_nc_map_p: Dict[float, int] = {}
                            sum_min_p = 0
                            probes_p = 0
                            _MAX_STAGE1_PROBES_P = 2_000_000
                            stage1_complete_p = True
                            for s_val, cnt_s in score_counts_p.items():
                                lo_found_p: Optional[int] = None
                                if s_val == 0.0 or s_val == 1.0:
                                    lo_found_p = q_base_p
                                else:
                                    for nc_p in range(q_base_p, ub_p + 1):
                                        probes_p += 1
                                        if _is_valid_pulse_zero_beta_score(s_val, nc_p, eff_n_tasks):
                                            lo_found_p = nc_p
                                            break
                                        if probes_p >= _MAX_STAGE1_PROBES_P:
                                            stage1_complete_p = False
                                            break
                                if not stage1_complete_p:
                                    break
                                if lo_found_p is None:
                                    raise ValueError(
                                        f"Contradictory PULSE-ext FixedBudgetResult: zero-beta score {s_val!r} "
                                        f"unreachable for any n_c in [{q_base_p}, {ub_p}] at N={eff_n_tasks}."
                                    )
                                lo_nc_map_p[s_val] = lo_found_p
                                sum_min_p += lo_found_p * cnt_s
                                if sum_min_p > self.paid_cells:
                                    raise ValueError(
                                        f"Contradictory PULSE-ext FixedBudgetResult: zero-beta minimum feasible "
                                        f"pull total {sum_min_p} exceeds paid_cells={self.paid_cells}."
                                    )
                            if stage1_complete_p:
                                slack_p = self.paid_cells - sum_min_p
                                if slack_p > 0:
                                    stage2_work_p = sum(
                                        min(ub_p, lo_nc_map_p[s_val] + slack_p) - lo_nc_map_p[s_val] + 1
                                        for s_val in score_counts_p
                                    )
                                    if stage2_work_p <= 250_000:
                                        valid_ncs_p: Dict[float, Tuple[int, ...]] = {}
                                        sum_max_p = 0
                                        for s_val, cnt_s in score_counts_p.items():
                                            lo_v = lo_nc_map_p[s_val]
                                            hi_cap = min(ub_p, lo_v + slack_p)
                                            if s_val == 0.0 or s_val == 1.0:
                                                v_nc = tuple(range(lo_v, hi_cap + 1))
                                            else:
                                                v_nc = (lo_v,) + tuple(
                                                    nc_p
                                                    for nc_p in range(lo_v + 1, hi_cap + 1)
                                                    if _is_valid_pulse_zero_beta_score(s_val, nc_p, eff_n_tasks)
                                                )
                                            valid_ncs_p[s_val] = v_nc
                                            sum_max_p += v_nc[-1] * cnt_s
                                        if self.paid_cells > sum_max_p:
                                            raise ValueError(
                                                f"Contradictory PULSE-ext FixedBudgetResult: zero-beta per-arm feasible pull "
                                                f"totals [{sum_min_p}, {sum_max_p}] exclude paid_cells={self.paid_cells}."
                                            )
                                        if slack_p <= 8192:
                                            dp_p = 1
                                            full_mask_p = (1 << (slack_p + 1)) - 1
                                            for s_val, cnt_s in score_counts_p.items():
                                                v_nc = valid_ncs_p[s_val]
                                                if len(v_nc) <= 1:
                                                    continue
                                                lo_v = v_nc[0]
                                                deltas_p = tuple(nc_v - lo_v for nc_v in v_nc if nc_v - lo_v <= slack_p)
                                                if len(deltas_p) <= 1:
                                                    continue
                                                for _ in range(cnt_s):
                                                    ndp_p = 0
                                                    for d_p in deltas_p:
                                                        ndp_p |= dp_p << d_p
                                                    dp_p = ndp_p & full_mask_p
                                                    if dp_p == full_mask_p:
                                                        break
                                                if dp_p == full_mask_p:
                                                    break
                                            if not ((dp_p >> slack_p) & 1):
                                                raise ValueError(
                                                    f"Contradictory PULSE-ext FixedBudgetResult: zero-beta per-arm feasible pull "
                                                    f"counts cannot sum to paid_cells={self.paid_cells} at N={eff_n_tasks}."
                                                )
            exp_waves = (self.paid_cells + self.max_executed_batch - 1) // self.max_executed_batch
            if self.paid_waves != exp_waves:
                raise ValueError(
                    f"Contradictory PULSE-ext FixedBudgetResult wave partition: paid_waves={self.paid_waves} != "
                    f"ceil(paid_cells={self.paid_cells} / max_batch={self.max_executed_batch})={exp_waves}."
                )
            if eff_n_tasks is not None:
                min_tasks = _min_single_loop_max_arm(self.paid_cells, m_cur, self.max_executed_batch, eff_n_tasks)
                if self.paid_tasks < min_tasks:
                    raise ValueError(
                        f"Contradictory PULSE-ext FixedBudgetResult allocation: paid_tasks={self.paid_tasks} < "
                        f"minimum reachable max-arm pulls {min_tasks} for paid_cells={self.paid_cells}, "
                        f"M={m_cur}, max_batch={self.max_executed_batch}, N={eff_n_tasks}."
                    )
            min_pulse_fb = _pulse_ext_min_unavoidable_fallbacks(
                self.paid_cells, m_cur, self.paid_tasks, self.max_executed_batch, eff_n_tasks
            )
            if self.zero_denom_fallbacks < min_pulse_fb:
                raise ValueError(
                    f"Contradictory PULSE-ext FixedBudgetResult: zero_denom_fallbacks={self.zero_denom_fallbacks} "
                    f"< minimum unavoidable n<2 fallbacks {min_pulse_fb} for paid_cells={self.paid_cells}, "
                    f"M={m_cur}, paid_tasks={self.paid_tasks}, max_batch={self.max_executed_batch}, N={eff_n_tasks}."
                )
        elif self.method == "Native-PULSE-adapted":
            if self.is_external_adaptation:
                raise ValueError(
                    "Contradictory Native-PULSE-adapted FixedBudgetResult: is_external_adaptation must be False."
                )
            if any(not (-1.0 <= s <= 2.0) for s in scores_f):
                raise ValueError(
                    f"Contradictory Native-PULSE-adapted FixedBudgetResult: estimated_scores must lie in [-1.0, 2.0], got {scores_f!r}."
                )
            if self.paid_tasks == 1 and any(not (0.0 <= s <= 1.0) for s in scores_f):
                raise ValueError(
                    f"Contradictory Native-PULSE-adapted FixedBudgetResult: paid_tasks=1 forces beta=0 and scores in [0, 1], got {scores_f!r}."
                )
            if (
                self.paid_cells == m_cur
                or self.zero_denom_fallbacks == 0
                or eff_n_tasks == 2
                or (eff_n_tasks is not None and self.paid_cells == m_cur * eff_n_tasks)
            ):
                if any(not (0.0 <= s <= 1.0) for s in scores_f):
                    raise ValueError(
                        f"Contradictory Native-PULSE-adapted FixedBudgetResult: warmup-only / N=2 / census "
                        f"regime forces scores in [0.0, 1.0], got {scores_f!r}."
                    )
                if eff_n_tasks is not None and self.paid_cells == m_cur * eff_n_tasks:
                    if any(not _is_exact_binary_mean(s, eff_n_tasks) for s in scores_f):
                        raise ValueError(
                            f"Contradictory Native-PULSE-adapted full-census scores: expected exact k/{eff_n_tasks}, got {scores_f!r}."
                        )
            # Native PULSE requires equal per-candidate warmup (w * M non-betting cells, w >= 1) in its OWN
            # wave loop, followed by post-warmup draws (post = paid_cells - w*M) in a SEPARATE wave loop!
            if self.paid_cells < m_cur:
                raise ValueError(
                    f"Contradictory Native-PULSE-adapted FixedBudgetResult: paid_cells={self.paid_cells} "
                    f"< mandatory equal warmup M={m_cur}."
                )
            max_native_fb = self.paid_cells - m_cur
            if self.zero_denom_fallbacks > max_native_fb:
                raise ValueError(
                    f"Contradictory Native-PULSE-adapted FixedBudgetResult: zero_denom_fallbacks="
                    f"{self.zero_denom_fallbacks} exceeds maximum post-warmup cells paid_cells-M={max_native_fb}."
                )
            if not _native_pulse_jointly_feasible(
                self.paid_cells,
                m_cur,
                self.paid_tasks,
                self.paid_waves,
                self.max_executed_batch,
                self.zero_denom_fallbacks,
                eff_n_tasks,
            ):
                raise ValueError(
                    f"Contradictory Native-PULSE-adapted FixedBudgetResult: zero_denom_fallbacks="
                    f"{self.zero_denom_fallbacks}, paid_waves={self.paid_waves}, max_batch={self.max_executed_batch}, "
                    f"paid_tasks={self.paid_tasks} are mathematically infeasible for any equal warmup w>=1 with "
                    f"paid_cells={self.paid_cells}, M={m_cur}, N={eff_n_tasks}."
                )
            # Exact Native-PULSE-adapted score realizability across all valid equal warmups w_cand >= 1:
            #   - For N == 2 with post = paid_cells - M > 0: at least `post` arms reach full census (n=2) -> {0.0, 0.5, 1.0}!
            #   - Whenever `zero_denom_fallbacks == post > 0`: every post-warmup pull had `beta == 0`, so every arm
            #     with m_c >= 1 post-warmup pull must realize `_is_valid_native_pulse_zero_beta_score(s, N, w_cand, m_c)`!
            if eff_n_tasks is not None and self.paid_cells > m_cur:
                # Since zero_denom_fallbacks <= rem_p_s = paid_cells - wc_s * m_cur, any feasible warmup satisfies
                # wc_s <= (paid_cells - zero_denom_fallbacks) // m_cur (e.g., = 1 whenever all post pulls fell back!).
                max_wc_s = min(eff_n_tasks, (self.paid_cells - self.zero_denom_fallbacks) // m_cur, self.paid_tasks)
                if 1 <= max_wc_s <= 2048:
                    any_wc_score_ok = False
                    for wc_s in range(1, max_wc_s + 1):
                        w_cells_s = wc_s * m_cur
                        rem_p_s = self.paid_cells - w_cells_s
                        if rem_p_s == 0 and self.zero_denom_fallbacks != 0:
                            continue
                        if self.zero_denom_fallbacks > rem_p_s:
                            continue
                        w_warm_s = (w_cells_s + self.max_executed_batch - 1) // self.max_executed_batch
                        w_post_s = (rem_p_s + self.max_executed_batch - 1) // self.max_executed_batch if rem_p_s > 0 else 0
                        if w_warm_s + w_post_s != self.paid_waves:
                            continue
                        if rem_p_s == 0:
                            if all(0.0 <= s <= 1.0 for s in scores_f):
                                any_wc_score_ok = True
                                break
                            continue
                        r_tot_s = eff_n_tasks - wc_s
                        if r_tot_s == 1:
                            # Every post-warmup pull reaches full census (N = wc_s + 1), forcing exact k/N!
                            n_census_ok = sum(1 for s in scores_f if _is_exact_binary_mean(s, eff_n_tasks))
                            if n_census_ok < rem_p_s:
                                continue
                        if self.zero_denom_fallbacks == rem_p_s:
                            cap_m_s = min(r_tot_s, rem_p_s, max(0, self.paid_tasks - wc_s))
                            score_counts_n: Dict[float, int] = {}
                            for s in scores_f:
                                score_counts_n[s] = score_counts_n.get(s, 0) + 1
                            if cap_m_s >= 1 and len(score_counts_n) * cap_m_s <= 2_000_000:
                                valid_mcs_n: Dict[float, Tuple[int, ...]] = {}
                                sum_min_m = 0
                                sum_max_m = 0
                                any_empty_n = False
                                for s_val, cnt_s in score_counts_n.items():
                                    v_mc_list: List[int] = [0] if (0.0 <= s_val <= 1.0) else []
                                    if s_val == 0.0 or s_val == 1.0:
                                        v_mc_list.extend(range(1, cap_m_s + 1))
                                    else:
                                        for mc_s in range(1, cap_m_s + 1):
                                            if _is_valid_native_pulse_zero_beta_score(s_val, eff_n_tasks, wc_s, mc_s):
                                                v_mc_list.append(mc_s)
                                    if not v_mc_list:
                                        any_empty_n = True
                                        break
                                    v_mc_t = tuple(v_mc_list)
                                    valid_mcs_n[s_val] = v_mc_t
                                    sum_min_m += v_mc_t[0] * cnt_s
                                    sum_max_m += v_mc_t[-1] * cnt_s
                                if any_empty_n or not (sum_min_m <= rem_p_s <= sum_max_m):
                                    continue
                                slack_n = rem_p_s - sum_min_m
                                if 0 < slack_n <= 8192:
                                    dp_n = 1
                                    full_mask_n = (1 << (slack_n + 1)) - 1
                                    for s_val, cnt_s in score_counts_n.items():
                                        v_mc_t = valid_mcs_n[s_val]
                                        if len(v_mc_t) <= 1:
                                            continue
                                        lo_vn = v_mc_t[0]
                                        deltas_n = tuple(mv - lo_vn for mv in v_mc_t if mv - lo_vn <= slack_n)
                                        if len(deltas_n) <= 1:
                                            continue
                                        for _ in range(cnt_s):
                                            ndp_n = 0
                                            for d_n in deltas_n:
                                                ndp_n |= dp_n << d_n
                                            dp_n = ndp_n & full_mask_n
                                            if dp_n == full_mask_n:
                                                break
                                        if dp_n == full_mask_n:
                                            break
                                    if not ((dp_n >> slack_n) & 1):
                                        continue
                            elif cap_m_s == 0:
                                continue
                        any_wc_score_ok = True
                        break
                    if not any_wc_score_ok:
                        raise ValueError(
                            f"Contradictory Native-PULSE-adapted FixedBudgetResult: estimated_scores {scores_f!r} "
                            f"cannot be realized by any feasible equal warmup w>=1 for N={eff_n_tasks}, M={m_cur}, "
                            f"paid_cells={self.paid_cells}, zero_denom_fallbacks={self.zero_denom_fallbacks}."
                        )
        # Exact seed-bound task-union occupancy check across UCB-E, PULSE-ext, and Native-PULSE-adapted:
        if (
            self.method in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted")
            and self.seed is not None
            and eff_n_tasks is not None
            and not _seed_task_occupancy_feasible(
                self.method,
                eff_n_tasks,
                m_cur,
                self.seed,
                self.paid_cells,
                self.paid_tasks,
                self.max_executed_batch,
                paid_waves=self.paid_waves,
                scores_f=scores_f,
                zero_denom_fallbacks=self.zero_denom_fallbacks,
            )
        ):
            raise ValueError(
                f"Contradictory {self.method} FixedBudgetResult paid_tasks={self.paid_tasks}: "
                f"infeasible under seed={self.seed} shuffle occupancy for N={eff_n_tasks}, M={m_cur}, "
                f"paid_cells={self.paid_cells}, max_batch={self.max_executed_batch}."
            )

    @property
    def budget_cells(self) -> int:
        return self.effective_budget_cells


def _validate_finite_nonneg(val: Any, name: str) -> float:
    if _is_strict_bool(val) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number, got {val!r}.")
    return float(val)


def _validate_finite_pos(val: Any, name: str) -> float:
    if _is_strict_bool(val) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {val!r}.")
    return float(val)


def _validate_tie_ranks(tie_ranks: Sequence[int], M: int) -> Tuple[int, ...]:
    if isinstance(tie_ranks, (str, bytes)):
        raise ValueError("tie_ranks must be a sequence of ints.")
    tr = tuple(tie_ranks)
    if len(tr) != M or any(not _is_strict_int(x) for x in tr) or set(tr) != set(range(M)):
        raise ValueError(f"tie_ranks must be a strict permutation of 0..{M-1}, got {tr}.")
    return tr


def _tie_broken_argmax_float(scores: Sequence[float], tie_ranks: Tuple[int, ...], eps: float = 1e-12) -> int:
    """
    Max-first tie-preserving argmax over finite scores:
      1. Validate every score is finite.
      2. Find exact maximum M = max(scores).
      3. Among candidates with M - score <= eps, return the one with minimum tie_ranks[c].
    """
    if len(scores) != len(tie_ranks) or len(scores) < 2:
        raise ValueError("scores and tie_ranks must have matching length >= 2.")
    for c, s in enumerate(scores):
        if not math.isfinite(s):
            raise ValueError(f"Non-finite score {s!r} for candidate {c}.")
    max_s = max(scores)
    tied = [c for c, s in enumerate(scores) if (max_s - s) <= eps]
    return min(tied, key=lambda c: tie_ranks[c])


def _predictable_alpha_null_slack_eta(
    sum_b_obs: int,
    sum_u_obs: int,
    prior_strength: int,
    D_val: int,
    U_rem: int,
    eta_min: Fr,
    eta_max: Fr,
) -> Fr:
    """
    Strictly F_{t-1}-predictable exact-rational null-slack bettor inspired by ALPHA / Kelly-WOR:
      - Estimates the shrunk empirical ratio r_hat = (prior_num + sum_b_obs) / (prior_den + sum_u_obs)
        of observed normalized payoff B_u / U_u in [0, 2].
      - Compares against the current null cap ratio mu_0 = D / U_rem in (0, 1].
      - Sets eta_t = clip((r_hat - mu_0) / (r_hat + mu_0) * 2 or strong Kelly fraction) into [eta_min, eta_max].
        When proxy matches cleanly (r_hat >= 1) and null slack mu_0 is small, bets aggressively up to eta_max;
        when noise lowers r_hat toward mu_0, backs off smoothly toward eta_min.
    """
    if D_val <= 0 or U_rem <= 0:
        return eta_max
    # Shrunk expected payoff-to-cap ratio (prior centered at 1.0 = clean match)
    r_hat = Fr(prior_strength + sum_b_obs, prior_strength + sum_u_obs)
    mu_0 = Fr(D_val, U_rem)
    if r_hat <= mu_0:
        return eta_min
    # Exact rational plug-in fraction proportional to excess edge (r_hat - mu_0) / r_hat,
    # scaled so strong edges quickly reach eta_max (up to 0.95) while small edges stay conservative.
    raw = Fr(19, 20) * (r_hat - mu_0) / r_hat
    if raw < eta_min:
        return eta_min
    if raw > eta_max:
        return eta_max
    return raw


# ---------------------------------------------------------------------------
# 1. Adaptive-Betting Weighted-WOR (Predictable Null-Slack Exact-Rational)
# ---------------------------------------------------------------------------

def run_row_alpha_adaptive(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta_min: Any = Fr(1, 10),
    eta_max: Any = Fr(19, 20),
    prior_strength: int = 2,
    seed: Optional[int] = None,
) -> AuditResult:
    """
    Adaptive-betting Lazy-Row weighted-WOR comparator with strictly F_{t-1}-predictable rational
    betting fractions eta_t(rv) in [eta_min, eta_max]. Processes sequential draw-by-draw wealth
    updates across every wave before applying paid-wave deterministic precedence to reporting.
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    e_min = _to_strict_unit_fraction(eta_min, "eta_min")
    e_max = _to_strict_unit_fraction(eta_max, "eta_max")
    if e_min > e_max:
        raise ValueError(f"eta_min ({e_min}) must be <= eta_max ({e_max}).")
    if not _is_strict_int(prior_strength) or prior_strength < 1:
        raise ValueError(f"prior_strength must be positive strict int, got {prior_strength!r}.")
    tr, rw, _, d_fr, _, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, e_max, b_cells, seed, require_row_wave_fit=True
    )

    tots_c = [sum(rw[i] * ch[i][c] for i in range(N)) for c in range(M)]
    w_hat = exact_winner(tots_c, tr)
    rivals = [c for c in range(M) if c != w_hat]
    h_map = {rv: (tots_c[w_hat] - tots_c[rv]) + (0 if tie_better(rv, w_hat, tr) else 1) for rv in rivals}
    U_mat = {rv: [rw[i] * max(0, 1 + ch[i][w_hat] - ch[i][rv]) for i in range(N)] for rv in rivals}
    thresh = Fr(1, 1) / d_fr

    rem = list(range(N))
    w_q = {rv: Fr(1, 1) for rv in rivals}
    latched_exact: Set[int] = set()
    latched_stat: Set[int] = set()
    cum_e = {rv: 0 for rv in rivals}
    U_rem = {rv: sum(U_mat[rv]) for rv in rivals}
    # Strictly predictable per-rival sufficient statistics (updated ONLY AFTER betting on draw t):
    sum_b_obs = {rv: 0 for rv in rivals}
    sum_u_obs = {rv: 0 for rv in rivals}
    revealed: Dict[Tuple[int, int], int] = {}
    bounds = _ScoreBounds(M, sum(rw), tr)
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    while rem:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        if not live:
            if bounds.is_globally_possible(w_hat):
                return AuditResult(
                    w_hat, False, False, len(latched_stat) > 0, True, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )

        wave_survivors = [w_hat] + live
        rows_per_wave = b_cells // len(wave_survivors)
        W_t = {i: max(U_mat[rv][i] for rv in live) for i in rem}
        batch = pps_draw_ordered_batch(rem, W_t, rows_per_wave, rng)
        if not batch:
            break

        req = [(idx, c) for idx in batch for c in wave_survivors if (idx, c) not in revealed]
        if req:
            res = _call_oracle_strict(oracle, req, N, M, b_cells)
            paid_waves += 1
            max_batch = max(max_batch, len(req))
            for cell, v in res.items():
                revealed[cell] = v
                bounds.record(cell[1], rw[cell[0]], v)
                paid_cells += 1

        # Process sequential draw-by-draw wealth updates strictly from pre-drawn prefixes FIRST:
        w_act_rem = {rv: sum(W_t[j] for j in rem if U_mat[rv][j] > 0) for rv in live}
        stat_cross_wave: Set[int] = set()
        for idx in batch:
            Wi = W_t[idx]
            for rv in list(live):
                if rv in latched_exact or rv in latched_stat or rv in stat_cross_wave:
                    continue
                ui = U_mat[rv][idx]
                ei = rw[idx] * ((ch[idx][w_hat] - ch[idx][rv]) - (revealed[(idx, w_hat)] - revealed[(idx, rv)]))
                rem_need = h_map[rv] - cum_e[rv]
                if rem_need > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                elif Wi > 0 and ui > 0:
                    D_val = U_rem[rv] - rem_need
                    eta_t = _predictable_alpha_null_slack_eta(
                        sum_b_obs[rv], sum_u_obs[rv], prior_strength, D_val, U_rem[rv], e_min, e_max
                    )
                    b_val = ui - ei
                    w_q[rv], cr = _cpps_step_fast(w_q[rv], b_val, w_act_rem[rv], Wi, D_val, eta_t, thresh)
                    if cr and D_val > 0:
                        stat_cross_wave.add(rv)
                    # Update predictable state strictly AFTER betting on draw t:
                    sum_b_obs[rv] += b_val
                    sum_u_obs[rv] += ui
                cum_e[rv] += ei
                U_rem[rv] -= ui
                if h_map[rv] - cum_e[rv] > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                    stat_cross_wave.discard(rv)
            rem.remove(idx)
            for rv in live:
                if U_mat[rv][idx] > 0:
                    w_act_rem[rv] -= Wi

        # Paid-wave deterministic precedence on reporting decision:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, len(latched_stat) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        # Deterministic eliminations first, then non-inferior statistical latches:
        for rv in list(live):
            if not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                latched_stat.discard(rv)
                stat_cross_wave.discard(rv)
        for rv in stat_cross_wave:
            if rv not in latched_exact and not bounds.beats_deterministically(rv, w_hat):
                latched_stat.add(rv)

        live_after = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        surv_after = [c for c in ([w_hat] + live_after) if bounds.is_globally_possible(c)]
        if not surv_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win = bounds.exact_winner_among(surv_after)
        if s_win is not None:
            return AuditResult(
                s_win, False, True, len(latched_stat) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        if len(surv_after) == 1:
            return AuditResult(
                surv_after[0], False, False, len(latched_stat) > 0, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

    survivors = [w_hat] + [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
    return _chunked_survivor_completion(
        oracle, revealed, bounds, N, M, rw, tr, survivors, b_cells, paid_cells, paid_waves, max_batch, len(latched_stat) > 0
    )


def run_atomic_cell_alpha_adaptive(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta_min: Any = Fr(1, 10),
    eta_max: Any = Fr(19, 20),
    prior_strength: int = 2,
    seed: Optional[int] = None,
) -> AuditResult:
    """Adaptive-betting Atomic-Cell weighted-WOR comparator with predictable null-slack rational eta_t(rv)."""
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    e_min = _to_strict_unit_fraction(eta_min, "eta_min")
    e_max = _to_strict_unit_fraction(eta_max, "eta_max")
    if e_min > e_max:
        raise ValueError(f"eta_min ({e_min}) must be <= eta_max ({e_max}).")
    if not _is_strict_int(prior_strength) or prior_strength < 1:
        raise ValueError(f"prior_strength must be positive strict int, got {prior_strength!r}.")
    tr, rw, _, d_fr, _, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, e_max, b_cells, seed
    )

    tots_c = [sum(rw[i] * ch[i][c] for i in range(N)) for c in range(M)]
    w_hat = exact_winner(tots_c, tr)
    rivals = [c for c in range(M) if c != w_hat]
    h_map = {rv: (tots_c[w_hat] - tots_c[rv]) + (0 if tie_better(rv, w_hat, tr) else 1) for rv in rivals}
    all_cells = [(i, c) for i in range(N) for c in range(M)]
    U_cell = {
        rv: {
            (i, c): (rw[i] * ch[i][w_hat] if c == w_hat else (rw[i] * (1 - ch[i][rv]) if c == rv else 0))
            for i, c in all_cells
        }
        for rv in rivals
    }
    thresh = Fr(1, 1) / d_fr

    rem = list(all_cells)
    w_q = {rv: Fr(1, 1) for rv in rivals}
    latched_exact: Set[int] = set()
    latched_stat: Set[int] = set()
    cum_e = {rv: 0 for rv in rivals}
    U_rem = {rv: sum(U_cell[rv][c] for c in rem) for rv in rivals}
    sum_b_obs = {rv: 0 for rv in rivals}
    sum_u_obs = {rv: 0 for rv in rivals}
    revealed: Dict[Tuple[int, int], int] = {}
    bounds = _ScoreBounds(M, sum(rw), tr)
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    while rem:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        if not live:
            if bounds.is_globally_possible(w_hat):
                return AuditResult(
                    w_hat, False, False, len(latched_stat) > 0, True, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )

        wave_survivors = [w_hat] + live
        W_t = {cell: max(U_cell[rv][cell] for rv in live) for cell in rem}
        batch = pps_draw_ordered_batch(rem, W_t, b_cells, rng)
        if not batch:
            break

        res = _call_oracle_strict(oracle, batch, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(batch))
        for cell, v in res.items():
            revealed[cell] = v
            bounds.record(cell[1], rw[cell[0]], v)
            paid_cells += 1

        w_act_rem = {rv: sum(W_t[c] for c in rem if U_cell[rv][c] > 0) for rv in live}
        stat_cross_wave: Set[int] = set()
        for (i, c_draw) in batch:
            val = revealed[(i, c_draw)]
            Wi = W_t[(i, c_draw)]
            for rv in list(live):
                if rv in latched_exact or rv in latched_stat or rv in stat_cross_wave:
                    continue
                ui = U_cell[rv][(i, c_draw)]
                gi = (
                    rw[i] * (ch[i][w_hat] - val)
                    if c_draw == w_hat
                    else (-rw[i] * (ch[i][rv] - val) if c_draw == rv else 0)
                )
                rem_need = h_map[rv] - cum_e[rv]
                if rem_need > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                elif ui > 0:
                    D_val = U_rem[rv] - rem_need
                    eta_t = _predictable_alpha_null_slack_eta(
                        sum_b_obs[rv], sum_u_obs[rv], prior_strength, D_val, U_rem[rv], e_min, e_max
                    )
                    b_val = ui - gi
                    w_q[rv], cr = _cpps_step_fast(w_q[rv], b_val, w_act_rem[rv], Wi, D_val, eta_t, thresh)
                    if cr and D_val > 0:
                        stat_cross_wave.add(rv)
                    sum_b_obs[rv] += b_val
                    sum_u_obs[rv] += ui
                cum_e[rv] += gi
                U_rem[rv] -= ui
                if h_map[rv] - cum_e[rv] > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                    stat_cross_wave.discard(rv)
            rem.remove((i, c_draw))
            for rv in live:
                if U_cell[rv][(i, c_draw)] > 0:
                    w_act_rem[rv] -= Wi

        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, len(latched_stat) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        for rv in list(live):
            if not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                latched_stat.discard(rv)
                stat_cross_wave.discard(rv)
        for rv in stat_cross_wave:
            if rv not in latched_exact and not bounds.beats_deterministically(rv, w_hat):
                latched_stat.add(rv)

        live_after = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        surv_after = [c for c in ([w_hat] + live_after) if bounds.is_globally_possible(c)]
        if not surv_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win = bounds.exact_winner_among(surv_after)
        if s_win is not None:
            return AuditResult(
                s_win, False, True, len(latched_stat) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        if len(surv_after) == 1:
            return AuditResult(
                surv_after[0], False, False, len(latched_stat) > 0, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

    survivors = [w_hat] + [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
    return _chunked_survivor_completion(
        oracle, revealed, bounds, N, M, rw, tr, survivors, b_cells, paid_cells, paid_waves, max_batch, len(latched_stat) > 0
    )


# ---------------------------------------------------------------------------
# 2. Sequential Anytime-Valid WOR Betting LUCB Baselines (WOR-CS LUCB & PP-LUCB)
# ---------------------------------------------------------------------------

_LUCB_LAM_DENOM = 1024
_LUCB_LAM_MAX_NUM = 64 * _LUCB_LAM_DENOM
_LUCB_FLOAT_SAFETY_PER_STEP = 1e-7


def _prod_fractions(factors: Sequence[Fr]) -> Fr:
    """Balanced divide-and-conquer exact Fraction product (avoids O(t^2) bit-length blowup)."""
    n = len(factors)
    if n == 0:
        return Fr(1, 1)
    if n == 1:
        return factors[0]
    mid = n // 2
    return _prod_fractions(factors[:mid]) * _prod_fractions(factors[mid:])


def _lucb_beats_bounds(a: int, b: int, lb: Sequence[int], ub: Sequence[int], tr: Tuple[int, ...]) -> bool:
    if a == b:
        return False
    if tie_better(a, b, tr):
        return lb[a] >= ub[b]
    return lb[a] > ub[b]


def _wor_betting_log_k_plus(
    S: int,
    offset: int,
    D_scale: int,
    N: int,
    c_cap: float,
    hist_num: Sequence[int],
    hist_zprev: Sequence[int],
    hist_lam: Sequence[int],
    step_t: int,
) -> float:
    """
    Float64 log-wealth of the one-sided upward without-replacement betting martingale K_t^+(S).
    Provably monotone non-increasing in hypothesized integer total S for all S in [L_det, U_det].
    """
    T = S + offset
    D_f = float(D_scale)
    inv_lam_den = 1.0 / float(_LUCB_LAM_DENOM)
    log_k = 0.0
    for j in range(step_t):
        u_num = T - hist_zprev[j]
        num_j = hist_num[j]
        if u_num < 0 or (u_num == 0 and num_j > 0):
            return math.inf
        if u_num == 0:
            continue
        u_den = D_scale * (N - j)
        mu = u_num / float(u_den)
        lam_j = hist_lam[j] * inv_lam_den
        lam = lam_j if lam_j * mu <= c_cap else (c_cap / mu)
        arg = lam * ((num_j / D_f) - mu)
        if arg <= -1.0:
            return -math.inf
        log_k += math.log1p(arg)
    return log_k


def _wor_betting_log_k_minus(
    S: int,
    offset: int,
    D_scale: int,
    N: int,
    c_cap: float,
    hist_num: Sequence[int],
    hist_zprev: Sequence[int],
    hist_lam: Sequence[int],
    step_t: int,
) -> float:
    """
    Float64 log-wealth of the one-sided downward without-replacement betting martingale K_t^-(S).
    Provably monotone non-decreasing in hypothesized integer total S for all S in [L_det, U_det].
    """
    T = S + offset
    D_f = float(D_scale)
    inv_lam_den = 1.0 / float(_LUCB_LAM_DENOM)
    log_k = 0.0
    for j in range(step_t):
        u_den = D_scale * (N - j)
        v_num = u_den - (T - hist_zprev[j])
        num_j = hist_num[j]
        if v_num < 0 or (v_num == 0 and num_j < D_scale):
            return math.inf
        if v_num == 0:
            continue
        v = v_num / float(u_den)
        lam_j = hist_lam[j] * inv_lam_den
        lam = lam_j if lam_j * v <= c_cap else (c_cap / v)
        arg = lam * (((D_scale - num_j) / D_f) - v)
        if arg <= -1.0:
            return -math.inf
        log_k += math.log1p(arg)
    return log_k


def _wor_betting_exact_k_plus_ge(
    S: int,
    offset: int,
    D_scale: int,
    N: int,
    c_fr: Fr,
    thresh_fr: Fr,
    hist_num: Sequence[int],
    hist_zprev: Sequence[int],
    hist_lam: Sequence[int],
    step_t: int,
) -> bool:
    """100% exact-rational verification of K_{step_t}^+(S) >= thresh_fr."""
    T = S + offset
    factors: List[Fr] = []
    for j in range(step_t):
        u_num = T - hist_zprev[j]
        num_j = hist_num[j]
        if u_num < 0 or (u_num == 0 and num_j > 0):
            return True
        if u_num == 0:
            continue
        u_den = D_scale * (N - j)
        mu = Fr(u_num, u_den)
        lam_cap = c_fr / mu
        lam_pred = Fr(hist_lam[j], _LUCB_LAM_DENOM)
        lam = lam_pred if lam_pred <= lam_cap else lam_cap
        fac = Fr(1, 1) + lam * (Fr(num_j, D_scale) - mu)
        if fac <= 0:
            return False
        factors.append(fac)
    return _prod_fractions(factors) >= thresh_fr


def _wor_betting_exact_k_minus_ge(
    S: int,
    offset: int,
    D_scale: int,
    N: int,
    c_fr: Fr,
    thresh_fr: Fr,
    hist_num: Sequence[int],
    hist_zprev: Sequence[int],
    hist_lam: Sequence[int],
    step_t: int,
) -> bool:
    """100% exact-rational verification of K_{step_t}^-(S) >= thresh_fr."""
    T = S + offset
    factors: List[Fr] = []
    for j in range(step_t):
        u_den = D_scale * (N - j)
        v_num = u_den - (T - hist_zprev[j])
        num_j = hist_num[j]
        if v_num < 0 or (v_num == 0 and num_j < D_scale):
            return True
        if v_num == 0:
            continue
        v = Fr(v_num, u_den)
        lam_cap = c_fr / v
        lam_pred = Fr(hist_lam[j], _LUCB_LAM_DENOM)
        lam = lam_pred if lam_pred <= lam_cap else lam_cap
        fac = Fr(1, 1) + lam * (Fr(D_scale - num_j, D_scale) - v)
        if fac <= 0:
            return False
        factors.append(fac)
    return _prod_fractions(factors) >= thresh_fr


def _run_wor_betting_lucb_core(
    *,
    N: int,
    M: int,
    oracle: OracleFn,
    tr: Tuple[int, ...],
    rw: Tuple[int, ...],
    d_fr: Fr,
    c_fr: Fr,
    b_cells: int,
    rng: random.Random,
    ch: Optional[Tuple[Tuple[int, ...], ...]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
    initial_revealed: Optional[Dict[Tuple[int, int], int]] = None,
    initial_bounds: Optional[_ScoreBounds] = None,
    initial_validate_cell_fn: Optional[Callable[[int, int, int], None]] = None,
    active_candidates: Optional[Sequence[int]] = None,
    pre_paid_cells: int = 0,
    pre_paid_waves: int = 0,
    pre_max_batch: int = 0,
    pre_used_stat_elim: bool = False,
) -> AuditResult:
    """
    Unified exact-safe finite-population without-replacement betting LUCB core:
      - ch is None  -> WOR-CS LUCB (Waudby-Smith & Ramdas WOR betting CS, no proxy).
      - ch provided, proxy_mode == 'two_sided' -> PP-LUCB (Prediction-Powered WOR betting CS on
        two-sided bounded residuals d_{ic} = s*_{ic} - s_hat_{ic} in {-1, 0, 1}, adapted from
        Ao et al. 2026 / arXiv:2601.21471).
      - ch provided, proxy_mode in {'under_halting', 'over_necessary'} -> Envelope-aware PP-LUCB
        pre-seeding F_0-known cells (halted_mask == 1 or cheap == 0) via `_prepare_directional_proxy_bounds`
        and sampling only each arm's unknown subset U_c with unit-width [0, 1] payoffs.
      - Optional conditional-continuation inputs (`initial_revealed`, `initial_bounds`,
        `active_candidates`, `pre_*`) allow Phase B of `run_gateaudit_unified` to resume cleanly
        from an F_tau-measurable survivor set S_tau using a fresh independent WOR permutation over
        still-unrevealed cells with exact union-bound threshold |S_tau| / delta_2.
    """
    W_tot = sum(rw)
    w_max = max(rw)
    use_proxy = ch is not None
    if initial_bounds is not None:
        bounds = initial_bounds
        validate_cell_fn = initial_validate_cell_fn
    elif ch is not None:
        _, bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode, ch=ch, halted_mask=halted_mask, rw=rw, N=N, M=M, tr=tr
        )
    else:
        if proxy_mode != "two_sided" or halted_mask is not None:
            raise ValueError("proxy_mode and halted_mask are only valid when cheap matrix is provided.")
        bounds = _ScoreBounds(M, W_tot, tr)
        validate_cell_fn = None

    if active_candidates is None:
        active_set: Tuple[int, ...] = tuple(range(M))
    else:
        active_set = tuple(dict.fromkeys(int(c) for c in active_candidates))
        if not active_set:
            raise ValueError("active_candidates must be non-empty.")
    active_lookup = set(active_set)
    is_subset_mode = len(active_set) < M

    use_two_sided_residual = use_proxy and proxy_mode == "two_sided"
    D_scale = (2 * w_max) if use_two_sided_residual else w_max

    # Shared uniform-WOR permutation of 0..N-1 filtered to each arm's still-unknown tasks U_c.
    shared_perm = list(range(N))
    rng.shuffle(shared_perm)
    arm_streams: List[List[int]] = []
    known_sum = [0] * M
    unknown_hat_S = [0] * M
    unknown_W = [0] * M
    for c in range(M):
        stream_c: List[int] = []
        ks = 0
        uh = 0
        uw = 0
        for i in shared_perm:
            if (i, c) in bounds.known_cells:
                ks += rw[i] * bounds.known_cells[(i, c)]
            else:
                if c in active_lookup:
                    stream_c.append(i)
                uw += rw[i]
                if ch is not None:
                    uh += rw[i] * ch[i][c]
        arm_streams.append(stream_c)
        known_sum[c] = ks
        unknown_hat_S[c] = uh
        unknown_W[c] = uw
    N_arm = [len(arm_streams[c]) for c in range(M)]
    cursor = [0] * M

    offsets = [
        (N_arm[c] * w_max - unknown_hat_S[c] - known_sum[c])
        if use_two_sided_residual
        else (-known_sum[c])
        for c in range(M)
    ]

    thresh_fr = Fr(len(active_set), 1) / d_fr
    log_thresh = math.log(float(thresh_fr))
    c_cap = float(c_fr)

    # Per-arm betting history & predictable variance state (strictly arm-c filtration G^c)
    hist_num: List[List[int]] = [[] for _ in range(M)]
    hist_zprev: List[List[int]] = [[] for _ in range(M)]
    hist_lam: List[List[int]] = [[] for _ in range(M)]
    z_cum = [0] * M
    sum_y = [0.0] * M
    sum_sq_dev = [0.0] * M
    mu_hat = [0.5] * M
    obs_w = [0] * M
    obs_sum_w = [0] * M
    obs_diff_w = [0] * M

    # Running-intersection CS bounds in exact integer total units [0, W_tot]
    L_cs = [0] * M
    U_cs = [W_tot] * M
    L_step = [0] * M
    U_step = [0] * M

    revealed: Dict[Tuple[int, int], int] = dict(initial_revealed) if initial_revealed is not None else {}
    paid_cells = pre_paid_cells
    paid_waves = pre_paid_waves
    max_batch = pre_max_batch

    def _effective_bounds() -> Tuple[List[int], List[int]]:
        # Clamping L_cs <= bounds.ub and U_cs >= bounds.lb is strictly conservative (never weakens
        # the probability guarantee) and guarantees deterministic precedence (impossible arms never win).
        l_eff = [max(bounds.lb[c], min(bounds.ub[c], L_cs[c])) for c in range(M)]
        u_eff = [min(bounds.ub[c], max(bounds.lb[c], U_cs[c])) for c in range(M)]
        return l_eff, u_eff

    def _update_arm_cs(c: int) -> None:
        t = len(hist_num[c])
        n_c = N_arm[c]
        if t == 0 or n_c == 0:
            return
        lb_d = bounds.lb[c]
        ub_d = bounds.ub[c]
        thresh_safe = log_thresh + _LUCB_FLOAT_SAFETY_PER_STEP * t

        # 1. Binary search largest S_lo in [max(lb_d, L_cs[c]), ub_d] where K_t^+(S_lo - 1) >= thresh_safe.
        # Valid because lam_pred is independent of S, so K_t^+(S) is provably non-increasing in S.
        cur_lo = max(lb_d, L_cs[c])
        if cur_lo < ub_d:
            if _wor_betting_log_k_plus(
                cur_lo, offsets[c], D_scale, n_c, c_cap, hist_num[c], hist_zprev[c], hist_lam[c], t
            ) >= thresh_safe:
                lo_s = cur_lo
                hi_s = ub_d - 1
                best_rej = cur_lo
                while lo_s <= hi_s:
                    mid = (lo_s + hi_s) // 2
                    if _wor_betting_log_k_plus(
                        mid, offsets[c], D_scale, n_c, c_cap, hist_num[c], hist_zprev[c], hist_lam[c], t
                    ) >= thresh_safe:
                        best_rej = mid
                        lo_s = mid + 1
                    else:
                        hi_s = mid - 1
                new_l = best_rej + 1
                if new_l > L_cs[c]:
                    L_cs[c] = new_l
                    L_step[c] = t

        # 2. Binary search smallest S_hi in [lb_d, min(ub_d, U_cs[c])] where K_t^-(S_hi + 1) >= thresh_safe.
        # Valid because lam_pred is independent of S, so K_t^-(S) is provably non-decreasing in S.
        cur_hi = min(ub_d, U_cs[c])
        if cur_hi > lb_d:
            if _wor_betting_log_k_minus(
                cur_hi, offsets[c], D_scale, n_c, c_cap, hist_num[c], hist_zprev[c], hist_lam[c], t
            ) >= thresh_safe:
                lo_s = lb_d + 1
                hi_s = cur_hi
                best_rej = cur_hi
                while lo_s <= hi_s:
                    mid = (lo_s + hi_s) // 2
                    if _wor_betting_log_k_minus(
                        mid, offsets[c], D_scale, n_c, c_cap, hist_num[c], hist_zprev[c], hist_lam[c], t
                    ) >= thresh_safe:
                        best_rej = mid
                        hi_s = mid - 1
                    else:
                        lo_s = mid + 1
                new_u = best_rej - 1
                if new_u < U_cs[c]:
                    U_cs[c] = new_u
                    U_step[c] = t

    def _check_certified_winner(preferred_order: Sequence[int]) -> Optional[AuditResult]:
        l_eff, u_eff = _effective_bounds()
        for h in preferred_order:
            if not bounds.is_globally_possible(h):
                continue
            if not all((c == h or _lucb_beats_bounds(h, c, l_eff, u_eff, tr)) for c in active_set):
                continue

            # Exact-rational verification of every statistical bound invoked by this certificate!
            ok = True
            if l_eff[h] > bounds.lb[h]:
                st_h = L_step[h]
                if st_h <= 0:
                    L_cs[h] = bounds.lb[h]
                    ok = False
                elif not _wor_betting_exact_k_plus_ge(
                    l_eff[h] - 1, offsets[h], D_scale, N_arm[h], c_fr, thresh_fr,
                    hist_num[h], hist_zprev[h], hist_lam[h], st_h,
                ):
                    lo_v = bounds.lb[h]
                    hi_v = l_eff[h] - 1
                    best_ok = bounds.lb[h]
                    while lo_v <= hi_v:
                        mid_v = (lo_v + hi_v) // 2
                        if mid_v == bounds.lb[h] or _wor_betting_exact_k_plus_ge(
                            mid_v - 1, offsets[h], D_scale, N_arm[h], c_fr, thresh_fr,
                            hist_num[h], hist_zprev[h], hist_lam[h], st_h,
                        ):
                            best_ok = mid_v
                            lo_v = mid_v + 1
                        else:
                            hi_v = mid_v - 1
                    L_cs[h] = best_ok
                    ok = False

            for c in active_set:
                if c == h or bounds.beats_deterministically(h, c):
                    continue
                if u_eff[c] < bounds.ub[c]:
                    st_c = U_step[c]
                    if st_c <= 0:
                        U_cs[c] = bounds.ub[c]
                        ok = False
                    elif not _wor_betting_exact_k_minus_ge(
                        u_eff[c] + 1, offsets[c], D_scale, N_arm[c], c_fr, thresh_fr,
                        hist_num[c], hist_zprev[c], hist_lam[c], st_c,
                    ):
                        lo_v = u_eff[c] + 1
                        hi_v = bounds.ub[c]
                        best_ok = bounds.ub[c]
                        while lo_v <= hi_v:
                            mid_v = (lo_v + hi_v) // 2
                            if mid_v == bounds.ub[c] or _wor_betting_exact_k_minus_ge(
                                mid_v + 1, offsets[c], D_scale, N_arm[c], c_fr, thresh_fr,
                                hist_num[c], hist_zprev[c], hist_lam[c], st_c,
                            ):
                                best_ok = mid_v
                                hi_v = mid_v - 1
                            else:
                                lo_v = mid_v + 1
                        U_cs[c] = best_ok
                        ok = False

            if not ok:
                l_eff, u_eff = _effective_bounds()
                if not all((c == h or _lucb_beats_bounds(h, c, l_eff, u_eff, tr)) for c in active_set):
                    continue

            relies_local = any(c != h and not bounds.beats_deterministically(h, c) for c in active_set)
            if not relies_local and not (is_subset_mode and pre_used_stat_elim):
                return AuditResult(
                    winner=h,
                    globally_determined=(paid_cells > 0),
                    determined_among_survivors=(paid_cells > 0),
                    relies_on_statistical_elimination=False,
                    early_certificate=False,
                    used_completion=False,
                    paid_cells=paid_cells,
                    paid_tasks=_count_tasks(revealed),
                    paid_waves=paid_waves,
                    max_executed_batch=max_batch,
                )
            if not relies_local and is_subset_mode and pre_used_stat_elim:
                if paid_cells == 0:
                    return AuditResult(h, False, False, False, False, False, 0, 0, 0, 0)
                return AuditResult(
                    winner=h,
                    globally_determined=False,
                    determined_among_survivors=True,
                    relies_on_statistical_elimination=True,
                    early_certificate=False,
                    used_completion=False,
                    paid_cells=paid_cells,
                    paid_tasks=_count_tasks(revealed),
                    paid_waves=paid_waves,
                    max_executed_batch=max_batch,
                )
            return AuditResult(
                winner=h,
                globally_determined=False,
                determined_among_survivors=False,
                relies_on_statistical_elimination=True,
                early_certificate=True,
                used_completion=False,
                paid_cells=paid_cells,
                paid_tasks=_count_tasks(revealed),
                paid_waves=paid_waves,
                max_executed_batch=max_batch,
            )
        return None

    def _point_estimate(c: int, l_eff: Sequence[int], u_eff: Sequence[int]) -> float:
        n_obs_c = len(hist_num[c])
        if N_arm[c] == 0:
            return float(known_sum[c])
        if n_obs_c == 0:
            if use_proxy:
                raw = float(known_sum[c] + unknown_hat_S[c])
            else:
                raw = known_sum[c] + 0.5 * unknown_W[c]
            return min(float(u_eff[c]), max(float(l_eff[c]), raw))
        # Unbiased Horvitz-Thompson estimator under uniform-WOR over U_c (even for non-uniform rw!)
        ht_scale = float(N_arm[c]) / float(n_obs_c)
        if use_two_sided_residual:
            raw = known_sum[c] + unknown_hat_S[c] + ht_scale * float(obs_diff_w[c])
        else:
            raw = known_sum[c] + ht_scale * float(obs_sum_w[c])
        return min(float(u_eff[c]), max(float(l_eff[c]), raw))

    while True:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                winner=g_win,
                globally_determined=(paid_cells > 0),
                determined_among_survivors=(paid_cells > 0),
                relies_on_statistical_elimination=False,
                early_certificate=False,
                used_completion=False,
                paid_cells=paid_cells,
                paid_tasks=_count_tasks(revealed),
                paid_waves=paid_waves,
                max_executed_batch=max_batch,
            )

        l_eff, u_eff = _effective_bounds()
        poss = [c for c in active_set if bounds.is_globally_possible(c)]
        if not poss:
            # All arms in active_set became globally impossible (only possible if a Phase-A
            # statistical latch dropped the true winner on the <= delta_1 error event);
            # fall back deterministically to all globally possible candidates.
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
            )
        if len(poss) == 1:
            h_only = poss[0]
            if paid_cells == 0:
                return AuditResult(h_only, False, False, False, False, False, 0, 0, 0, 0)
            if not pre_used_stat_elim:
                return _chunked_survivor_completion(
                    oracle, revealed, bounds, N, M, rw, tr,
                    bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                    validate_cell_fn=validate_cell_fn,
                )
            return AuditResult(
                winner=h_only,
                globally_determined=False,
                determined_among_survivors=False,
                relies_on_statistical_elimination=True,
                early_certificate=True,
                used_completion=False,
                paid_cells=paid_cells,
                paid_tasks=_count_tasks(revealed),
                paid_waves=paid_waves,
                max_executed_batch=max_batch,
            )
        if is_subset_mode:
            s_win = bounds.exact_winner_among(poss)
            if s_win is not None:
                if paid_cells == 0:
                    return AuditResult(s_win, False, False, False, False, False, 0, 0, 0, 0)
                return AuditResult(
                    winner=s_win,
                    globally_determined=False,
                    determined_among_survivors=True,
                    relies_on_statistical_elimination=pre_used_stat_elim,
                    early_certificate=False,
                    used_completion=False,
                    paid_cells=paid_cells,
                    paid_tasks=_count_tasks(revealed),
                    paid_waves=paid_waves,
                    max_executed_batch=max_batch,
                )
        est = [_point_estimate(c, l_eff, u_eff) for c in range(M)]
        h_t = max(poss, key=lambda c: (est[c], -tr[c]))

        cert = _check_certified_winner([h_t] + [c for c in poss if c != h_t])
        if cert is not None:
            return cert

        # Refresh bounds in case exact verification conservatively widened an arm
        l_eff, u_eff = _effective_bounds()
        unpulled = [c for c in sorted(poss, key=lambda c: tr[c]) if cursor[c] == 0 and N_arm[c] > 0]
        req: List[Tuple[int, int]] = []

        if unpulled:
            for c in unpulled[:b_cells]:
                idx = arm_streams[c][cursor[c]]
                cursor[c] += 1
                req.append((idx, c))
        else:
            chal = [c for c in poss if c != h_t and not _lucb_beats_bounds(h_t, c, l_eff, u_eff, tr)]
            if not chal:
                chal = [c for c in poss if c != h_t]
            chal_sorted = sorted(chal, key=lambda c: (u_eff[c], u_eff[c] - l_eff[c], -tr[c]), reverse=True)
            l_t = chal_sorted[0]

            # Batched LUCB pair allocation (evenly across h_t and l_t, spilling if one exhausts U_c)
            rem_h = N_arm[h_t] - cursor[h_t]
            rem_l = N_arm[l_t] - cursor[l_t]
            if rem_h > 0 and rem_l > 0:
                half = b_cells // 2
                extra = b_cells - 2 * half
                w_h = u_eff[h_t] - l_eff[h_t]
                w_l = u_eff[l_t] - l_eff[l_t]
                if w_h > w_l or (w_h == w_l and tie_better(h_t, l_t, tr)):
                    q_h, q_l = half + extra, half
                else:
                    q_h, q_l = half, half + extra
                take_h = min(rem_h, q_h)
                take_l = min(rem_l, q_l)
                leftover = b_cells - (take_h + take_l)
                if leftover > 0:
                    add_h = min(rem_h - take_h, leftover)
                    take_h += add_h
                    leftover -= add_h
                if leftover > 0:
                    add_l = min(rem_l - take_l, leftover)
                    take_l += add_l
                    leftover -= add_l
                arm_quotas: List[Tuple[int, int]] = [(h_t, take_h), (l_t, take_l)]
            else:
                arm_quotas = []
                leftover = b_cells
                for c_try in (h_t, l_t):
                    if leftover <= 0:
                        break
                    take_c = min(N_arm[c_try] - cursor[c_try], leftover)
                    if take_c > 0:
                        arm_quotas.append((c_try, take_c))
                        leftover -= take_c

            if leftover > 0:
                seen_pair = {h_t, l_t}
                for c_spill in chal_sorted[1:] + [c for c in poss if c not in seen_pair]:
                    if leftover <= 0:
                        break
                    if c_spill in seen_pair:
                        continue
                    seen_pair.add(c_spill)
                    take_s = min(N_arm[c_spill] - cursor[c_spill], leftover)
                    if take_s > 0:
                        arm_quotas.append((c_spill, take_s))
                        leftover -= take_s

            for c_a, q_a in arm_quotas:
                for _ in range(q_a):
                    idx = arm_streams[c_a][cursor[c_a]]
                    cursor[c_a] += 1
                    req.append((idx, c_a))

        if not req:
            g_fin = bounds.global_exact_winner()
            if g_fin is not None:
                return AuditResult(
                    winner=g_fin,
                    globally_determined=(paid_cells > 0),
                    determined_among_survivors=(paid_cells > 0),
                    relies_on_statistical_elimination=False,
                    early_certificate=False,
                    used_completion=False,
                    paid_cells=paid_cells,
                    paid_tasks=_count_tasks(revealed),
                    paid_waves=paid_waves,
                    max_executed_batch=max_batch,
                )
            if is_subset_mode:
                s_fin = bounds.exact_winner_among(poss)
                if s_fin is not None:
                    return AuditResult(
                        winner=s_fin,
                        globally_determined=False,
                        determined_among_survivors=(paid_cells > 0),
                        relies_on_statistical_elimination=pre_used_stat_elim,
                        early_certificate=False,
                        used_completion=False,
                        paid_cells=paid_cells,
                        paid_tasks=_count_tasks(revealed),
                        paid_waves=paid_waves,
                        max_executed_batch=max_batch,
                    )
            raise RuntimeError("LUCB loop exhausted all unknown cells without a deterministic winner.")

        res = _call_oracle_strict(oracle, req, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(req))
        touched_arms: Set[int] = set()

        for (i, c) in req:
            val = res[(i, c)]
            if validate_cell_fn is not None:
                validate_cell_fn(i, c, val)
            revealed[(i, c)] = val
            bounds.record_cell(i, c, rw[i], val)
            paid_cells += 1
            touched_arms.add(c)

            # 1. Compute strictly arm-c G_{t-1}^c-predictable rational bet BEFORE seeing draw t
            j_idx = len(hist_num[c]) + 1
            var_prev = (0.25 + sum_sq_dev[c]) / float(j_idx)
            lam_raw = math.sqrt((2.0 * log_thresh) / (var_prev * float(j_idx) * max(1.0, math.log(1.0 + j_idx))))
            lam_num = min(_LUCB_LAM_MAX_NUM, max(1, int(round(lam_raw * _LUCB_LAM_DENOM))))

            # 2. Record draw & exact numerator
            if use_two_sided_residual:
                assert ch is not None
                diff_ic = val - ch[i][c]
                num_val = rw[i] * diff_ic + w_max
                obs_diff_w[c] += rw[i] * diff_ic
            else:
                num_val = rw[i] * val
            hist_zprev[c].append(z_cum[c])
            hist_num[c].append(num_val)
            hist_lam[c].append(lam_num)
            z_cum[c] += num_val
            obs_w[c] += rw[i]
            obs_sum_w[c] += rw[i] * val

            # 3. Update arm-c predictable empirical mean/variance state AFTER draw t
            y_val = num_val / float(D_scale)
            sum_y[c] += y_val
            mu_new = (0.5 + sum_y[c]) / float(j_idx + 1)
            sum_sq_dev[c] += (y_val - mu_hat[c]) ** 2
            mu_hat[c] = mu_new

        for c in touched_arms:
            _update_arm_cs(c)


def run_wor_cs_lucb(
    N: int,
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    bet_cap: Any = Fr(3, 4),
    seed: Optional[int] = None,
) -> AuditResult:
    """
    Sequential anytime-valid WOR-CS LUCB baseline (Waudby-Smith & Ramdas without-replacement
    betting confidence sequences inside batched LUCB, M-arm union bound alpha = delta / M).
    No proxy is used; stopping certificates are verified in exact rational arithmetic.
    """
    tr, rw, _, d_fr, c_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, bet_cap, b_cells, seed
    )
    return _run_wor_betting_lucb_core(
        N=N, M=M, oracle=oracle, tr=tr, rw=rw, d_fr=d_fr, c_fr=c_fr, b_cells=b_cells, rng=rng, ch=None
    )


def run_pp_lucb(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    bet_cap: Any = Fr(3, 4),
    seed: Optional[int] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> AuditResult:
    """
    Sequential anytime-valid Prediction-Powered LUCB (PP-LUCB, adapted from Ao et al. 2026 /
    arXiv:2601.21471 to finite-population without-replacement binary matrices).
      - Default `proxy_mode='two_sided'`: faithful Ao et al. (2026) adaptation running per-arm WOR
        betting CS on two-sided bounded residuals d_{ic} = s*_{ic} - s_hat_{ic} in {-1, 0, 1}
        (weighted via rw[i]*d + w_max so perfect proxies yield zero weight-induced variance).
      - Optional `proxy_mode in {'under_halting', 'over_necessary'}`: causal-envelope-aware
        PP-LUCB ablation that pre-seeds F_0-known cells (`halted_mask == 1` or `cheap == 0`)
        and runs WOR betting CS only over each arm's unknown subset U_c (still paying the M-arm
        union bound alpha = delta / M and sampling both leader and challenger arms).
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, c_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, bet_cap, b_cells, seed
    )
    return _run_wor_betting_lucb_core(
        N=N,
        M=M,
        oracle=oracle,
        tr=tr,
        rw=rw,
        d_fr=d_fr,
        c_fr=c_fr,
        b_cells=b_cells,
        rng=rng,
        ch=ch,
        proxy_mode=proxy_mode,
        halted_mask=halted_mask,
    )


def run_gateaudit_unified(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta_grid: Sequence[Any] = DEFAULT_MIXTURE_ETA_GRID,
    phase1_delta_frac: Any = Fr(4, 5),
    suspect_wealth_thresh: Any = Fr(1, 4),
    min_suspect_obs: int = 4,
    bet_cap: Any = Fr(3, 4),
    seed: Optional[int] = None,
    *,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> AuditResult:
    """
    Unified Adaptive-Anchor Exact-Rational GateAudit (`GateAudit-Unified`):
      Splits the error budget delta = delta_1 + delta_2 in exact Fraction arithmetic:
      - Phase A (multiplicity-free at delta_1 = phase1_delta_frac * delta): runs active-conditioned
        discrete-mixture Atomic-Cell CPPS anchored at proxy winner w_hat (threshold 1 / delta_1,
        ZERO M-multiplicity penalty). If a rival rv accumulates strong inversion evidence
        (obs_active >= min_suspect_obs and mixture wealth <= suspect_wealth_thresh), rv is marked
        `suspect` (an F_{t-1}-predictable stopping event that pauses rv's Phase-A martingale without
        latching it) so Phase A rapidly finishes eliminating non-suspect weak rivals at 1 / delta_1.
      - Phase B (conditional survivor re-anchoring at delta_2 = delta - delta_1): entered if
        suspect rivals remain, w_hat becomes globally impossible, or Phase A exhausts active cells
        (e.g., all w_hat active cells in over_necessary mode) while live rivals remain. Runs
        exact-rational WOR betting LUCB over the F_tau-measurable survivor subset S_tau using a
        FRESH independent WOR permutation over still-unrevealed cells with exact union-bound
        threshold |S_tau| / delta_2.

    Exact finite-sample risk guarantee (<= delta for every deterministic matrix S* consistent with
    the F_0 causal envelope under an idealized RNG model):
      Let E_1 = {Phase A statistically latches w*}. By Ville's inequality on the single exact
      nonnegative mixture supermartingale M_s^mix(w*), P(E_1) <= delta_1 (ZERO Bonferroni factor).
      On E_1^c, either Phase A terminates with a deterministic exact winner (= w*), or it hands
      off to Phase B with w* in S_tau guaranteed. Conditioned on F_tau on {w* in S_tau}, Phase B's
      fresh independent WOR permutation satisfies P(Phase B errs | F_tau) <= delta_2.
      Hence P(w_out != w*) <= delta_1 + delta_2 = delta identically.
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, c_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, bet_cap, b_cells, seed
    )
    e_grid = _validate_eta_grid(eta_grid)
    p1_fr = _to_strict_unit_fraction(phase1_delta_frac, "phase1_delta_frac")
    susp_fr = _to_strict_unit_fraction(suspect_wealth_thresh, "suspect_wealth_thresh")
    if not _is_strict_int(min_suspect_obs) or min_suspect_obs < 1:
        raise ValueError(f"min_suspect_obs must be positive strict int, got {min_suspect_obs!r}.")

    d1_fr = d_fr * p1_fr
    d2_fr = d_fr - d1_fr
    assert d1_fr > 0 and d2_fr > 0 and (d1_fr + d2_fr == d_fr)

    hm_snap, bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
        proxy_mode=proxy_mode, ch=ch, halted_mask=halted_mask, rw=rw, N=N, M=M, tr=tr
    )
    tots_c = [sum(rw[i] * ch[i][c] for i in range(N)) for c in range(M)]
    w_hat = exact_winner(tots_c, tr)
    rivals = [c for c in range(M) if c != w_hat]
    h_map = {rv: (tots_c[w_hat] - tots_c[rv]) + (0 if tie_better(rv, w_hat, tr) else 1) for rv in rivals}
    thresh1 = Fr(1, 1) / d1_fr
    L_grid = len(e_grid)
    susp_sum_thresh = susp_fr * L_grid

    rem = [(i, c) for i in range(N) for c in range(M) if (i, c) not in bounds.known_cells]
    w_q_mix = {rv: [Fr(1, 1)] * L_grid for rv in rivals}
    obs_active_cnt = {rv: 0 for rv in rivals}
    latched_exact: Set[int] = set()
    latched_stat: Set[int] = set()
    suspect: Set[int] = set()
    cum_e = {rv: 0 for rv in rivals}

    if proxy_mode == "under_halting":
        assert hm_snap is not None
        assert all(
            (i, c) in bounds.known_cells
            for i in range(N)
            for c in range(M)
            if hm_snap[i][c] == 1
        ), "under_halting invariant violated: halted cell missing from bounds.known_cells."
        U_rem = {rv: sum(rw[i] for i in range(N) if (i, rv) not in bounds.known_cells) for rv in rivals}
    elif proxy_mode == "over_necessary":
        assert all(
            (i, c) in bounds.known_cells
            for i in range(N)
            for c in range(M)
            if ch[i][c] == 0
        ), "over_necessary invariant violated: cheap==0 cell missing from bounds.known_cells."
        w_hat_active = sum(rw[i] for i in range(N) if (i, w_hat) not in bounds.known_cells and ch[i][w_hat] == 1)
        U_rem = {rv: w_hat_active for rv in rivals}
    else:
        w_hat_active = sum(rw[i] * ch[i][w_hat] for i in range(N) if (i, w_hat) not in bounds.known_cells)
        U_rem = {
            rv: w_hat_active + sum(rw[i] * (1 - ch[i][rv]) for i in range(N) if (i, rv) not in bounds.known_cells)
            for rv in rivals
        }

    for rv in rivals:
        if h_map[rv] - cum_e[rv] > U_rem[rv] or not bounds.is_globally_possible(rv):
            latched_exact.add(rv)

    revealed: Dict[Tuple[int, int], int] = {}
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    def _handoff_phase_b() -> AuditResult:
        assert set(revealed).issubset(bounds.known_cells), (
            "Phase-B handoff invariant violated: revealed cell missing from bounds.known_cells."
        )
        s_tau = [
            c
            for c in range(M)
            if c not in latched_exact and c not in latched_stat and bounds.is_globally_possible(c)
        ]
        if not s_tau:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
            )
        if len(s_tau) == 1:
            h_only = s_tau[0]
            if paid_cells == 0:
                return AuditResult(h_only, False, False, False, False, False, 0, 0, 0, 0)
            if len(latched_stat) == 0 and bounds.global_exact_winner() == h_only:
                return AuditResult(
                    h_only, True, True, False, False, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return AuditResult(
                h_only, False, False, len(latched_stat) > 0, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        # Fresh independent RNG conditioned on F_tau:
        rng_b: random.Random = secrets.SystemRandom() if seed is None else random.Random(rng.getrandbits(128))
        return _run_wor_betting_lucb_core(
            N=N,
            M=M,
            oracle=oracle,
            tr=tr,
            rw=rw,
            d_fr=d2_fr,
            c_fr=c_fr,
            b_cells=b_cells,
            rng=rng_b,
            ch=ch,
            proxy_mode=proxy_mode,
            halted_mask=halted_mask,
            initial_revealed=revealed,
            initial_bounds=bounds,
            initial_validate_cell_fn=validate_cell_fn,
            active_candidates=s_tau,
            pre_paid_cells=paid_cells,
            pre_paid_waves=paid_waves,
            pre_max_batch=max_batch,
            pre_used_stat_elim=(len(latched_stat) > 0),
        )

    while True:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            if paid_cells == 0:
                return AuditResult(g_win, False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        for rv in rivals:
            if rv not in latched_exact and not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                latched_stat.discard(rv)
                suspect.discard(rv)

        if not bounds.is_globally_possible(w_hat):
            return _handoff_phase_b()

        live_unpaused = [
            rv for rv in rivals
            if rv not in latched_exact and rv not in latched_stat and rv not in suspect
        ]
        live_suspect = [
            rv for rv in rivals
            if rv in suspect and rv not in latched_exact and rv not in latched_stat
        ]

        if not live_unpaused:
            if not live_suspect:
                if paid_cells == 0:
                    return AuditResult(w_hat, False, False, False, False, False, 0, 0, 0, 0)
                return AuditResult(
                    w_hat, False, False, len(latched_stat) > 0, True, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return _handoff_phase_b()

        if not rem:
            return _handoff_phase_b()

        wave_all_surv = [w_hat] + live_unpaused + live_suspect
        live_set = set(live_unpaused)
        if proxy_mode == "under_halting":
            W_t = {cell: (rw[cell[0]] if cell[1] in live_set else 0) for cell in rem}
        elif proxy_mode == "over_necessary":
            W_t = {cell: (rw[cell[0]] if cell[1] == w_hat else 0) for cell in rem}
        else:
            W_t = {
                cell: (
                    rw[cell[0]] * ch[cell[0]][w_hat]
                    if cell[1] == w_hat
                    else (rw[cell[0]] * (1 - ch[cell[0]][cell[1]]) if cell[1] in live_set else 0)
                )
                for cell in rem
            }
        batch = pps_draw_ordered_batch(rem, W_t, b_cells, rng)
        if not batch:
            return _handoff_phase_b()

        wave_res = _call_oracle_strict(oracle, batch, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(batch))
        latched_stat_before_wave = set(latched_stat)
        w_act_rem = {rv: U_rem[rv] for rv in live_unpaused}

        for (i, c_draw) in batch:
            val = wave_res[(i, c_draw)]
            validate_cell_fn(i, c_draw, val)
            revealed[(i, c_draw)] = val
            bounds.record_cell(i, c_draw, rw[i], val)
            paid_cells += 1

            Wi = W_t[(i, c_draw)]
            if c_draw == w_hat:
                affected_rivals = live_unpaused
            elif c_draw in live_set:
                affected_rivals = [c_draw]
            else:
                affected_rivals = ()

            for rv in affected_rivals:
                if rv in latched_exact or rv in latched_stat:
                    continue
                if proxy_mode == "under_halting":
                    ui = rw[i] if c_draw == rv else 0
                elif proxy_mode == "over_necessary":
                    ui = rw[i] * ch[i][w_hat] if c_draw == w_hat else 0
                else:
                    ui = rw[i] * ch[i][w_hat] if c_draw == w_hat else (rw[i] * (1 - ch[i][rv]) if c_draw == rv else 0)
                gi = (
                    rw[i] * (ch[i][w_hat] - val)
                    if c_draw == w_hat
                    else (-rw[i] * (ch[i][rv] - val) if c_draw == rv else 0)
                )
                rem_need = h_map[rv] - cum_e[rv]
                if rem_need > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                elif ui > 0:
                    D_val = U_rem[rv] - rem_need
                    obs_active_cnt[rv] += 1
                    w_q_mix[rv], cr = _cpps_mixture_step_fast(
                        w_q_mix[rv], ui - gi, w_act_rem[rv], Wi, D_val, e_grid, thresh1
                    )
                    if cr and D_val > 0 and not bounds.beats_deterministically(rv, w_hat):
                        latched_stat.add(rv)
                cum_e[rv] += gi
                U_rem[rv] -= ui
                if ui > 0:
                    w_act_rem[rv] -= Wi
                if h_map[rv] - cum_e[rv] > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)

            # Update exact U_rem / cum_e bookkeeping for paused suspect rivals if c_draw == w_hat
            if c_draw == w_hat and live_suspect:
                for rv in live_suspect:
                    if rv in latched_exact:
                        continue
                    ui_s = rw[i] * ch[i][w_hat] if proxy_mode in ("over_necessary", "two_sided") else 0
                    gi_s = rw[i] * (ch[i][w_hat] - val)
                    cum_e[rv] += gi_s
                    U_rem[rv] -= ui_s
                    if h_map[rv] - cum_e[rv] > U_rem[rv]:
                        latched_exact.add(rv)
                        suspect.discard(rv)

        batch_set = set(batch)
        rem = [cell for cell in rem if cell not in batch_set]

        # Strict deterministic precedence before statistical latches
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_all_surv)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, len(latched_stat_before_wave) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        # F_t-predictable suspect pausing for next wave:
        for rv in live_unpaused:
            if rv in latched_exact or rv in latched_stat:
                continue
            if not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                continue
            rem_need_rv = h_map[rv] - cum_e[rv]
            d_rv = U_rem[rv] - rem_need_rv
            if (
                bounds.beats_deterministically(rv, w_hat)
                or d_rv <= 0
                or (obs_active_cnt[rv] >= min_suspect_obs and sum(w_q_mix[rv], Fr(0, 1)) <= susp_sum_thresh)
            ):
                suspect.add(rv)


@dataclass(frozen=True)
class SequentialHalvingResult:
    method: str
    winner: int
    paid_cells: int
    paid_tasks: int
    paid_waves: int
    max_executed_batch: int
    requested_budget_cells: int
    effective_budget_cells: int
    estimated_scores: Tuple[float, ...]
    final_survivors: Tuple[int, ...]
    seed: int
    n_tasks: int


@dataclass(frozen=True)
class CertifiedSpotcheckResult:
    result: AuditResult
    spotcheck_cells_queried: int
    spotcheck_violations_found: int
    spotcheck_passed: bool
    fallback_used: bool
    certified_max_violation_count_upper: Optional[int]
    certified_max_violation_rate_upper: Optional[float]
    spotcheck_delta: float
    audit_delta: float
    violation_message: str


@dataclass(frozen=True)
class PulseCIStopResult:
    method: str
    winner: int
    paid_cells: int
    paid_tasks: int
    paid_waves: int
    max_executed_batch: int
    stopped_early_by_ci: bool
    ci_stop_delta: float
    ci_bonferroni: bool
    estimated_scores: Tuple[float, ...]
    is_external_adaptation: bool
    zero_denom_fallbacks: int
    seed: int
    n_tasks: int


@dataclass(frozen=True)
class FlakyFallbackResult:
    result: AuditResult
    violation_detected: bool
    fallback_used: bool
    pre_fallback_cells: int
    violation_message: str


def run_audit_with_flaky_fallback(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    *,
    proxy_mode: str = "under_halting",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    engine: str = "unified",
    fallback_mode: str = "wor_cs_lucb",
    seed: Optional[int] = None,
) -> FlakyFallbackResult:
    """
    Fail-closed wrapper for flaky-test / envelope-violation robustness:
    Runs the requested directional GateAudit engine; if `CausalProxyViolationError` is raised on
    any revealed cell (or F_0 precondition), immediately discards all directional proxy assumptions,
    retains ONLY genuinely observed oracle cells, and falls back to an exact-safe non-directional
    method (`wor_cs_lucb` at level delta using fresh independent WOR draws, or exact `full`
    completion with zero error).
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, c_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, Fr(3, 4), b_cells, seed
    )
    if engine not in ("unified", "cpps_mix", "cpps", "pp_lucb_env"):
        raise ValueError(f"Unsupported engine={engine!r}.")
    if fallback_mode not in ("wor_cs_lucb", "full"):
        raise ValueError(f"Unsupported fallback_mode={fallback_mode!r}.")

    observed: Dict[Tuple[int, int], int] = {}
    wave_counter = [0]
    max_b = [0]

    def recording_oracle(req: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
        clean = _call_oracle_strict(oracle, req, N, M, b_cells)
        wave_counter[0] += 1
        max_b[0] = max(max_b[0], len(req))
        for k, v in clean.items():
            observed[k] = v
        return clean

    inner_seed = None if seed is None else int(rng.getrandbits(64))
    try:
        if engine == "unified":
            res = run_gateaudit_unified(
                ch, recording_oracle, tr, row_weights=rw, delta=d_fr, b_cells=b_cells,
                seed=inner_seed, proxy_mode=proxy_mode, halted_mask=halted_mask,
            )
        elif engine == "cpps_mix":
            from gateaudit.certifier import run_atomic_cell_cpps
            res = run_atomic_cell_cpps(
                ch, recording_oracle, tr, row_weights=rw, delta=d_fr, b_cells=b_cells,
                seed=inner_seed, proxy_mode=proxy_mode, halted_mask=halted_mask,
                eta_grid=DEFAULT_MIXTURE_ETA_GRID,
            )
        elif engine == "cpps":
            from gateaudit.certifier import run_atomic_cell_cpps
            res = run_atomic_cell_cpps(
                ch, recording_oracle, tr, row_weights=rw, delta=d_fr, b_cells=b_cells,
                seed=inner_seed, proxy_mode=proxy_mode, halted_mask=halted_mask,
            )
        else:
            res = run_pp_lucb(
                ch, recording_oracle, tr, row_weights=rw, delta=d_fr, b_cells=b_cells,
                seed=inner_seed, proxy_mode=proxy_mode, halted_mask=halted_mask,
            )
        return FlakyFallbackResult(
            result=res,
            violation_detected=False,
            fallback_used=False,
            pre_fallback_cells=res.paid_cells,
            violation_message="",
        )
    except CausalProxyViolationError as exc:
        pre_cells = len(observed)
        clean_bounds = _ScoreBounds(M, sum(rw), tr)
        for (i, c), v in observed.items():
            clean_bounds.record_cell(i, c, rw[i], v)
        assert set(observed).issubset(clean_bounds.known_cells), (
            "Fallback invariant violated: observed cell missing from clean_bounds.known_cells."
        )
        if fallback_mode == "full":
            fb_res = _chunked_survivor_completion(
                oracle, dict(observed), clean_bounds, N, M, rw, tr,
                clean_bounds.possible_candidates(), b_cells, pre_cells, wave_counter[0], max_b[0],
                False,
            )
        else:
            rng_fb: random.Random = secrets.SystemRandom() if seed is None else random.Random(rng.getrandbits(128))
            fb_res = _run_wor_betting_lucb_core(
                N=N,
                M=M,
                oracle=oracle,
                tr=tr,
                rw=rw,
                d_fr=d_fr,
                c_fr=c_fr,
                b_cells=b_cells,
                rng=rng_fb,
                ch=None,
                initial_revealed=observed,
                initial_bounds=clean_bounds,
                pre_paid_cells=pre_cells,
                pre_paid_waves=wave_counter[0],
                pre_max_batch=max_b[0],
                pre_used_stat_elim=False,
            )
        return FlakyFallbackResult(
            result=fb_res,
            violation_detected=True,
            fallback_used=True,
            pre_fallback_cells=pre_cells,
            violation_message=str(exc),
        )


def _exact_hypergeom_zero_violation_upper(pop_size: int, sample_size: int, delta_spot: Fr) -> int:
    """
    Exact finite-population without-replacement upper confidence bound V_upper on the number of
    violated cells in a population of size `pop_size` after observing 0 violations in `sample_size`
    uniform-WOR draws: returns the smallest integer V in 0..pop_size such that
    P(0 violations in sample_size | V violations in pop_size) = C(pop_size - V, sample_size) / C(pop_size, sample_size) <= delta_spot.
    """
    if sample_size <= 0 or pop_size <= 0:
        return pop_size
    if sample_size >= pop_size:
        return 0
    total_comb = math.comb(pop_size, sample_size)
    # Binary search smallest V such that comb(pop_size - V, sample_size) * delta_spot.denominator <= total_comb * delta_spot.numerator
    lo, hi = 1, pop_size - sample_size + 1
    rhs = total_comb * delta_spot.numerator
    den = delta_spot.denominator
    ans = pop_size - sample_size + 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if math.comb(pop_size - mid, sample_size) * den <= rhs:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return min(pop_size, ans)


def run_certified_spotcheck_audit(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    *,
    proxy_mode: str = "under_halting",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    spotcheck_cells: int = 100,
    spotcheck_delta_frac: Any = Fr(1, 5),
    b_cells: int = 16,
    engine: str = "unified",
    seed: Optional[int] = None,
) -> CertifiedSpotcheckResult:
    """
    Certified Envelope Spot-Check Audit (addresses silent F_0-skipped cell flakiness):
      1. Draws `K_spot = min(spotcheck_cells, |F_0_known|)` uniform-WOR cells from the F_0-known
         envelope cells (`halted_mask == 1` in under_halting, `cheap == 0` in over_necessary) and
         re-verifies them against the oracle.
      2. If ANY spot-checked cell violates its F_0 directional bound (or F_0 preconditions fail),
         aborts fail-closed IMMEDIATELY, discards ALL directional assumptions while retaining all
         genuinely observed oracle cells, and completes via fresh conditional WOR-CS LUCB at full
         level `delta` (exact risk <= delta with zero directional assumption!).
      3. If ALL `K_spot` spot-checked cells pass, computes the exact finite-population
         hypergeometric upper confidence bound on undetected F_0 violations at level
         `delta_spot = spotcheck_delta_frac * delta`, and runs the directional audit at
         `delta_audit = delta - delta_spot` (counting the spot-check queries in `paid_cells` and
         skipping re-querying any spot-checked cells).
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, c_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, Fr(3, 4), b_cells, seed
    )
    if proxy_mode not in ("under_halting", "over_necessary"):
        raise ValueError("run_certified_spotcheck_audit requires directional proxy_mode ('under_halting' or 'over_necessary').")
    if not _is_strict_int(spotcheck_cells) or spotcheck_cells < 1:
        raise ValueError(f"spotcheck_cells must be positive strict int, got {spotcheck_cells!r}.")
    sp_frac = _to_strict_unit_fraction(spotcheck_delta_frac, "spotcheck_delta_frac")
    d_spot = d_fr * sp_frac
    d_audit = d_fr - d_spot

    observed: Dict[Tuple[int, int], int] = {}
    spot_waves = 0
    spot_max_b = 0
    violations = 0
    viol_msg = ""

    try:
        _, f0_bounds, validate_f0 = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode, ch=ch, halted_mask=halted_mask, rw=rw, N=N, M=M, tr=tr
        )
        f0_cells = sorted(f0_bounds.known_cells.keys())
        k_pop = len(f0_cells)
        k_draw = min(spotcheck_cells, k_pop)
        if k_draw > 0:
            perm = list(f0_cells)
            rng.shuffle(perm)
            spot_list = perm[:k_draw]
            pos = 0
            while pos < len(spot_list):
                chunk = spot_list[pos : pos + b_cells]
                pos += len(chunk)
                res_s = _call_oracle_strict(oracle, chunk, N, M, b_cells)
                spot_waves += 1
                spot_max_b = max(spot_max_b, len(chunk))
                for (i, c), val in res_s.items():
                    observed[(i, c)] = val
                    expected_v = f0_bounds.known_cells[(i, c)]
                    if val != expected_v:
                        violations += 1
                        viol_msg = (
                            f"Spot-check envelope violation at cell ({i}, {c}): "
                            f"F_0 claimed {expected_v}, oracle returned {val}."
                        )
                    else:
                        validate_f0(i, c, val)
                if violations > 0:
                    raise CausalProxyViolationError(viol_msg)
    except CausalProxyViolationError as exc:
        viol_msg = str(exc)
        pre_cells = len(observed)
        clean_bounds = _ScoreBounds(M, sum(rw), tr)
        for (i, c), v in observed.items():
            clean_bounds.record_cell(i, c, rw[i], v)
        assert set(observed).issubset(clean_bounds.known_cells)
        rng_fb: random.Random = secrets.SystemRandom() if seed is None else random.Random(rng.getrandbits(128))
        fb_res = _run_wor_betting_lucb_core(
            N=N,
            M=M,
            oracle=oracle,
            tr=tr,
            rw=rw,
            d_fr=d_fr,
            c_fr=c_fr,
            b_cells=b_cells,
            rng=rng_fb,
            ch=None,
            initial_revealed=observed,
            initial_bounds=clean_bounds,
            pre_paid_cells=pre_cells,
            pre_paid_waves=spot_waves,
            pre_max_batch=spot_max_b,
            pre_used_stat_elim=False,
        )
        return CertifiedSpotcheckResult(
            result=fb_res,
            spotcheck_cells_queried=pre_cells,
            spotcheck_violations_found=max(1, violations),
            spotcheck_passed=False,
            fallback_used=True,
            certified_max_violation_count_upper=None,
            certified_max_violation_rate_upper=None,
            spotcheck_delta=float(d_spot),
            audit_delta=float(d_audit),
            violation_message=viol_msg,
        )

    # All K_spot F_0-known cells matched oracle -> run directional audit at d_audit
    v_upper = _exact_hypergeom_zero_violation_upper(k_pop, k_draw, d_spot) if k_pop > 0 else 0
    rate_upper = (v_upper / float(k_pop)) if k_pop > 0 else 0.0
    audit_seed = None if seed is None else int(rng.getrandbits(64))
    audit_fb = run_audit_with_flaky_fallback(
        ch, oracle, tr, proxy_mode=proxy_mode, halted_mask=halted_mask, row_weights=rw,
        delta=d_audit, b_cells=b_cells, engine=engine, fallback_mode="wor_cs_lucb", seed=audit_seed,
    )
    a_res = audit_fb.result
    # Charge total paid_cells including the spot-check queries accurately.
    combined = AuditResult(
        winner=a_res.winner,
        globally_determined=a_res.globally_determined,
        determined_among_survivors=a_res.determined_among_survivors,
        relies_on_statistical_elimination=a_res.relies_on_statistical_elimination,
        early_certificate=a_res.early_certificate,
        used_completion=a_res.used_completion,
        paid_cells=len(observed) + a_res.paid_cells,
        paid_tasks=min(N, len({i for (i, _) in observed}) + a_res.paid_tasks),
        paid_waves=spot_waves + a_res.paid_waves,
        max_executed_batch=max(spot_max_b, a_res.max_executed_batch),
    )
    return CertifiedSpotcheckResult(
        result=combined,
        spotcheck_cells_queried=len(observed),
        spotcheck_violations_found=0 if not audit_fb.violation_detected else 1,
        spotcheck_passed=(not audit_fb.violation_detected),
        fallback_used=audit_fb.fallback_used,
        certified_max_violation_count_upper=v_upper,
        certified_max_violation_rate_upper=round(rate_upper, 6),
        spotcheck_delta=float(d_spot),
        audit_delta=float(d_audit),
        violation_message=audit_fb.violation_message,
    )


def run_sequential_halving(
    N: int,
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    budget_cells: int,
    b_cells: int = 16,
    seed: int = 0,
    *,
    cheap: Optional[Sequence[Sequence[int]]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> SequentialHalvingResult:
    """
    Without-replacement Sequential Halving (Karnin, Koren & Somekh, ICML 2013) fixed-budget
    best-arm identification baseline (budget-recycling + cumulative-sample-reuse variant, strictly
    disclosed):
      - Winner is selected strictly from the final Sequential-Halving survivor set (NEVER from
        previously eliminated arms).
      - Once surviving arms exhaust their available pools, sampling stops without leaking budget
        to eliminated arms.
      - Optional directional envelope pre-seeding (`cheap` + `proxy_mode in {'under_halting',
        'over_necessary'}` + `halted_mask`) pre-seeds F_0-known cells and samples only unknown
        subsets U_c (`SH+Env`) for apples-to-apples algorithmic comparisons against GateAudit.
    """
    if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M < 2:
        raise ValueError(f"Invalid dimensions N={N!r}, M={M!r}.")
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    if not _is_strict_int(budget_cells) or budget_cells < 1:
        raise ValueError(f"budget_cells must be positive strict int, got {budget_cells!r}.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"b_cells must be positive strict int, got {b_cells!r}.")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")

    use_env = cheap is not None and proxy_mode in ("under_halting", "over_necessary")
    known_sum = [0] * M
    known_cnt = [0] * M
    validate_cell_fn: Optional[Callable[[int, int, int], None]] = None
    rem_lists: List[List[int]] = []
    if use_env:
        ch_mat = _materialize_binary_matrix(cheap, "cheap", expected_N=N, expected_M=M)
        _, env_bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode, ch=ch_mat, halted_mask=halted_mask,
            rw=tuple(1 for _ in range(N)), N=N, M=M, tr=tr_snap,
        )
        for c in range(M):
            pool_c = _LazyArmPool(N, seed, c)
            seq_c: List[int] = []
            for _ in range(N):
                i_t = pool_c.pop()
                if (i_t, c) in env_bounds.known_cells:
                    known_cnt[c] += 1
                    known_sum[c] += env_bounds.known_cells[(i_t, c)]
                else:
                    seq_c.append(i_t)
            seq_c.reverse()
            rem_lists.append(seq_c)
    else:
        for c in range(M):
            pool_c = _LazyArmPool(N, seed, c)
            seq_c = [pool_c.pop() for _ in range(N)]
            seq_c.reverse()
            rem_lists.append(seq_c)

    unknown_N = [len(rem_lists[c]) for c in range(M)]
    revealed: Dict[Tuple[int, int], int] = {}
    obs_cnt = [0] * M
    obs_sum = [0] * M
    paid_cells = 0
    paid_waves = 0
    max_batch = 0
    eff_budget = min(budget_cells, sum(unknown_N))

    def _arm_score_frac(c: int) -> Fr:
        if unknown_N[c] == 0:
            return Fr(known_sum[c], N)
        if obs_cnt[c] == 0:
            return Fr(known_sum[c], N)
        return (Fr(known_sum[c], 1) + Fr(unknown_N[c] * obs_sum[c], obs_cnt[c])) / Fr(N, 1)

    survivors = sorted(range(M), key=lambda c: tr_snap[c])
    total_rounds = max(1, math.ceil(math.log2(M)))

    for r_idx in range(total_rounds):
        if len(survivors) <= 1 or paid_cells >= eff_budget:
            break
        rem_rounds = total_rounds - r_idx
        rem_budget = eff_budget - paid_cells
        if len(survivors) == 2 or rem_rounds == 1:
            per_arm_target = math.ceil(rem_budget / len(survivors))
        else:
            per_arm_target = max(1, rem_budget // (len(survivors) * rem_rounds))
        round_cells: List[Tuple[int, int]] = []
        for _ in range(per_arm_target):
            progressed = False
            for c in survivors:
                if len(round_cells) >= rem_budget:
                    break
                if rem_lists[c]:
                    round_cells.append((rem_lists[c].pop(), c))
                    progressed = True
            if not progressed or len(round_cells) >= rem_budget:
                break
        if not round_cells:
            break
        pos = 0
        while pos < len(round_cells):
            chunk = round_cells[pos : pos + b_cells]
            pos += len(chunk)
            res = _call_oracle_strict(oracle, chunk, N, M, b_cells)
            paid_waves += 1
            max_batch = max(max_batch, len(chunk))
            for (i, c) in chunk:
                y = res[(i, c)]
                if validate_cell_fn is not None:
                    validate_cell_fn(i, c, y)
                revealed[(i, c)] = y
                obs_cnt[c] += 1
                obs_sum[c] += y
                paid_cells += 1
        keep_n = max(1, math.ceil(len(survivors) / 2))
        survivors.sort(key=lambda c: (_arm_score_frac(c), -tr_snap[c]), reverse=True)
        survivors = survivors[:keep_n]

    final_ests = [float(_arm_score_frac(c)) for c in range(M)]
    winner = max(survivors, key=lambda c: (_arm_score_frac(c), -tr_snap[c]))
    return SequentialHalvingResult(
        method="Sequential-Halving+Env" if use_env else "Sequential-Halving",
        winner=winner,
        paid_cells=paid_cells,
        paid_tasks=_count_tasks(revealed),
        paid_waves=paid_waves,
        max_executed_batch=max_batch,
        requested_budget_cells=budget_cells,
        effective_budget_cells=paid_cells,
        estimated_scores=tuple(final_ests),
        final_survivors=tuple(survivors),
        seed=seed,
        n_tasks=N,
    )


# ---------------------------------------------------------------------------
# 3. UCB-E Fixed-Budget Baseline (Audibert et al. COLT 2010 / PULSE §4)
# ---------------------------------------------------------------------------

def run_ucbe_fixed_budget(
    N: int,
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    budget_cells: int,
    b_cells: int = 16,
    ucb_a: float = 2.0,
    seed: int = 0,
    *,
    cheap: Optional[Sequence[Sequence[int]]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> FixedBudgetResult:
    """
    Faithful without-replacement UCB-E (Audibert et al., COLT 2010; PULSE §4):
      - Default (cheap=None): pure empirical sample means (no proxy / no pseudo-observations).
      - Optional directional envelope pre-seeding (`cheap` + `proxy_mode in {'under_halting',
        'over_necessary'}` + `halted_mask`): pre-seeds F_0-known cells and runs UCB-E strictly
        over each arm's unknown subset U_c (`UCB-E+Env`) for apples-to-apples comparisons.
    """
    if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M < 2:
        raise ValueError(f"Invalid dimensions N={N!r}, M={M!r}.")
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    if not _is_strict_int(budget_cells) or budget_cells < 1:
        raise ValueError(f"budget_cells must be positive strict int, got {budget_cells!r}.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"b_cells must be positive strict int, got {b_cells!r}.")
    a_val = _validate_finite_nonneg(ucb_a, "ucb_a")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")

    use_env = cheap is not None and proxy_mode in ("under_halting", "over_necessary")
    known_sum = [0] * M
    validate_cell_fn: Optional[Callable[[int, int, int], None]] = None
    rem_lists: Optional[List[List[int]]] = None
    rem_by_col: Optional[List[_LazyArmPool]] = None
    if use_env:
        ch_mat = _materialize_binary_matrix(cheap, "cheap", expected_N=N, expected_M=M)
        _, env_bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode, ch=ch_mat, halted_mask=halted_mask,
            rw=tuple(1 for _ in range(N)), N=N, M=M, tr=tr_snap,
        )
        rem_lists = []
        for c in range(M):
            pool_c = _LazyArmPool(N, seed, c)
            seq_c: List[int] = []
            for _ in range(N):
                i_t = pool_c.pop()
                if (i_t, c) in env_bounds.known_cells:
                    known_sum[c] += env_bounds.known_cells[(i_t, c)]
                else:
                    seq_c.append(i_t)
            seq_c.reverse()
            rem_lists.append(seq_c)
        unknown_N = [len(rem_lists[c]) for c in range(M)]
        eff_budget = min(budget_cells, sum(unknown_N))
    else:
        rem_by_col = [_LazyArmPool(N, seed, c) for c in range(M)]
        unknown_N = [N] * M
        eff_budget = min(budget_cells, N * M)

    revealed: Dict[Tuple[int, int], int] = {}
    obs_cnt = [0] * M
    obs_sum = [0] * M
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    def _has_rem(c: int) -> bool:
        return bool(rem_lists[c]) if rem_lists is not None else bool(rem_by_col[c])  # type: ignore[index]

    def _rem_len(c: int) -> int:
        return len(rem_lists[c]) if rem_lists is not None else rem_by_col[c].remaining  # type: ignore[index]

    def _pop_rem(c: int) -> int:
        return rem_lists[c].pop() if rem_lists is not None else rem_by_col[c].pop()  # type: ignore[index]

    def _arm_mean_est(c: int) -> float:
        if not use_env:
            return (obs_sum[c] / obs_cnt[c]) if obs_cnt[c] > 0 else 0.0
        if unknown_N[c] == 0:
            return known_sum[c] / N
        if obs_cnt[c] == 0:
            return known_sum[c] / N
        return (known_sum[c] + unknown_N[c] * (obs_sum[c] / obs_cnt[c])) / N

    def _arm_ucb_idx(c: int) -> float:
        if unknown_N[c] == 0:
            return known_sum[c] / N
        if obs_cnt[c] == 0:
            return float("inf")
        if not use_env:
            return obs_sum[c] / obs_cnt[c] + math.sqrt(a_val / obs_cnt[c])
        return _arm_mean_est(c) + (unknown_N[c] / N) * math.sqrt(a_val / obs_cnt[c])

    while paid_cells < eff_budget:
        avail = [c for c in range(M) if _has_rem(c)]
        if not avail:
            break
        wave_size = min(b_cells, eff_budget - paid_cells)
        req: List[Tuple[int, int]] = []

        unpulled = sorted([c for c in avail if obs_cnt[c] == 0], key=lambda c: tr_snap[c])
        if unpulled:
            idx_u = 0
            while len(req) < wave_size and any(_has_rem(c) for c in unpulled):
                c = unpulled[idx_u % len(unpulled)]
                if _has_rem(c):
                    req.append((_pop_rem(c), c))
                idx_u += 1

        if len(req) < wave_size:
            while len(req) < wave_size:
                avail_now = [c for c in range(M) if _has_rem(c)]
                if not avail_now:
                    break
                best_arm = max(avail_now, key=lambda c: (_arm_ucb_idx(c), -tr_snap[c]))
                take = min(wave_size - len(req), _rem_len(best_arm))
                for _ in range(take):
                    req.append((_pop_rem(best_arm), best_arm))

        res = _call_oracle_strict(oracle, req, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(req))
        for (i, c) in req:
            y = res[(i, c)]
            if validate_cell_fn is not None:
                validate_cell_fn(i, c, y)
            revealed[(i, c)] = y
            obs_cnt[c] += 1
            obs_sum[c] += y
            paid_cells += 1

    final_ests = [_arm_mean_est(c) for c in range(M)]
    winner = max(
        range(M),
        key=lambda c: (
            (Fr(known_sum[c], 1) + (Fr(unknown_N[c] * obs_sum[c], obs_cnt[c]) if obs_cnt[c] > 0 else Fr(0, 1))) / Fr(N, 1),
            -tr_snap[c],
        ),
    )

    return FixedBudgetResult(
        method="UCB-E+Env" if use_env else "UCB-E",
        winner=winner,
        paid_cells=paid_cells,
        paid_tasks=_count_tasks(revealed),
        paid_waves=paid_waves,
        max_executed_batch=max_batch,
        requested_budget_cells=budget_cells,
        effective_budget_cells=eff_budget,
        estimated_scores=tuple(final_ests),
        is_external_adaptation=False,
        zero_denom_fallbacks=0,
        seed=seed,
        n_tasks=N,
    )


# ---------------------------------------------------------------------------
# 3. PULSE-ext & Native PULSE (Exact Finite-Population Lemma-1 WOR + Max-UCB)
# ---------------------------------------------------------------------------

class _RunningBetaTracker:
    """O(1) running sufficient statistics for strictly predictable beta = clip(Cov(Y,P)/Var(P), 0, 1)."""

    __slots__ = ("n", "sum_p", "sum_y", "sum_pp", "sum_py")

    def __init__(self) -> None:
        self.n = 0
        self.sum_p = 0.0
        self.sum_y = 0.0
        self.sum_pp = 0.0
        self.sum_py = 0.0

    def predictable_beta(self, clip_low: float = 0.0, clip_high: float = 1.0) -> Tuple[float, bool]:
        if self.n < 2:
            return 0.0, True
        mean_p = self.sum_p / self.n
        mean_y = self.sum_y / self.n
        var_p = self.sum_pp - self.n * mean_p * mean_p
        if var_p <= 1e-12:
            return 0.0, True
        cov = self.sum_py - self.n * mean_p * mean_y
        beta = cov / var_p
        if beta < clip_low:
            beta = clip_low
        elif beta > clip_high:
            beta = clip_high
        return beta, False

    def update(self, p: float, y: int) -> None:
        self.n += 1
        self.sum_p += p
        self.sum_y += y
        self.sum_pp += p * p
        self.sum_py += p * y


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class FrozenItemEmbeddings:
    task_ids: Tuple[str, ...]
    rank: int
    item_vecs: Tuple[Tuple[float, ...], ...]  # N x rank
    item_bias: Tuple[float, ...]  # N
    n_historical_models: int


def _validate_embeddings_strict(
    embeddings: Any, expected_task_ids: Tuple[str, ...], min_hist_models: int = 2
) -> FrozenItemEmbeddings:
    if embeddings is None:
        raise NativePulseUnavailableError("Native PULSE unavailable: no same-task-ID item embeddings provided.")
    if not isinstance(embeddings, FrozenItemEmbeddings):
        raise ValueError(f"embeddings must be FrozenItemEmbeddings, got {type(embeddings).__name__}.")
    if embeddings.task_ids != expected_task_ids:
        raise NativePulseUnavailableError(
            "Native PULSE unavailable: provided embeddings do not match exact target task_ids."
        )
    N = len(expected_task_ids)
    if not _is_strict_int(embeddings.n_historical_models) or embeddings.n_historical_models < min_hist_models:
        raise NativePulseUnavailableError(
            f"Native PULSE requires >= {min_hist_models} historical models, got {embeddings.n_historical_models!r}."
        )
    if not _is_strict_int(embeddings.rank) or embeddings.rank < 1 or embeddings.rank >= embeddings.n_historical_models:
        raise ValueError(
            f"Invalid embeddings rank={embeddings.rank!r} for n_historical_models={embeddings.n_historical_models}."
        )
    if len(embeddings.item_vecs) != N or len(embeddings.item_bias) != N:
        raise ValueError("embeddings item_vecs / item_bias length mismatch with task_ids.")
    clean_vecs: List[Tuple[float, ...]] = []
    clean_bias: List[float] = []
    for i in range(N):
        b = embeddings.item_bias[i]
        if _is_strict_bool(b) or not isinstance(b, (int, float)) or not math.isfinite(float(b)):
            raise ValueError(f"Non-finite item_bias at index {i}: {b!r}.")
        clean_bias.append(float(b))
        v = tuple(embeddings.item_vecs[i])
        if len(v) != embeddings.rank:
            raise ValueError(f"item_vecs[{i}] length {len(v)} != rank {embeddings.rank}.")
        row_f: List[float] = []
        for k, x in enumerate(v):
            if _is_strict_bool(x) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError(f"Non-finite item_vecs[{i}][{k}]: {x!r}.")
            row_f.append(float(x))
        clean_vecs.append(tuple(row_f))
    return FrozenItemEmbeddings(
        task_ids=expected_task_ids,
        rank=embeddings.rank,
        item_vecs=tuple(clean_vecs),
        item_bias=tuple(clean_bias),
        n_historical_models=embeddings.n_historical_models,
    )


def _materialize_history_matrix(mat: Any, expected_N: int) -> Tuple[Tuple[int, ...], ...]:
    """History-specific rectangular binary validator permitting width 0 or 1 so insufficient history raises NativePulseUnavailableError."""
    if isinstance(mat, (str, bytes)):
        raise ValueError("historical_matrix must be a 2D sequence of binary ints.")
    declared_len = len(mat) if hasattr(mat, "__len__") else None
    rows: List[Tuple[int, ...]] = []
    width: Optional[int] = None
    for i, row in enumerate(mat):
        if isinstance(row, (str, bytes)):
            raise ValueError(f"historical_matrix row {i} must be a sequence of binary ints.")
        declared_row_len = len(row) if hasattr(row, "__len__") else None
        rt = tuple(row)
        if declared_row_len is not None and declared_row_len != len(rt):
            raise ValueError(f"historical_matrix row {i} __len__ disagrees with yielded entries.")
        if width is None:
            width = len(rt)
        elif len(rt) != width:
            raise ValueError(f"historical_matrix row {i} width {len(rt)} != {width}.")
        for c, v in enumerate(rt):
            if not _is_strict_binary(v):
                raise ValueError(f"historical_matrix[{i}][{c}] must be strict binary int, got {v!r}.")
        rows.append(rt)
    if declared_len is not None and declared_len != len(rows):
        raise ValueError("historical_matrix __len__ disagrees with yielded row count.")
    if len(rows) != expected_N:
        raise ValueError(f"historical_matrix row count {len(rows)} != expected N={expected_N}.")
    return tuple(rows)


def fit_native_pulse_item_embeddings(
    task_ids: Sequence[str],
    historical_matrix: Sequence[Sequence[int]],
    rank: int = 2,
    reg: float = 0.5,
    steps: int = 120,
    lr: float = 0.15,
    min_hist_models: int = 4,
    seed: int = 0,
) -> FrozenItemEmbeddings:
    """
    Fit frozen low-rank logistic item embeddings strictly from historical checkpoints evaluated on
    the EXACT SAME task IDs. Raises NativePulseUnavailableError if width < min_hist_models.
    """
    if isinstance(task_ids, (str, bytes)):
        raise ValueError("task_ids must be a sequence of unique non-empty strings.")
    tids = tuple(task_ids)
    if not tids or any(type(t) is not str or not t for t in tids) or len(set(tids)) != len(tids):
        raise ValueError("task_ids must be a non-empty sequence of unique non-empty strings.")
    if not _is_strict_int(min_hist_models) or min_hist_models < 2:
        raise ValueError("min_hist_models must be strict int >= 2.")
    reg_f = _validate_finite_nonneg(reg, "reg")
    lr_f = _validate_finite_pos(lr, "lr")
    if not _is_strict_int(steps) or steps < 1 or not _is_strict_int(seed):
        raise ValueError("steps (>= 1) and seed must be strict ints.")

    hist = _materialize_history_matrix(historical_matrix, expected_N=len(tids))
    N = len(hist)
    H = len(hist[0]) if N > 0 else 0
    if H < min_hist_models:
        raise NativePulseUnavailableError(
            f"Native PULSE requires >= {min_hist_models} historical models on the same task IDs, got {H}."
        )
    if not _is_strict_int(rank) or rank < 1 or rank >= H:
        raise ValueError(f"rank must satisfy 1 <= rank < H ({H}), got {rank!r}.")

    rng = random.Random(seed)
    V = [[rng.uniform(-0.2, 0.2) for _ in range(rank)] for _ in range(N)]
    U = [[rng.uniform(-0.2, 0.2) for _ in range(rank)] for _ in range(H)]
    b_i = [0.0] * N
    b_h = [0.0] * H

    inv_nh = 1.0 / (N * H)
    for step in range(steps):
        gV = [[reg_f * V[i][k] * inv_nh for k in range(rank)] for i in range(N)]
        gU = [[reg_f * U[h][k] * inv_nh for k in range(rank)] for h in range(H)]
        gbi = [reg_f * b_i[i] * inv_nh for i in range(N)]
        gbh = [reg_f * b_h[h] * inv_nh for h in range(H)]
        for i in range(N):
            vi = V[i]
            bi = b_i[i]
            row = hist[i]
            for h in range(H):
                uh = U[h]
                logit = bi + b_h[h] + sum(vi[k] * uh[k] for k in range(rank))
                if not math.isfinite(logit):
                    raise ValueError(f"Optimization diverged (non-finite logit) at step {step}.")
                diff = (_sigmoid(logit) - row[h]) * inv_nh
                gbi[i] += diff
                gbh[h] += diff
                for k in range(rank):
                    gV[i][k] += diff * uh[k]
                    gU[h][k] += diff * vi[k]
        for i in range(N):
            b_i[i] -= lr_f * gbi[i]
            if not math.isfinite(b_i[i]):
                raise ValueError(f"Optimization diverged (non-finite item_bias) at step {step}.")
            for k in range(rank):
                V[i][k] -= lr_f * gV[i][k]
                if not math.isfinite(V[i][k]):
                    raise ValueError(f"Optimization diverged (non-finite item_vec) at step {step}.")
        for h in range(H):
            b_h[h] -= lr_f * gbh[h]
            if not math.isfinite(b_h[h]):
                raise ValueError(f"Optimization diverged (non-finite model_bias) at step {step}.")
            for k in range(rank):
                U[h][k] -= lr_f * gU[h][k]
                if not math.isfinite(U[h][k]):
                    raise ValueError(f"Optimization diverged (non-finite model_vec) at step {step}.")

    return FrozenItemEmbeddings(
        task_ids=tids,
        rank=rank,
        item_vecs=tuple(tuple(row) for row in V),
        item_bias=tuple(b_i),
        n_historical_models=H,
    )


def _fit_candidate_logit_vec(
    item_vecs: Tuple[Tuple[float, ...], ...],
    item_bias: Tuple[float, ...],
    obs_indices: Sequence[int],
    obs_y: Sequence[int],
    reg: float = 0.5,
    steps: int = 80,
    lr: float = 0.25,
) -> Tuple[List[float], float]:
    """Fit candidate factor u_c and bias b_c strictly from previously observed pulls; guard divergence."""
    rank = len(item_vecs[0])
    u = [0.0] * rank
    b_c = 0.0
    n = len(obs_indices)
    if n == 0:
        return u, b_c
    inv_n = 1.0 / n
    for step in range(steps):
        gu = [reg * u[k] * inv_n for k in range(rank)]
        gb = reg * b_c * inv_n
        for idx, y in zip(obs_indices, obs_y):
            vi = item_vecs[idx]
            logit = item_bias[idx] + b_c + sum(vi[k] * u[k] for k in range(rank))
            if not math.isfinite(logit):
                raise ValueError(f"Candidate factor optimization diverged at step {step}.")
            diff = (_sigmoid(logit) - y) * inv_n
            gb += diff
            for k in range(rank):
                gu[k] += diff * vi[k]
        b_c -= lr * gb
        if not math.isfinite(b_c):
            raise ValueError(f"Candidate bias diverged at step {step}.")
        for k in range(rank):
            u[k] -= lr * gu[k]
            if not math.isfinite(u[k]):
                raise ValueError(f"Candidate vector diverged at step {step}.")
    return u, b_c


def _run_pulse_core(
    N: int,
    M: int,
    oracle: OracleFn,
    tr_snap: Tuple[int, ...],
    requested_budget: int,
    b_cells: int,
    ucb_alpha: float,
    seed: int,
    method_name: str,
    is_external_adaptation: bool,
    static_preds: Optional[Tuple[Tuple[float, ...], ...]] = None,
    embeddings: Optional[FrozenItemEmbeddings] = None,
    warmup_per_candidate: int = 0,
    reg: float = 0.5,
    lr: float = 0.25,
    ci_stop_delta: Optional[float] = None,
    ci_bonferroni: bool = True,
    min_ci_samples: int = 20,
    env_cheap: Optional[Sequence[Sequence[int]]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> Any:
    """
    Shared PULSE Lemma-1 exact finite-population WOR core with maximum-UCB arm selection:
      - In PULSE-ext mode (static_preds provided): external frozen S_hat with O(1) predictable beta.
      - In Native PULSE mode (embeddings provided): equal per-arm charged warm-up followed by
        periodic wave-start candidate-factor refitting strictly from F_{t-1} observations, so the
        wave predictor p^{(t-1)} is 100% F_{t-1}-predictable on the remaining pool P_{t-1} and
        every draw satisfies E[Z_t | F_{t-1}] == mu_R EXACTLY.
      - Optional directional envelope pre-seeding (`env_cheap` + `proxy_mode in {'under_halting',
        'over_necessary'}` + `halted_mask`): pre-seeds F_0-known cells as free known counts and
        runs Lemma-1 WOR sampling strictly over each arm's unknown pool U_c (`PULSE+Env`).
      - When `ci_stop_delta` is set: uses Welford online variance of Lemma-1 martingale draws Z_t
        (WITHOUT double-applying a finite-population factor, since Z_t already incorporates k_t/r)
        with a Jeffreys add-1/2 variance floor to prevent zero-variance collapse on short streaks.
    """
    rng = random.Random(seed)
    use_env = env_cheap is not None and proxy_mode in ("under_halting", "over_necessary")
    validate_cell_fn: Optional[Callable[[int, int, int], None]] = None
    env_known_cells: Dict[Tuple[int, int], int] = {}
    if use_env:
        ch_env = _materialize_binary_matrix(env_cheap, "env_cheap", expected_N=N, expected_M=M)
        _, env_bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode, ch=ch_env, halted_mask=halted_mask,
            rw=tuple(1 for _ in range(N)), N=N, M=M, tr=tr_snap,
        )
        env_known_cells = dict(env_bounds.known_cells)

    rem_by_col: List[List[int]] = []
    warmup_count = [0] * M
    warmup_y_sum = [0] * M
    env_known_cnt = [0] * M
    for c in range(M):
        pool_c = _LazyArmPool(N, seed, c)
        seq_c: List[int] = []
        for _ in range(N):
            i_t = pool_c.pop()
            if (i_t, c) in env_known_cells:
                warmup_count[c] += 1
                warmup_y_sum[c] += env_known_cells[(i_t, c)]
                env_known_cnt[c] += 1
            else:
                seq_c.append(i_t)
        seq_c.reverse()
        rem_by_col.append(seq_c)

    total_unknown = sum(len(rem_by_col[c]) for c in range(M))
    eff_budget = min(requested_budget, total_unknown)

    revealed: Dict[Tuple[int, int], int] = {}
    paid_cells = 0
    paid_waves = 0
    max_batch = 0
    zero_denom_fallbacks = 0

    # Equal per-candidate charged warm-up for Native PULSE:
    if embeddings is not None and warmup_per_candidate > 0 and eff_budget > 0:
        max_rem_arm = max((len(rem_by_col[c]) for c in range(M)), default=0)
        eff_warm_per_cand = min(warmup_per_candidate, max_rem_arm, eff_budget // M)
        if not use_env and eff_warm_per_cand < 1:
            raise ValueError(
                f"budget_cells={requested_budget} is too small for equal warm-up across M={M} candidates."
            )
        if eff_warm_per_cand >= 1:
            warm_cells: List[Tuple[int, int]] = []
            for _ in range(eff_warm_per_cand):
                for c in range(M):
                    if rem_by_col[c] and len(warm_cells) < eff_budget:
                        warm_cells.append((rem_by_col[c].pop(), c))
            pos = 0
            while pos < len(warm_cells):
                chunk = warm_cells[pos : pos + b_cells]
                pos += len(chunk)
                res = _call_oracle_strict(oracle, chunk, N, M, b_cells)
                paid_waves += 1
                max_batch = max(max_batch, len(chunk))
                for (i, c) in chunk:
                    y = res[(i, c)]
                    if validate_cell_fn is not None:
                        validate_cell_fn(i, c, y)
                    revealed[(i, c)] = y
                    warmup_count[c] += 1
                    warmup_y_sum[c] += y
                    paid_cells += 1

    init_rem_size = [len(rem_by_col[c]) for c in range(M)]
    obs_post_indices: List[List[int]] = [[] for _ in range(M)]
    obs_post_y: List[List[int]] = [[] for _ in range(M)]
    post_y_sum = [0] * M
    z_sum = [0.0] * M
    z_mean = [0.0] * M
    z_m2 = [0.0] * M
    beta_trackers = [_RunningBetaTracker() for _ in range(M)]

    cur_preds: List[List[float]] = [
        [static_preds[i][c] for i in range(N)] if static_preds is not None else [0.5] * N
        for c in range(M)
    ]

    def refit_native_wave_predictions() -> None:
        if embeddings is None:
            return
        for c in range(M):
            obs_idx: List[int] = []
            obs_y: List[int] = []
            for (i_k, col_k), v_k in env_known_cells.items():
                if col_k == c:
                    obs_idx.append(i_k)
                    obs_y.append(v_k)
            for (i_r, col_r), v_r in revealed.items():
                if col_r == c:
                    obs_idx.append(i_r)
                    obs_y.append(v_r)
            u_c, b_c = _fit_candidate_logit_vec(
                embeddings.item_vecs, embeddings.item_bias, obs_idx, obs_y, reg=reg, lr=lr
            )
            new_col: List[float] = []
            for i in range(N):
                logit = (
                    embeddings.item_bias[i]
                    + b_c
                    + sum(embeddings.item_vecs[i][k] * u_c[k] for k in range(embeddings.rank))
                )
                if not math.isfinite(logit):
                    raise ValueError(f"Non-finite held-out logit at task {i}, candidate {c}.")
                new_col.append(_sigmoid(logit))
            cur_preds[c] = new_col

    refit_native_wave_predictions()
    last_refit_paid_cells = paid_cells

    def current_estimates() -> Tuple[List[float], List[float]]:
        ests: List[float] = []
        ucbs: List[float] = []
        for c in range(M):
            m_c = len(obs_post_indices[c])
            w_c = warmup_count[c]
            n_tot_c = w_c + m_c
            r_tot = init_rem_size[c]
            if r_tot == 0 or m_c == r_tot:
                exact_mean = (warmup_y_sum[c] + post_y_sum[c]) / N
                ests.append(exact_mean)
                ucbs.append(exact_mean)
            elif n_tot_c == 0:
                pred_r_mean = sum(cur_preds[c][i] for i in rem_by_col[c]) / r_tot
                ests.append(pred_r_mean)
                ucbs.append(float("inf"))
            elif m_c == 0:
                pred_r_mean = sum(cur_preds[c][i] for i in rem_by_col[c]) / r_tot
                est = (warmup_y_sum[c] + r_tot * pred_r_mean) / N
                rad = (r_tot / N) * math.sqrt(ucb_alpha / max(1, n_tot_c - env_known_cnt[c] if use_env else n_tot_c))
                ests.append(est)
                ucbs.append(est + rad)
            else:
                mu_r_hat = z_sum[c] / m_c
                est = (warmup_y_sum[c] + r_tot * mu_r_hat) / N
                rad = (r_tot / N if use_env else 1.0) * math.sqrt(ucb_alpha / (m_c if use_env else n_tot_c))
                ests.append(est)
                ucbs.append(est + rad)
        return ests, ucbs

    z_crit: Optional[float] = None
    if ci_stop_delta is not None:
        alpha_ci = (ci_stop_delta / float(M)) if ci_bonferroni else ci_stop_delta
        z_crit = statistics.NormalDist().inv_cdf(1.0 - alpha_ci / 2.0)

    def ci_separated_winner(ests_cur: Sequence[float]) -> Optional[int]:
        if z_crit is None:
            return None
        for c in range(M):
            m_c = len(obs_post_indices[c])
            r_tot = init_rem_size[c]
            if r_tot > 0 and m_c < r_tot and m_c < min_ci_samples:
                return None
        se = [0.0] * M
        for c in range(M):
            m_c = len(obs_post_indices[c])
            r_tot = init_rem_size[c]
            if r_tot > 0 and m_c < r_tot:
                # Welford unbiased sample variance of Lemma-1 martingale draws Z_t.
                # Note: Z_t - mu = (k_t / r_tot) * (Y_t - E[Y_t | F_{t-1}]) already incorporates
                # the finite-population shrinkage k_t / r_tot, so we do NOT multiply by an extra
                # (1 - m_c / r_tot) factor. A Jeffreys add-1/2 variance floor prevents degenerate
                # se = 0 collapse on homogeneous short streaks.
                var_z = (z_m2[c] / max(1, m_c - 1)) if m_c > 1 else 0.25
                p_tilde = (post_y_sum[c] + 0.5) / (m_c + 1.0)
                avg_k_ratio_sq = ((r_tot - 0.5 * (m_c - 1)) / float(r_tot)) ** 2
                var_floor = p_tilde * (1.0 - p_tilde) * avg_k_ratio_sq
                eff_var = max(var_z, var_floor)
                se[c] = (float(r_tot) / float(N)) * math.sqrt(eff_var / float(m_c))
        h = _tie_broken_argmax_float(ests_cur, tr_snap)
        lcb_h = ests_cur[h] - z_crit * se[h]
        for c in range(M):
            if c == h:
                continue
            ucb_c = ests_cur[c] + z_crit * se[c]
            if lcb_h < ucb_c:
                return None
            if lcb_h == ucb_c and not (se[h] == 0.0 and se[c] == 0.0 and tie_better(h, c, tr_snap)):
                return None
        return h

    stopped_early_ci = False
    while paid_cells < eff_budget:
        if embeddings is not None and paid_cells > last_refit_paid_cells:
            refit_native_wave_predictions()
            last_refit_paid_cells = paid_cells

        ests, ucbs = current_estimates()
        if z_crit is not None and ci_separated_winner(ests) is not None:
            stopped_early_ci = True
            break
        avail = [c for c in range(M) if rem_by_col[c]]
        if not avail:
            break
        wave_size = min(b_cells, eff_budget - paid_cells)

        rem_k_pre = [len(rem_by_col[c]) for c in range(M)]
        rem_p_sum_pre = [sum(cur_preds[c][i] for i in rem_by_col[c]) for c in range(M)]

        req: List[Tuple[int, int]] = []
        unpulled = sorted(
            [
                c
                for c in avail
                if ((len(obs_post_indices[c]) == 0 and (warmup_count[c] - env_known_cnt[c]) == 0) if use_env else (warmup_count[c] + len(obs_post_indices[c]) == 0))
            ],
            key=lambda c: tr_snap[c],
        )
        if unpulled:
            idx_u = 0
            while len(req) < wave_size and any(rem_by_col[c] for c in unpulled):
                c = unpulled[idx_u % len(unpulled)]
                if rem_by_col[c]:
                    req.append((rem_by_col[c].pop(), c))
                idx_u += 1

        while len(req) < wave_size:
            avail_now = [c for c in range(M) if rem_by_col[c]]
            if not avail_now:
                break
            best_arm = max(avail_now, key=lambda c: (ucbs[c], -tr_snap[c]))
            take = min(wave_size - len(req), len(rem_by_col[best_arm]))
            for _ in range(take):
                req.append((rem_by_col[best_arm].pop(), best_arm))

        res = _call_oracle_strict(oracle, req, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(req))

        for (i, c) in req:
            y_val = res[(i, c)]
            if validate_cell_fn is not None:
                validate_cell_fn(i, c, y_val)
            revealed[(i, c)] = y_val
            paid_cells += 1
            p_val = cur_preds[c][i]
            beta_t, fell_back = beta_trackers[c].predictable_beta()
            if fell_back:
                zero_denom_fallbacks += 1
            k_prev = rem_k_pre[c]
            mean_p_prev = rem_p_sum_pre[c] / k_prev
            z_t = (post_y_sum[c] + k_prev * (y_val + beta_t * (mean_p_prev - p_val))) / init_rem_size[c]
            z_sum[c] += z_t
            m_new = len(obs_post_indices[c]) + 1
            delta_w = z_t - z_mean[c]
            z_mean[c] += delta_w / m_new
            z_m2[c] += delta_w * (z_t - z_mean[c])
            rem_k_pre[c] -= 1
            rem_p_sum_pre[c] -= p_val
            post_y_sum[c] += y_val
            obs_post_indices[c].append(i)
            obs_post_y[c].append(y_val)
            beta_trackers[c].update(p_val, y_val)

    final_ests, _ = current_estimates()
    if all(warmup_count[c] + len(obs_post_indices[c]) == N for c in range(M)):
        winner = exact_winner([warmup_y_sum[c] + post_y_sum[c] for c in range(M)], tr_snap)
    else:
        winner = _tie_broken_argmax_float(final_ests, tr_snap)

    if ci_stop_delta is not None:
        return PulseCIStopResult(
            method=method_name,
            winner=winner,
            paid_cells=paid_cells,
            paid_tasks=_count_tasks(revealed),
            paid_waves=paid_waves,
            max_executed_batch=max_batch,
            stopped_early_by_ci=stopped_early_ci,
            ci_stop_delta=ci_stop_delta,
            ci_bonferroni=ci_bonferroni,
            estimated_scores=tuple(final_ests),
            is_external_adaptation=is_external_adaptation,
            zero_denom_fallbacks=zero_denom_fallbacks,
            seed=seed,
            n_tasks=N,
        )

    return FixedBudgetResult(
        method=method_name,
        winner=winner,
        paid_cells=paid_cells,
        paid_tasks=_count_tasks(revealed),
        paid_waves=paid_waves,
        max_executed_batch=max_batch,
        requested_budget_cells=requested_budget,
        effective_budget_cells=eff_budget,
        estimated_scores=tuple(final_ests),
        is_external_adaptation=is_external_adaptation,
        zero_denom_fallbacks=zero_denom_fallbacks,
        seed=seed,
        n_tasks=N,
    )


def run_pulse_ext(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    budget_cells: int,
    b_cells: int = 16,
    ucb_alpha: float = 1.0,
    seed: int = 0,
    *,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> FixedBudgetResult:
    """
    PULSE-ext adaptation: receives the exact same external binary S_hat as GateAudit and runs
    Lemma-1 predictable residual-corrected WOR allocation with max-UCB arm selection.
    Optional directional `proxy_mode` + `halted_mask` enables envelope-seeded `PULSE-ext+Env`.
    """
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    if not _is_strict_int(budget_cells) or budget_cells < 1:
        raise ValueError(f"budget_cells must be positive strict int, got {budget_cells!r}.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"b_cells must be positive strict int, got {b_cells!r}.")
    alpha_f = _validate_finite_nonneg(ucb_alpha, "ucb_alpha")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")
    preds = tuple(tuple(float(v) for v in row) for row in ch)
    use_env = proxy_mode in ("under_halting", "over_necessary")
    return _run_pulse_core(
        N=N,
        M=M,
        oracle=oracle,
        tr_snap=tr_snap,
        requested_budget=budget_cells,
        b_cells=b_cells,
        ucb_alpha=alpha_f,
        seed=seed,
        method_name="PULSE-ext+Env" if use_env else "PULSE-ext",
        is_external_adaptation=True,
        static_preds=preds,
        env_cheap=ch if use_env else None,
        proxy_mode=proxy_mode,
        halted_mask=halted_mask,
    )


def run_native_pulse(
    task_ids: Sequence[str],
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    embeddings: Optional[FrozenItemEmbeddings],
    budget_cells: int,
    warmup_per_candidate: int = 4,
    b_cells: int = 16,
    ucb_alpha: float = 1.0,
    reg: float = 0.5,
    lr: float = 0.25,
    min_hist_models: int = 2,
    seed: int = 0,
    *,
    env_cheap: Optional[Sequence[Sequence[int]]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> FixedBudgetResult:
    """
    Faithful Native PULSE comparator:
      - Validates EVERY argument, snapshots tie_ranks & embeddings BEFORE the first oracle call.
      - Requires frozen item embeddings learned from >= min_hist_models historical checkpoints on
        the EXACT SAME task_ids (raises NativePulseUnavailableError if unavailable/mismatched).
      - Runs equal per-arm charged warm-up (requires budget_cells >= M), then periodically refits
        candidate factors at each wave start from F_{t-1} observations under max-UCB WOR selection.
      - Optional directional `env_cheap` + `proxy_mode` + `halted_mask` enables `Native-PULSE+Env`.
    """
    if isinstance(task_ids, (str, bytes)):
        raise ValueError("task_ids must be a sequence of unique non-empty strings.")
    tids = tuple(task_ids)
    if not tids or any(type(t) is not str or not t for t in tids) or len(set(tids)) != len(tids):
        raise ValueError("task_ids must be a non-empty sequence of unique non-empty strings.")
    if not _is_strict_int(M) or M < 2:
        raise ValueError(f"M must be strict int >= 2, got {M!r}.")
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    if not _is_strict_int(budget_cells) or budget_cells < 1:
        raise ValueError(f"budget_cells must be positive strict int, got {budget_cells!r}.")
    if not _is_strict_int(warmup_per_candidate) or warmup_per_candidate < 1:
        raise ValueError(f"warmup_per_candidate must be positive strict int, got {warmup_per_candidate!r}.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"b_cells must be positive strict int, got {b_cells!r}.")
    alpha_f = _validate_finite_nonneg(ucb_alpha, "ucb_alpha")
    reg_f = _validate_finite_nonneg(reg, "reg")
    lr_f = _validate_finite_pos(lr, "lr")
    if not _is_strict_int(min_hist_models) or min_hist_models < 2:
        raise ValueError("min_hist_models must be strict int >= 2.")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")
    emb_snap = _validate_embeddings_strict(embeddings, tids, min_hist_models=min_hist_models)
    use_env = env_cheap is not None and proxy_mode in ("under_halting", "over_necessary")
    if not use_env and budget_cells < M:
        raise ValueError(
            f"Native PULSE equal per-arm warm-up requires budget_cells >= M ({M}), got {budget_cells}."
        )

    return _run_pulse_core(
        N=len(tids),
        M=M,
        oracle=oracle,
        tr_snap=tr_snap,
        requested_budget=budget_cells,
        b_cells=b_cells,
        ucb_alpha=alpha_f,
        seed=seed,
        method_name="Native-PULSE+Env" if use_env else "Native-PULSE-adapted",
        is_external_adaptation=False,
        embeddings=emb_snap,
        warmup_per_candidate=warmup_per_candidate,
        reg=reg_f,
        lr=lr_f,
        env_cheap=env_cheap if use_env else None,
        proxy_mode=proxy_mode,
        halted_mask=halted_mask,
    )


def run_native_pulse_ci_stopped(
    task_ids: Sequence[str],
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    embeddings: Optional[FrozenItemEmbeddings],
    *,
    delta: float = 0.05,
    bonferroni: bool = True,
    min_ci_samples: int = 20,
    warmup_per_candidate: int = 4,
    b_cells: int = 16,
    ucb_alpha: float = 1.0,
    reg: float = 0.5,
    lr: float = 0.25,
    min_hist_models: int = 2,
    seed: int = 0,
    env_cheap: Optional[Sequence[Sequence[int]]] = None,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> PulseCIStopResult:
    """
    Native PULSE stopped by its own doubly robust asymptotic CLT confidence-interval separation
    rule (Welford variance + Jeffreys add-1/2 variance floor + no double FPC + default
    min_ci_samples=20; budget uncapped at N*M). Optional `env_cheap` + `proxy_mode` + `halted_mask`
    enables envelope-seeded `Native-PULSE-CI-stop+Env`.
    """
    if isinstance(task_ids, (str, bytes)):
        raise ValueError("task_ids must be a sequence of unique non-empty strings.")
    tids = tuple(task_ids)
    if not tids or any(type(t) is not str or not t for t in tids) or len(set(tids)) != len(tids):
        raise ValueError("task_ids must be a non-empty sequence of unique non-empty strings.")
    if not _is_strict_int(M) or M < 2:
        raise ValueError(f"M must be strict int >= 2, got {M!r}.")
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    d_val = float(_to_strict_unit_fraction(delta, "delta"))
    if not _is_strict_bool(bonferroni):
        raise ValueError("bonferroni must be strict bool.")
    if not _is_strict_int(min_ci_samples) or min_ci_samples < 2:
        raise ValueError("min_ci_samples must be strict int >= 2.")
    if not _is_strict_int(warmup_per_candidate) or warmup_per_candidate < 1:
        raise ValueError("warmup_per_candidate must be positive strict int.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError("b_cells must be positive strict int.")
    alpha_f = _validate_finite_nonneg(ucb_alpha, "ucb_alpha")
    reg_f = _validate_finite_nonneg(reg, "reg")
    lr_f = _validate_finite_pos(lr, "lr")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")
    emb_snap = _validate_embeddings_strict(embeddings, tids, min_hist_models=min_hist_models)
    use_env = env_cheap is not None and proxy_mode in ("under_halting", "over_necessary")

    return _run_pulse_core(
        N=len(tids),
        M=M,
        oracle=oracle,
        tr_snap=tr_snap,
        requested_budget=len(tids) * M,
        b_cells=b_cells,
        ucb_alpha=alpha_f,
        seed=seed,
        method_name="Native-PULSE-CI-stop+Env" if use_env else "Native-PULSE-CI-stop",
        is_external_adaptation=False,
        embeddings=emb_snap,
        warmup_per_candidate=warmup_per_candidate,
        reg=reg_f,
        lr=lr_f,
        ci_stop_delta=d_val,
        ci_bonferroni=bonferroni,
        min_ci_samples=min_ci_samples,
        env_cheap=env_cheap if use_env else None,
        proxy_mode=proxy_mode,
        halted_mask=halted_mask,
    )


def run_pulse_ext_ci_stopped(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    *,
    delta: float = 0.05,
    bonferroni: bool = True,
    min_ci_samples: int = 20,
    b_cells: int = 16,
    ucb_alpha: float = 1.0,
    seed: int = 0,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> PulseCIStopResult:
    """PULSE-ext stopped by its own asymptotic CLT CI-separation rule (optional envelope seeding)."""
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr_snap = _validate_tie_ranks(tie_ranks, M)
    d_val = float(_to_strict_unit_fraction(delta, "delta"))
    if not _is_strict_bool(bonferroni):
        raise ValueError("bonferroni must be strict bool.")
    if not _is_strict_int(min_ci_samples) or min_ci_samples < 2:
        raise ValueError("min_ci_samples must be strict int >= 2.")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError("b_cells must be positive strict int.")
    alpha_f = _validate_finite_nonneg(ucb_alpha, "ucb_alpha")
    if not _is_strict_int(seed):
        raise ValueError("Explicit strict int seed is mandatory.")
    preds = tuple(tuple(float(v) for v in row) for row in ch)
    use_env = proxy_mode in ("under_halting", "over_necessary")
    return _run_pulse_core(
        N=N,
        M=M,
        oracle=oracle,
        tr_snap=tr_snap,
        requested_budget=N * M,
        b_cells=b_cells,
        ucb_alpha=alpha_f,
        seed=seed,
        method_name="PULSE-ext-CI-stop+Env" if use_env else "PULSE-ext-CI-stop",
        is_external_adaptation=True,
        static_preds=preds,
        ci_stop_delta=d_val,
        ci_bonferroni=bonferroni,
        min_ci_samples=min_ci_samples,
        env_cheap=ch if use_env else None,
        proxy_mode=proxy_mode,
        halted_mask=halted_mask,
    )


def evaluate_fixed_budget_curve(
    budgets: Sequence[int],
    seeds: Sequence[int],
    true_winner: int,
    runner_factory: Callable[[int, int], FixedBudgetResult],
    tie_ranks: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate a precommitted fixed-budget cost-identification curve with immutable snapshotted
    budgets and seeds, strict result consistency validation, fixed tie-breaking consistency across
    all curve runs (explicit `tie_ranks` when supplied, and universal DAG acyclicity of implied
    tie-break precedence otherwise), and requested-vs-effective budgets.
    """
    if isinstance(budgets, (str, bytes)) or isinstance(seeds, (str, bytes)):
        raise ValueError("budgets and seeds must be sequences of strict ints.")
    budgets_snap = tuple(budgets)
    seeds_snap = tuple(seeds)
    if not budgets_snap or any(not _is_strict_int(b) or b < 1 for b in budgets_snap):
        raise ValueError("budgets must be a non-empty sequence of positive strict ints.")
    if not seeds_snap or any(not _is_strict_int(s) for s in seeds_snap):
        raise ValueError("seeds must be a non-empty sequence of strict ints.")
    if len(set(seeds_snap)) != len(seeds_snap):
        raise ValueError("Duplicate seeds detected in evaluate_fixed_budget_curve; seeds must be unique.")
    if not _is_strict_int(true_winner) or true_winner < 0:
        raise ValueError("true_winner must be nonnegative strict int.")
    tr_raw_snap: Optional[Tuple[Any, ...]] = None
    if tie_ranks is not None:
        if isinstance(tie_ranks, (str, bytes)):
            raise ValueError("tie_ranks must be a sequence of strict ints.")
        tr_raw_snap = tuple(tie_ranks)

    out: List[Dict[str, Any]] = []
    expected_method: Optional[str] = None
    expected_M: Optional[int] = None
    expected_N: Optional[int] = None
    min_observed_N: int = 0
    all_curve_points: List[Tuple[int, int, List[FixedBudgetResult]]] = []  # (req_b, eff_b, results)

    for req_b in budgets_snap:
        results: List[FixedBudgetResult] = []
        for s in seeds_snap:
            res = runner_factory(req_b, s)
            if type(res) is not FixedBudgetResult:
                raise ValueError(f"runner_factory must return FixedBudgetResult, got {type(res).__name__}.")
            res_d = object.__getattribute__(res, "__dict__")
            fbr_fnames = tuple(f.name for f in dataclass_fields(FixedBudgetResult))
            if (
                type(res_d) is not dict
                or dict.__contains__(res_d, "__post_init__")
                or any(not dict.__contains__(res_d, fn) for fn in fbr_fnames)
            ):
                raise ValueError("Damaged or shadowed FixedBudgetResult field store.")
            FixedBudgetResult.__post_init__(res)
            if expected_method is None:
                expected_method = res.method
            elif res.method != expected_method:
                raise ValueError(f"Mixed methods in curve: expected {expected_method!r}, got {res.method!r}.")
            m_cur = len(res.estimated_scores)
            if expected_M is None:
                expected_M = m_cur
                if true_winner >= expected_M:
                    raise ValueError(f"true_winner={true_winner} out of range for M={expected_M}.")
            elif m_cur != expected_M:
                raise ValueError(f"Inconsistent candidate count M={m_cur} != {expected_M}.")
            if res.requested_budget_cells != req_b:
                raise ValueError(
                    f"Result requested_budget_cells={res.requested_budget_cells} != curve budget {req_b}."
                )
            if not _is_strict_int(res.seed) or res.seed != s:
                raise ValueError(
                    f"Executed result seed {res.seed!r} does not match requested curve seed {s!r}."
                )
            # Reconcile pool size N across explicit n_tasks, census-capped points, and observed paid_tasks!
            run_exact_N: Optional[int] = res.n_tasks
            if res.effective_budget_cells < req_b:
                # Census-capped run implies exact N = effective_budget_cells // M == paid_tasks!
                capped_N = res.paid_tasks
                if run_exact_N is not None and run_exact_N != capped_N:
                    raise ValueError(
                        f"Budget violation: n_tasks={run_exact_N} contradicts census-capped paid_tasks={capped_N}."
                    )
                run_exact_N = capped_N
            if run_exact_N is not None:
                if expected_N is None:
                    expected_N = run_exact_N
                elif run_exact_N != expected_N:
                    raise ValueError(
                        f"Inconsistent task-pool size N across fixed-budget curve: {run_exact_N} != {expected_N}."
                    )
            min_observed_N = max(min_observed_N, res.paid_tasks)
            if expected_N is not None:
                if min_observed_N > expected_N:
                    raise ValueError(
                        f"Inconsistent task-pool size across fixed-budget curve: paid_tasks={min_observed_N} > N={expected_N}."
                    )
                exp_eff_n = min(req_b, expected_N * expected_M)
                if res.effective_budget_cells != exp_eff_n:
                    raise ValueError(
                        f"Budget violation: effective_budget_cells={res.effective_budget_cells} != "
                        f"min(requested={req_b}, N*M={expected_N * expected_M})."
                    )
                # At full census (paid_cells == N * M), all implemented comparators return exact_winner == true_winner!
                if (
                    res.paid_cells == expected_N * expected_M
                    and res.method in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted")
                    and res.winner != true_winner
                ):
                    raise ValueError(
                        f"Contradictory full-census {res.method} FixedBudgetResult: "
                        f"paid all N*M={expected_N * expected_M} cells yet returned winner={res.winner} != true_winner={true_winner}."
                    )
            if results and res.effective_budget_cells != results[0].effective_budget_cells:
                raise ValueError(
                    f"Inconsistent effective_budget_cells within budget group {req_b}: "
                    f"{res.effective_budget_cells} vs {results[0].effective_budget_cells}."
                )
            results.append(res)

        all_curve_points.append((req_b, results[0].effective_budget_cells, results))
        n = len(results)
        out.append({
            "method": expected_method,
            "requested_budget_cells": req_b,
            "effective_budget_cells": results[0].effective_budget_cells,
            "n_seeds": n,
            "accuracy": Fr(sum(1 for r in results if r.winner == true_winner), n),
            "mean_paid_cells": Fr(sum(r.paid_cells for r in results), n),
            "mean_paid_tasks": Fr(sum(r.paid_tasks for r in results), n),
            "mean_paid_waves": Fr(sum(r.paid_waves for r in results), n),
            "total_zero_denom_fallbacks": sum(r.zero_denom_fallbacks for r in results),
        })

    # Post-pass: verify cross-budget pool-size, fixed tie-rank order, & full-census exact-winner consistency!
    if expected_M is not None:
        def _binary64_count_bounds_on_n(sc_v: float, n_tot: int) -> Tuple[int, int]:
            if sc_v == 0.0:
                p_hi = (Fr(math.nextafter(0.0, 1.0)) / 2) * n_tot
                return 0, min(n_tot, p_hi.numerator // p_hi.denominator)
            if sc_v == 1.0:
                p_lo = ((Fr(math.nextafter(1.0, 0.0)) + Fr(1)) / 2) * n_tot
                return max(0, (p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator), n_tot
            lo_r = (Fr(math.nextafter(sc_v, 0.0)) + Fr(sc_v)) / 2
            hi_r = (Fr(sc_v) + Fr(math.nextafter(sc_v, 1.0))) / 2
            lo_cl = float(lo_r) == sc_v
            hi_cl = float(hi_r) == sc_v
            p_lo = lo_r * n_tot
            p_hi = hi_r * n_tot
            k_lo_v = (
                (p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator
                if lo_cl
                else (p_lo.numerator // p_lo.denominator + 1)
            )
            k_hi_v = (
                p_hi.numerator // p_hi.denominator
                if hi_cl
                else ((p_hi.numerator - 1) // p_hi.denominator)
            )
            return max(0, k_lo_v), min(n_tot, k_hi_v)

        tr_curve: Optional[Tuple[int, ...]] = (
            _validate_tie_ranks(tr_raw_snap, expected_M) if tr_raw_snap is not None else None
        )
        tie_adj: Dict[int, Set[int]] = {}
        for _rb_t, _eb_t, grp_t in all_curve_points:
            for r_t in grp_t:
                sc_t = tuple(float(x) for x in r_t.estimated_scores)
                max_t = max(sc_t)
                w_t = r_t.winner
                is_census_t = (expected_N is not None and r_t.paid_cells == expected_N * expected_M)
                if is_census_t:
                    # Full census breaks ties strictly on exact integer counts `K_c in [k_lo, k_hi]`:
                    # exact binary64 pre-image handles ALL N (including N=2^53, 2^54, 2^1000, 2^2000)!
                    assert expected_N is not None
                    k_bds_t = [_binary64_count_bounds_on_n(sc_t[c_t], expected_N) for c_t in range(expected_M)]
                    w_lo_t, w_hi_t = k_bds_t[w_t]
                    for c_t in range(expected_M):
                        if c_t == w_t:
                            continue
                        c_lo_t, c_hi_t = k_bds_t[c_t]
                        if w_lo_t <= w_hi_t and c_lo_t <= c_hi_t:
                            if w_hi_t < c_lo_t:
                                raise ValueError(
                                    f"Contradictory full-census winner on {expected_method} curve "
                                    f"(budget={_rb_t}, seed={r_t.seed}): winner={w_t} count <= {w_hi_t} < arm {c_t} count >= {c_lo_t}."
                                )
                            if w_lo_t == w_hi_t == c_lo_t == c_hi_t:
                                if tr_curve is not None and tr_curve[w_t] > tr_curve[c_t]:
                                    raise ValueError(
                                        f"Contradictory full-census tie-breaking on {expected_method} curve "
                                        f"(budget={_rb_t}, seed={r_t.seed}): winner={w_t} is outranked by tied arm {c_t} under fixed tie_ranks."
                                    )
                                tie_adj.setdefault(w_t, set()).add(c_t)
                elif expected_method == "UCB-E":
                    # `run_ucbe_fixed_budget` selects winner by exact rational argmax `Fr(y_sum, n_pulls)`
                    # (strict eps=0.0, NEVER 1e-12 near-tie!). Distinct binary fractions with denominators
                    # `< 2^26` (~67M) are strictly injective in binary64 (`1/(p*q) > 2^-52`).
                    if sc_t[w_t] < max_t:
                        raise ValueError(
                            f"Contradictory UCB-E winner on curve (budget={_rb_t}, seed={r_t.seed}): "
                            f"winner={w_t} has score {sc_t[w_t]!r} < max {max_t!r}."
                        )
                    max_n_u = min(expected_N, r_t.paid_tasks) if expected_N is not None else r_t.paid_tasks
                    if max_n_u < (1 << 26):
                        if tr_curve is not None:
                            exp_w_t = _tie_broken_argmax_float(sc_t, tr_curve, eps=0.0)
                            if w_t != exp_w_t:
                                raise ValueError(
                                    f"Contradictory UCB-E tie-breaking on curve (budget={_rb_t}, seed={r_t.seed}): "
                                    f"winner={w_t} != expected {exp_w_t} under fixed tie_ranks."
                                )
                        for c_t in range(expected_M):
                            if c_t != w_t and sc_t[c_t] == max_t:
                                tie_adj.setdefault(w_t, set()).add(c_t)
                else:
                    tie_eps_t = 1e-12 if expected_method in ("PULSE-ext", "Native-PULSE-adapted") else 0.0
                    if tr_curve is not None:
                        exp_w_t = _tie_broken_argmax_float(sc_t, tr_curve, eps=tie_eps_t)
                        if w_t != exp_w_t:
                            raise ValueError(
                                f"Contradictory tie-breaking on {expected_method} curve "
                                f"(budget={_rb_t}, seed={r_t.seed}): winner={w_t} != expected {exp_w_t} under fixed tie_ranks."
                            )
                    for c_t in range(expected_M):
                        if c_t != w_t and sc_t[c_t] >= max_t - tie_eps_t:
                            tie_adj.setdefault(w_t, set()).add(c_t)
        if tie_adj:
            active_t_nodes: Set[int] = set(tie_adj.keys())
            for nbrs_t in tie_adj.values():
                active_t_nodes.update(nbrs_t)
            indeg_t: Dict[int, int] = {u_t: 0 for u_t in active_t_nodes}
            for u_t, nbrs_t in tie_adj.items():
                for v_t in nbrs_t:
                    indeg_t[v_t] += 1
            q_t = collections.deque(u_t for u_t, deg_t in indeg_t.items() if deg_t == 0)
            visited_t = 0
            while q_t:
                u_t = q_t.popleft()
                visited_t += 1
                for v_t in tie_adj.get(u_t, ()):
                    indeg_t[v_t] -= 1
                    if indeg_t[v_t] == 0:
                        q_t.append(v_t)
            if visited_t < len(active_t_nodes):
                raise ValueError(
                    f"Contradictory tie-breaking order across {expected_method} fixed-budget curve: "
                    f"no single fixed tie_ranks permutation explains all tied/near-tied winners."
                )
        if expected_N is not None:
            if min_observed_N > expected_N:
                raise ValueError(
                    f"Inconsistent task-pool size across fixed-budget curve: paid_tasks={min_observed_N} > N={expected_N}."
                )
            census_scores: Optional[Tuple[float, ...]] = None
            for req_b_i, eff_b_i, grp_results in all_curve_points:
                if eff_b_i != min(req_b_i, expected_N * expected_M):
                    raise ValueError(
                        f"Budget violation across curve: requested={req_b_i} reported effective={eff_b_i} != "
                        f"min(requested, N*M={expected_N * expected_M})."
                    )
                for r_i in grp_results:
                    if r_i.n_tasks is None:
                        # Revalidate earlier n_tasks=None receipts with now-established pool size expected_N
                        # (enforcing full-census UCB-E binary means, wave-block fallbacks, and min max-arm pulls!).
                        FixedBudgetResult(
                            method=r_i.method,
                            winner=r_i.winner,
                            paid_cells=r_i.paid_cells,
                            paid_tasks=r_i.paid_tasks,
                            paid_waves=r_i.paid_waves,
                            max_executed_batch=r_i.max_executed_batch,
                            requested_budget_cells=r_i.requested_budget_cells,
                            effective_budget_cells=r_i.effective_budget_cells,
                            estimated_scores=r_i.estimated_scores,
                            is_external_adaptation=r_i.is_external_adaptation,
                            zero_denom_fallbacks=r_i.zero_denom_fallbacks,
                            seed=r_i.seed,
                            n_tasks=expected_N,
                        )
                if eff_b_i == expected_N * expected_M and expected_method in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted"):
                    for r_i in grp_results:
                        if r_i.winner != true_winner:
                            raise ValueError(
                                f"Contradictory full-census {expected_method} FixedBudgetResult at budget={req_b_i}: "
                                f"paid all N*M={expected_N * expected_M} cells yet returned winner={r_i.winner} != true_winner={true_winner}."
                            )
                        if census_scores is None:
                            census_scores = r_i.estimated_scores
                        elif r_i.estimated_scores != census_scores:
                            raise ValueError(
                                f"Inconsistent full-census {expected_method} estimated_scores across seeds/budgets on "
                                f"the same fixed matrix: {r_i.estimated_scores!r} != {census_scores!r} at budget={req_b_i}, seed={r_i.seed}."
                            )
                if expected_method in ("UCB-E", "PULSE-ext"):
                    for r_i in grp_results:
                        min_t_i = _min_single_loop_max_arm(eff_b_i, expected_M, r_i.max_executed_batch, expected_N)
                        if r_i.paid_tasks < min_t_i:
                            raise ValueError(
                                f"Contradictory {expected_method} FixedBudgetResult allocation at budget={req_b_i}: "
                                f"paid_tasks={r_i.paid_tasks} < minimum reachable max-arm pulls {min_t_i} "
                                f"for paid_cells={eff_b_i}, M={expected_M}, max_batch={r_i.max_executed_batch}, N={expected_N}."
                            )
                if expected_method == "Native-PULSE-adapted":
                    for r_i in grp_results:
                        if not _native_pulse_jointly_feasible(
                            eff_b_i,
                            expected_M,
                            r_i.paid_tasks,
                            r_i.paid_waves,
                            r_i.max_executed_batch,
                            r_i.zero_denom_fallbacks,
                            expected_N,
                        ):
                            raise ValueError(
                                f"Contradictory Native-PULSE-adapted FixedBudgetResult at budget={req_b_i}: "
                                f"fallbacks={r_i.zero_denom_fallbacks}, waves={r_i.paid_waves}, "
                                f"max_batch={r_i.max_executed_batch}, paid_tasks={r_i.paid_tasks} are infeasible "
                                f"for paid_cells={eff_b_i}, M={expected_M}, N={expected_N}."
                            )
                if expected_method == "PULSE-ext":
                    for r_i in grp_results:
                        min_fb_i = _pulse_ext_min_unavoidable_fallbacks(
                            eff_b_i, expected_M, min(expected_N, r_i.paid_tasks), r_i.max_executed_batch, expected_N
                        )
                        if r_i.zero_denom_fallbacks < min_fb_i:
                            raise ValueError(
                                f"Contradictory PULSE-ext FixedBudgetResult at budget={req_b_i}: "
                                f"zero_denom_fallbacks={r_i.zero_denom_fallbacks} < minimum unavoidable "
                                f"{min_fb_i} for paid_cells={eff_b_i}, M={expected_M}, paid_tasks={r_i.paid_tasks}, "
                                f"max_batch={r_i.max_executed_batch}, N={expected_N}."
                            )
            if census_scores is not None and expected_method in ("PULSE-ext", "Native-PULSE-adapted"):
                # Exact partial-vs-census invariant for PULSE-ext and Native-PULSE-adapted:
                # Guard constant-column inference with exact IEEE-754 binary64 pre-image checks
                # (all-zero requires (nextafter(0,1)/2)*N < 1; all-one requires N <= 2^53).
                all_zero_exact = (Fr(math.nextafter(0.0, 1.0)) / 2) * expected_N < 1
                all_one_exact = expected_N <= (1 << 53)
                for req_b_i, eff_b_i, grp_results in all_curve_points:
                    for r_i in grp_results:
                        if expected_method == "PULSE-ext" and r_i.paid_cells >= expected_M:
                            # PULSE-ext has warmup=0, so paid_cells >= M guarantees m_c >= 1 on EVERY arm.
                            # On a constant column, cov(p, y) == 0 => beta_t == 0 at every step t, forcing
                            # exact 0.0 (when all y==0) or exact 1.0 (when all y==1, N <= 2^53)!
                            for c_idx, sc_p in enumerate(r_i.estimated_scores):
                                sc_full = census_scores[c_idx]
                                if sc_full == 0.0 and all_zero_exact and sc_p != 0.0:
                                    raise ValueError(
                                        f"Inconsistent PULSE-ext curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                        f"arm {c_idx} partial estimate {sc_p!r} contradicts all-zero full-census mean 0.0."
                                    )
                                if sc_full == 1.0 and all_one_exact and sc_p != 1.0:
                                    raise ValueError(
                                        f"Inconsistent PULSE-ext curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                        f"arm {c_idx} partial estimate {sc_p!r} contradicts all-one full-census mean 1.0."
                                    )
                        elif expected_method == "Native-PULSE-adapted":
                            # Native-PULSE-adapted has equal warmup w_c >= 1 on every arm. If m_c >= 1,
                            # constant-column beta_t == 0 forces 0.0 (or 1.0); if m_c == 0 (warmup-only),
                            # est = (warmup_y + r_tot * pred_mean) / N lies in [0, (N-1)/N] (all-zero)
                            # or [1/N, 1] (all-one)!
                            for c_idx, sc_p in enumerate(r_i.estimated_scores):
                                sc_full = census_scores[c_idx]
                                if sc_full == 0.0 and all_zero_exact:
                                    hi_zero = (expected_N - 1) / expected_N if expected_N <= (1 << 53) else 1.0
                                    if sc_p < 0.0 or sc_p > hi_zero:
                                        raise ValueError(
                                            f"Inconsistent Native-PULSE-adapted curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                            f"arm {c_idx} partial estimate {sc_p!r} exceeds all-zero bound [0, {hi_zero!r}]."
                                        )
                                if sc_full == 1.0 and all_one_exact:
                                    lo_one = 1.0 / expected_N
                                    if sc_p < lo_one or sc_p > 1.0:
                                        raise ValueError(
                                            f"Inconsistent Native-PULSE-adapted curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                            f"arm {c_idx} partial estimate {sc_p!r} falls outside all-one bound [{lo_one!r}, 1]."
                                        )
            if census_scores is not None and expected_method == "UCB-E":
                # Reconcile EVERY partial UCB-E point against the exact valid census success interval
                # [k_lo_t, k_hi_t] for each arm (exact O(1) IEEE-754 binary64 pre-image on expected_N,
                # valid both below and above 2^53 without loops or float overflow!), plus exact
                # reduced-fraction pull-count bounds [n_lo_c, n_hi_c] and aggregate cell/task sums!
                k_bounds: List[Tuple[int, int]] = []
                for c_true in census_scores:
                    if c_true == 0.0:
                        k_lo_t = 0
                        p_hi = (Fr(math.nextafter(0.0, 1.0)) / 2) * expected_N
                        k_hi_t = min(expected_N, p_hi.numerator // p_hi.denominator)
                    elif c_true == 1.0:
                        p_lo = ((Fr(math.nextafter(1.0, 0.0)) + Fr(1)) / 2) * expected_N
                        k_lo_t = max(0, (p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator)
                        k_hi_t = expected_N
                    else:
                        lo_r = (Fr(math.nextafter(c_true, 0.0)) + Fr(c_true)) / 2
                        hi_r = (Fr(c_true) + Fr(math.nextafter(c_true, 1.0))) / 2
                        lo_cl = float(lo_r) == c_true
                        hi_cl = float(hi_r) == c_true
                        p_lo = lo_r * expected_N
                        p_hi = hi_r * expected_N
                        k_lo_t = max(
                            0,
                            ((p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator)
                            if lo_cl
                            else (p_lo.numerator // p_lo.denominator + 1),
                        )
                        k_hi_t = min(
                            expected_N,
                            (p_hi.numerator // p_hi.denominator)
                            if hi_cl
                            else ((p_hi.numerator - 1) // p_hi.denominator),
                        )
                    k_bounds.append((k_lo_t, k_hi_t))

                for req_b_i, eff_b_i, grp_results in all_curve_points:
                    for r_i in grp_results:
                        n_min_i = max(1, r_i.max_executed_batch // expected_M) if r_i.paid_cells >= expected_M else 0
                        if n_min_i < 1:
                            # paid_cells < M: `paid_cells` distinct arms were pulled once each (n_c in {0, 1}),
                            # and unpulled arms report 0.0. An arm with score 1.0 MUST be pulled & have k_hi >= 1;
                            # an arm with score 0.0 can be pulled ONLY IF k_lo < N (has at least one 0 cell!).
                            must_pull = 0
                            can_pull = 0
                            for c_idx, sc in enumerate(r_i.estimated_scores):
                                k_lo_t, k_hi_t = k_bounds[c_idx]
                                if sc == 1.0:
                                    if k_hi_t < 1:
                                        raise ValueError(
                                            f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                            f"arm {c_idx} observed 1.0 contradicting full-census mean 0.0."
                                        )
                                    must_pull += 1
                                    can_pull += 1
                                elif sc == 0.0:
                                    if k_lo_t < expected_N:
                                        can_pull += 1
                                else:
                                    raise ValueError(
                                        f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                        f"paid_cells={r_i.paid_cells} < M={expected_M} cannot yield score {sc}."
                                    )
                            if not (must_pull <= r_i.paid_cells <= can_pull):
                                raise ValueError(
                                    f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                    f"paid_cells={r_i.paid_cells} cannot be realized against full-census totals "
                                    f"(must_pull={must_pull}, can_pull={can_pull})."
                                )
                            continue
                        n_max_i = min(r_i.paid_tasks, r_i.paid_cells - (expected_M - 1) * n_min_i)
                        n_lo_list: List[int] = []
                        n_hi_list: List[int] = []
                        for c_idx, sc in enumerate(r_i.estimated_scores):
                            k_lo_t, k_hi_t = k_bounds[c_idx]
                            max_succ_c = k_hi_t
                            max_fail_c = expected_N - k_lo_t
                            if sc == 0.0:
                                n_lo_c = n_min_i
                                p_z = (Fr(math.nextafter(0.0, 1.0)) / 2) * n_max_i
                                if p_z < 1:
                                    n_hi_c = min(n_max_i, max_fail_c)
                                else:
                                    n_hi_c = n_max_i
                            elif sc == 1.0:
                                n_lo_c = n_min_i
                                if n_max_i <= (1 << 53):
                                    n_hi_c = min(n_max_i, max_succ_c)
                                else:
                                    lo_1 = (Fr(math.nextafter(1.0, 0.0)) + Fr(1)) / 2
                                    p_s1 = Fr(max_succ_c) / lo_1
                                    n_hi_c = min(n_max_i, p_s1.numerator // p_s1.denominator)
                            elif n_max_i <= 67_108_864:
                                fr_u = Fr(sc).limit_denominator(n_max_i)
                                p_u, q_u = fr_u.numerator, fr_u.denominator
                                m_lo = (n_min_i + q_u - 1) // q_u
                                m_hi = min(n_max_i // q_u, max_succ_c // p_u, max_fail_c // (q_u - p_u))
                                n_lo_c = m_lo * q_u
                                n_hi_c = m_hi * q_u
                            else:
                                sc_lo = (Fr(math.nextafter(sc, 0.0)) + Fr(sc)) / 2
                                sc_hi = (Fr(sc) + Fr(math.nextafter(sc, 1.0))) / 2
                                sc_even = (struct.unpack(">Q", struct.pack(">d", sc))[0] & 1) == 0
                                p_ns = Fr(max_succ_c) / sc_lo
                                p_nf = Fr(max_fail_c) / (Fr(1) - sc_hi)
                                # Under IEEE-754 round-to-nearest-even, odd-significand floats have OPEN
                                # preimage endpoints (sc_lo, sc_hi), so m/n > sc_lo => n < max_succ_c / sc_lo
                                # strictly (when p_ns is an exact integer, max valid n is p_ns - 1!).
                                n_hi_succ = (
                                    (p_ns.numerator // p_ns.denominator)
                                    if sc_even
                                    else ((p_ns.numerator - 1) // p_ns.denominator if p_ns.numerator > 0 else 0)
                                )
                                n_hi_fail = (
                                    (p_nf.numerator // p_nf.denominator)
                                    if sc_even
                                    else ((p_nf.numerator - 1) // p_nf.denominator if p_nf.numerator > 0 else 0)
                                )
                                n_lo_c = n_min_i
                                n_hi_c = min(n_max_i, n_hi_succ, n_hi_fail)
                            if n_lo_c > n_hi_c:
                                raise ValueError(
                                    f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                    f"arm {c_idx} score={sc!r} (pull bounds [{n_lo_c}, {n_hi_c}]) contradicts "
                                    f"full-census mean {census_scores[c_idx]!r} (census passes in [{k_lo_t}, {k_hi_t}]/{expected_N})."
                                )
                            n_lo_list.append(n_lo_c)
                            n_hi_list.append(n_hi_c)
                        if sum(n_lo_list) > r_i.paid_cells or sum(n_hi_list) < r_i.paid_cells:
                            raise ValueError(
                                f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                f"census-constrained arm pull bounds [{n_lo_list}, {n_hi_list}] cannot sum to "
                                f"paid_cells={r_i.paid_cells}."
                            )
                        if not _ucbe_scores_jointly_feasible(
                            r_i.estimated_scores,
                            r_i.paid_cells,
                            r_i.paid_tasks,
                            r_i.paid_waves,
                            r_i.max_executed_batch,
                            expected_N,
                            per_arm_min_pulls=n_lo_list,
                            per_arm_max_pulls=n_hi_list,
                        ):
                            raise ValueError(
                                f"Inconsistent UCB-E curve scores at budget={req_b_i}, seed={r_i.seed}: "
                                f"no reachable UCB-E wave allocation simultaneously satisfies partial scores "
                                f"{r_i.estimated_scores!r} and full-census pull bounds [{n_lo_list}, {n_hi_list}]."
                            )
        else:
            for req_b_i, eff_b_i, _ in all_curve_points:
                if eff_b_i < min(req_b_i, min_observed_N * expected_M):
                    raise ValueError(
                        f"Budget violation across curve: requested={req_b_i} reported effective={eff_b_i} < "
                        f"min(requested, observed_N*M={min_observed_N * expected_M})."
                    )

        # Same-seed paid_tasks prefix consistency for PULSE-ext & Native-PULSE-adapted whenever
        # a run with `paid_cells <= M` (1 pull per opened arm along the fixed seed permutation) is
        # compared against any larger same-seed budget (`revealed(a) subset revealed(b)`):
        if expected_method in ("PULSE-ext", "Native-PULSE-adapted"):
            p_by_seed: Dict[int, List[Tuple[int, FixedBudgetResult]]] = {}
            for req_b_i, _, grp_results in all_curve_points:
                for r_i in grp_results:
                    p_by_seed.setdefault(r_i.seed, []).append((req_b_i, r_i))
            for seed_val, s_runs_p in p_by_seed.items():
                if len(s_runs_p) < 2:
                    continue
                s_runs_p.sort(key=lambda item: (item[1].paid_cells, item[0]))
                for i_p, (req_a, r_a) in enumerate(s_runs_p):
                    if r_a.paid_cells > expected_M:
                        break
                    for req_b, r_b in s_runs_p[i_p + 1 :]:
                        if (
                            r_b.paid_tasks < r_a.paid_tasks
                            or r_b.paid_tasks > r_a.paid_tasks + (r_b.paid_cells - r_a.paid_cells)
                        ):
                            raise ValueError(
                                f"Inconsistent same-seed {expected_method} curve paid_tasks on seed={seed_val}: "
                                f"budget={req_a} (paid_cells={r_a.paid_cells}, paid_tasks={r_a.paid_tasks}) "
                                f"is a cell subset of budget={req_b} (paid_cells={r_b.paid_cells}, paid_tasks={r_b.paid_tasks})."
                            )
                        # Same-seed PULSE-ext score-prefix consistency across BOTH partial first round
                        # (paid_cells_a < M) AND post-first-round draws (paid_cells_a == M):
                        #   - Every arm whose score changed from `r_a` to `r_b` required >= 1 new draw,
                        #     so `len(changed_p) <= paid_cells_b - paid_cells_a`.
                        #   - While `paid_cells_a < paid_cells_b <= M`, the `paid_cells_a` arms already pulled
                        #     once in `r_a` (chosen from arms with binary scores in {0.0, 1.0}) receive NO
                        #     second draw in `r_b`, so at least `paid_cells_a` binary-scored arms MUST retain
                        #     their exact score from `r_a` to `r_b`!
                        if expected_method == "PULSE-ext" and r_a.paid_cells < r_b.paid_cells:
                            k_delta_p = r_b.paid_cells - r_a.paid_cells
                            if r_a.paid_cells < expected_M:
                                changed_pre = [
                                    c_p
                                    for c_p in range(expected_M)
                                    if r_b.estimated_scores[c_p] != r_a.estimated_scores[c_p]
                                ]
                                if len(changed_pre) > k_delta_p:
                                    raise ValueError(
                                        f"Inconsistent same-seed PULSE-ext pre-round-1 curve scores on seed={seed_val}: "
                                        f"budget={req_a} (paid_cells={r_a.paid_cells}, scores={r_a.estimated_scores!r}) -> "
                                        f"budget={req_b} (paid_cells={r_b.paid_cells}, scores={r_b.estimated_scores!r}) "
                                        f"changed {len(changed_pre)} arms with only {k_delta_p} extra cell(s)."
                                    )
                                if r_b.paid_cells <= expected_M:
                                    elig_a = [
                                        c_p
                                        for c_p in range(expected_M)
                                        if r_a.estimated_scores[c_p] in (0.0, 1.0)
                                    ]
                                    kept_a = sum(
                                        1
                                        for c_p in elig_a
                                        if r_b.estimated_scores[c_p] == r_a.estimated_scores[c_p]
                                    )
                                    if kept_a < r_a.paid_cells:
                                        raise ValueError(
                                            f"Inconsistent same-seed PULSE-ext first-round curve scores on seed={seed_val}: "
                                            f"budget={req_a} (paid_cells={r_a.paid_cells}, scores={r_a.estimated_scores!r}) -> "
                                            f"budget={req_b} (paid_cells={r_b.paid_cells}, scores={r_b.estimated_scores!r}) "
                                            f"retained only {kept_a} observed first-draw bit(s) (< {r_a.paid_cells})."
                                        )
                        if expected_method == "PULSE-ext" and r_a.paid_cells == expected_M and r_b.paid_cells > expected_M:
                            k_extra_p = r_b.paid_cells - expected_M
                            if k_extra_p < expected_M:
                                changed_p = [
                                    c_p
                                    for c_p in range(expected_M)
                                    if r_b.estimated_scores[c_p] != r_a.estimated_scores[c_p]
                                ]
                                if len(changed_p) > k_extra_p:
                                    raise ValueError(
                                        f"Inconsistent same-seed PULSE-ext curve scores on seed={seed_val}: "
                                        f"budget={req_a} (paid_cells={expected_M}, scores={r_a.estimated_scores!r}) -> "
                                        f"budget={req_b} (paid_cells={r_b.paid_cells}, scores={r_b.estimated_scores!r}) "
                                        f"changed {len(changed_p)} arms with only {k_extra_p} extra cell(s)."
                                    )
                                if k_extra_p == 1 and len(changed_p) == 1:
                                    c0_p = changed_p[0]
                                    y1_p = r_a.estimated_scores[c0_p]
                                    s2_p = r_b.estimated_scores[c0_p]
                                    if expected_N is not None:
                                        if expected_N == 2:
                                            # Second pull saturates arm c0_p (`m_c == N == 2`), switching to exact mean (y1+y2)/2 = 0.5!
                                            exp_s2 = 0.5
                                        else:
                                            y2_p = 1 if y1_p == 0.0 else 0
                                            try:
                                                z1_p = (0 + expected_N * float(int(y1_p))) / expected_N
                                                z2_p = (int(y1_p) + (expected_N - 1) * float(y2_p)) / expected_N
                                                mu_p = (z1_p + z2_p) / 2
                                                exp_s2 = (0 + expected_N * mu_p) / expected_N
                                            except OverflowError:
                                                exp_s2 = 0.5
                                        if s2_p != exp_s2:
                                            raise ValueError(
                                                f"Inconsistent same-seed PULSE-ext draw-2 score on seed={seed_val}: "
                                                f"arm {c0_p} moved {y1_p!r} -> {s2_p!r} (expected exact {exp_s2!r} for N={expected_N})."
                                            )
                                    else:
                                        ok_s2 = (0.0 < s2_p <= 0.5) if y1_p == 0.0 else (0.5 <= s2_p < 1.0)
                                        if not ok_s2:
                                            raise ValueError(
                                                f"Inconsistent same-seed PULSE-ext draw-2 score on seed={seed_val}: "
                                                f"arm {c0_p} moved {y1_p} -> {s2_p} with beta=0."
                                            )

                # Same-seed PULSE-ext post-first-round prefix & shared first-draw consistency
                # (`paid_cells_a >= M` and `paid_cells_b > paid_cells_a`):
                if expected_method == "PULSE-ext":
                    for i_p2, (req_a, r_a) in enumerate(s_runs_p):
                        if r_a.paid_cells < expected_M:
                            continue
                        for req_b, r_b in s_runs_p[i_p2 + 1 :]:
                            if r_b.paid_cells <= r_a.paid_cells:
                                continue
                            k_delta_p2 = r_b.paid_cells - r_a.paid_cells
                            is_strict_cont = (
                                r_a.max_executed_batch == r_b.max_executed_batch
                                and r_a.paid_cells == r_a.paid_waves * r_a.max_executed_batch
                            )
                            if is_strict_cont:
                                if (
                                    r_b.paid_tasks < r_a.paid_tasks
                                    or r_b.paid_tasks > r_a.paid_tasks + k_delta_p2
                                ):
                                    raise ValueError(
                                        f"Inconsistent same-seed PULSE-ext continuation paid_tasks on seed={seed_val}: "
                                        f"budget={req_a} (C={r_a.paid_cells}, T={r_a.paid_tasks}) -> "
                                        f"budget={req_b} (C={r_b.paid_cells}, T={r_b.paid_tasks})."
                                    )
                                if r_b.zero_denom_fallbacks < r_a.zero_denom_fallbacks:
                                    raise ValueError(
                                        f"Inconsistent same-seed PULSE-ext continuation fallbacks on seed={seed_val}: "
                                        f"budget={req_a} (fb={r_a.zero_denom_fallbacks}) -> "
                                        f"budget={req_b} (fb={r_b.zero_denom_fallbacks})."
                                    )
                                changed_p2 = [
                                    c_p
                                    for c_p in range(expected_M)
                                    if r_b.estimated_scores[c_p] != r_a.estimated_scores[c_p]
                                ]
                                if len(changed_p2) > k_delta_p2:
                                    raise ValueError(
                                        f"Inconsistent same-seed PULSE-ext continuation scores on seed={seed_val}: "
                                        f"budget={req_a} (C={r_a.paid_cells}, scores={r_a.estimated_scores!r}) -> "
                                        f"budget={req_b} (C={r_b.paid_cells}, scores={r_b.estimated_scores!r}) "
                                        f"changed {len(changed_p2)} arm(s) with only {k_delta_p2} extra cell(s)."
                                    )
                                if expected_N == 2:
                                    for c_p in range(expected_M):
                                        if r_a.estimated_scores[c_p] == 0.5 and r_b.estimated_scores[c_p] != 0.5:
                                            raise ValueError(
                                                f"Inconsistent same-seed N=2 PULSE-ext continuation on seed={seed_val}: "
                                                f"saturated arm {c_p} changed from 0.5 to {r_b.estimated_scores[c_p]!r}."
                                            )
                            if expected_N == 2:
                                for c_p in range(expected_M):
                                    sa_c = r_a.estimated_scores[c_p]
                                    sb_c = r_b.estimated_scores[c_p]
                                    if (sa_c == 0.0 and sb_c == 1.0) or (sa_c == 1.0 and sb_c == 0.0):
                                        raise ValueError(
                                            f"Inconsistent same-seed N=2 PULSE-ext first-draw bit on seed={seed_val}: "
                                            f"arm {c_p} had score {sa_c!r} at budget={req_a} and {sb_c!r} at budget={req_b}."
                                        )

        # Same-seed UCB-E prefix consistency across budgets on the same fixed matrix:
        # `run_ucbe_fixed_budget` shuffles each arm's column permutation `rem_by_col[c]` solely from
        # `(N, M, seed)`, so every run on the same `seed` draws a prefix of the exact same binary
        # sequence `y_{c,1}, ..., y_{c,N}` per arm! Whenever an arm is pulled >= 1 time in two runs
        # on the same seed, one pull count MUST be a prefix of the other (`n_a <= n_b` or `n_b <= n_a`),
        # enforcing exact monotone binary64 pre-image bounds on both 1-counts and 0-counts.
        if expected_method == "UCB-E":
            def _ucbe_k_bounds_at_n(sc: float, n_val: int) -> Tuple[int, int]:
                if sc == 0.0:
                    p_hi = (Fr(math.nextafter(0.0, 1.0)) / 2) * n_val
                    return 0, min(n_val, p_hi.numerator // p_hi.denominator)
                if sc == 1.0:
                    p_lo = ((Fr(math.nextafter(1.0, 0.0)) + Fr(1)) / 2) * n_val
                    return max(0, (p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator), n_val
                lo_r = (Fr(math.nextafter(sc, 0.0)) + Fr(sc)) / 2
                hi_r = (Fr(sc) + Fr(math.nextafter(sc, 1.0))) / 2
                lo_cl = float(lo_r) == sc
                hi_cl = float(hi_r) == sc
                p_lo = lo_r * n_val
                p_hi = hi_r * n_val
                k_lo = (
                    (p_lo.numerator + p_lo.denominator - 1) // p_lo.denominator
                    if lo_cl
                    else (p_lo.numerator // p_lo.denominator + 1)
                )
                k_hi = (
                    p_hi.numerator // p_hi.denominator
                    if hi_cl
                    else ((p_hi.numerator - 1) // p_hi.denominator)
                )
                return max(0, k_lo), min(n_val, k_hi)

            def _ucbe_run_arm_bounds(r_run: FixedBudgetResult) -> Tuple[List[int], List[int]]:
                if r_run.paid_cells < expected_M:
                    los = [1 if sc > 0.0 else 0 for sc in r_run.estimated_scores]
                    his = [1] * expected_M
                    return los, his
                b_lo = max(1, min(r_run.max_executed_batch, r_run.paid_cells) // expected_M)
                b_hi = min(r_run.paid_tasks, r_run.paid_cells - (expected_M - 1) * b_lo)
                if expected_N is not None:
                    b_hi = min(b_hi, expected_N)
                los = [b_lo] * expected_M
                his = [b_hi] * expected_M
                for c_idx, sc in enumerate(r_run.estimated_scores):
                    if 0.0 < sc < 1.0:
                        if b_hi <= 67_108_864:
                            d_c = Fr(sc).limit_denominator(b_hi).denominator
                        else:
                            lo_s = (Fr(math.nextafter(sc, 0.0)) + Fr(sc)) / 2
                            hi_s = (Fr(sc) + Fr(math.nextafter(sc, 1.0))) / 2
                            simp = _min_denom_fraction_in_interval(
                                lo_s, float(lo_s) == sc, hi_s, float(hi_s) == sc
                            )
                            d_c = simp[1] if simp is not None else b_lo
                        if d_c > los[c_idx]:
                            los[c_idx] = d_c
                for _ in range(2):
                    s_lo = sum(los)
                    s_hi = sum(his)
                    changed = False
                    for c_idx in range(expected_M):
                        hc = r_run.paid_cells - (s_lo - los[c_idx])
                        lc = r_run.paid_cells - (s_hi - his[c_idx])
                        if hc < his[c_idx]:
                            his[c_idx] = hc
                            changed = True
                        if lc > los[c_idx]:
                            los[c_idx] = lc
                            changed = True
                    if not changed:
                        break
                return los, his

            def _exact_score_modulus(sc_v: float, hi_bound: int) -> int:
                if sc_v <= 0.0 or sc_v >= 1.0 or hi_bound < 1:
                    return 1
                if hi_bound <= 67_108_864:
                    return Fr(sc_v).limit_denominator(hi_bound).denominator
                lo_s = (Fr(math.nextafter(sc_v, 0.0)) + Fr(sc_v)) / 2
                hi_s = (Fr(sc_v) + Fr(math.nextafter(sc_v, 1.0))) / 2
                simp = _min_denom_fraction_in_interval(
                    lo_s, float(lo_s) == sc_v, hi_s, float(hi_s) == sc_v
                )
                if simp is not None and Fr(1, hi_bound * simp[1]) > (hi_s - lo_s):
                    return simp[1]
                return 1

            def _snap_interval_by_score(sc_v: float, lo_v: int, hi_v: int) -> Optional[Tuple[int, int]]:
                if lo_v > hi_v:
                    return None
                if 0.0 < sc_v < 1.0:
                    d_s = _exact_score_modulus(sc_v, hi_v)
                    if d_s > 1:
                        lo_v = max(d_s, ((lo_v + d_s - 1) // d_s) * d_s)
                        hi_v = (hi_v // d_s) * d_s
                        if lo_v > hi_v:
                            return None
                if lo_v == hi_v and lo_v >= 1 and not _is_exact_binary_mean(sc_v, lo_v):
                    return None
                return lo_v, hi_v

            def _ucbe_pair_pulls_compatible(
                sc_a: float, n_a: int, sc_b: float, n_b: int
            ) -> bool:
                if n_a == 0 or n_b == 0:
                    return True
                ka1, ka2 = _ucbe_k_bounds_at_n(sc_a, n_a)
                kb1, kb2 = _ucbe_k_bounds_at_n(sc_b, n_b)
                if n_a <= n_b:
                    return ka1 <= kb2 and kb1 <= ka2 + (n_b - n_a)
                return kb1 <= ka2 and ka1 <= kb2 + (n_a - n_b)

            def _tighten_ucbe_arm_against_peer(
                sc_a: float, lo_a: int, hi_a: int, sc_b: float, lo_b: int, hi_b: int
            ) -> Optional[Tuple[int, int]]:
                kmin_b_lo, kmax_b_lo = _ucbe_k_bounds_at_n(sc_b, lo_b)
                zmin_b_lo = lo_b - kmax_b_lo
                if hi_b == lo_b:
                    kmin_b_hi, kmax_b_hi = kmin_b_lo, kmax_b_lo
                else:
                    kmin_b_hi, kmax_b_hi = _ucbe_k_bounds_at_n(sc_b, hi_b)
                zmax_b_hi = hi_b - kmin_b_hi

                # Sub-interval A: n_a <= n_b (monotone upper-bounded in [lo_a, min(hi_a, hi_b)])
                has_le = False
                best_hi_le = lo_a - 1
                hi_cand = min(hi_a, hi_b)
                if lo_a <= hi_cand:
                    def _ok_le(nv: int) -> bool:
                        ka1, ka2 = _ucbe_k_bounds_at_n(sc_a, nv)
                        return ka1 <= kmax_b_hi and (nv - ka2) <= zmax_b_hi
                    if _ok_le(lo_a):
                        has_le = True
                        if _ok_le(hi_cand):
                            best_hi_le = hi_cand
                        else:
                            l_bs, r_bs = lo_a, hi_cand
                            while l_bs < r_bs:
                                mid_bs = (l_bs + r_bs + 1) // 2
                                if _ok_le(mid_bs):
                                    l_bs = mid_bs
                                else:
                                    r_bs = mid_bs - 1
                            best_hi_le = l_bs

                # Sub-interval B: n_a >= n_b (monotone lower-bounded in [max(lo_a, lo_b), hi_a])
                has_ge = False
                best_lo_ge = hi_a + 1
                lo_cand = max(lo_a, lo_b)
                if lo_cand <= hi_a:
                    def _ok_ge(nv: int) -> bool:
                        ka1, ka2 = _ucbe_k_bounds_at_n(sc_a, nv)
                        return ka2 >= kmin_b_lo and (nv - ka1) >= zmin_b_lo
                    if _ok_ge(hi_a):
                        has_ge = True
                        if _ok_ge(lo_cand):
                            best_lo_ge = lo_cand
                        else:
                            l_bs, r_bs = lo_cand, hi_a
                            while l_bs < r_bs:
                                mid_bs = (l_bs + r_bs) // 2
                                if _ok_ge(mid_bs):
                                    r_bs = mid_bs
                                else:
                                    l_bs = mid_bs + 1
                            best_lo_ge = l_bs

                if not (has_le or has_ge):
                    return None
                new_lo = lo_a if has_le else best_lo_ge
                new_hi = hi_a if has_ge else best_hi_le
                return _snap_interval_by_score(sc_a, new_lo, new_hi)

            def _tighten_run_domains_bitset(
                r_r: FixedBudgetResult,
                los_r: List[int],
                his_r: List[int],
                doms_r: List[Optional[Tuple[int, ...]]],
            ) -> Tuple[bool, bool]:
                s_lo = sum(los_r)
                s_hi = sum(his_r)
                if s_lo > r_r.paid_cells or s_hi < r_r.paid_cells:
                    return False, False
                target = r_r.paid_cells - s_lo
                if target > 4096 or any(his_r[c] - los_r[c] > 4096 for c in range(expected_M)):
                    return True, False

                shifts_per_arm: List[List[int]] = []
                cand_doms: List[List[int]] = []
                for c_idx in range(expected_M):
                    lo_c, hi_c = los_r[c_idx], his_r[c_idx]
                    sc_c = r_r.estimated_scores[c_idx]
                    prev_dom = doms_r[c_idx]
                    if prev_dom is not None:
                        vals_c = [v for v in prev_dom if lo_c <= v <= hi_c]
                    else:
                        vals_c = []
                        if lo_c == 0 and r_r.paid_cells < expected_M and sc_c == 0.0:
                            vals_c.append(0)
                        start_v = max(1, lo_c)
                        if start_v <= hi_c:
                            d_c = _exact_score_modulus(sc_c, hi_c)
                            if d_c > 1:
                                first_v = ((start_v + d_c - 1) // d_c) * d_c
                                for v in range(first_v, hi_c + 1, d_c):
                                    if _is_exact_binary_mean(sc_c, v):
                                        vals_c.append(v)
                            else:
                                for v in range(start_v, hi_c + 1):
                                    if sc_c in (0.0, 1.0) or _is_exact_binary_mean(sc_c, v):
                                        vals_c.append(v)
                    if not vals_c:
                        return False, False
                    cand_doms.append(vals_c)
                    shifts_per_arm.append([v - lo_c for v in vals_c])

                full_mask = (1 << (target + 1)) - 1
                pref = [0] * (expected_M + 1)
                pref[0] = 1
                for c_idx in range(expected_M):
                    pc = pref[c_idx]
                    nxt = 0
                    for sh in shifts_per_arm[c_idx]:
                        if sh <= target:
                            nxt |= pc << sh
                    pref[c_idx + 1] = nxt & full_mask
                if not ((pref[expected_M] >> target) & 1):
                    return False, False

                suff = [0] * (expected_M + 1)
                suff[expected_M] = 1
                for c_idx in range(expected_M - 1, -1, -1):
                    sc_mask = suff[c_idx + 1]
                    nxt = 0
                    for sh in shifts_per_arm[c_idx]:
                        if sh <= target:
                            nxt |= sc_mask << sh
                    suff[c_idx] = nxt & full_mask

                changed_any = False
                bit_w = target + 1
                for c_idx in range(expected_M):
                    pc = pref[c_idx]
                    rev_s = int(f"{suff[c_idx + 1]:0{bit_w}b}"[::-1], 2)
                    lo_c = los_r[c_idx]
                    kept_vs = tuple(
                        v for v, sh in zip(cand_doms[c_idx], shifts_per_arm[c_idx])
                        if sh <= target and ((pc << sh) & rev_s) != 0
                    )
                    if not kept_vs:
                        return False, False
                    if doms_r[c_idx] != kept_vs:
                        doms_r[c_idx] = kept_vs
                        changed_any = True
                    if kept_vs[0] != los_r[c_idx] or kept_vs[-1] != his_r[c_idx]:
                        los_r[c_idx] = kept_vs[0]
                        his_r[c_idx] = kept_vs[-1]
                        changed_any = True
                return True, changed_any

            def _is_ucbe_same_batch_prefix(r_a: FixedBudgetResult, r_b: FixedBudgetResult) -> bool:
                if r_a.paid_cells >= r_b.paid_cells:
                    return False
                if r_a.paid_waves == 1 and r_b.paid_waves == 1:
                    return True
                if r_a.paid_waves == 1 and r_b.paid_waves >= 2 and r_a.paid_cells <= r_b.max_executed_batch:
                    return True
                if r_a.paid_waves >= 2 and r_b.paid_waves >= r_a.paid_waves and r_a.max_executed_batch == r_b.max_executed_batch:
                    return True
                return False

            def _is_ucbe_wave_boundary_prefix(r_a: FixedBudgetResult, r_b: FixedBudgetResult) -> bool:
                if not _is_ucbe_same_batch_prefix(r_a, r_b):
                    return False
                if r_a.paid_cells < expected_M or r_b.paid_waves <= r_a.paid_waves:
                    return False
                return r_a.paid_cells == r_a.paid_waves * r_b.max_executed_batch

            def _ucbe_pair_t_constraint(
                c_hi: int,
                m1: float,
                n1: int,
                c_lo: int,
                m2: float,
                n2: int,
                t_lo: float,
                t_hi: float,
                need_pos_t: bool,
                tie_edges: List[Tuple[int, int]],
            ) -> Optional[Tuple[float, float, bool]]:
                """
                Binary64-sound feasibility check for arm `c_hi` (mean `m1`, pulls `n1`) beating or
                tie-winning over arm `c_lo` (mean `m2`, pulls `n2`) under UCB-E index
                `m_c + sqrt(a / n_c)` for some finite `a >= 0` (`t = sqrt(a) in [t_lo, t_hi]`).
                """
                if n1 == n2:
                    if m1 > m2:
                        if tr_curve is not None and tr_curve[c_hi] > tr_curve[c_lo]:
                            # Huge a >= 2^106 * n1 would saturate m1 + s == m2 + s and lose on tie_ranks.
                            cap_t = (2**54) * (m1 - m2) * math.sqrt(n1)
                            if cap_t < t_hi:
                                t_hi = cap_t
                    elif m1 == m2:
                        if tr_curve is not None:
                            if tr_curve[c_hi] > tr_curve[c_lo]:
                                return None
                        else:
                            tie_edges.append((c_hi, c_lo))
                    else:
                        # m1 < m2 with n1 == n2: ONLY possible if huge `a` saturates binary64 addition
                        # AND `c_hi` outranks `c_lo`!
                        if tr_curve is not None:
                            if tr_curve[c_hi] > tr_curve[c_lo]:
                                return None
                        else:
                            tie_edges.append((c_hi, c_lo))
                        req_t = (2**50) * (m2 - m1) * math.sqrt(n1)
                        if req_t > t_lo:
                            t_lo = req_t
                        need_pos_t = True
                elif n1 > n2:
                    # c_hi has MORE pulls => SMALLER exploration bonus than c_lo for every a > 0.
                    if m1 < m2:
                        if n1 < (1 << 50):
                            return None
                    elif m1 == m2:
                        # Only possible if a == 0 or tiny a vanishes in binary64, AND c_hi outranks c_lo!
                        if tr_curve is not None:
                            if tr_curve[c_hi] > tr_curve[c_lo]:
                                return None
                        else:
                            tie_edges.append((c_hi, c_lo))
                        if n1 < (1 << 50):
                            tiny_cap = max(2e-15 * m1 * math.sqrt(n2), 1e-160 * math.sqrt(n2))
                            if tiny_cap < t_hi:
                                t_hi = tiny_cap
                    else:
                        if n1 < (1 << 50):
                            gap_s = (1.0 / math.sqrt(n2)) - (1.0 / math.sqrt(n1))
                            if gap_s > 0.0:
                                cap_t = ((m1 - m2) / gap_s) * (1.0 + 1e-10) + 1e-12
                                if cap_t < t_hi:
                                    t_hi = cap_t
                else:
                    # n1 < n2: c_hi has FEWER pulls => LARGER exploration bonus than c_lo.
                    if m1 == m2:
                        if tr_curve is not None and tr_curve[c_hi] > tr_curve[c_lo]:
                            need_pos_t = True
                            if m1 > 0.0 and n2 < (1 << 50):
                                req_t = 1e-18 * m1 * math.sqrt(n1)
                                if req_t > t_lo:
                                    t_lo = req_t
                    elif m1 < m2:
                        need_pos_t = True
                        if n2 < (1 << 50):
                            gap_s = (1.0 / math.sqrt(n1)) - (1.0 / math.sqrt(n2))
                            if gap_s > 0.0:
                                req_t = max(0.0, ((m2 - m1) / gap_s) * (1.0 - 1e-10) - 1e-12)
                                if req_t > t_lo:
                                    t_lo = req_t
                if t_lo > t_hi or (need_pos_t and t_hi <= 0.0):
                    return None
                return t_lo, t_hi, need_pos_t

            def _ucbe_tie_dag_acyclic(extra_edges: Sequence[Tuple[int, int]]) -> bool:
                if not extra_edges:
                    return True
                adj_d: Dict[int, Set[int]] = {u: set(vs) for u, vs in tie_adj.items()}
                nodes_d: Set[int] = set(adj_d.keys())
                for vs in adj_d.values():
                    nodes_d.update(vs)
                for u, v in extra_edges:
                    if u == v:
                        return False
                    adj_d.setdefault(u, set()).add(v)
                    nodes_d.add(u)
                    nodes_d.add(v)
                indeg_d: Dict[int, int] = {u: 0 for u in nodes_d}
                for u, vs in adj_d.items():
                    for v in vs:
                        indeg_d[v] += 1
                q_d = collections.deque(u for u, d in indeg_d.items() if d == 0)
                vis_d = 0
                while q_d:
                    u = q_d.popleft()
                    vis_d += 1
                    for v in adj_d.get(u, ()):
                        indeg_d[v] -= 1
                        if indeg_d[v] == 0:
                            q_d.append(v)
                return vis_d == len(nodes_d)

            def _ucbe_wave_step_feasible(
                r_a: FixedBudgetResult,
                alloc_a: Tuple[int, ...],
                r_b: FixedBudgetResult,
                alloc_b: Tuple[int, ...],
                t_lo: float,
                t_hi: float,
                need_pos_t: bool,
                tie_edges: List[Tuple[int, int]],
            ) -> Optional[Tuple[float, float, bool]]:
                deltas = [alloc_b[c] - alloc_a[c] for c in range(expected_M)]
                if any(d < 0 for d in deltas):
                    return None
                sc_a = r_a.estimated_scores
                b_w = r_b.max_executed_batch
                rem_w = r_b.paid_cells - r_a.paid_cells
                if r_b.paid_waves == r_a.paid_waves + 1 and rem_w <= b_w:
                    sat_picked = [
                        c for c in range(expected_M)
                        if deltas[c] > 0 and expected_N is not None and alloc_b[c] == expected_N
                    ]
                    unsat_picked = [
                        c for c in range(expected_M)
                        if deltas[c] > 0 and (expected_N is None or alloc_b[c] < expected_N)
                    ]
                    unpicked_avail = [
                        c for c in range(expected_M)
                        if deltas[c] == 0 and (expected_N is None or alloc_a[c] < expected_N)
                    ]
                    if expected_N is not None and len(unsat_picked) > 1:
                        return None
                    new_edges: List[Tuple[int, int]] = []
                    cur_lo, cur_hi, cur_pos = t_lo, t_hi, need_pos_t
                    for c_hi in sat_picked + unsat_picked:
                        for c_lo in unpicked_avail:
                            res_tc = _ucbe_pair_t_constraint(
                                c_hi, sc_a[c_hi], alloc_a[c_hi],
                                c_lo, sc_a[c_lo], alloc_a[c_lo],
                                cur_lo, cur_hi, cur_pos, new_edges,
                            )
                            if res_tc is None:
                                return None
                            cur_lo, cur_hi, cur_pos = res_tc
                    for c_hi in sat_picked:
                        for c_lo in unsat_picked:
                            res_tc = _ucbe_pair_t_constraint(
                                c_hi, sc_a[c_hi], alloc_a[c_hi],
                                c_lo, sc_a[c_lo], alloc_a[c_lo],
                                cur_lo, cur_hi, cur_pos, new_edges,
                            )
                            if res_tc is None:
                                return None
                            cur_lo, cur_hi, cur_pos = res_tc
                    tie_edges.extend(new_edges)
                    return cur_lo, cur_hi, cur_pos
                # Multi-wave jump (`r_b.paid_waves > r_a.paid_waves + 1`): wave `r_a.paid_waves + 1` MUST
                # pick at least one first arm `c_first` receiving >= min(b_w, N - alloc_a[c_first], rem_w)
                # pulls that beats every other available arm at `(sc_a, alloc_a)`!
                avail_a = [c for c in range(expected_M) if expected_N is None or alloc_a[c] < expected_N]
                surviving_cands: List[Tuple[float, float, bool, List[Tuple[int, int]]]] = []
                for c_first in avail_a:
                    min_first_take = min(b_w, rem_w)
                    if expected_N is not None:
                        min_first_take = min(min_first_take, expected_N - alloc_a[c_first])
                    if deltas[c_first] < min_first_take or deltas[c_first] <= 0:
                        continue
                    c_edges: List[Tuple[int, int]] = []
                    c_lo, c_hi, c_pos = t_lo, t_hi, need_pos_t
                    ok_cf = True
                    for c_other in avail_a:
                        if c_other == c_first:
                            continue
                        res_tc = _ucbe_pair_t_constraint(
                            c_first, sc_a[c_first], alloc_a[c_first],
                            c_other, sc_a[c_other], alloc_a[c_other],
                            c_lo, c_hi, c_pos, c_edges,
                        )
                        if res_tc is None:
                            ok_cf = False
                            break
                        c_lo, c_hi, c_pos = res_tc
                    if ok_cf and _ucbe_tie_dag_acyclic(tie_edges + c_edges):
                        surviving_cands.append((c_lo, c_hi, c_pos, c_edges))
                if not surviving_cands:
                    return None
                if len(surviving_cands) == 1:
                    s_lo, s_hi, s_pos, s_edges = surviving_cands[0]
                    tie_edges.extend(s_edges)
                    return s_lo, s_hi, s_pos
                return (
                    min(x[0] for x in surviving_cands),
                    max(x[1] for x in surviving_cands),
                    all(x[2] for x in surviving_cands),
                )

            by_seed_runs: Dict[int, List[Tuple[int, FixedBudgetResult]]] = {}
            for req_b_i, _, grp_results in all_curve_points:
                for r_i in grp_results:
                    by_seed_runs.setdefault(r_i.seed, []).append((req_b_i, r_i))

            curve_t_lo_u = 0.0
            curve_t_hi_u = math.inf
            curve_need_pos_u = False
            curve_extra_ties_u: List[Tuple[int, int]] = []

            for seed_val, s_runs in by_seed_runs.items():
                if len(s_runs) < 2:
                    continue
                s_runs.sort(key=lambda item: (item[1].paid_cells, item[0]))
                n_sr = len(s_runs)
                run_los: List[List[int]] = []
                run_his: List[List[int]] = []
                run_doms: List[List[Optional[Tuple[int, ...]]]] = []
                for _, r_i in s_runs:
                    los_i, his_i = _ucbe_run_arm_bounds(r_i)
                    run_los.append(los_i)
                    run_his.append(his_i)
                    run_doms.append([None] * expected_M)

                if n_sr <= 64:
                    pair_indices = [(i_p, j_p) for i_p in range(n_sr) for j_p in range(i_p + 1, n_sr)]
                else:
                    pair_set: Set[Tuple[int, int]] = set()
                    for i_p in range(n_sr - 1):
                        pair_set.add((i_p, i_p + 1))
                        pair_set.add((0, i_p + 1))
                        pair_set.add((i_p, n_sr - 1))
                    pair_indices = sorted(pair_set)

                for _iter_fp in range(16):
                    any_tightened = False
                    # 1. Exact per-run prefix/suffix bitset domain tightening when slack is bounded:
                    for idx_r, (req_r, r_r) in enumerate(s_runs):
                        ok_bs, ch_bs = _tighten_run_domains_bitset(
                            r_r, run_los[idx_r], run_his[idx_r], run_doms[idx_r]
                        )
                        if not ok_bs:
                            raise ValueError(
                                f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                                f"no discrete arm pull allocation within prefix-constrained domains "
                                f"(lo={run_los[idx_r]}, hi={run_his[idx_r]}) sums to paid_cells={r_r.paid_cells}."
                            )
                        if ch_bs:
                            any_tightened = True

                    # 2. Pairwise prefix-compatibility tightening (exact discrete domains when available):
                    for i_p, j_p in pair_indices:
                        req_a, r_a = s_runs[i_p]
                        req_b, r_b = s_runs[j_p]
                        same_batch_pref = _is_ucbe_same_batch_prefix(r_a, r_b)
                        for c_idx in range(expected_M):
                            sc_a = r_a.estimated_scores[c_idx]
                            sc_b = r_b.estimated_scores[c_idx]
                            dom_a = run_doms[i_p][c_idx]
                            dom_b = run_doms[j_p][c_idx]
                            if dom_a is not None and dom_b is not None:
                                new_dom_a = tuple(
                                    va for va in dom_a
                                    if any(
                                        (not same_batch_pref or va <= vb)
                                        and _ucbe_pair_pulls_compatible(sc_a, va, sc_b, vb)
                                        for vb in dom_b
                                    )
                                )
                                if not new_dom_a:
                                    raise ValueError(
                                        f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                        f"budget={req_a} (paid_cells={r_a.paid_cells}, score={sc_a!r}, "
                                        f"domain={dom_a}) contradicts budget={req_b} "
                                        f"(paid_cells={r_b.paid_cells}, score={sc_b!r}, domain={dom_b})."
                                    )
                                if new_dom_a != dom_a:
                                    run_doms[i_p][c_idx] = new_dom_a
                                    run_los[i_p][c_idx] = new_dom_a[0]
                                    run_his[i_p][c_idx] = new_dom_a[-1]
                                    dom_a = new_dom_a
                                    any_tightened = True
                                new_dom_b = tuple(
                                    vb for vb in dom_b
                                    if any(
                                        (not same_batch_pref or va <= vb)
                                        and _ucbe_pair_pulls_compatible(sc_b, vb, sc_a, va)
                                        for va in dom_a
                                    )
                                )
                                if not new_dom_b:
                                    raise ValueError(
                                        f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                        f"budget={req_b} (paid_cells={r_b.paid_cells}, score={sc_b!r}, "
                                        f"domain={dom_b}) contradicts budget={req_a} "
                                        f"(paid_cells={r_a.paid_cells}, score={sc_a!r}, domain={dom_a})."
                                    )
                                if new_dom_b != dom_b:
                                    run_doms[j_p][c_idx] = new_dom_b
                                    run_los[j_p][c_idx] = new_dom_b[0]
                                    run_his[j_p][c_idx] = new_dom_b[-1]
                                    any_tightened = True
                                continue

                            lo_a, hi_a = run_los[i_p][c_idx], run_his[i_p][c_idx]
                            lo_b, hi_b = run_los[j_p][c_idx], run_his[j_p][c_idx]
                            if same_batch_pref:
                                if hi_a > hi_b:
                                    hi_a = hi_b
                                    if lo_a > hi_a:
                                        raise ValueError(
                                            f"Inconsistent same-seed UCB-E continuation on seed={seed_val}, arm={c_idx}: "
                                            f"budget={req_a} pull lower bound {lo_a} exceeds budget={req_b} upper bound {hi_b}."
                                        )
                                    run_his[i_p][c_idx] = hi_a
                                    any_tightened = True
                                if lo_b < lo_a:
                                    lo_b = lo_a
                                    if lo_b > hi_b:
                                        raise ValueError(
                                            f"Inconsistent same-seed UCB-E continuation on seed={seed_val}, arm={c_idx}: "
                                            f"budget={req_a} pull lower bound {lo_a} exceeds budget={req_b} upper bound {hi_b}."
                                        )
                                    run_los[j_p][c_idx] = lo_b
                                    any_tightened = True
                            if lo_a < 1 or lo_b < 1:
                                continue
                            res_a = _tighten_ucbe_arm_against_peer(sc_a, lo_a, hi_a, sc_b, lo_b, hi_b)
                            if res_a is None:
                                raise ValueError(
                                    f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                    f"budget={req_a} (paid_cells={r_a.paid_cells}, score={sc_a!r}, "
                                    f"pulls in [{lo_a}, {hi_a}]) contradicts budget={req_b} "
                                    f"(paid_cells={r_b.paid_cells}, score={sc_b!r}, pulls in [{lo_b}, {hi_b}])."
                                )
                            if res_a != (lo_a, hi_a):
                                run_los[i_p][c_idx], run_his[i_p][c_idx] = res_a
                                lo_a, hi_a = res_a
                                if dom_a is not None:
                                    clipped_a = tuple(v for v in dom_a if lo_a <= v <= hi_a)
                                    if not clipped_a:
                                        raise ValueError(
                                            f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                            f"budget={req_a} discrete pull domain emptied against budget={req_b}."
                                        )
                                    run_doms[i_p][c_idx] = clipped_a
                                    run_los[i_p][c_idx], run_his[i_p][c_idx] = clipped_a[0], clipped_a[-1]
                                    lo_a, hi_a = clipped_a[0], clipped_a[-1]
                                any_tightened = True
                            res_b = _tighten_ucbe_arm_against_peer(sc_b, lo_b, hi_b, sc_a, lo_a, hi_a)
                            if res_b is None:
                                raise ValueError(
                                    f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                    f"budget={req_b} (paid_cells={r_b.paid_cells}, score={sc_b!r}, "
                                    f"pulls in [{lo_b}, {hi_b}]) contradicts budget={req_a} "
                                    f"(paid_cells={r_a.paid_cells}, score={sc_a!r}, pulls in [{lo_a}, {hi_a}])."
                                )
                            if res_b != (lo_b, hi_b):
                                run_los[j_p][c_idx], run_his[j_p][c_idx] = res_b
                                if dom_b is not None:
                                    clipped_b = tuple(v for v in dom_b if res_b[0] <= v <= res_b[1])
                                    if not clipped_b:
                                        raise ValueError(
                                            f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}, arm={c_idx}: "
                                            f"budget={req_b} discrete pull domain emptied against budget={req_a}."
                                        )
                                    run_doms[j_p][c_idx] = clipped_b
                                    run_los[j_p][c_idx], run_his[j_p][c_idx] = clipped_b[0], clipped_b[-1]
                                any_tightened = True

                    # 3. Propagate per-run total paid_cells conservation + score-modulus snapping:
                    for idx_r, (req_r, r_r) in enumerate(s_runs):
                        los_r = run_los[idx_r]
                        his_r = run_his[idx_r]
                        doms_r = run_doms[idx_r]
                        s_lo = sum(los_r)
                        s_hi = sum(his_r)
                        if s_lo > r_r.paid_cells or s_hi < r_r.paid_cells or any(los_r[c] > his_r[c] for c in range(expected_M)):
                            raise ValueError(
                                f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                                f"prefix-constrained arm pull bounds (lo={los_r}, hi={his_r}) cannot sum to "
                                f"paid_cells={r_r.paid_cells}."
                            )
                        for c_idx in range(expected_M):
                            hc = min(his_r[c_idx], r_r.paid_cells - (s_lo - los_r[c_idx]))
                            lc = max(los_r[c_idx], r_r.paid_cells - (s_hi - his_r[c_idx]))
                            snapped = _snap_interval_by_score(r_r.estimated_scores[c_idx], lc, hc)
                            if snapped is None:
                                raise ValueError(
                                    f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                                    f"arm {c_idx} tightened pull interval [{lc}, {hc}] is empty."
                                )
                            lc, hc = snapped
                            if doms_r[c_idx] is not None:
                                clipped = tuple(v for v in doms_r[c_idx] if lc <= v <= hc)
                                if not clipped:
                                    raise ValueError(
                                        f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                                        f"arm {c_idx} discrete domain emptied after paid_cells conservation."
                                    )
                                if clipped != doms_r[c_idx]:
                                    doms_r[c_idx] = clipped
                                    any_tightened = True
                                lc, hc = clipped[0], clipped[-1]
                            if hc < his_r[c_idx]:
                                his_r[c_idx] = hc
                                any_tightened = True
                            if lc > los_r[c_idx]:
                                los_r[c_idx] = lc
                                any_tightened = True
                    if not any_tightened:
                        break

                # Step A wave-boundary strict-dominance guard (O(M^2), applies even to large non-compact runs):
                for i_p, j_p in pair_indices:
                    req_a, r_a = s_runs[i_p]
                    req_b, r_b = s_runs[j_p]
                    if not _is_ucbe_wave_boundary_prefix(r_a, r_b):
                        continue
                    cands_first = [c for c in range(expected_M) if run_his[j_p][c] > run_los[i_p][c]]
                    if not cands_first:
                        raise ValueError(
                            f"Inconsistent same-seed UCB-E acquisition prefix on seed={seed_val}: "
                            f"budget={req_a} -> budget={req_b} leaves no arm with feasible positive pull delta."
                        )
                    if expected_N is not None:
                        avail_def = [c for c in range(expected_M) if run_his[i_p][c] < expected_N]
                        any_undom = False
                        for c_cand in cands_first:
                            dom_by_avail = False
                            for c_oth in avail_def:
                                if c_oth == c_cand:
                                    continue
                                if (
                                    r_a.estimated_scores[c_cand] < r_a.estimated_scores[c_oth]
                                    and run_los[i_p][c_cand] > run_his[i_p][c_oth]
                                    and run_his[i_p][c_cand] < (1 << 50)
                                ):
                                    dom_by_avail = True
                                    break
                            if not dom_by_avail:
                                any_undom = True
                                break
                        if not any_undom:
                            raise ValueError(
                                f"Inconsistent same-seed UCB-E acquisition prefix on seed={seed_val}: "
                                f"at budget={req_a} -> budget={req_b}, every arm with positive pull delta "
                                f"({cands_first}) is strictly dominated under every finite ucb_a >= 0."
                            )

                # Universal same-seed `paid_tasks` & pre-round-1 score prefix consistency across budgets:
                # Whenever `r_a` opens a subset of `r_b`'s cells (`paid_cells_a <= M` and `paid_cells_b >= paid_cells_a`),
                # OR more generally via `paid_tasks(A) - paid_tasks(B) <= sum_c max(0, n_A[c] - n_B[c])`!
                for i_p, j_p in pair_indices:
                    req_a, r_a = s_runs[i_p]
                    req_b, r_b = s_runs[j_p]
                    if r_a.paid_cells < expected_M and r_b.paid_cells > r_a.paid_cells:
                        # Any arm with score == 1.0 in pre-round-1 `r_a` was pulled once with outcome 1;
                        # under the same seed & oracle, `r_b` pulls a superset of those round-1 arms,
                        # so that arm can NEVER drop to 0.0 (and MUST remain 1.0 while paid_cells_b <= M)!
                        for c_pre in range(expected_M):
                            sa_pre = float(r_a.estimated_scores[c_pre])
                            sb_pre = float(r_b.estimated_scores[c_pre])
                            if sa_pre == 1.0:
                                if sb_pre == 0.0 or (r_b.paid_cells <= expected_M and sb_pre != 1.0):
                                    raise ValueError(
                                        f"Inconsistent same-seed UCB-E pre-round-1 curve scores on seed={seed_val}: "
                                        f"budget={req_a} (paid_cells={r_a.paid_cells}, arm {c_pre} score=1.0) "
                                        f"cannot regress to score={sb_pre} at budget={req_b} (paid_cells={r_b.paid_cells})."
                                    )
                        if r_b.paid_cells <= expected_M:
                            n_newly_one = sum(
                                1 for c_pre in range(expected_M)
                                if float(r_a.estimated_scores[c_pre]) == 0.0 and float(r_b.estimated_scores[c_pre]) == 1.0
                            )
                            if n_newly_one > r_b.paid_cells - r_a.paid_cells:
                                raise ValueError(
                                    f"Inconsistent same-seed UCB-E pre-round-1 curve scores on seed={seed_val}: "
                                    f"budget={req_a} -> budget={req_b} flipped {n_newly_one} arms from 0.0 to 1.0 "
                                    f"with only {r_b.paid_cells - r_a.paid_cells} extra cell(s)."
                                )
                    if r_a.paid_cells <= expected_M and r_b.paid_cells >= r_a.paid_cells:
                        if r_b.paid_tasks < r_a.paid_tasks or r_b.paid_tasks > r_a.paid_tasks + (r_b.paid_cells - r_a.paid_cells):
                            raise ValueError(
                                f"Inconsistent same-seed UCB-E curve paid_tasks on seed={seed_val}: "
                                f"budget={req_a} (paid_cells={r_a.paid_cells}, paid_tasks={r_a.paid_tasks}) "
                                f"is a cell subset of budget={req_b} (paid_cells={r_b.paid_cells}, paid_tasks={r_b.paid_tasks})."
                            )
                    max_drop_ab = sum(max(0, run_his[i_p][c] - run_los[j_p][c]) for c in range(expected_M))
                    max_drop_ba = sum(max(0, run_his[j_p][c] - run_los[i_p][c]) for c in range(expected_M))
                    if r_a.paid_tasks - r_b.paid_tasks > max_drop_ab or r_b.paid_tasks - r_a.paid_tasks > max_drop_ba:
                        raise ValueError(
                            f"Inconsistent same-seed UCB-E curve paid_tasks on seed={seed_val}: "
                            f"budget={req_a} (paid_tasks={r_a.paid_tasks}) vs budget={req_b} (paid_tasks={r_b.paid_tasks}) "
                            f"exceeds maximum possible distinct-cell difference (ab<={max_drop_ab}, ba<={max_drop_ba})."
                        )

                # Jointly verify EVERY run's wave allocation against its prefix-tightened pull bounds!
                for idx_r, (req_r, r_r) in enumerate(s_runs):
                    if r_r.paid_cells >= expected_M and not _ucbe_scores_jointly_feasible(
                        r_r.estimated_scores,
                        r_r.paid_cells,
                        r_r.paid_tasks,
                        r_r.paid_waves,
                        r_r.max_executed_batch,
                        expected_N,
                        per_arm_min_pulls=run_los[idx_r],
                        per_arm_max_pulls=run_his[idx_r],
                    ):
                        raise ValueError(
                            f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                            f"no reachable UCB-E wave allocation realizes scores {r_r.estimated_scores!r} within "
                            f"prefix-tightened arm pull bounds (lo={run_los[idx_r]}, hi={run_his[idx_r]})."
                        )

                # Step B: Exact joint multi-run witness verification over ALL runs in the same-seed
                # group that admit a compact discrete allocation set (no artificial `n_sr <= 32` cliff,
                # so padding an impossible core with 30+ extra budgets can NEVER disable joint verification!).
                max_allocs_per_run = 256
                compact_run_indices: List[int] = []
                per_run_allocs_by_idx: Dict[int, List[Tuple[int, ...]]] = {}
                max_need_stepb = [
                    max((run_his[idx_r][c_i] for idx_r in range(len(s_runs))), default=0)
                    for c_i in range(expected_M)
                ]
                seed_draws_stepb: Optional[Tuple[Tuple[int, ...], ...]] = (
                    _build_seed_draws_by_col(expected_N, expected_M, seed_val, max_need_stepb)
                    if (
                        expected_N is not None
                        and seed_val is not None
                        and sum(max_need_stepb) <= 250_000
                    )
                    else None
                )
                for idx_r, (req_r, r_r) in enumerate(s_runs):
                    if any(d is None for d in run_doms[idx_r]):
                        continue
                    doms_r_exact = [d for d in run_doms[idx_r] if d is not None]
                    suf_min = [0] * (expected_M + 1)
                    suf_max = [0] * (expected_M + 1)
                    for c_idx in range(expected_M - 1, -1, -1):
                        suf_min[c_idx] = suf_min[c_idx + 1] + doms_r_exact[c_idx][0]
                        suf_max[c_idx] = suf_max[c_idx + 1] + doms_r_exact[c_idx][-1]
                    reach_states: Optional[Set[Tuple[int, ...]]] = None
                    if (
                        expected_N is not None
                        and r_r.paid_cells >= expected_M
                        and r_r.max_executed_batch > 1
                        and expected_M <= 512
                        and r_r.paid_waves <= 2048
                    ):
                        reach_states = _ucbe_reachable_states_bounded(
                            expected_M, expected_N, r_r.paid_cells, r_r.max_executed_batch, max_states=4096
                        )
                    allocs_r: List[Tuple[int, ...]] = []
                    cur_a = [0] * expected_M
                    overflowed_r = False
                    # Iterative explicit-stack DFS (immune to Python recursion depth at M >= 1000!):
                    enum_stack: List[Tuple[int, int, int]] = [(0, r_r.paid_cells, 0)]
                    while enum_stack and not overflowed_r:
                        c_i, rem_sum, v_idx = enum_stack[-1]
                        if c_i == expected_M:
                            enum_stack.pop()
                            if rem_sum == 0:
                                tup = tuple(cur_a)
                                if max(tup) <= r_r.paid_tasks and (
                                    reach_states is None or tuple(sorted(tup)) in reach_states
                                ):
                                    if seed_draws_stepb is not None:
                                        occ_set: Set[int] = set()
                                        for _c_o, _n_o in enumerate(tup):
                                            if _n_o > 0:
                                                occ_set.update(seed_draws_stepb[_c_o][:_n_o])
                                        if len(occ_set) != r_r.paid_tasks:
                                            continue
                                    allocs_r.append(tup)
                                    if len(allocs_r) > max_allocs_per_run:
                                        overflowed_r = True
                            continue
                        dom_c = doms_r_exact[c_i]
                        if v_idx >= len(dom_c):
                            enum_stack.pop()
                            continue
                        enum_stack[-1] = (c_i, rem_sum, v_idx + 1)
                        v = dom_c[v_idx]
                        rem_next = rem_sum - v
                        if rem_next < suf_min[c_i + 1]:
                            enum_stack.pop()
                            continue
                        if rem_next > suf_max[c_i + 1]:
                            continue
                        cur_a[c_i] = v
                        enum_stack.append((c_i + 1, rem_next, 0))
                    if not allocs_r:
                        raise ValueError(
                            f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val} at budget={req_r}: "
                            f"zero reachable arm pull allocations survive prefix-tightened domains."
                        )
                    if not overflowed_r:
                        compact_run_indices.append(idx_r)
                        per_run_allocs_by_idx[idx_r] = allocs_r

                if len(compact_run_indices) >= 2:
                    def _arm_prefix_realizable(obs_list: List[Tuple[int, int, int]]) -> bool:
                        if len(obs_list) <= 1:
                            return True
                        pts = sorted(obs_list, key=lambda x: x[0])
                        prev_n, lo_k, hi_k = pts[0]
                        for nv, kl, kh in pts[1:]:
                            dn = nv - prev_n
                            lo_k = max(kl, lo_k)
                            hi_k = min(kh, hi_k + dn)
                            if lo_k > hi_k:
                                return False
                            prev_n = nv
                        return True

                    # Try 3 complementary search orderings (singletons + ascending budget,
                    # singletons + descending budget, and smallest-domain-first) so padding
                    # an infeasible core at either end can never starve the DFS node budget!
                    cand_orders = [
                        sorted(
                            compact_run_indices,
                            key=lambda idx: (0 if len(per_run_allocs_by_idx[idx]) == 1 else 1, s_runs[idx][1].paid_cells, len(per_run_allocs_by_idx[idx])),
                        ),
                        sorted(
                            compact_run_indices,
                            key=lambda idx: (0 if len(per_run_allocs_by_idx[idx]) == 1 else 1, -s_runs[idx][1].paid_cells, len(per_run_allocs_by_idx[idx])),
                        ),
                        sorted(
                            compact_run_indices,
                            key=lambda idx: (len(per_run_allocs_by_idx[idx]), s_runs[idx][1].paid_cells),
                        ),
                    ]
                    seen_orders: Set[Tuple[int, ...]] = set()
                    n_compact = len(compact_run_indices)
                    for order_r in cand_orders:
                        ord_key = tuple(order_r)
                        if ord_key in seen_orders:
                            continue
                        seen_orders.add(ord_key)
                        arm_obs: List[List[Tuple[int, int, int]]] = [[] for _ in range(expected_M)]
                        chosen_allocs: List[Tuple[int, Tuple[int, ...]]] = []
                        chosen_by_idx: Dict[int, Tuple[int, ...]] = {}
                        dfs_nodes = 0
                        dfs_budget_hit = False

                        def _witness_acq_feasible() -> bool:
                            c_idxs = sorted(chosen_by_idx.keys(), key=lambda i: (s_runs[i][1].paid_cells, s_runs[i][0]))
                            t_lo_w = curve_t_lo_u
                            t_hi_w = curve_t_hi_u
                            need_pos_w = curve_need_pos_u
                            extra_tie_w: List[Tuple[int, int]] = list(curve_extra_ties_u)
                            n_ci = len(c_idxs)
                            for a_pos in range(n_ci):
                                idx_a = c_idxs[a_pos]
                                r_a_w = s_runs[idx_a][1]
                                alloc_a_w = chosen_by_idx[idx_a]
                                for b_pos in range(a_pos + 1, n_ci):
                                    idx_b = c_idxs[b_pos]
                                    r_b_w = s_runs[idx_b][1]
                                    if not _is_ucbe_wave_boundary_prefix(r_a_w, r_b_w):
                                        continue
                                    alloc_b_w = chosen_by_idx[idx_b]
                                    res_ws = _ucbe_wave_step_feasible(
                                        r_a_w, alloc_a_w, r_b_w, alloc_b_w,
                                        t_lo_w, t_hi_w, need_pos_w, extra_tie_w,
                                    )
                                    if res_ws is None:
                                        return False
                                    t_lo_w, t_hi_w, need_pos_w = res_ws
                            return _ucbe_tie_dag_acyclic(extra_tie_w)

                        def _find_joint_witness(pos_o: int) -> bool:
                            nonlocal dfs_nodes, dfs_budget_hit
                            if pos_o == n_compact:
                                return _witness_acq_feasible()
                            idx_r = order_r[pos_o]
                            r_cur_w = s_runs[idx_r][1]
                            sc_r = r_cur_w.estimated_scores
                            pt_r = r_cur_w.paid_tasks
                            for alloc in per_run_allocs_by_idx[idx_r]:
                                dfs_nodes += 1
                                if dfs_nodes > 50_000:
                                    dfs_budget_hit = True
                                    return True
                                ok_tasks = True
                                for prev_idx, prev_alloc in chosen_by_idx.items():
                                    r_prev_w = s_runs[prev_idx][1]
                                    if _is_ucbe_same_batch_prefix(r_prev_w, r_cur_w):
                                        if any(pa > ca for pa, ca in zip(prev_alloc, alloc)):
                                            ok_tasks = False
                                            break
                                    elif _is_ucbe_same_batch_prefix(r_cur_w, r_prev_w):
                                        if any(ca > pa for ca, pa in zip(alloc, prev_alloc)):
                                            ok_tasks = False
                                            break
                                if not ok_tasks:
                                    continue
                                for prev_pt, prev_alloc in chosen_allocs:
                                    if prev_pt > pt_r:
                                        if prev_pt - pt_r > sum(max(0, pa - ca) for pa, ca in zip(prev_alloc, alloc)):
                                            ok_tasks = False
                                            break
                                    elif pt_r > prev_pt:
                                        if pt_r - prev_pt > sum(max(0, ca - pa) for pa, ca in zip(prev_alloc, alloc)):
                                            ok_tasks = False
                                            break
                                if ok_tasks and len(chosen_allocs) >= 2:
                                    # Universal seed-independent submodular lattice bound on task-union
                                    # cardinalities: for every pair (x, y) of pull allocations,
                                    # |T(join(x,y))| + |T(meet(x,y))| <= |T(x)| + |T(y)|!
                                    all_pts = chosen_allocs + [(pt_r, alloc)]
                                    n_ap = len(all_pts)
                                    for ix in range(n_ap):
                                        pt_x, ax = all_pts[ix]
                                        for iy in range(ix + 1, n_ap):
                                            pt_y, ay = all_pts[iy]
                                            best_join_lb = pt_x if pt_x >= pt_y else pt_y
                                            best_meet_lb = 0
                                            for pt_u, au in all_pts:
                                                ex_j = 0
                                                ex_m = 0
                                                for uc, xc, yc in zip(au, ax, ay):
                                                    j_c = xc if xc >= yc else yc
                                                    m_c = xc if xc <= yc else yc
                                                    if uc > j_c:
                                                        ex_j += uc - j_c
                                                    if uc > m_c:
                                                        ex_m += uc - m_c
                                                lb_j = pt_u - ex_j
                                                lb_m = pt_u - ex_m
                                                if lb_j > best_join_lb:
                                                    best_join_lb = lb_j
                                                if lb_m > best_meet_lb:
                                                    best_meet_lb = lb_m
                                            if best_join_lb + best_meet_lb > pt_x + pt_y:
                                                ok_tasks = False
                                                break
                                        if not ok_tasks:
                                            break
                                if not ok_tasks:
                                    continue
                                pushed: List[int] = []
                                ok_all = True
                                for c_idx in range(expected_M):
                                    nv = alloc[c_idx]
                                    if nv == 0:
                                        continue
                                    kl, kh = _ucbe_k_bounds_at_n(sc_r[c_idx], nv)
                                    arm_obs[c_idx].append((nv, kl, kh))
                                    pushed.append(c_idx)
                                    if not _arm_prefix_realizable(arm_obs[c_idx]):
                                        ok_all = False
                                        break
                                if ok_all:
                                    chosen_allocs.append((pt_r, alloc))
                                    chosen_by_idx[idx_r] = alloc
                                    if _find_joint_witness(pos_o + 1):
                                        return True
                                    chosen_allocs.pop()
                                    del chosen_by_idx[idx_r]
                                for c_idx in pushed:
                                    arm_obs[c_idx].pop()
                            return False

                        found_or_capped = _find_joint_witness(0)
                        if not found_or_capped and not dfs_budget_hit:
                            raise ValueError(
                                f"Inconsistent same-seed UCB-E curve prefix on seed={seed_val}: "
                                f"no joint per-run pull allocation across budgets {[s_runs[i][0] for i in compact_run_indices]} "
                                f"simultaneously admits a monotone binary outcome prefix and valid UCB-E acquisition rule."
                            )
                        if found_or_capped and not dfs_budget_hit:
                            # Fold unconditional singleton-pair UCB-E `sqrt(a)` bounds into the curve-wide
                            # shared `ucb_a` interval so conflicting exploration scales across seeds are caught!
                            sing_idxs = sorted(
                                (i for i in compact_run_indices if len(per_run_allocs_by_idx[i]) == 1),
                                key=lambda i: (s_runs[i][1].paid_cells, s_runs[i][0]),
                            )
                            for a_sp in range(len(sing_idxs)):
                                idx_sa = sing_idxs[a_sp]
                                r_sa = s_runs[idx_sa][1]
                                al_sa = per_run_allocs_by_idx[idx_sa][0]
                                for b_sp in range(a_sp + 1, len(sing_idxs)):
                                    idx_sb = sing_idxs[b_sp]
                                    r_sb = s_runs[idx_sb][1]
                                    if not _is_ucbe_wave_boundary_prefix(r_sa, r_sb):
                                        continue
                                    al_sb = per_run_allocs_by_idx[idx_sb][0]
                                    res_sp = _ucbe_wave_step_feasible(
                                        r_sa, al_sa, r_sb, al_sb,
                                        curve_t_lo_u, curve_t_hi_u, curve_need_pos_u, curve_extra_ties_u,
                                    )
                                    if res_sp is None or not _ucbe_tie_dag_acyclic(curve_extra_ties_u):
                                        raise ValueError(
                                            f"Inconsistent cross-seed UCB-E acquisition rule on seed={seed_val}: "
                                            f"no single finite ucb_a >= 0 and fixed tie_ranks explain all seeds on the curve."
                                        )
                                    curve_t_lo_u, curve_t_hi_u, curve_need_pos_u = res_sp
                            break

        # Same-seed Wave-2 & single-wave deterministic acquisition-prefix consistency (UCB-E & PULSE-ext):
        # 1. Wave-2 after exact Round 1 (`M % B == 0`, `paid_waves == M // B + 1`, `1 <= rem_b <= min(B, N-1)`):
        #    every arm has `n_pulls == 1` and binary score `sc_a[c] in {0.0, 1.0}`, so ALL `rem_b` pulls of
        #    that wave go to ONE single arm `c*`:
        #      - If `sc_a` is all-equal (all 0.0 or all 1.0): `sc_a[c] + sqrt(alpha)` is bit-for-bit identical
        #        for EVERY finite `alpha >= 0`, so `c* == r_a.winner` unconditionally.
        #      - If `sc_a` has both 0.0 and 1.0: `c* == r_a.winner` for normal `alpha`, or `c* == rank0` if
        #        huge `alpha >= 2^106` saturates binary64 addition (`0.0 + sqrt(alpha) == 1.0 + sqrt(alpha)`);
        #        in ALL cases at most one arm changes, and if `tr_curve` is given, `c* in {r_a.winner, rank0}`.
        # 2. Single-wave spillover (`paid_waves == 1`, `1 <= rem_b < M`):
        #    the round-robin over `unpulled` sorted by `tr_snap` pulls ONLY the first `rem_b` arms a 2nd time.
        if expected_method in ("UCB-E", "PULSE-ext") and (expected_N is None or expected_N >= 2):
            by_seed_acq: Dict[int, List[Tuple[int, FixedBudgetResult]]] = {}
            for req_b_aq, _, grp_aq in all_curve_points:
                for r_aq in grp_aq:
                    if r_aq.seed is not None:
                        by_seed_acq.setdefault(r_aq.seed, []).append((req_b_aq, r_aq))
            ranked_arms_explicit: Optional[Tuple[int, ...]] = (
                tuple(sorted(range(expected_M), key=lambda c: tr_curve[c])) if tr_curve is not None else None
            )
            rank0_explicit: Optional[int] = ranked_arms_explicit[0] if ranked_arms_explicit is not None else None
            for seed_aq, runs_aq in by_seed_acq.items():
                r_m_list = [(rb, r) for rb, r in runs_aq if r.paid_cells == expected_M]
                if not r_m_list:
                    continue
                req_a_aq, r_a_aq = r_m_list[0]
                sc_a_aq = tuple(float(x) for x in r_a_aq.estimated_scores)
                all_equal_a = len(set(sc_a_aq)) == 1
                for req_b_aq, r_b_aq in runs_aq:
                    if r_b_aq.paid_cells <= expected_M:
                        continue
                    rem_b_aq = r_b_aq.paid_cells - expected_M
                    sc_b_aq = tuple(float(x) for x in r_b_aq.estimated_scores)
                    changed_aq = [c_aq for c_aq in range(expected_M) if sc_b_aq[c_aq] != sc_a_aq[c_aq]]
                    max_no_spill_aq = (
                        (expected_N - 1) if expected_N is not None else max(1, r_b_aq.paid_tasks - 1)
                    )
                    if (
                        expected_M % r_b_aq.max_executed_batch == 0
                        and r_b_aq.paid_waves == (expected_M // r_b_aq.max_executed_batch) + 1
                        and rem_b_aq <= r_b_aq.max_executed_batch
                        and rem_b_aq <= max_no_spill_aq
                    ):
                        if len(changed_aq) > 1:
                            raise ValueError(
                                f"Inconsistent same-seed {expected_method} acquisition prefix on seed={seed_aq}: "
                                f"after budget={req_a_aq} scores {sc_a_aq!r}, all {rem_b_aq} pull(s) of wave "
                                f"{r_b_aq.paid_waves} at budget={req_b_aq} go to a single arm, so arms {changed_aq} cannot all change."
                            )
                        if len(changed_aq) == 1:
                            c_ch = changed_aq[0]
                            if all_equal_a:
                                if c_ch != r_a_aq.winner:
                                    raise ValueError(
                                        f"Inconsistent same-seed {expected_method} acquisition prefix on seed={seed_aq}: "
                                        f"after budget={req_a_aq} equal scores {sc_a_aq!r} (winner={r_a_aq.winner}), "
                                        f"the next {rem_b_aq} pull(s) at budget={req_b_aq} are deterministically forced "
                                        f"onto arm {r_a_aq.winner}, so arm {c_ch} cannot change from {sc_a_aq[c_ch]!r} to {sc_b_aq[c_ch]!r}."
                                    )
                            elif rank0_explicit is not None:
                                allowed_w2 = {r_a_aq.winner, rank0_explicit}
                                if c_ch not in allowed_w2:
                                    raise ValueError(
                                        f"Inconsistent same-seed {expected_method} acquisition prefix on seed={seed_aq}: "
                                        f"after budget={req_a_aq} scores {sc_a_aq!r} (winner={r_a_aq.winner}), "
                                        f"wave-{r_b_aq.paid_waves} arm at budget={req_b_aq} must be in {sorted(allowed_w2)}, "
                                        f"so arm {c_ch} cannot change from {sc_a_aq[c_ch]!r} to {sc_b_aq[c_ch]!r}."
                                    )
                            elif sc_a_aq[c_ch] == 1.0 and c_ch != r_a_aq.winner:
                                raise ValueError(
                                    f"Inconsistent same-seed {expected_method} acquisition prefix on seed={seed_aq}: "
                                    f"after budget={req_a_aq} scores {sc_a_aq!r} (winner={r_a_aq.winner}), "
                                    f"arm {c_ch} (score 1.0) is strictly outranked by winner {r_a_aq.winner} and cannot "
                                    f"receive wave-{r_b_aq.paid_waves} pulls at budget={req_b_aq}."
                                )
                    elif r_b_aq.paid_waves == 1 and rem_b_aq < expected_M:
                        allowed_rr: Optional[Set[int]] = None
                        if ranked_arms_explicit is not None:
                            allowed_rr = set(ranked_arms_explicit[:rem_b_aq])
                        elif rem_b_aq == 1 and all_equal_a:
                            allowed_rr = {r_a_aq.winner}
                        if allowed_rr is not None:
                            for c_aq in changed_aq:
                                if c_aq not in allowed_rr:
                                    raise ValueError(
                                        f"Inconsistent same-seed {expected_method} single-wave round-robin prefix on seed={seed_aq}: "
                                        f"at budget={req_b_aq} (rem={rem_b_aq}), only arms {sorted(allowed_rr)} receive a 2nd pull, "
                                        f"so arm {c_aq} cannot change from {sc_a_aq[c_aq]!r} to {sc_b_aq[c_aq]!r}."
                                    )

        # Same-seed PULSE-ext post-round-1 wave-boundary acquisition consistency:
        # At any wave boundary `r_a` (`paid_cells == M + 1` with unique non-binary pull-2 arm `c2`,
        # pinning `n_a`), the next single-cell wave `r_b` (`paid_waves == r_a.paid_waves + 1`, `rem == 1`)
        # chooses `best_arm = argmax_c (est_c + sqrt(ucb_alpha / n_c), -tr[c])`, so a strictly dominated
        # arm (`n_pick > n_oth` and `sc_a[pick] < sc_a[oth]`) can NEVER receive that pull for any finite alpha >= 0!
        if expected_method == "PULSE-ext" and expected_N is not None and expected_N >= 2:
            census_k_hi_p: Optional[List[int]] = None
            census_k_lo_p: Optional[List[int]] = None
            if census_scores is not None and expected_N <= (1 << 53):
                census_k_lo_p = [int(round(c_s * expected_N)) for c_s in census_scores]
                census_k_hi_p = list(census_k_lo_p)
            for seed_pq, runs_pq in by_seed_acq.items():
                runs_pq_s = sorted(runs_pq, key=lambda item: (item[1].paid_cells, item[0]))
                for idx_pa, (req_pa, r_pa) in enumerate(runs_pq_s):
                    if r_pa.paid_cells != expected_M + 1:
                        continue
                    sc_pa = tuple(float(x) for x in r_pa.estimated_scores)
                    non_bin_pa = [c for c in range(expected_M) if sc_pa[c] not in (0.0, 1.0)]
                    if len(non_bin_pa) != 1:
                        continue
                    c2_pa = non_bin_pa[0]
                    n_pa = [2 if c == c2_pa else 1 for c in range(expected_M)]
                    for req_pb, r_pb in runs_pq_s[idx_pa + 1 :]:
                        if r_pb.paid_cells != r_pa.paid_cells + 1 or r_pb.paid_waves != r_pa.paid_waves + 1:
                            continue
                        b_pb = r_pb.max_executed_batch
                        if r_pa.paid_cells != r_pa.paid_waves * b_pb:
                            continue
                        if r_pa.paid_waves >= 2 and r_pa.max_executed_batch != b_pb:
                            continue
                        sc_pb = tuple(float(x) for x in r_pb.estimated_scores)
                        changed_pb = [c for c in range(expected_M) if sc_pb[c] != sc_pa[c]]
                        if len(changed_pb) > 1:
                            raise ValueError(
                                f"Inconsistent same-seed PULSE-ext acquisition prefix on seed={seed_pq}: "
                                f"budget={req_pa} -> budget={req_pb} changed {len(changed_pb)} arms with 1 extra cell."
                            )
                        avail_pa = [c for c in range(expected_M) if n_pa[c] < expected_N]
                        if len(changed_pb) == 1:
                            cand_pb = [changed_pb[0]] if changed_pb[0] in avail_pa else []
                        else:
                            cand_pb = []
                            for c_p in avail_pa:
                                # Draw 2 of PULSE-ext ALWAYS uses beta_2 == 0 (`_RunningBetaTracker.n == 1 < 2`),
                                # so an arm at n=1 with score 1.0 (or 0.0) and only one 1 (or one 0) in census
                                # CANNOT remain at 1.0 (or 0.0) after receiving pull 2!
                                if n_pa[c_p] == 1 and census_k_hi_p is not None and census_k_lo_p is not None:
                                    if sc_pa[c_p] == 1.0 and census_k_hi_p[c_p] <= 1:
                                        continue
                                    if sc_pa[c_p] == 0.0 and census_k_lo_p[c_p] >= expected_N - 1:
                                        continue
                                cand_pb.append(c_p)
                        any_valid_pb = False
                        for c_pick in cand_pb:
                            dominated = False
                            for c_oth in avail_pa:
                                if c_oth == c_pick:
                                    continue
                                if n_pa[c_pick] > n_pa[c_oth] and sc_pa[c_pick] < sc_pa[c_oth]:
                                    dominated = True
                                    break
                                if n_pa[c_pick] == n_pa[c_oth] and sc_pa[c_pick] == sc_pa[c_oth]:
                                    if tr_curve is not None and tr_curve[c_pick] > tr_curve[c_oth]:
                                        dominated = True
                                        break
                            if not dominated:
                                any_valid_pb = True
                                break
                        if not any_valid_pb:
                            raise ValueError(
                                f"Inconsistent same-seed PULSE-ext acquisition prefix on seed={seed_pq}: "
                                f"at budget={req_pa} (scores={sc_pa!r}, pulls={n_pa}) -> budget={req_pb} "
                                f"(scores={sc_pb!r}), every feasible recipient arm {cand_pb} is strictly dominated."
                            )

        # Cross-seed common-matrix cell consistency across ALL budgets and seeds:
        # `evaluate_fixed_budget_curve` evaluates ONE fixed deterministic binary matrix `S* in {0, 1}^{N x M}`
        # across all `(budget, seed)` runs. Whenever two runs on the same or DIFFERENT seeds deterministically
        # reveal the exact binary outcome of the same coordinate `(task_idx, col)` (e.g., identical first-draw
        # coordinates under different seeds at `paid_cells == M`, unanimous `0.0`/`1.0` UCB-E Wave-1 pulls, or
        # `n_c in {1, 2}` PULSE-ext `0.0`/`1.0` pulls), they MUST agree on `S*[task_idx, col]` and stay
        # consistent with any full-census column sum `K_c = round(census_scores[c] * N)`!
        if expected_N is not None and expected_method in ("UCB-E", "PULSE-ext", "Native-PULSE-adapted"):
            known_cells: Dict[Tuple[int, int], int] = {}
            col_ones = [0] * expected_M
            col_zeros = [0] * expected_M
            cross_draws_used = 0
            _MAX_CROSS_SEED_DRAWS = 500_000
            _np_lo_y1 = float(Fr(1, expected_N))
            _np_hi_y0 = float(Fr(expected_N - 1, expected_N))

            col_subset_constraints: List[List[Tuple[FrozenSet[int], int, str]]] = [[] for _ in range(expected_M)]

            def _record_matrix_cell(tid_c: int, col_c: int, y_c: int, src_desc: str) -> None:
                prev_y = known_cells.get((tid_c, col_c))
                if prev_y is not None:
                    if prev_y != y_c:
                        raise ValueError(
                            f"Contradictory cross-seed {expected_method} curve on shared matrix cell "
                            f"({tid_c}, {col_c}): observed {prev_y} and {y_c} ({src_desc})."
                        )
                    return
                known_cells[(tid_c, col_c)] = y_c
                if y_c == 1:
                    col_ones[col_c] += 1
                else:
                    col_zeros[col_c] += 1

            for req_b_cs, _, grp_cs in all_curve_points:
                for r_cs in grp_cs:
                    if r_cs.seed is None:
                        continue
                    sc_cs = r_cs.estimated_scores
                    if expected_method == "Native-PULSE-adapted":
                        # For any warmup-only run (paid_cells == M or single-wave equal warmup w*M) or
                        # zero-beta w=1 post-warmup run (M < paid_cells < 2*M with zero_denom_fallbacks == paid_cells - M,
                        # incl. paid_cells == M + 1): every arm satisfies est = (warmup_y_sum + (N-w)*m_hat) / N
                        # with m_hat in [0, 1]. Hence:
                        #   sc < float(1/N)       unconditionally forces warmup_y_sum == 0 (all w warmup cells = 0),
                        #   sc > float((N-1)/N)   unconditionally forces warmup_y_sum == w (all w warmup cells = 1)!
                        w_forced_np: Optional[int] = None
                        if r_cs.paid_cells == expected_M:
                            w_forced_np = 1
                        elif (r_cs.paid_waves == 1 or r_cs.zero_denom_fallbacks == 0) and r_cs.paid_cells % expected_M == 0:
                            w_forced_np = r_cs.paid_cells // expected_M
                        elif r_cs.paid_cells == expected_M + 1:
                            w_forced_np = 1
                        elif (
                            r_cs.paid_cells > expected_M
                            and r_cs.zero_denom_fallbacks == r_cs.paid_cells - expected_M
                        ):
                            w_forced_np = 1
                        if w_forced_np is not None and 1 <= w_forced_np <= expected_N:
                            forced_arms_np = [
                                (c_cs, 0 if sc_cs[c_cs] < _np_lo_y1 else 1)
                                for c_cs in range(expected_M)
                                if sc_cs[c_cs] < _np_lo_y1 or sc_cs[c_cs] > _np_hi_y0
                            ]
                            if forced_arms_np and cross_draws_used + len(forced_arms_np) * w_forced_np <= _MAX_CROSS_SEED_DRAWS:
                                for c_cs, y_f_np in forced_arms_np:
                                    if w_forced_np == 1:
                                        cross_draws_used += 1
                                        _record_matrix_cell(
                                            _lazy_first_draw(expected_N, r_cs.seed, c_cs),
                                            c_cs,
                                            y_f_np,
                                            f"budget={req_b_cs}, seed={r_cs.seed}",
                                        )
                                    else:
                                        pool_np = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                        for _ in range(w_forced_np):
                                            cross_draws_used += 1
                                            _record_matrix_cell(
                                                pool_np.pop(),
                                                c_cs,
                                                y_f_np,
                                                f"budget={req_b_cs}, seed={r_cs.seed}",
                                            )
                        # Single-active-post-arm forced pulls: when w=1 is forced and ALL post-warmup pulls
                        # had beta==0 (`zero_denom_fallbacks == paid_cells - M > 0`), any arm whose score
                        # is unrealizable for every `m_c in 1..max_mc_cs` provably had `m_c == 0` post-warmup
                        # pulls. If ONLY ONE arm `c_only` remains eligible, ALL `rem_p_cs = paid_cells - M`
                        # post-warmup pulls are mathematically forced onto `c_only` (`1 + rem_p_cs` pulls)!
                        if (
                            w_forced_np == 1
                            and r_cs.paid_cells > expected_M
                            and r_cs.zero_denom_fallbacks == r_cs.paid_cells - expected_M
                        ):
                            rem_p_cs = r_cs.paid_cells - expected_M
                            max_mc_cs = min(expected_N - 1, rem_p_cs, max(0, r_cs.paid_tasks - 1))
                            if max_mc_cs >= 1 and expected_M * max_mc_cs <= 200_000:
                                active_post_arms: List[int] = []
                                for c_cs in range(expected_M):
                                    sc_v = sc_cs[c_cs]
                                    if sc_v == 0.0 or sc_v == 1.0:
                                        active_post_arms.append(c_cs)
                                    else:
                                        for mc_try in range(1, max_mc_cs + 1):
                                            if _is_valid_native_pulse_zero_beta_score(sc_v, expected_N, 1, mc_try):
                                                active_post_arms.append(c_cs)
                                                break
                                if len(active_post_arms) == 1:
                                    c_only = active_post_arms[0]
                                    if rem_p_cs > expected_N - 1:
                                        raise ValueError(
                                            f"Contradictory Native-PULSE-adapted curve on arm {c_only}: "
                                            f"only eligible post-warmup arm cannot absorb {rem_p_cs} pulls at N={expected_N}."
                                        )
                                    n_only = 1 + rem_p_cs
                                    sc_only = sc_cs[c_only]
                                    if sc_only == 0.0 and expected_N < (1 << 1000):
                                        if cross_draws_used + n_only <= _MAX_CROSS_SEED_DRAWS:
                                            pool_only = _LazyArmPool(expected_N, r_cs.seed, c_only)
                                            for _ in range(n_only):
                                                cross_draws_used += 1
                                                _record_matrix_cell(
                                                    pool_only.pop(),
                                                    c_only,
                                                    0,
                                                    f"budget={req_b_cs}, seed={r_cs.seed}",
                                                )
                                    elif sc_only == 1.0:
                                        r_tot_o = expected_N - 1
                                        safe_one = (
                                            expected_N <= (1 << 52)
                                            if n_only == expected_N
                                            else (r_tot_o - rem_p_cs + 1) * (1 << 46) > rem_p_cs * expected_N
                                        )
                                        if safe_one and cross_draws_used + n_only <= _MAX_CROSS_SEED_DRAWS:
                                            pool_only = _LazyArmPool(expected_N, r_cs.seed, c_only)
                                            for _ in range(n_only):
                                                cross_draws_used += 1
                                                _record_matrix_cell(
                                                    pool_only.pop(),
                                                    c_only,
                                                    1,
                                                    f"budget={req_b_cs}, seed={r_cs.seed}",
                                                )
                                    elif n_only == expected_N and expected_N <= 4096:
                                        col_subset_constraints[c_only].append(
                                            (
                                                frozenset(range(expected_N)),
                                                round(Fr(sc_only) * expected_N),
                                                f"budget={req_b_cs}, seed={r_cs.seed}",
                                            )
                                        )
                        continue
                    if r_cs.paid_cells == expected_M:
                        if cross_draws_used + expected_M > _MAX_CROSS_SEED_DRAWS:
                            continue
                        cross_draws_used += expected_M
                        for c_cs in range(expected_M):
                            tid_cs = _lazy_first_draw(expected_N, r_cs.seed, c_cs)
                            _record_matrix_cell(
                                tid_cs, c_cs, 1 if sc_cs[c_cs] == 1.0 else 0,
                                f"budget={req_b_cs}, seed={r_cs.seed}",
                            )
                    elif expected_method == "UCB-E" and r_cs.paid_cells < expected_M:
                        for c_cs in range(expected_M):
                            if sc_cs[c_cs] == 1.0 and cross_draws_used < _MAX_CROSS_SEED_DRAWS:
                                cross_draws_used += 1
                                tid_cs = _lazy_first_draw(expected_N, r_cs.seed, c_cs)
                                _record_matrix_cell(tid_cs, c_cs, 1, f"budget={req_b_cs}, seed={r_cs.seed}")
                    elif expected_method == "UCB-E" and r_cs.paid_cells > expected_M:
                        w1_cs = min(r_cs.paid_cells, r_cs.max_executed_batch)
                        qb_cs = max(1, min(expected_N, w1_cs // expected_M))
                        unanimous_arms = [c_cs for c_cs in range(expected_M) if sc_cs[c_cs] in (0.0, 1.0)]
                        if unanimous_arms and cross_draws_used + len(unanimous_arms) * qb_cs <= _MAX_CROSS_SEED_DRAWS:
                            for c_cs in unanimous_arms:
                                y_u = 1 if sc_cs[c_cs] == 1.0 else 0
                                if qb_cs == 1:
                                    cross_draws_used += 1
                                    _record_matrix_cell(
                                        _lazy_first_draw(expected_N, r_cs.seed, c_cs), c_cs, y_u,
                                        f"budget={req_b_cs}, seed={r_cs.seed}",
                                    )
                                else:
                                    pool_cs = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                    for _ in range(qb_cs):
                                        cross_draws_used += 1
                                        _record_matrix_cell(
                                            pool_cs.pop(), c_cs, y_u,
                                            f"budget={req_b_cs}, seed={r_cs.seed}",
                                        )
                        # Exact subset-sum constraints for single-wave UCB-E runs (paid_waves == 1) and
                        # exact 2-pull arms (paid_cells == M + 1 with score 0.5):
                        if r_cs.paid_waves == 1 and cross_draws_used + r_cs.paid_cells <= _MAX_CROSS_SEED_DRAWS:
                            r1_cs = r_cs.paid_cells % expected_M
                            for c_cs in range(expected_M):
                                exact_nc: Optional[int] = None
                                if r1_cs == 0:
                                    exact_nc = qb_cs
                                else:
                                    ok_q = _is_exact_binary_mean(sc_cs[c_cs], qb_cs)
                                    ok_q1 = _is_exact_binary_mean(sc_cs[c_cs], qb_cs + 1)
                                    if ok_q and not ok_q1:
                                        exact_nc = qb_cs
                                    elif ok_q1 and not ok_q:
                                        exact_nc = qb_cs + 1
                                if exact_nc is not None and 1 <= exact_nc <= expected_N:
                                    pool_sub = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                    rows_sub = frozenset(pool_sub.pop() for _ in range(exact_nc))
                                    cross_draws_used += exact_nc
                                    sum_sub = round(Fr(sc_cs[c_cs]) * exact_nc)
                                    col_subset_constraints[c_cs].append(
                                        (rows_sub, sum_sub, f"budget={req_b_cs}, seed={r_cs.seed}")
                                    )
                        elif r_cs.paid_cells == expected_M + 1 and cross_draws_used + 2 <= _MAX_CROSS_SEED_DRAWS:
                            for c_cs in range(expected_M):
                                if sc_cs[c_cs] == 0.5:
                                    pool_sub = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                    rows_sub = frozenset((pool_sub.pop(), pool_sub.pop()))
                                    cross_draws_used += 2
                                    col_subset_constraints[c_cs].append(
                                        (rows_sub, 1, f"budget={req_b_cs}, seed={r_cs.seed}")
                                    )
                    elif expected_method == "PULSE-ext" and r_cs.paid_cells > expected_M:
                        # Whenever EVERY pull had beta==0 (`zero_denom_fallbacks == paid_cells`), every arm's
                        # zero-beta score is a strictly positive-weight convex combination of its observed bits,
                        # so `sc == 0.0` (resp. `1.0`) unconditionally forces ALL Wave-1 pulls `qb_p_cs` on that
                        # arm to equal 0 (resp. 1)!
                        if r_cs.zero_denom_fallbacks == r_cs.paid_cells:
                            w1_p_cs = min(r_cs.paid_cells, r_cs.max_executed_batch)
                            qb_p_cs = max(1, min(expected_N, w1_p_cs // expected_M))
                            unanimous_p = [c_cs for c_cs in range(expected_M) if sc_cs[c_cs] in (0.0, 1.0)]
                            if unanimous_p and cross_draws_used + len(unanimous_p) * qb_p_cs <= _MAX_CROSS_SEED_DRAWS:
                                for c_cs in unanimous_p:
                                    y_pu = 1 if sc_cs[c_cs] == 1.0 else 0
                                    if qb_p_cs == 1:
                                        cross_draws_used += 1
                                        _record_matrix_cell(
                                            _lazy_first_draw(expected_N, r_cs.seed, c_cs),
                                            c_cs,
                                            y_pu,
                                            f"budget={req_b_cs}, seed={r_cs.seed}",
                                        )
                                    else:
                                        pool_pu = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                        for _ in range(qb_p_cs):
                                            cross_draws_used += 1
                                            _record_matrix_cell(
                                                pool_pu.pop(),
                                                c_cs,
                                                y_pu,
                                                f"budget={req_b_cs}, seed={r_cs.seed}",
                                            )
                        all_le2_cs = (
                            r_cs.paid_cells == expected_M + 1
                            or r_cs.paid_tasks <= 2
                            or (r_cs.paid_waves == 1 and r_cs.paid_cells <= 2 * expected_M)
                            or expected_N == 2
                        )
                        if all_le2_cs:
                            bin_arms = [c_cs for c_cs in range(expected_M) if sc_cs[c_cs] in (0.0, 1.0)]
                            if bin_arms and cross_draws_used + len(bin_arms) <= _MAX_CROSS_SEED_DRAWS:
                                for c_cs in bin_arms:
                                    cross_draws_used += 1
                                    _record_matrix_cell(
                                        _lazy_first_draw(expected_N, r_cs.seed, c_cs),
                                        c_cs,
                                        1 if sc_cs[c_cs] == 1.0 else 0,
                                        f"budget={req_b_cs}, seed={r_cs.seed}",
                                    )
                            if r_cs.paid_cells == expected_M + 1 and cross_draws_used + 2 <= _MAX_CROSS_SEED_DRAWS:
                                for c_cs in range(expected_M):
                                    if sc_cs[c_cs] not in (0.0, 1.0):
                                        pool_p2 = _LazyArmPool(expected_N, r_cs.seed, c_cs)
                                        t0_p, t1_p = pool_p2.pop(), pool_p2.pop()
                                        cross_draws_used += 2
                                        if expected_N == 2:
                                            col_subset_constraints[c_cs].append(
                                                (frozenset((t0_p, t1_p)), 1, f"budget={req_b_cs}, seed={r_cs.seed}")
                                            )
                                        elif sc_cs[c_cs] == float(Fr(expected_N - 1, 2 * expected_N)):
                                            _record_matrix_cell(t0_p, c_cs, 0, f"budget={req_b_cs}, seed={r_cs.seed}")
                                            _record_matrix_cell(t1_p, c_cs, 1, f"budget={req_b_cs}, seed={r_cs.seed}")
                                        elif sc_cs[c_cs] == float(Fr(expected_N + 1, 2 * expected_N)):
                                            _record_matrix_cell(t0_p, c_cs, 1, f"budget={req_b_cs}, seed={r_cs.seed}")
                                            _record_matrix_cell(t1_p, c_cs, 0, f"budget={req_b_cs}, seed={r_cs.seed}")
            # Propagate known cells into subset-sum constraints and check pairwise overlap consistency!
            for c_cs in range(expected_M):
                raw_cons = col_subset_constraints[c_cs]
                if not raw_cons:
                    continue
                changed_prop = True
                active_cons = list(raw_cons)
                while changed_prop:
                    changed_prop = False
                    next_cons: List[Tuple[FrozenSet[int], int, str]] = []
                    for rows_s, sum_s, desc_s in active_cons:
                        rem_rows: List[int] = []
                        rem_sum = sum_s
                        for r_id in rows_s:
                            kv = known_cells.get((r_id, c_cs))
                            if kv is not None:
                                rem_sum -= kv
                            else:
                                rem_rows.append(r_id)
                        if rem_sum < 0 or rem_sum > len(rem_rows):
                            raise ValueError(
                                f"Contradictory cross-seed {expected_method} curve subset sum on arm {c_cs}: "
                                f"remaining sum {rem_sum} infeasible for {len(rem_rows)} unknown row(s) ({desc_s})."
                            )
                        if not rem_rows:
                            continue
                        if rem_sum == 0 or rem_sum == len(rem_rows):
                            y_forced = 0 if rem_sum == 0 else 1
                            for r_id in rem_rows:
                                _record_matrix_cell(r_id, c_cs, y_forced, desc_s)
                            changed_prop = True
                        else:
                            next_cons.append((frozenset(rem_rows), rem_sum, desc_s))
                    active_cons = next_cons
                # Deduplicate identical subsets (detecting conflicting sums immediately) and check pairwise
                # intersection bounds: [max(0, sA - |A\B|), min(sA, |A&B|)] must intersect [max(0, sB - |B\A|), min(sB, |A&B|)]!
                dedup: Dict[FrozenSet[int], Tuple[int, str]] = {}
                for rows_s, sum_s, desc_s in active_cons:
                    prev_sub = dedup.get(rows_s)
                    if prev_sub is not None:
                        if prev_sub[0] != sum_s:
                            raise ValueError(
                                f"Contradictory cross-seed {expected_method} curve on arm {c_cs} for identical "
                                f"coordinate set {sorted(rows_s)}: observed sums {prev_sub[0]} ({prev_sub[1]}) and "
                                f"{sum_s} ({desc_s})."
                            )
                        continue
                    dedup[rows_s] = (sum_s, desc_s)
                dedup_list = [(rs, sv, ds) for rs, (sv, ds) in dedup.items()]
                if len(dedup_list) <= 256:
                    for i_d in range(len(dedup_list)):
                        r_a, s_a, d_a = dedup_list[i_d]
                        for j_d in range(i_d + 1, len(dedup_list)):
                            r_b, s_b, d_b = dedup_list[j_d]
                            inter_sz = len(r_a & r_b)
                            if inter_sz == 0:
                                continue
                            lo_a = max(0, s_a - (len(r_a) - inter_sz))
                            hi_a = min(s_a, inter_sz)
                            lo_b = max(0, s_b - (len(r_b) - inter_sz))
                            hi_b = min(s_b, inter_sz)
                            if max(lo_a, lo_b) > min(hi_a, hi_b):
                                raise ValueError(
                                    f"Contradictory cross-seed {expected_method} curve overlapping subsets on arm {c_cs}: "
                                    f"sum({sorted(r_a)})={s_a} ({d_a}) incompatible with sum({sorted(r_b)})={s_b} ({d_b})."
                                )
                # Exact global GF(2) parity feasibility (catches odd-cycle contradictions like
                # x0+x1=1, x1+x2=1, x0+x2=1 across ANY subset count!) + exact {0,1} feasibility for <=24 vars:
                if len(dedup_list) >= 3:
                    u_rows = sorted({r_id for rs_d, _, _ in dedup_list for r_id in rs_d})
                    n_uv = len(u_rows)
                    if n_uv <= 2048:
                        row_to_idx = {r_id: idx_r for idx_r, r_id in enumerate(u_rows)}
                        basis_gf2: Dict[int, int] = {}
                        for rs_d, sv_d, _ in dedup_list:
                            m_row = 0
                            for r_id in rs_d:
                                m_row |= (1 << row_to_idx[r_id])
                            rhs_bit = sv_d & 1
                            while m_row:
                                piv = m_row.bit_length() - 1
                                b_val = basis_gf2.get(piv)
                                if b_val is None:
                                    basis_gf2[piv] = (m_row << 1) | rhs_bit
                                    break
                                m_row ^= (b_val >> 1)
                                rhs_bit ^= (b_val & 1)
                            else:
                                if rhs_bit != 0:
                                    raise ValueError(
                                        f"Contradictory cross-seed {expected_method} curve on arm {c_cs}: "
                                        f"subset-sum system has no binary solution (GF(2) parity contradiction)."
                                    )
                    if n_uv <= 24:
                        row_to_idx2 = {r_id: idx_r for idx_r, r_id in enumerate(u_rows)}
                        cons_idx = [
                            (tuple(row_to_idx2[r_id] for r_id in rs_d), sv_d)
                            for rs_d, sv_d, _ in dedup_list
                        ]
                        var_to_cons: List[List[int]] = [[] for _ in range(n_uv)]
                        for ci_k, (v_tup, _) in enumerate(cons_idx):
                            for vi_k in v_tup:
                                var_to_cons[vi_k].append(ci_k)
                        rem_cnt = [len(v_tup) for v_tup, _ in cons_idx]
                        rem_need = [sv_d for _, sv_d in cons_idx]
                        assign_v = [-1] * n_uv
                        var_order = sorted(range(n_uv), key=lambda vi: -len(var_to_cons[vi]))

                        def _sat_binary(pos_o: int) -> bool:
                            if pos_o == n_uv:
                                return True
                            v_cur = var_order[pos_o]
                            for bit_v in (0, 1):
                                ok_b = True
                                for ci_k in var_to_cons[v_cur]:
                                    rem_cnt[ci_k] -= 1
                                    rem_need[ci_k] -= bit_v
                                    if rem_need[ci_k] < 0 or rem_need[ci_k] > rem_cnt[ci_k]:
                                        ok_b = False
                                assign_v[v_cur] = bit_v
                                if ok_b and _sat_binary(pos_o + 1):
                                    return True
                                for ci_k in var_to_cons[v_cur]:
                                    rem_cnt[ci_k] += 1
                                    rem_need[ci_k] += bit_v
                            assign_v[v_cur] = -1
                            return False

                        if not _sat_binary(0):
                            raise ValueError(
                                f"Contradictory cross-seed {expected_method} curve on arm {c_cs}: "
                                f"subset-sum constraints admit no common binary vector in {{0,1}}^{n_uv}."
                            )
            # Unified global per-arm full-column total reconciliation across ALL seeds & budgets
            # (UCB-E, PULSE-ext, Native-PULSE-adapted): whenever `sum(min_miss) == N*M - paid_cells`,
            # every arm with `min_miss[c] == 0` is mathematically forced to be saturated (`n_c == N`),
            # reporting the exact true column mean `K_c / N` regardless of seed, budget, or proxy!
            col_K_lo = [col_ones[c_cs] for c_cs in range(expected_M)]
            col_K_hi = [expected_N - col_zeros[c_cs] for c_cs in range(expected_M)]
            census_k_bds: Optional[List[Tuple[int, int]]] = None
            if census_scores is not None:
                census_k_bds = [
                    _binary64_count_bounds_on_n(census_scores[c_cs], expected_N)
                    for c_cs in range(expected_M)
                ]
                for c_cs in range(expected_M):
                    k_lo_c, k_hi_c = census_k_bds[c_cs]
                    if k_lo_c > col_K_lo[c_cs]:
                        col_K_lo[c_cs] = k_lo_c
                    if k_hi_c < col_K_hi[c_cs]:
                        col_K_hi[c_cs] = k_hi_c
                    if col_K_lo[c_cs] > col_K_hi[c_cs]:
                        raise ValueError(
                            f"Contradictory cross-seed {expected_method} curve outcomes on arm {c_cs}: "
                            f"revealed ({col_ones[c_cs]} ones, {col_zeros[c_cs]} zeros) incompatible with "
                            f"full-census total in [{k_lo_c}, {k_hi_c}]/{expected_N}."
                        )
            for req_b_cs, _, grp_cs in all_curve_points:
                for r_cs in grp_cs:
                    miss_cs = expected_N * expected_M - r_cs.paid_cells
                    if miss_cs <= 0:
                        continue
                    sc_cs = r_cs.estimated_scores
                    if miss_cs < expected_M or expected_method == "UCB-E":
                        # Check forced saturated arms (`n_c == N`) when `miss_cs` is small enough to pin them:
                        if miss_cs <= expected_M:
                            min_miss_cs = [
                                0 if _is_exact_binary_mean(sc_cs[c_cs], expected_N) else 1
                                for c_cs in range(expected_M)
                            ]
                            sum_mm = sum(min_miss_cs)
                            if sum_mm > miss_cs:
                                raise ValueError(
                                    f"Contradictory {expected_method} near-census scores at budget={req_b_cs}, seed={r_cs.seed}: "
                                    f"{sum_mm} arm(s) cannot have full count N={expected_N}, exceeding missing cells {miss_cs}."
                                )
                            if sum_mm == miss_cs:
                                for c_cs in range(expected_M):
                                    if min_miss_cs[c_cs] == 0:
                                        kl_f, kh_f = _binary64_count_bounds_on_n(sc_cs[c_cs], expected_N)
                                        if kl_f > col_K_lo[c_cs]:
                                            col_K_lo[c_cs] = kl_f
                                        if kh_f < col_K_hi[c_cs]:
                                            col_K_hi[c_cs] = kh_f
                                        if col_K_lo[c_cs] > col_K_hi[c_cs]:
                                            raise ValueError(
                                                f"Contradictory forced full-column total on {expected_method} curve arm {c_cs} "
                                                f"(budget={req_b_cs}, seed={r_cs.seed}): implied [{kl_f}, {kh_f}]/{expected_N} "
                                                f"disjoint from curve bounds [{col_K_lo[c_cs]}, {col_K_hi[c_cs]}]/{expected_N}."
                                            )
                            if miss_cs == 1 and census_k_bds is not None:
                                disjoint_cen = 0
                                for c_cs in range(expected_M):
                                    kl_f, kh_f = _binary64_count_bounds_on_n(sc_cs[c_cs], expected_N)
                                    kc_lo, kc_hi = census_k_bds[c_cs]
                                    if kh_f < kc_lo or kl_f > kc_hi or not _is_exact_binary_mean(sc_cs[c_cs], expected_N):
                                        disjoint_cen += 1
                                if disjoint_cen > 1:
                                    raise ValueError(
                                        f"Contradictory {expected_method} near-census scores vs full census at "
                                        f"budget={req_b_cs}, seed={r_cs.seed}: {disjoint_cen} arms disagree with census despite only 1 missing cell."
                                    )
                    if expected_method == "UCB-E" and 0 < miss_cs < expected_N:
                        n_lo_m = max(1, expected_N - miss_cs)
                        for c_cs in range(expected_M):
                            sc_v = sc_cs[c_cs]
                            if miss_cs <= 64:
                                best_kl = expected_N + 1
                                best_kh = -1
                                for n_try in range(n_lo_m, expected_N + 1):
                                    if _is_exact_binary_mean(sc_v, n_try):
                                        kl_t, kh_t = _binary64_count_bounds_on_n(sc_v, n_try)
                                        if kl_t < best_kl:
                                            best_kl = kl_t
                                        if kh_t + (expected_N - n_try) > best_kh:
                                            best_kh = kh_t + (expected_N - n_try)
                                if best_kl > best_kh:
                                    raise ValueError(
                                        f"Contradictory UCB-E near-census score on arm {c_cs} at budget={req_b_cs}, "
                                        f"seed={r_cs.seed}: score {sc_v!r} unreachable for n in [{n_lo_m}, {expected_N}]."
                                    )
                            else:
                                kl_t, _ = _binary64_count_bounds_on_n(sc_v, n_lo_m)
                                _, kh_t = _binary64_count_bounds_on_n(sc_v, expected_N)
                                best_kl = kl_t
                                best_kh = min(expected_N, kh_t + miss_cs)
                            if best_kl > col_K_lo[c_cs]:
                                col_K_lo[c_cs] = best_kl
                            if best_kh < col_K_hi[c_cs]:
                                col_K_hi[c_cs] = best_kh
                            if col_K_lo[c_cs] > col_K_hi[c_cs]:
                                raise ValueError(
                                    f"Contradictory UCB-E cross-run column total on arm {c_cs} "
                                    f"(budget={req_b_cs}, seed={r_cs.seed}): implied [{best_kl}, {best_kh}]/{expected_N} "
                                    f"disjoint from curve bounds [{col_K_lo[c_cs]}, {col_K_hi[c_cs]}]/{expected_N}."
                                )
            for c_cs in range(expected_M):
                k_lo_c, k_hi_c = col_K_lo[c_cs], col_K_hi[c_cs]
                if col_ones[c_cs] > k_hi_c or col_zeros[c_cs] > expected_N - k_lo_c:
                    raise ValueError(
                        f"Contradictory cross-seed {expected_method} curve outcomes on arm {c_cs}: "
                        f"revealed ({col_ones[c_cs]} ones, {col_zeros[c_cs]} zeros) incompatible with "
                        f"column total in [{k_lo_c}, {k_hi_c}]/{expected_N}."
                    )
                for rows_s, sum_s, desc_s in col_subset_constraints[c_cs]:
                    if sum_s > k_hi_c or (len(rows_s) - sum_s) > expected_N - k_lo_c:
                        raise ValueError(
                            f"Contradictory cross-seed {expected_method} curve subset sum on arm {c_cs}: "
                            f"subset sum {sum_s}/{len(rows_s)} ({desc_s}) incompatible with column "
                            f"total in [{k_lo_c}, {k_hi_c}]/{expected_N}."
                        )

            # Exact compact-N cross-seed shared-matrix bitvector verification for UCB-E (`N <= 10`):
            # Checks exact existence of a common binary column vector `v_c in {0,1}^N` per arm across
            # ALL seeds & budgets (and for `M == 2, N <= 8`, an exact joint binary matrix `(v_0, v_1)`
            # matching every run's feasible `(n_0, n_1)` allocation, scores, and `paid_tasks`!).
            if expected_method == "UCB-E" and expected_N <= 10:
                seeded_ucbe_runs = [
                    (req_b_cs, r_cs)
                    for req_b_cs, _, grp_cs in all_curve_points
                    for r_cs in grp_cs
                    if r_cs.seed is not None
                ]
                if 2 <= len(seeded_ucbe_runs) <= 64:
                    perm_masks_cache: Dict[Tuple[int, int], Tuple[int, ...]] = {}
                    perm_rows_cache: Dict[Tuple[int, int], Tuple[int, ...]] = {}

                    def _get_prefix_masks(s_k: int, c_k: int) -> Tuple[int, ...]:
                        key_m = (s_k, c_k)
                        res_m = perm_masks_cache.get(key_m)
                        if res_m is None:
                            pool_m = _LazyArmPool(expected_N, s_k, c_k)
                            rows_m = tuple(pool_m.pop() for _ in range(expected_N))
                            perm_rows_cache[key_m] = rows_m
                            masks_m = [0]
                            cur_m = 0
                            for r_id_m in rows_m:
                                cur_m |= 1 << r_id_m
                                masks_m.append(cur_m)
                            res_m = tuple(masks_m)
                            perm_masks_cache[key_m] = res_m
                        return res_m

                    # Per-run feasible pull domains (respecting paid_cells, max_batch, scores, and N):
                    run_arm_feas: List[List[Tuple[int, ...]]] = []
                    run_m2_pairs: List[List[Tuple[int, int]]] = []
                    for _req_u, r_u in seeded_ucbe_runs:
                        sc_u = r_u.estimated_scores
                        if r_u.paid_cells < expected_M:
                            doms_u = [
                                (1,) if sc_u[c_u] > 0.0 else (0, 1)
                                for c_u in range(expected_M)
                            ]
                        else:
                            b_lo_u = max(1, min(r_u.max_executed_batch, r_u.paid_cells) // expected_M)
                            b_hi_u = min(expected_N, r_u.paid_tasks, r_u.paid_cells - (expected_M - 1) * b_lo_u)
                            doms_u = [
                                tuple(
                                    nv for nv in range(b_lo_u, b_hi_u + 1)
                                    if _is_exact_binary_mean(sc_u[c_u], nv)
                                )
                                for c_u in range(expected_M)
                            ]
                        run_arm_feas.append(doms_u)
                        if expected_M == 2:
                            m0 = _get_prefix_masks(r_u.seed, 0)  # type: ignore[arg-type]
                            m1 = _get_prefix_masks(r_u.seed, 1)  # type: ignore[arg-type]
                            pairs_u = [
                                (n0, n1)
                                for n0 in doms_u[0]
                                for n1 in doms_u[1]
                                if n0 + n1 == r_u.paid_cells
                                and (m0[n0] | m1[n1]).bit_count() == r_u.paid_tasks
                            ]
                            run_m2_pairs.append(pairs_u)

                    valid_cols: List[List[int]] = []
                    for c_u in range(expected_M):
                        cands_v = [
                            v for v in range(1 << expected_N)
                            if col_K_lo[c_u] <= v.bit_count() <= col_K_hi[c_u]
                        ]
                        for r_idx_u, (_req_u, r_u) in enumerate(seeded_ucbe_runs):
                            masks_rc = _get_prefix_masks(r_u.seed, c_u)  # type: ignore[arg-type]
                            sc_rc = r_u.estimated_scores[c_u]
                            ns_rc = run_arm_feas[r_idx_u][c_u]
                            if expected_M == 2:
                                ns_rc = tuple(sorted({p[c_u] for p in run_m2_pairs[r_idx_u]}))
                            cands_v = [
                                v for v in cands_v
                                if any(
                                    (sc_rc == 0.0 if nv == 0 else ((v & masks_rc[nv]).bit_count() / nv == sc_rc))
                                    for nv in ns_rc
                                )
                            ]
                            if not cands_v:
                                raise ValueError(
                                    f"Contradictory cross-seed UCB-E curve on arm {c_u}: "
                                    f"no common binary column vector in {{0,1}}^{expected_N} explains all runs."
                                )
                        valid_cols.append(cands_v)

                    if expected_M == 2 and expected_N <= 8:
                        # Exact joint 2-column matrix witness check across ALL runs and seeds:
                        found_mat2 = False
                        for v0 in valid_cols[0]:
                            # Precompute matching (n0, n1) per run for this v0:
                            ok_v0 = True
                            rem_pairs_per_run: List[List[Tuple[int, int]]] = []
                            for r_idx_u, (_req_u, r_u) in enumerate(seeded_ucbe_runs):
                                m0 = _get_prefix_masks(r_u.seed, 0)  # type: ignore[arg-type]
                                sc0 = r_u.estimated_scores[0]
                                fp = [
                                    (n0, n1) for n0, n1 in run_m2_pairs[r_idx_u]
                                    if (sc0 == 0.0 if n0 == 0 else ((v0 & m0[n0]).bit_count() / n0 == sc0))
                                ]
                                if not fp:
                                    ok_v0 = False
                                    break
                                rem_pairs_per_run.append(fp)
                            if not ok_v0:
                                continue
                            for v1 in valid_cols[1]:
                                ok_v1 = True
                                for r_idx_u, (_req_u, r_u) in enumerate(seeded_ucbe_runs):
                                    m1 = _get_prefix_masks(r_u.seed, 1)  # type: ignore[arg-type]
                                    sc1 = r_u.estimated_scores[1]
                                    if not any(
                                        (sc1 == 0.0 if n1 == 0 else ((v1 & m1[n1]).bit_count() / n1 == sc1))
                                        for _n0, n1 in rem_pairs_per_run[r_idx_u]
                                    ):
                                        ok_v1 = False
                                        break
                                if ok_v1:
                                    found_mat2 = True
                                    break
                            if found_mat2:
                                break
                        if not found_mat2:
                            raise ValueError(
                                f"Contradictory cross-seed UCB-E curve: no common binary matrix in "
                                f"{{0,1}}^({expected_N}x2) jointly explains all runs across seeds and budgets."
                            )
    return out
