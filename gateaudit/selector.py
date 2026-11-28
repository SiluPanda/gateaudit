"""
Two-stage blind prospective unit selector for GateAudit:
  - Stage 0 (Pre-Proxy): estimates the true blind continuation cost E_C[E[L_{a_hat(C)} | C]] via
    nested split-sample Monte Carlo (inner selection draws strictly separate from independent inner
    valuation draws — eliminating Jensen/perfect-information bias and finite-sample selection optimism!).
    Compares continuation costs from the exact Stage-0 decision point, billing calibrated future
    Stage-1 selection overhead ONLY on the P1 path and using dev-calibrated expected post-P1 residency.
  - Stage 1 (Post-Proxy): deeply immutable (MappingProxyType + validated immutable family triples)
    binary-compatible Dirichlet-smoothed conditional transition model P_hat(S*_i | S_hat_i) over
    complete {0, 1}^M support, exact-Fraction wave-occupancy pricing (consistent across audit waves
    and full-cohort schedules, zero floating-point tie drift on proportional objectives), overflow-safe
    scaled Monte Carlo SE (None when < 2 draws), and paired evaluation against cell-count-only selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as Fr
import hashlib
import json
import math
import random
import re
import sys
import time
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

from gateaudit.certifier import (
    CausalProxyViolationError,
    VALID_PROXY_MODES,
    _is_strict_binary,
    _is_strict_int,
    _materialize_binary_matrix,
    _to_strict_unit_fraction,
    make_matrix_oracle,
    run_atomic_cell_cpps,
    run_atomic_cell_cpps_halting,
    run_atomic_cell_cpps_overapprox,
    run_row_cpps,
    run_row_cpps_halting,
    run_row_cpps_overapprox,
)


APPWORLD_FAMILY_SIZE = 3


def _exact_rational_str(val: int | float | Fr) -> str:
    f = val if isinstance(val, Fr) else Fr(val)
    num, den = f.numerator, f.denominator
    if num.bit_length() <= 14000 and den.bit_length() <= 14000:
        return f"{num}/{den}"
    sign = "-" if num < 0 else ""
    return f"{sign}0x{abs(num):x}/0x{den:x}"


def _validate_exact_nonneg_fr(val: Any, name: str) -> Fr:
    """Validate finite nonnegative int | float | Fraction without float-truncation loss!"""
    if type(val) is bool or not isinstance(val, (int, float, Fr)):
        raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
    if isinstance(val, Fr):
        if val < 0:
            raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
        try:
            f = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows float range, got {val!r}.") from exc
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
        return val
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range, got {val!r}.") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
    return Fr(val)


def _validate_exact_nonneg_fr_unbounded(val: Any, name: str) -> Fr:
    """Validate arbitrary-magnitude nonnegative exact int | Fraction (or finite float) without float64 cap."""
    if type(val) is bool or not isinstance(val, (int, float, Fr)):
        raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
    if type(val) is int:
        if val < 0:
            raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
        return Fr(val)
    if isinstance(val, Fr):
        if val < 0:
            raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
        return val
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range, got {val!r}.") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
    return Fr(val)


def _validate_exact_unit_fr(val: Any, name: str) -> Fr:
    fr = _validate_exact_nonneg_fr(val, name)
    if fr > Fr(1):
        raise ValueError(f"{name} must lie in [0, 1], got {val!r}.")
    return fr


def _validate_finite_nonneg(val: Any, name: str) -> float:
    return float(_validate_exact_nonneg_fr(val, name))


def _validate_unit_interval(val: Any, name: str) -> float:
    return float(_validate_exact_unit_fr(val, name))


def _validate_tie_ranks(tie_ranks: Sequence[int], M: int) -> Tuple[int, ...]:
    if isinstance(tie_ranks, (str, bytes)):
        raise ValueError("tie_ranks must be a sequence of strict ints.")
    tr = tuple(tie_ranks)
    if len(tr) != M or any(not _is_strict_int(x) for x in tr) or set(tr) != set(range(M)):
        raise ValueError(f"tie_ranks must be a strict permutation of 0..{M-1}.")
    return tr


def _check_finite_result(val: float, label: str) -> float:
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Non-finite or negative computed cost for {label}: {val!r}.")
    return val


def _fraction_to_finite_float(val: Fr, label: str) -> float:
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"Overflow converting {label} to finite float.") from exc
    return _check_finite_result(out, label)


def full_cohort_wave_sizes(N: int, M: int, b_cells: int) -> Tuple[int, ...]:
    """Canonical chunked wave schedule for full execution of N x M cells capped at b_cells per wave."""
    if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M < 2 or not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"Invalid dimensions N={N!r}, M={M!r}, b_cells={b_cells!r}.")
    q, rem = divmod(N * M, b_cells)
    if rem > 0:
        return (b_cells,) * q + (rem,)
    return (b_cells,) * q


@dataclass(frozen=True)
class ServingCostModel:
    """
    Dev-calibrated physical serving & sandbox latency model (all times in milliseconds).
    Uses exact rational arithmetic internally for wave-occupancy pricing so both audit waves
    and full-cohort schedules share one identical pricer with zero floating-point tie drift!
    """
    p1_proxy_ms_per_task: float
    cold_task_setup_ms: float  # cold KV prefix miss + fixture load (scaled by 1 - residency)
    private_reset_ms: float  # always-paid private DB clone/reset per task opened
    marginal_cell_ms: float  # marginal decode + tool rollout time per cell
    wave_barrier_ms: float  # synchronization/barrier overhead per audit wave
    fork_discount_factor: float = 1.0  # (0, 1]: dev-measured forked-full rollout ratio vs. independent MN
    fork_replay_ms_per_task: float = 0.0  # dev-measured explicit action-replay overhead per forked task
    batch_concurrency_factor: float = 1.0  # >= 1.0: effective parallel cell slots per wave
    expected_stage1_selector_ms: float = 0.0  # dev-calibrated future Stage-1 selection elapsed time (P1 path only)
    expected_post_p1_residency: float = 0.0  # dev-calibrated expected task residency after P1 (default 0.0 = conservative)
    post_p1_rollout_multiplier: float = 1.0  # > 0: ratio of post-P1 continuation cell cost to full cell cost (1.0 default)

    def __post_init__(self) -> None:
        _validate_exact_nonneg_fr(self.p1_proxy_ms_per_task, "p1_proxy_ms_per_task")
        _validate_exact_nonneg_fr(self.cold_task_setup_ms, "cold_task_setup_ms")
        _validate_exact_nonneg_fr(self.private_reset_ms, "private_reset_ms")
        _validate_exact_nonneg_fr(self.marginal_cell_ms, "marginal_cell_ms")
        _validate_exact_nonneg_fr(self.wave_barrier_ms, "wave_barrier_ms")
        _validate_exact_nonneg_fr(self.fork_replay_ms_per_task, "fork_replay_ms_per_task")
        _validate_exact_nonneg_fr(self.expected_stage1_selector_ms, "expected_stage1_selector_ms")
        _validate_exact_unit_fr(self.expected_post_p1_residency, "expected_post_p1_residency")
        fd = _validate_exact_nonneg_fr(self.fork_discount_factor, "fork_discount_factor")
        if fd <= Fr(0) or fd > Fr(1):
            raise ValueError(f"fork_discount_factor must lie in (0, 1], got {self.fork_discount_factor!r}.")
        bc = _validate_exact_nonneg_fr(self.batch_concurrency_factor, "batch_concurrency_factor")
        if bc < Fr(1):
            raise ValueError(f"batch_concurrency_factor must be >= 1.0, got {self.batch_concurrency_factor!r}.")
        prm = _validate_exact_nonneg_fr(self.post_p1_rollout_multiplier, "post_p1_rollout_multiplier")
        if prm <= Fr(0):
            raise ValueError(
                f"post_p1_rollout_multiplier must be strictly positive, got {self.post_p1_rollout_multiplier!r}."
            )

    def _effective_task_open_exact(self, cache_residency: Any) -> Fr:
        res_fr = _validate_exact_unit_fr(cache_residency, "cache_residency")
        return (Fr(1) - res_fr) * Fr(self.cold_task_setup_ms) + Fr(self.private_reset_ms)

    def effective_task_open_ms(self, cache_residency: Any) -> float:
        return _fraction_to_finite_float(self._effective_task_open_exact(cache_residency), "effective_task_open_ms")

    def predict_wave_sequence_wall_exact(
        self,
        wave_sizes: Sequence[int],
        paid_tasks: int | float | Fr,
        cache_residency: Any,
        rollout_multiplier: int | float | Fr = 1.0,
        opened_task_indices: Optional[Sequence[int]] = None,
        per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
        per_task_residency: Optional[Sequence[Any]] = None,
    ) -> Fr:
        """
        Exact-Fraction wave-occupancy-aware latency: each non-empty wave of size k >= 1 consumes
        `max(1, k / batch_concurrency_factor)` sequential cell slots.
        When `opened_task_indices` and per-task cold setup or residency vectors are supplied, prices
        each opened task `i` individually as `(1 - r_i) * cold_setup_i + private_reset_ms`.
        """
        if isinstance(wave_sizes, (str, bytes)):
            raise ValueError("wave_sizes must be a sequence of positive strict ints.")
        tasks_fr = _validate_exact_nonneg_fr_unbounded(paid_tasks, "paid_tasks")
        rm_fr = _validate_exact_nonneg_fr(rollout_multiplier, "rollout_multiplier")
        res_default = _validate_exact_unit_fr(cache_residency, "cache_residency")
        if opened_task_indices is not None:
            if isinstance(opened_task_indices, (str, bytes)):
                raise ValueError("opened_task_indices must be a sequence of unique non-negative strict ints.")
            idx_tuple = tuple(opened_task_indices)
            if any(not _is_strict_int(idx) or idx < 0 for idx in idx_tuple):
                raise ValueError(f"opened_task_indices must contain non-negative strict ints, got {idx_tuple!r}.")
            if len(set(idx_tuple)) != len(idx_tuple):
                raise ValueError(f"opened_task_indices contains duplicate task indices: {idx_tuple!r}.")
            if Fr(len(idx_tuple)) != tasks_fr:
                raise ValueError(
                    f"opened_task_indices length ({len(idx_tuple)}) disagrees with paid_tasks ({paid_tasks!r})."
                )
        else:
            idx_tuple = None
        if per_task_cold_setup_ms is not None or per_task_residency is not None:
            if idx_tuple is None:
                raise ValueError(
                    "opened_task_indices is required when per_task_cold_setup_ms or per_task_residency is provided."
                )
            if per_task_cold_setup_ms is not None:
                if isinstance(per_task_cold_setup_ms, (str, bytes)):
                    raise ValueError("per_task_cold_setup_ms must be a sequence of nonnegative numbers.")
                cold_seq = tuple(
                    _validate_exact_nonneg_fr(v, f"per_task_cold_setup_ms[{i}]")
                    for i, v in enumerate(per_task_cold_setup_ms)
                )
            else:
                cold_seq = None
            if per_task_residency is not None:
                if isinstance(per_task_residency, (str, bytes)):
                    raise ValueError("per_task_residency must be a sequence of unit probabilities.")
                res_seq = tuple(
                    _validate_exact_unit_fr(v, f"per_task_residency[{i}]")
                    for i, v in enumerate(per_task_residency)
                )
            else:
                res_seq = None
            if cold_seq is not None and res_seq is not None and len(cold_seq) != len(res_seq):
                raise ValueError(
                    f"per_task_cold_setup_ms length ({len(cold_seq)}) != per_task_residency length ({len(res_seq)})."
                )
            reset_fr = Fr(self.private_reset_ms)
            cold_default = Fr(self.cold_task_setup_ms)
            open_cost = Fr(0)
            for idx in idx_tuple:
                if res_seq is not None and idx >= len(res_seq):
                    raise ValueError(f"opened_task_indices entry {idx} out of bounds for per_task_residency (len={len(res_seq)}).")
                if cold_seq is not None and idx >= len(cold_seq):
                    raise ValueError(f"opened_task_indices entry {idx} out of bounds for per_task_cold_setup_ms (len={len(cold_seq)}).")
                r_i = res_seq[idx] if res_seq is not None else res_default
                c_i = cold_seq[idx] if cold_seq is not None else cold_default
                open_cost += (Fr(1) - r_i) * c_i + reset_fr
        else:
            open_cost = tasks_fr * self._effective_task_open_exact(res_default)
        conc_fr = Fr(self.batch_concurrency_factor)
        eff_slots = Fr(0)
        n_waves = 0
        for sz in wave_sizes:
            if not _is_strict_int(sz) or sz < 1:
                raise ValueError(f"wave_sizes must contain positive strict ints, got {sz!r}.")
            n_waves += 1
            ratio = Fr(sz) / conc_fr
            eff_slots += ratio if ratio > Fr(1) else Fr(1)
        return (
            open_cost
            + eff_slots * Fr(self.marginal_cell_ms) * rm_fr
            + Fr(n_waves) * Fr(self.wave_barrier_ms)
        )

    def predict_wave_sequence_wall_ms(
        self,
        wave_sizes: Sequence[int],
        paid_tasks: float,
        cache_residency: float,
    ) -> float:
        exact = self.predict_wave_sequence_wall_exact(wave_sizes, paid_tasks, cache_residency)
        return _fraction_to_finite_float(exact, "predict_wave_sequence_wall_ms")

    def predict_audit_wall_ms(
        self,
        paid_cells: int | float | Fr,
        paid_tasks: int | float | Fr,
        paid_waves: int | float | Fr,
        cache_residency: Any,
    ) -> float:
        """Aggregate wave-occupancy-aware heuristic (each wave consumes >= 1 sequential slot)."""
        cells_fr = _validate_exact_nonneg_fr(paid_cells, "paid_cells")
        tasks_fr = _validate_exact_nonneg_fr(paid_tasks, "paid_tasks")
        waves_fr = _validate_exact_nonneg_fr(paid_waves, "paid_waves")
        p_eff = self._effective_task_open_exact(cache_residency)
        if cells_fr > Fr(0):
            c_slots = cells_fr / Fr(self.batch_concurrency_factor)
            eff_slots = c_slots if c_slots > waves_fr else waves_fr
        else:
            eff_slots = Fr(0)
        total = tasks_fr * p_eff + eff_slots * Fr(self.marginal_cell_ms) + waves_fr * Fr(self.wave_barrier_ms)
        return _fraction_to_finite_float(total, "predict_audit_wall_ms")

    def predict_full_forked_wall_exact(
        self,
        N: int,
        M: int,
        b_cells: int,
        cache_residency: Any,
        per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
        per_task_residency: Optional[Sequence[Any]] = None,
    ) -> Fr:
        """
        Exact-Fraction full-cohort latency using the EXACT SAME wave-occupancy pricer as
        `predict_wave_sequence_wall_exact` over the canonical chunked schedule `(b_cells, ..., rem)`.
        """
        if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M < 2 or not _is_strict_int(b_cells) or b_cells < 1:
            raise ValueError(f"Invalid dimensions N={N!r}, M={M!r}, b_cells={b_cells!r}.")
        res_default = _validate_exact_unit_fr(cache_residency, "cache_residency")
        if per_task_cold_setup_ms is not None or per_task_residency is not None:
            if per_task_cold_setup_ms is not None:
                if isinstance(per_task_cold_setup_ms, (str, bytes)):
                    raise ValueError("per_task_cold_setup_ms must be a sequence of nonnegative numbers.")
                cold_seq = tuple(per_task_cold_setup_ms)
                if len(cold_seq) != N:
                    raise ValueError(f"per_task_cold_setup_ms length ({len(cold_seq)}) must equal N ({N}).")
            else:
                cold_seq = None
            if per_task_residency is not None:
                if isinstance(per_task_residency, (str, bytes)):
                    raise ValueError("per_task_residency must be a sequence of unit probabilities.")
                res_seq = tuple(per_task_residency)
                if len(res_seq) != N:
                    raise ValueError(f"per_task_residency length ({len(res_seq)}) must equal N ({N}).")
            else:
                res_seq = None
            reset_fr = Fr(self.private_reset_ms)
            cold_default = Fr(self.cold_task_setup_ms)
            open_cost = Fr(0)
            for idx in range(N):
                r_i = _validate_exact_unit_fr(res_seq[idx], f"per_task_residency[{idx}]") if res_seq is not None else res_default
                c_i = _validate_exact_nonneg_fr(cold_seq[idx], f"per_task_cold_setup_ms[{idx}]") if cold_seq is not None else cold_default
                open_cost += (Fr(1) - r_i) * c_i + reset_fr
        else:
            open_cost = Fr(N) * self._effective_task_open_exact(res_default)
        conc_fr = Fr(self.batch_concurrency_factor)
        q, rem = divmod(N * M, b_cells)
        full_slot = Fr(b_cells) / conc_fr
        if full_slot < Fr(1):
            full_slot = Fr(1)
        eff_slots = Fr(q) * full_slot
        n_waves = q
        if rem > 0:
            rem_slot = Fr(rem) / conc_fr
            if rem_slot < Fr(1):
                rem_slot = Fr(1)
            eff_slots += rem_slot
            n_waves += 1
        return (
            open_cost + Fr(N) * Fr(self.fork_replay_ms_per_task)
            + eff_slots * Fr(self.marginal_cell_ms) * Fr(self.fork_discount_factor)
            + Fr(n_waves) * Fr(self.wave_barrier_ms)
        )

    def predict_full_forked_wall_ms(
        self, N: int, M: int, b_cells: int, cache_residency: float
    ) -> float:
        exact = self.predict_full_forked_wall_exact(N, M, b_cells, cache_residency)
        return _fraction_to_finite_float(exact, "predict_full_forked_wall_ms")

    def fingerprint_dict(self) -> Dict[str, str]:
        """Lossless exact-rational parameter representation (preserves 2**53 vs 2**53+1!)."""
        out = {
            "p1_proxy_ms_per_task": _exact_rational_str(self.p1_proxy_ms_per_task),
            "cold_task_setup_ms": _exact_rational_str(self.cold_task_setup_ms),
            "private_reset_ms": _exact_rational_str(self.private_reset_ms),
            "marginal_cell_ms": _exact_rational_str(self.marginal_cell_ms),
            "wave_barrier_ms": _exact_rational_str(self.wave_barrier_ms),
            "fork_discount_factor": _exact_rational_str(self.fork_discount_factor),
            "fork_replay_ms_per_task": _exact_rational_str(self.fork_replay_ms_per_task),
            "batch_concurrency_factor": _exact_rational_str(self.batch_concurrency_factor),
            "expected_stage1_selector_ms": _exact_rational_str(self.expected_stage1_selector_ms),
            "expected_post_p1_residency": _exact_rational_str(self.expected_post_p1_residency),
        }
        if Fr(self.post_p1_rollout_multiplier) != Fr(1):
            out["post_p1_rollout_multiplier"] = _exact_rational_str(self.post_p1_rollout_multiplier)
        return out


def _all_bitvectors(M: int) -> Tuple[Tuple[int, ...], ...]:
    if not _is_strict_int(M) or M < 2 or M > 8:
        raise ValueError(f"Exact 2^M transition table supports strict int 2 <= M <= 8, got M={M!r}.")
    return tuple(tuple((mask >> (M - 1 - bit)) & 1 for bit in range(M)) for mask in range(1 << M))


def _validate_bitvector(row: Any, M: int, label: str) -> Tuple[int, ...]:
    if isinstance(row, (str, bytes)) or not isinstance(row, (tuple, list)):
        raise ValueError(f"{label} must be a length-{M} sequence of strict binary ints, got {row!r}.")
    rt = tuple(row)
    if len(rt) != M or any(not _is_strict_binary(v) for v in rt):
        raise ValueError(f"{label} must be a length-{M} tuple of strict binary ints, got {row!r}.")
    return rt


def _normalize_and_validate_cdf_dist(
    probs_by_pat: Mapping[Tuple[int, ...], Union[float, Fr]],
    all_pats: Tuple[Tuple[int, ...], ...],
    label: str,
    *,
    require_unit_sum: bool = True,
    require_all_positive: bool = False,
    preserve_unit_floats: bool = False,
) -> Tuple[Tuple[Tuple[int, ...], float], ...]:
    """
    Order-invariantly normalize a discrete distribution over `all_pats` via exact rational summation
    and verify every exact-positive bin is strictly reachable by `rng.random()` in float64 `[0.0, 1.0)`.
    """
    # Exact Fr sum is associative and 100% independent of caller input ordering!
    exact_by_pat: Dict[Tuple[int, ...], Fr] = {
        v: (probs_by_pat[v] if isinstance(probs_by_pat[v], Fr) else Fr(probs_by_pat[v]))
        for v in all_pats
    }
    tot_fr = sum(exact_by_pat.values(), Fr(0))
    if tot_fr <= 0:
        raise ValueError(f"{label} probabilities must sum to a positive total, got 0.")
    if require_unit_sum:
        tot_f = float(tot_fr)
        if not math.isfinite(tot_f) or abs(tot_f - 1.0) > 1e-6:
            raise ValueError(f"{label} probabilities must sum to 1.0, got {tot_f}.")
    # Idempotence fix: if caller passed already-normalized float64 probabilities whose exact rational
    # sum lies within the exact IEEE-754 half-ULP pre-image envelope of 1.0, preserve them verbatim
    # without re-dividing by `tot_fr` (so `dataclasses.replace(model)` is strictly idempotent!).
    already_unit_floats = False
    if require_unit_sum and (preserve_unit_floats or all(type(probs_by_pat[v]) is float for v in all_pats)):
        max_round_err = sum((Fr(math.ulp(float(exact_by_pat[v]))) / 2 for v in all_pats), Fr(0))
        if abs(tot_fr - Fr(1)) <= max_round_err:
            already_unit_floats = True
    norm_dist_list: List[Tuple[Tuple[int, ...], float]] = []
    for v in all_pats:
        p_ex = exact_by_pat[v]
        p_f = float(p_ex) if already_unit_floats else float(p_ex / tot_fr)
        if p_ex > 0 and p_f <= 0.0:
            raise ValueError(
                f"{label}[{v}] positive probability {p_ex} underflows to 0.0 in float64 (unsampleable)."
            )
        norm_dist_list.append((v, p_f))
    norm_dist = tuple(norm_dist_list)
    pos_indices = [idx for idx, (_, p) in enumerate(norm_dist) if p > 0.0]
    if not pos_indices:
        raise ValueError(f"{label} has no positive probability mass.")
    if require_all_positive and len(pos_indices) != len(norm_dist):
        raise ValueError(f"{label} produces an unsampleable/underflowed zero-mass CDF bin in float64.")
    last_pos_idx = pos_indices[-1]
    scale_53 = 1 << 53
    acc = 0.0
    for idx, (pat, prob) in enumerate(norm_dist):
        if prob <= 0.0:
            continue
        prev_acc = acc
        next_acc = prev_acc + prob
        # Every positive bin must satisfy:
        #   1. (1.0 + prob) > 1.0 (order-independent > 2^-53 mass),
        #   2. prev_acc < 1.0 (otherwise u in [0, 1) was already absorbed before this bin!),
        #   3. next_acc > prev_acc, and
        #   4. at least one 53-bit rng.random() lattice point k * 2^-53 lands in [prev_acc, next_acc).
        if (1.0 + prob) <= 1.0 or prev_acc >= 1.0 or next_acc <= prev_acc:
            raise ValueError(
                f"{label}[{pat}] has unsampleable/underflowed positive float64 CDF bin "
                f"(prob={prob!r}, prefix_cdf={prev_acc!r})."
            )
        k_lo = math.ceil(Fr(prev_acc) * scale_53)
        k_hi = scale_53 if idx == last_pos_idx else min(scale_53, math.ceil(Fr(next_acc) * scale_53))
        if k_lo >= k_hi:
            raise ValueError(
                f"{label}[{pat}] has zero reachable rng.random() draws in float64 [0, 1) "
                f"(prob={prob!r}, prefix_cdf={prev_acc!r}, next_cdf={next_acc!r})."
            )
        acc = next_acc
    return norm_dist


@dataclass(frozen=True)
class ConditionalBitTransitionModel:
    """
    Deeply immutable, binary-compatible Dirichlet-smoothed conditional transition table
    P_hat(S*_i | S_hat_i) over {0, 1}^M support, supporting both Theorem 1 (`proxy_mode='two_sided'`)
    and Theorem 2 causal envelopes (`proxy_mode='over_necessary'` for CPPS-OC where S_hat=0 => S*=0,
    and `proxy_mode='under_halting'` for CPPS-HC where H=1 => S*=S_hat and H=0 => S_hat=0).
    Optionally retains validated deeply frozen 3-variant dev family blocks (and paired exact-rational
    runtime covariates `(cold_setup_ms, post_p1_residency)` when supplied) for joint family/runtime
    resampling on matched family cheap signatures.
    """
    M: int
    n_dev_tasks: int
    transitions: Mapping[Tuple[int, ...], Tuple[Tuple[Tuple[int, ...], float], ...]]
    cheap_pattern_probs: Tuple[Tuple[Tuple[int, ...], float], ...]
    dev_family_blocks: Tuple[Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...], ...]
    dev_fingerprint_sha256: str
    model_version: str = "cond_bit_v3"
    prior_strength: float = 2.0
    cheap_prior_total_mass: float = 1.0
    dev_family_runtime_blocks: Tuple[Tuple[Tuple[Optional[Fr], Optional[Fr]], ...], ...] = ()
    proxy_mode: str = "two_sided"
    dev_halting_rows: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = ()
    unhalted_pass_probs: Tuple[float, ...] = ()
    tri_state_marginals: Tuple[Tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if type(self.proxy_mode) is not str or self.proxy_mode not in VALID_PROXY_MODES:
            raise ValueError(f"proxy_mode must be one of {VALID_PROXY_MODES}, got {self.proxy_mode!r}.")
        all_pats = _all_bitvectors(self.M)
        all_pats_set = set(all_pats)
        if not _is_strict_int(self.n_dev_tasks) or self.n_dev_tasks < 1:
            raise ValueError(f"n_dev_tasks must be positive strict int, got {self.n_dev_tasks!r}.")
        if type(self.dev_fingerprint_sha256) is not str or not _SHA256_RE.match(self.dev_fingerprint_sha256):
            raise ValueError("dev_fingerprint_sha256 must be a valid lowercase 64-hex SHA-256 string.")
        if type(self.model_version) is not str or not self.model_version:
            raise ValueError(f"model_version must be a non-empty strict str, got {self.model_version!r}.")
        ps_fr = _validate_exact_nonneg_fr(self.prior_strength, "prior_strength")
        if ps_fr <= 0:
            raise ValueError(f"prior_strength must be strictly positive, got {self.prior_strength!r}.")
        ps_f = float(ps_fr)
        if not math.isfinite(ps_f) or ps_f <= 0.0:
            raise ValueError(f"prior_strength={self.prior_strength!r} underflows/overflows in float64.")
        cm_fr = _validate_exact_nonneg_fr(self.cheap_prior_total_mass, "cheap_prior_total_mass")
        if cm_fr <= 0:
            raise ValueError(f"cheap_prior_total_mass must be strictly positive, got {self.cheap_prior_total_mass!r}.")
        cm_f = float(cm_fr)
        if not math.isfinite(cm_f) or cm_f <= 0.0:
            raise ValueError(
                f"cheap_prior_total_mass={self.cheap_prior_total_mass!r} underflows/overflows in float64."
            )
        if not ((1.0 / (1.0 + ps_f)) < 1.0):
            raise ValueError(
                f"prior_strength={self.prior_strength!r} is too small for 53-bit float64 family smoothing "
                f"(empirical weight 1/(1+prior_strength) rounds to 1.0, making smoothing unreachable)."
            )
        if not ((1.0 / (1.0 + cm_f)) < 1.0):
            raise ValueError(
                f"cheap_prior_total_mass={self.cheap_prior_total_mass!r} is too small for 53-bit float64 "
                f"family smoothing (empirical weight 1/(1+mass) rounds to 1.0, making smoothing unreachable)."
            )
        if not isinstance(self.transitions, Mapping):
            raise ValueError("transitions must be a Mapping.")

        # Validate complete {0,1}^M keys AND causal-mode target support for every key!
        frozen_trans: Dict[Tuple[int, ...], Tuple[Tuple[Tuple[int, ...], float], ...]] = {}
        raw_keys = list(self.transitions.keys())
        validated_keys = [_validate_bitvector(k, self.M, "transitions key") for k in raw_keys]
        if len(validated_keys) != len(all_pats) or set(validated_keys) != all_pats_set:
            raise ValueError("transitions must define distributions over the complete {0, 1}^M support.")
        key_lookup = {vk: rk for vk, rk in zip(validated_keys, raw_keys)}
        for u in all_pats:
            raw_dist = self.transitions[key_lookup[u]]
            if isinstance(raw_dist, (str, bytes)):
                raise ValueError(f"transitions[{u}] must be a sequence of (target, prob) pairs.")
            dist_items = tuple(raw_dist)
            seen_targets: Dict[Tuple[int, ...], Fr] = {}
            all_target_floats = True
            for item in dist_items:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError(f"transitions[{u}] entries must be (target, prob) pairs.")
                target, prob = item
                if type(prob) is not float:
                    all_target_floats = False
                tv = _validate_bitvector(target, self.M, f"transitions[{u}] target")
                if tv in seen_targets:
                    raise ValueError(f"Duplicate target {tv} in transitions[{u}].")
                pf = _validate_exact_nonneg_fr(prob, f"transitions[{u}][{tv}] prob")
                seen_targets[tv] = pf
            if set(seen_targets.keys()) != all_pats_set:
                raise ValueError(f"transitions[{u}] must cover the complete {{0, 1}}^{self.M} target support.")
            if self.proxy_mode == "over_necessary":
                for tv, pf in seen_targets.items():
                    allowed = all(tv[c] <= u[c] for c in range(self.M))
                    if not allowed and pf > 0:
                        raise CausalProxyViolationError(
                            f"over_necessary transition transitions[{u}][{tv}] has positive prob {pf} violating S* <= S_hat."
                        )
                    if allowed and pf <= 0:
                        raise ValueError(
                            f"over_necessary transition transitions[{u}][{tv}] must have strictly positive mass."
                        )
            elif self.proxy_mode == "under_halting":
                for tv, pf in seen_targets.items():
                    allowed = all(tv[c] >= u[c] for c in range(self.M))
                    if not allowed and pf > 0:
                        raise CausalProxyViolationError(
                            f"under_halting transition transitions[{u}][{tv}] has positive prob {pf} violating S* >= S_hat."
                        )
                    if allowed and pf <= 0:
                        raise ValueError(
                            f"under_halting transition transitions[{u}][{tv}] must have strictly positive mass."
                        )
            frozen_trans[u] = _normalize_and_validate_cdf_dist(
                seen_targets,
                all_pats,
                f"transitions[{u}]",
                require_all_positive=(self.proxy_mode == "two_sided"),
                require_unit_sum=True,
                preserve_unit_floats=all_target_floats,
            )

        # Validate complete {0,1}^M support for cheap_pattern_probs!
        if isinstance(self.cheap_pattern_probs, (str, bytes)):
            raise ValueError("cheap_pattern_probs must be a sequence of (pattern, prob) pairs.")
        raw_cp = tuple(self.cheap_pattern_probs)
        seen_cp: Dict[Tuple[int, ...], Fr] = {}
        all_cp_floats = True
        for item in raw_cp:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("cheap_pattern_probs entries must be (pattern, prob) pairs.")
            pat, prob = item
            if type(prob) is not float:
                all_cp_floats = False
            pv = _validate_bitvector(pat, self.M, "cheap_pattern_probs key")
            if pv in seen_cp:
                raise ValueError(f"Duplicate pattern {pv} in cheap_pattern_probs.")
            pf = _validate_exact_nonneg_fr(prob, "cheap_pattern_probs val")
            seen_cp[pv] = pf
        if set(seen_cp.keys()) != all_pats_set:
            raise ValueError(f"cheap_pattern_probs must cover the complete {{0, 1}}^{self.M} support.")
        norm_cp = _normalize_and_validate_cdf_dist(
            seen_cp,
            all_pats,
            "cheap_pattern_probs",
            require_all_positive=True,
            require_unit_sum=True,
            preserve_unit_floats=all_cp_floats,
        )

        # Validate & deeply freeze dev_family_blocks (strictly intact 3-variant AppWorld families!)
        if isinstance(self.dev_family_blocks, (str, bytes)) or not isinstance(self.dev_family_blocks, (tuple, list)):
            raise ValueError("dev_family_blocks must be a sequence of 3-variant family blocks.")
        frozen_blocks: List[Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]] = []
        for b_idx, blk in enumerate(self.dev_family_blocks):
            if isinstance(blk, (str, bytes)) or not isinstance(blk, (tuple, list)):
                raise ValueError(f"dev_family_blocks[{b_idx}] must be a sequence of 3 (cheap, full) pairs.")
            if len(blk) != APPWORLD_FAMILY_SIZE:
                raise ValueError(
                    f"dev_family_blocks[{b_idx}] has size {len(blk)}; expected exact intact family size {APPWORLD_FAMILY_SIZE}."
                )
            clean_blk: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
            for r_idx, pair in enumerate(blk):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"dev_family_blocks[{b_idx}][{r_idx}] must be a (cheap_row, full_row) pair.")
                c_row = _validate_bitvector(pair[0], self.M, f"dev_family_blocks[{b_idx}][{r_idx}].cheap")
                f_row = _validate_bitvector(pair[1], self.M, f"dev_family_blocks[{b_idx}][{r_idx}].full")
                if self.proxy_mode == "over_necessary" and any(f_row[c] > c_row[c] for c in range(self.M)):
                    raise CausalProxyViolationError(
                        f"over_necessary family block ({b_idx}, {r_idx}) violates S* <= S_hat: cheap={c_row}, full={f_row}."
                    )
                if self.proxy_mode == "under_halting" and any(f_row[c] < c_row[c] for c in range(self.M)):
                    raise CausalProxyViolationError(
                        f"under_halting family block ({b_idx}, {r_idx}) violates S* >= S_hat: cheap={c_row}, full={f_row}."
                    )
                clean_blk.append((c_row, f_row))
            frozen_blocks.append(tuple(clean_blk))
        # Validate & deeply freeze optional paired dev_family_runtime_blocks ((setup_ms, residency) per variant)
        if isinstance(self.dev_family_runtime_blocks, (str, bytes)) or not isinstance(
            self.dev_family_runtime_blocks, (tuple, list)
        ):
            raise ValueError("dev_family_runtime_blocks must be a sequence of 3-variant runtime blocks.")
        frozen_rt_blocks: List[Tuple[Tuple[Optional[Fr], Optional[Fr]], ...]] = []
        if self.dev_family_runtime_blocks:
            if not frozen_blocks:
                raise ValueError("dev_family_runtime_blocks requires non-empty dev_family_blocks.")
            if len(self.dev_family_runtime_blocks) != len(frozen_blocks):
                raise ValueError(
                    f"dev_family_runtime_blocks length ({len(self.dev_family_runtime_blocks)}) "
                    f"!= dev_family_blocks length ({len(frozen_blocks)})."
                )
            has_setup_flag: Optional[bool] = None
            has_res_flag: Optional[bool] = None
            for b_idx, rt_blk in enumerate(self.dev_family_runtime_blocks):
                if isinstance(rt_blk, (str, bytes)) or not isinstance(rt_blk, (tuple, list)):
                    raise ValueError(
                        f"dev_family_runtime_blocks[{b_idx}] must be a sequence of {APPWORLD_FAMILY_SIZE} pairs."
                    )
                if len(rt_blk) != APPWORLD_FAMILY_SIZE:
                    raise ValueError(
                        f"dev_family_runtime_blocks[{b_idx}] has size {len(rt_blk)}; "
                        f"expected {APPWORLD_FAMILY_SIZE}."
                    )
                clean_rt: List[Tuple[Optional[Fr], Optional[Fr]]] = []
                for r_idx, pair in enumerate(rt_blk):
                    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                        raise ValueError(
                            f"dev_family_runtime_blocks[{b_idx}][{r_idx}] must be a (cold_setup_ms, residency) pair."
                        )
                    raw_s, raw_r = pair
                    s_val = None if raw_s is None else _validate_exact_nonneg_fr(
                        raw_s, f"dev_family_runtime_blocks[{b_idx}][{r_idx}].cold_setup_ms"
                    )
                    r_val = None if raw_r is None else _validate_exact_unit_fr(
                        raw_r, f"dev_family_runtime_blocks[{b_idx}][{r_idx}].post_p1_residency"
                    )
                    if s_val is None and r_val is None:
                        raise ValueError(
                            f"dev_family_runtime_blocks[{b_idx}][{r_idx}] must supply at least one runtime covariate."
                        )
                    if has_setup_flag is None:
                        has_setup_flag = s_val is not None
                        has_res_flag = r_val is not None
                    elif (s_val is not None) != has_setup_flag or (r_val is not None) != has_res_flag:
                        raise ValueError(
                            "dev_family_runtime_blocks must provide consistent covariate fields across all tasks."
                        )
                    clean_rt.append((s_val, r_val))
                frozen_rt_blocks.append(tuple(clean_rt))

        if frozen_blocks:
            if sum(len(blk) for blk in frozen_blocks) != self.n_dev_tasks:
                raise ValueError(
                    f"Contradictory dev_family_blocks: {sum(len(blk) for blk in frozen_blocks)} rows "
                    f"disagrees with n_dev_tasks={self.n_dev_tasks}."
                )
            if frozen_rt_blocks:
                paired_sorted = sorted(
                    zip(frozen_blocks, frozen_rt_blocks),
                    key=lambda item: (
                        item[0],
                        tuple(
                            (
                                (0, Fr(0)) if s is None else (1, s),
                                (0, Fr(0)) if r is None else (1, r),
                            )
                            for s, r in item[1]
                        ),
                    ),
                )
                frozen_blocks = [p[0] for p in paired_sorted]
                frozen_rt_blocks = [p[1] for p in paired_sorted]
            else:
                frozen_blocks.sort()
            sig_counts: Dict[Tuple[Tuple[int, ...], ...], int] = {}
            for blk in frozen_blocks:
                c_sig = tuple(c_row for c_row, _ in blk)
                sig_counts[c_sig] = sig_counts.get(c_sig, 0) + 1
            max_sig_cnt = max(sig_counts.values())
            if not ((max_sig_cnt / (max_sig_cnt + ps_f)) < 1.0):
                raise ValueError(
                    f"prior_strength={self.prior_strength!r} is too small for 53-bit float64 family smoothing "
                    f"at matched signature count {max_sig_cnt} (empirical weight rounds to 1.0)."
                )
            n_dev_fams = len(frozen_blocks)
            if not ((n_dev_fams / (n_dev_fams + cm_f)) < 1.0):
                raise ValueError(
                    f"cheap_prior_total_mass={self.cheap_prior_total_mass!r} is too small for 53-bit float64 "
                    f"family smoothing at {n_dev_fams} dev families (empirical weight rounds to 1.0)."
                )

        # Validate Theorem 2a under_halting structures strictly!
        frozen_h_rows: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = ()
        frozen_unh_probs: Tuple[float, ...] = ()
        frozen_tri_marg: Tuple[Tuple[float, float, float], ...] = ()
        if self.proxy_mode == "under_halting":
            if isinstance(self.dev_halting_rows, (str, bytes)) or not isinstance(self.dev_halting_rows, (tuple, list)):
                raise ValueError("under_halting mode requires dev_halting_rows sequence of (cheap, halted, full) triples.")
            if len(self.dev_halting_rows) != self.n_dev_tasks:
                raise ValueError(
                    f"dev_halting_rows length ({len(self.dev_halting_rows)}) != n_dev_tasks ({self.n_dev_tasks})."
                )
            clean_h_rows: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []
            uh_counts: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}
            for r_i, triple in enumerate(self.dev_halting_rows):
                if not isinstance(triple, (tuple, list)) or len(triple) != 3:
                    raise ValueError(f"dev_halting_rows[{r_i}] must be a (cheap, halted, full) triple.")
                u_r = _validate_bitvector(triple[0], self.M, f"dev_halting_rows[{r_i}].cheap")
                h_r = _validate_bitvector(triple[1], self.M, f"dev_halting_rows[{r_i}].halted")
                v_r = _validate_bitvector(triple[2], self.M, f"dev_halting_rows[{r_i}].full")
                for c in range(self.M):
                    if h_r[c] == 0 and u_r[c] != 0:
                        raise CausalProxyViolationError(
                            f"dev_halting_rows[{r_i}] col {c}: halted=0 requires conservative cheap=0, got {u_r[c]}."
                        )
                    if h_r[c] == 1 and v_r[c] != u_r[c]:
                        raise CausalProxyViolationError(
                            f"dev_halting_rows[{r_i}] col {c}: halted=1 requires full==cheap ({u_r[c]}), got {v_r[c]}."
                        )
                clean_h_rows.append((u_r, h_r, v_r))
                uh_counts[(u_r, h_r)] = uh_counts.get((u_r, h_r), 0) + 1
            clean_h_rows.sort()
            frozen_h_rows = tuple(clean_h_rows)
            max_uh = max(uh_counts.values())
            if not ((max_uh / (max_uh + ps_f)) < 1.0):
                raise ValueError(f"prior_strength={self.prior_strength!r} too small for halting row smoothing.")
            if not ((self.n_dev_tasks / (self.n_dev_tasks + cm_f)) < 1.0):
                raise ValueError(f"cheap_prior_total_mass={self.cheap_prior_total_mass!r} too small for halting row smoothing.")

            if isinstance(self.unhalted_pass_probs, (str, bytes)) or len(self.unhalted_pass_probs) != self.M:
                raise ValueError(f"under_halting requires length-{self.M} unhalted_pass_probs in (0, 1).")
            u_probs: List[float] = []
            for c, p_raw in enumerate(self.unhalted_pass_probs):
                p_fr = _to_strict_unit_fraction(p_raw, f"unhalted_pass_probs[{c}]")
                p_f = float(p_fr)
                if (1.0 + p_f) <= 1.0 or (1.0 + (1.0 - p_f)) <= 1.0:
                    raise ValueError(f"unhalted_pass_probs[{c}]={p_raw!r} underflows float64 Bernoulli support.")
                u_probs.append(p_f)
            frozen_unh_probs = tuple(u_probs)

            if isinstance(self.tri_state_marginals, (str, bytes)) or len(self.tri_state_marginals) != self.M:
                raise ValueError(f"under_halting requires length-{self.M} tri_state_marginals triples.")
            t_margs: List[Tuple[float, float, float]] = []
            for c, triple_p in enumerate(self.tri_state_marginals):
                if not isinstance(triple_p, (tuple, list)) or len(triple_p) != 3:
                    raise ValueError(f"tri_state_marginals[{c}] must be a (p_unhalt, p_halt0, p_halt1) triple.")
                ps_c = [_to_strict_unit_fraction(v, f"tri_state_marginals[{c}][{k}]") for k, v in enumerate(triple_p)]
                tot_c = sum(ps_c, Fr(0))
                if abs(float(tot_c) - 1.0) > 1e-6:
                    raise ValueError(f"tri_state_marginals[{c}] must sum to 1.0, got {float(tot_c)}.")
                norm_c = tuple(float(p / tot_c) for p in ps_c)
                if any((1.0 + pf) <= 1.0 for pf in norm_c):
                    raise ValueError(f"tri_state_marginals[{c}] has underflowed probability bin.")
                t_margs.append((norm_c[0], norm_c[1], norm_c[2]))
            frozen_tri_marg = tuple(t_margs)
        else:
            if self.dev_halting_rows or self.unhalted_pass_probs or self.tri_state_marginals:
                raise ValueError(
                    f"dev_halting_rows, unhalted_pass_probs, and tri_state_marginals are only valid for "
                    f"proxy_mode='under_halting', got proxy_mode={self.proxy_mode!r}."
                )

        # Deeply freeze EVERY container so post-construction mutation is impossible!
        object.__setattr__(self, "transitions", MappingProxyType(frozen_trans))
        object.__setattr__(self, "cheap_pattern_probs", norm_cp)
        object.__setattr__(self, "dev_family_blocks", tuple(frozen_blocks))
        object.__setattr__(self, "dev_family_runtime_blocks", tuple(frozen_rt_blocks))
        object.__setattr__(self, "prior_strength", ps_f)
        object.__setattr__(self, "cheap_prior_total_mass", cm_f)
        object.__setattr__(self, "dev_halting_rows", frozen_h_rows)
        object.__setattr__(self, "unhalted_pass_probs", frozen_unh_probs)
        object.__setattr__(self, "tri_state_marginals", frozen_tri_marg)

    @property
    def canonical_law_sha256(self) -> str:
        """
        Lossless cryptographic digest of the ACTUAL frozen probability law.
        Preserves exact `canonical_law_v2` byte-for-byte for default `proxy_mode='two_sided'`,
        and upgrades to `canonical_law_v3` binding causal mode and halting structures for Theorem 2.
        """
        all_pats = _all_bitvectors(self.M)
        law_obj: Dict[str, Any] = {
            "version": "canonical_law_v2" if self.proxy_mode == "two_sided" else "canonical_law_v3",
            "model_version": self.model_version,
            "M": self.M,
            "n_dev_tasks": self.n_dev_tasks,
            "prior_strength": _exact_rational_str(self.prior_strength),
            "cheap_prior_total_mass": _exact_rational_str(self.cheap_prior_total_mass),
            "transitions": [
                [list(u), [[list(v), _exact_rational_str(p)] for v, p in self.transitions[u]]]
                for u in all_pats
            ],
            "cheap_pattern_probs": [
                [list(u), _exact_rational_str(p)] for u, p in self.cheap_pattern_probs
            ],
            "dev_family_blocks": [
                [[list(c_row), list(f_row)] for c_row, f_row in blk]
                for blk in self.dev_family_blocks
            ],
        }
        if self.proxy_mode != "two_sided":
            law_obj["proxy_mode"] = self.proxy_mode
        if self.dev_halting_rows:
            law_obj["dev_halting_rows"] = [
                [list(u), list(h), list(v)] for u, h, v in self.dev_halting_rows
            ]
            law_obj["unhalted_pass_probs"] = [_exact_rational_str(p) for p in self.unhalted_pass_probs]
            law_obj["tri_state_marginals"] = [
                [_exact_rational_str(x) for x in triple] for triple in self.tri_state_marginals
            ]
        if self.dev_family_runtime_blocks:
            law_obj["dev_family_runtime_blocks"] = [
                [
                    [
                        None if s is None else _exact_rational_str(s),
                        None if r is None else _exact_rational_str(r),
                    ]
                    for s, r in rt_blk
                ]
                for rt_blk in self.dev_family_runtime_blocks
            ]
        payload = json.dumps(law_obj, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _draw_exact_bernoulli(prob: Fr, rng: random.Random) -> bool:
        """
        Exact arbitrary-precision rational Bernoulli(prob) draw with zero 53-bit lattice bias:
        uses `rng.randrange(prob.denominator) < prob.numerator` on standard `random.Random`
        (exact probability `num / den` even when `den > 2^1200`), falling back to `Fr(rng.random()) < prob`
        only for minimal `.random()`-only stubs without `randrange`.
        """
        if prob <= 0:
            return False
        if prob >= 1:
            return True
        if hasattr(rng, "randrange"):
            return bool(rng.randrange(prob.denominator) < prob.numerator)
        return Fr(rng.random()) < prob

    @staticmethod
    def _draw_weighted_index(weights: Sequence[Fr], rng: random.Random) -> int:
        """
        Exact arbitrary-precision rational discrete draw over strictly positive rational weights:
        scales weights by their exact LCM into positive integers and samples via `rng.randrange(total_int)`
        so every strictly positive rational bin receives its EXACT probability `w_i / sum(w)` with zero
        53-bit float lattice distortion.
        """
        pos_entries = [(idx, w) for idx, w in enumerate(weights) if w > 0]
        if not pos_entries:
            raise ValueError("Weighted index draw requires strictly positive total weight.")
        if len(pos_entries) == 1:
            return pos_entries[0][0]
        lcd = math.lcm(*(w.denominator for _, w in pos_entries))
        int_entries = [(idx, int(w * lcd)) for idx, w in pos_entries]
        total_int = sum(iw for _, iw in int_entries)
        if hasattr(rng, "randrange"):
            ticket = rng.randrange(total_int)
            acc = 0
            for idx, iw in int_entries:
                acc += iw
                if ticket < acc:
                    return idx
            return int_entries[-1][0]
        u_fr = Fr(rng.random()) * total_int
        acc_f = 0
        for idx, iw in int_entries:
            acc_f += iw
            if u_fr < acc_f:
                return idx
        return int_entries[-1][0]

    def _draw_from_dist(
        self, dist: Tuple[Tuple[Tuple[int, ...], float], ...], rng: random.Random
    ) -> Tuple[int, ...]:
        """Half-open CDF sampling (u < cumulative) that strictly skips zero-mass bins."""
        u = rng.random()
        acc = 0.0
        last_pos: Optional[Tuple[int, ...]] = None
        for target, prob in dist:
            if prob <= 0.0:
                continue
            last_pos = target
            acc += prob
            if u < acc:
                return target
        assert last_pos is not None
        return last_pos

    def sample_full_matrix(
        self,
        cheap: Sequence[Sequence[int]],
        rng: random.Random,
        family_ids: Optional[Sequence[str]] = None,
        per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
        per_task_post_p1_residency: Optional[Sequence[Any]] = None,
        halted_mask: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[Tuple[int, ...], ...]:
        """
        Sample a strictly binary N x M full matrix S* ~ P_hat(S* | cheap, [halted_mask], runtime_covariates).
          - When `proxy_mode == 'under_halting'`: requires `halted_mask`, enforces halting invariance
            (H=1 => S*=cheap, H=0 => cheap=0) fail-closed, and resamples unhalted coordinates from
            matched calibration `(cheap, halted)` rows with exact-rational Dirichlet smoothing
            `n_matched / (n_matched + prior_strength)` + factorized `unhalted_pass_probs` fallback.
          - When `proxy_mode == 'over_necessary'`: every transition row has exact zero mass outside
            `{v <= cheap}`, so every sampled S* satisfies `S* <= cheap` deterministically.
          - When `family_ids` and `dev_family_blocks` are available (for two_sided / over_necessary),
            draws from the Dirichlet-smoothed family-block / runtime-kernel mixture.
        """
        ch = _materialize_binary_matrix(cheap, "cheap", expected_M=self.M)
        N = len(ch)
        pt_setup: Optional[Tuple[Fr, ...]] = None
        if per_task_cold_setup_ms is not None:
            if isinstance(per_task_cold_setup_ms, (str, bytes)) or len(per_task_cold_setup_ms) != N:
                raise ValueError(f"per_task_cold_setup_ms must have length N={N}.")
            pt_setup = tuple(
                _validate_exact_nonneg_fr(v, f"per_task_cold_setup_ms[{i}]")
                for i, v in enumerate(per_task_cold_setup_ms)
            )
        pt_res: Optional[Tuple[Fr, ...]] = None
        if per_task_post_p1_residency is not None:
            if isinstance(per_task_post_p1_residency, (str, bytes)) or len(per_task_post_p1_residency) != N:
                raise ValueError(f"per_task_post_p1_residency must have length N={N}.")
            pt_res = tuple(
                _validate_exact_unit_fr(v, f"per_task_post_p1_residency[{i}]")
                for i, v in enumerate(per_task_post_p1_residency)
            )
        if self.proxy_mode == "under_halting":
            if halted_mask is None:
                raise ValueError("sample_full_matrix requires halted_mask when proxy_mode='under_halting'.")
            hm = _materialize_binary_matrix(halted_mask, "halted_mask", expected_N=N, expected_M=self.M)
            for i in range(N):
                for c in range(self.M):
                    if hm[i][c] == 0 and ch[i][c] != 0:
                        raise CausalProxyViolationError(
                            f"halted_mask[{i}][{c}]=0 requires conservative cheap[{i}][{c}]=0, got {ch[i][c]}."
                        )
            by_uh: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[Tuple[int, ...]]] = {}
            for u_r, h_r, v_r in self.dev_halting_rows:
                by_uh.setdefault((u_r, h_r), []).append(v_r)
            ps_fr = Fr(self.prior_strength)
            unh_frs = tuple(Fr(p) for p in self.unhalted_pass_probs)
            out_h: List[Tuple[int, ...]] = []
            for i in range(N):
                u_i = ch[i]
                h_i = hm[i]
                if all(h_i):
                    out_h.append(u_i)
                    continue
                matched_v = by_uh.get((u_i, h_i))
                if matched_v:
                    n_m = len(matched_v)
                    p_emp = Fr(n_m, 1) / (Fr(n_m, 1) + ps_fr)
                    if self._draw_exact_bernoulli(p_emp, rng):
                        out_h.append(matched_v[rng.randrange(n_m)])
                        continue
                row_v = tuple(
                    u_i[c] if h_i[c] == 1 else (1 if self._draw_exact_bernoulli(unh_frs[c], rng) else 0)
                    for c in range(self.M)
                )
                out_h.append(row_v)
            return tuple(out_h)
        if halted_mask is not None:
            raise ValueError(f"halted_mask is only valid when proxy_mode='under_halting', got {self.proxy_mode!r}.")
        if family_ids is not None and self.dev_family_blocks:
            if isinstance(family_ids, (str, bytes)):
                raise ValueError("family_ids must be a sequence of non-empty strings.")
            fids = tuple(family_ids)
            if len(fids) != N or any(type(f) is not str or not f for f in fids):
                raise ValueError("family_ids must be a length-N sequence of non-empty strings.")
            has_rt = bool(self.dev_family_runtime_blocks)
            setup_range = Fr(0)
            res_range = Fr(0)
            if has_rt:
                s_vals = [s for blk in self.dev_family_runtime_blocks for s, _ in blk if s is not None]
                if s_vals:
                    setup_range = max(s_vals) - min(s_vals)
                r_vals = [r for blk in self.dev_family_runtime_blocks for _, r in blk if r is not None]
                if r_vals:
                    res_range = max(r_vals) - min(r_vals)
            use_rt_cond = has_rt and (
                (pt_setup is not None and setup_range > 0)
                or (pt_res is not None and res_range > 0)
            )
            by_cheap_sig: Dict[
                Tuple[Tuple[int, ...], ...],
                List[Tuple[Tuple[Tuple[int, ...], ...], Optional[Tuple[Tuple[Optional[Fr], Optional[Fr]], ...]]]],
            ] = {}
            for b_idx, block in enumerate(self.dev_family_blocks):
                c_sig = tuple(c_row for c_row, _ in block)
                f_sig = tuple(f_row for _, f_row in block)
                rt_sig = self.dev_family_runtime_blocks[b_idx] if has_rt else None
                by_cheap_sig.setdefault(c_sig, []).append((f_sig, rt_sig))

            out_rows: List[Optional[Tuple[int, ...]]] = [None] * N
            fam_positions: Dict[str, List[int]] = {}
            for i, fid in enumerate(fids):
                fam_positions.setdefault(fid, []).append(i)
            ps_fr = Fr(self.prior_strength)
            for fid, pos_list in fam_positions.items():
                if len(pos_list) != APPWORLD_FAMILY_SIZE:
                    raise ValueError(
                        f"Family {fid!r} has {len(pos_list)} variants; expected exact intact family size {APPWORLD_FAMILY_SIZE}."
                    )
                c_sig = tuple(ch[i] for i in pos_list)
                matched = by_cheap_sig.get(c_sig)
                if matched:
                    if not use_rt_cond:
                        n_matched = len(matched)
                        p_emp_fr = Fr(n_matched, 1) / (Fr(n_matched, 1) + ps_fr)
                        if self._draw_exact_bernoulli(p_emp_fr, rng):
                            chosen_block = matched[rng.randrange(n_matched)][0]
                            for idx_in_blk, row_idx in enumerate(pos_list):
                                out_rows[row_idx] = chosen_block[idx_in_blk]
                        else:
                            for row_idx in pos_list:
                                out_rows[row_idx] = self._draw_from_dist(self.transitions[ch[row_idx]], rng)
                    else:
                        weights: List[Fr] = []
                        for _f_sig, rt_sig in matched:
                            assert rt_sig is not None
                            d_parts: List[Fr] = []
                            if pt_setup is not None and setup_range > 0 and rt_sig[0][0] is not None:
                                d_s = sum(
                                    (abs(pt_setup[row_idx] - rt_sig[k][0]) for k, row_idx in enumerate(pos_list)),  # type: ignore[operator]
                                    Fr(0),
                                ) / (APPWORLD_FAMILY_SIZE * setup_range)
                                d_parts.append(d_s)
                            if pt_res is not None and res_range > 0 and rt_sig[0][1] is not None:
                                d_r = sum(
                                    (abs(pt_res[row_idx] - rt_sig[k][1]) for k, row_idx in enumerate(pos_list)),  # type: ignore[operator]
                                    Fr(0),
                                ) / (APPWORLD_FAMILY_SIZE * res_range)
                                d_parts.append(d_r)
                            d_b = sum(d_parts, Fr(0)) / len(d_parts) if d_parts else Fr(0)
                            scaled_d = Fr(8, 1) * d_b
                            weights.append(Fr(1, 1) / (Fr(1, 1) + scaled_d * scaled_d))
                        eff_n = sum(weights, Fr(0))
                        p_emp_rt_fr = eff_n / (eff_n + ps_fr)
                        if self._draw_exact_bernoulli(p_emp_rt_fr, rng):
                            chosen_idx = self._draw_weighted_index(weights, rng)
                            chosen_block = matched[chosen_idx][0]
                            for idx_in_blk, row_idx in enumerate(pos_list):
                                out_rows[row_idx] = chosen_block[idx_in_blk]
                        else:
                            for row_idx in pos_list:
                                out_rows[row_idx] = self._draw_from_dist(self.transitions[ch[row_idx]], rng)
                else:
                    for row_idx in pos_list:
                        out_rows[row_idx] = self._draw_from_dist(self.transitions[ch[row_idx]], rng)
            res_fam = tuple(r for r in out_rows if r is not None)
            if self.proxy_mode == "over_necessary":
                for i in range(N):
                    for c in range(self.M):
                        if res_fam[i][c] > ch[i][c]:
                            raise CausalProxyViolationError(
                                f"Sampled family OC matrix violated S* <= S_hat at ({i}, {c})."
                            )
            return res_fam

        res_iid = tuple(self._draw_from_dist(self.transitions[row], rng) for row in ch)
        if self.proxy_mode == "over_necessary":
            for i in range(N):
                for c in range(self.M):
                    if res_iid[i][c] > ch[i][c]:
                        raise CausalProxyViolationError(
                            f"Sampled OC matrix violated S* <= S_hat at ({i}, {c})."
                        )
        return res_iid

    def sample_cheap_matrix_with_runtime(
        self, N: int, rng: random.Random, use_family_blocks: bool = False
    ) -> Tuple[
        Tuple[Tuple[int, ...], ...],
        Optional[Tuple[str, ...]],
        Optional[Tuple[Fr, ...]],
        Optional[Tuple[Fr, ...]],
    ]:
        """
        Jointly sample an N x M synthetic cheap matrix alongside paired family-block runtime
        covariates `(per_task_cold_setup_ms, per_task_post_p1_residency)` when `use_family_blocks=True`
        and `dev_family_runtime_blocks` is populated (otherwise returns `(rows, fids, None, None)`
        consuming the exact same RNG sequence as `sample_cheap_matrix`).
        """
        if not _is_strict_int(N) or N < 1:
            raise ValueError(f"N must be positive strict int, got {N!r}.")
        if type(use_family_blocks) is not bool:
            raise ValueError("use_family_blocks must be strict bool.")
        if use_family_blocks and self.dev_family_blocks and self.dev_family_runtime_blocks:
            if N % APPWORLD_FAMILY_SIZE != 0:
                raise ValueError(
                    f"Family-block sampling requires N to be a multiple of {APPWORLD_FAMILY_SIZE} "
                    f"(refusing to truncate intact families), got N={N}."
                )
            rows: List[Tuple[int, ...]] = []
            fids: List[str] = []
            has_setup = self.dev_family_runtime_blocks[0][0][0] is not None
            has_res = self.dev_family_runtime_blocks[0][0][1] is not None
            setups: List[Fr] = []
            resids: List[Fr] = []
            n_fams = N // APPWORLD_FAMILY_SIZE
            n_dev_fams = len(self.dev_family_blocks)
            p_emp_fam_fr = Fr(n_dev_fams, 1) / (Fr(n_dev_fams, 1) + Fr(self.cheap_prior_total_mass))
            for fam_idx in range(n_fams):
                fam_name = f"sim_fam_{fam_idx}"
                if self._draw_exact_bernoulli(p_emp_fam_fr, rng):
                    b_idx = rng.randrange(n_dev_fams)
                    blk = self.dev_family_blocks[b_idx]
                    rt_blk = self.dev_family_runtime_blocks[b_idx]
                    for (c_row, _), (s_v, r_v) in zip(blk, rt_blk):
                        rows.append(c_row)
                        fids.append(fam_name)
                        if has_setup:
                            assert s_v is not None
                            setups.append(s_v)
                        if has_res:
                            assert r_v is not None
                            resids.append(r_v)
                else:
                    rt_blk = self.dev_family_runtime_blocks[rng.randrange(n_dev_fams)]
                    for s_v, r_v in rt_blk:
                        rows.append(self._draw_from_dist(self.cheap_pattern_probs, rng))
                        fids.append(fam_name)
                        if has_setup:
                            assert s_v is not None
                            setups.append(s_v)
                        if has_res:
                            assert r_v is not None
                            resids.append(r_v)
            return (
                tuple(rows),
                tuple(fids),
                tuple(setups) if has_setup else None,
                tuple(resids) if has_res else None,
            )
        rows_base, fids_base = self.sample_cheap_matrix(N, rng, use_family_blocks=use_family_blocks)
        return rows_base, fids_base, None, None

    def sample_cheap_matrix(
        self, N: int, rng: random.Random, use_family_blocks: bool = False
    ) -> Tuple[Tuple[Tuple[int, ...], ...], Optional[Tuple[str, ...]]]:
        """
        Sample an N x M synthetic cheap matrix. When `use_family_blocks=True` and dev family blocks
        are present, requires `N` to be an exact multiple of 3 (never truncating an intact family!)
        and draws each 3-variant family from the smoothed mixture: empirical dev family block with
        probability n_dev_fams / (n_dev_fams + cheap_prior_total_mass), otherwise 3 rows from
        `self.cheap_pattern_probs`.
        """
        if not _is_strict_int(N) or N < 1:
            raise ValueError(f"N must be positive strict int, got {N!r}.")
        if type(use_family_blocks) is not bool:
            raise ValueError("use_family_blocks must be strict bool.")
        if use_family_blocks and self.dev_family_blocks:
            if N % APPWORLD_FAMILY_SIZE != 0:
                raise ValueError(
                    f"Family-block sampling requires N to be a multiple of {APPWORLD_FAMILY_SIZE} "
                    f"(refusing to truncate intact families), got N={N}."
                )
            rows: List[Tuple[int, ...]] = []
            fids: List[str] = []
            n_fams = N // APPWORLD_FAMILY_SIZE
            n_dev_fams = len(self.dev_family_blocks)
            p_emp_fam_fr = Fr(n_dev_fams, 1) / (Fr(n_dev_fams, 1) + Fr(self.cheap_prior_total_mass))
            for fam_idx in range(n_fams):
                fam_name = f"sim_fam_{fam_idx}"
                if self._draw_exact_bernoulli(p_emp_fam_fr, rng):
                    blk = self.dev_family_blocks[rng.randrange(n_dev_fams)]
                    for c_row, _ in blk:
                        rows.append(c_row)
                        fids.append(fam_name)
                else:
                    for _ in range(APPWORLD_FAMILY_SIZE):
                        rows.append(self._draw_from_dist(self.cheap_pattern_probs, rng))
                        fids.append(fam_name)
            return tuple(rows), tuple(fids)
        return tuple(self._draw_from_dist(self.cheap_pattern_probs, rng) for _ in range(N)), None

    def sample_cheap_and_halted_matrix(
        self, N: int, rng: random.Random
    ) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]:
        """
        Jointly sample an N x M synthetic `(cheap, halted_mask)` pair for Theorem 2a (`under_halting`)
        from the Dirichlet-smoothed mixture of calibration `(u, h)` rows (`n_dev / (n_dev + c_mass)`)
        and factorized 3-state marginals `(p_unhalt, p_halt0, p_halt1)`. Guaranteed `H=0 => cheap=0`.
        """
        if self.proxy_mode != "under_halting":
            raise ValueError(
                f"sample_cheap_and_halted_matrix requires proxy_mode='under_halting', got {self.proxy_mode!r}."
            )
        if not _is_strict_int(N) or N < 1:
            raise ValueError(f"N must be positive strict int, got {N!r}.")
        n_dev = len(self.dev_halting_rows)
        p_emp_fr = Fr(n_dev, 1) / (Fr(n_dev, 1) + Fr(self.cheap_prior_total_mass))
        tri_frs = tuple(tuple(Fr(x) for x in triple) for triple in self.tri_state_marginals)
        cheap_rows: List[Tuple[int, ...]] = []
        halted_rows: List[Tuple[int, ...]] = []
        for _ in range(N):
            if self._draw_exact_bernoulli(p_emp_fr, rng):
                u_r, h_r, _ = self.dev_halting_rows[rng.randrange(n_dev)]
                cheap_rows.append(u_r)
                halted_rows.append(h_r)
            else:
                u_list: List[int] = []
                h_list: List[int] = []
                for c in range(self.M):
                    st = self._draw_weighted_index(tri_frs[c], rng)
                    if st == 0:
                        u_list.append(0)
                        h_list.append(0)
                    elif st == 1:
                        u_list.append(0)
                        h_list.append(1)
                    else:
                        u_list.append(1)
                        h_list.append(1)
                cheap_rows.append(tuple(u_list))
                halted_rows.append(tuple(h_list))
        return tuple(cheap_rows), tuple(halted_rows)


def fit_transition_model_from_dev(
    dev_cheap: Sequence[Sequence[int]],
    dev_full: Sequence[Sequence[int]],
    prior_strength: float = 2.0,
    dev_family_ids: Optional[Sequence[str]] = None,
    cheap_prior_total_mass: float = 1.0,
    dev_task_cold_setup_ms: Optional[Sequence[Any]] = None,
    dev_task_post_p1_residency: Optional[Sequence[Any]] = None,
    proxy_mode: str = "two_sided",
    dev_halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> ConditionalBitTransitionModel:
    """
    Fit a deeply immutable, numerically stable binary-compatible Dirichlet-smoothed transition model
    strictly from dev matrices (never reading held-out test data!).
      - `proxy_mode='two_sided'` (default): Theorem 1 full `{0, 1}^M` support (bit-for-bit unchanged).
      - `proxy_mode='over_necessary'`: Theorem 2b (`CPPS-OC`) fail-closed causal envelope `S* <= S_hat`.
      - `proxy_mode='under_halting'`: Theorem 2a (`CPPS-HC`) fail-closed halting envelope requiring
        `dev_halted_mask` (`H=1 => S*=S_hat`, `H=0 => S_hat=0`).
    """
    if type(proxy_mode) is not str or proxy_mode not in VALID_PROXY_MODES:
        raise ValueError(f"proxy_mode must be one of {VALID_PROXY_MODES}, got {proxy_mode!r}.")
    ch = _materialize_binary_matrix(dev_cheap, "dev_cheap")
    N = len(ch)
    M = len(ch[0])
    fu = _materialize_binary_matrix(dev_full, "dev_full", expected_N=N, expected_M=M)
    hm: Optional[Tuple[Tuple[int, ...], ...]] = None
    if proxy_mode == "under_halting":
        if dev_halted_mask is None:
            raise ValueError("proxy_mode='under_halting' requires dev_halted_mask.")
        hm = _materialize_binary_matrix(dev_halted_mask, "dev_halted_mask", expected_N=N, expected_M=M)
        for i in range(N):
            for c in range(M):
                if hm[i][c] == 0 and ch[i][c] != 0:
                    raise CausalProxyViolationError(
                        f"Calibration cell ({i}, {c}) violates conservative halting proxy: halted=0 but cheap={ch[i][c]}."
                    )
                if hm[i][c] == 1 and fu[i][c] != ch[i][c]:
                    raise CausalProxyViolationError(
                        f"Calibration cell ({i}, {c}) violates halting invariance: halted=1, cheap={ch[i][c]} != full={fu[i][c]}."
                    )
    else:
        if dev_halted_mask is not None:
            raise ValueError(f"dev_halted_mask is only valid for proxy_mode='under_halting', got {proxy_mode!r}.")
        if proxy_mode == "over_necessary":
            for i in range(N):
                for c in range(M):
                    if fu[i][c] > ch[i][c]:
                        raise CausalProxyViolationError(
                            f"Calibration cell ({i}, {c}) violates over_necessary envelope: cheap={ch[i][c]} < full={fu[i][c]}."
                        )

    alpha = _validate_finite_nonneg(prior_strength, "prior_strength")
    if alpha <= 0.0:
        raise ValueError("prior_strength must be strictly positive.")
    c_mass = _validate_finite_nonneg(cheap_prior_total_mass, "cheap_prior_total_mass")
    if c_mass <= 0.0:
        raise ValueError("cheap_prior_total_mass must be strictly positive.")
    if (dev_task_cold_setup_ms is not None or dev_task_post_p1_residency is not None) and dev_family_ids is None:
        raise ValueError(
            "dev_task_cold_setup_ms and dev_task_post_p1_residency require dev_family_ids "
            "for intact family-block runtime coupling."
        )
    dev_pt_setup: Optional[Tuple[Fr, ...]] = None
    if dev_task_cold_setup_ms is not None:
        if isinstance(dev_task_cold_setup_ms, (str, bytes)) or len(dev_task_cold_setup_ms) != N:
            raise ValueError(f"dev_task_cold_setup_ms must have length N={N}.")
        dev_pt_setup = tuple(
            _validate_exact_nonneg_fr(v, f"dev_task_cold_setup_ms[{i}]")
            for i, v in enumerate(dev_task_cold_setup_ms)
        )
    dev_pt_res: Optional[Tuple[Fr, ...]] = None
    if dev_task_post_p1_residency is not None:
        if isinstance(dev_task_post_p1_residency, (str, bytes)) or len(dev_task_post_p1_residency) != N:
            raise ValueError(f"dev_task_post_p1_residency must have length N={N}.")
        dev_pt_res = tuple(
            _validate_exact_unit_fr(v, f"dev_task_post_p1_residency[{i}]")
            for i, v in enumerate(dev_task_post_p1_residency)
        )

    all_pats = _all_bitvectors(M)

    p_0to1: List[float] = []
    p_1to0: List[float] = []
    for c in range(M):
        n0 = sum(1 for i in range(N) if ch[i][c] == 0)
        n1 = N - n0
        f01 = sum(1 for i in range(N) if ch[i][c] == 0 and fu[i][c] == 1)
        f10 = sum(1 for i in range(N) if ch[i][c] == 1 and fu[i][c] == 0)
        p_0to1.append(0.0 if proxy_mode == "over_necessary" else (f01 + 0.5) / (n0 + 1.0))
        p_1to0.append(0.0 if proxy_mode == "under_halting" else (f10 + 0.5) / (n1 + 1.0))

    joint_counts: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {u: {} for u in all_pats}
    cheap_counts: Dict[Tuple[int, ...], int] = {u: 0 for u in all_pats}
    for i in range(N):
        u = ch[i]
        v = fu[i]
        cheap_counts[u] += 1
        joint_counts[u][v] = joint_counts[u].get(v, 0) + 1

    transitions: Dict[Tuple[int, ...], Tuple[Tuple[Tuple[int, ...], float], ...]] = {}
    for u in all_pats:
        prior_map: Dict[Tuple[int, ...], float] = {}
        for v in all_pats:
            if proxy_mode == "over_necessary" and any(v[c] > u[c] for c in range(M)):
                prior_map[v] = 0.0
                continue
            if proxy_mode == "under_halting" and any(v[c] < u[c] for c in range(M)):
                prior_map[v] = 0.0
                continue
            pv = 1.0
            for c in range(M):
                if u[c] == 0:
                    pv *= p_0to1[c] if v[c] == 1 else (1.0 - p_0to1[c])
                else:
                    pv *= p_1to0[c] if v[c] == 0 else (1.0 - p_1to0[c])
            prior_map[v] = pv
        try:
            norm_prior = _normalize_and_validate_cdf_dist(
                prior_map,
                all_pats,
                f"Factorized transition prior for u={u}",
                require_unit_sum=False,
                require_all_positive=(proxy_mode == "two_sided"),
            )
        except ValueError as exc:
            raise ValueError(
                f"Factorized transition prior for u={u} produces an unsampleable/underflowed "
                f"CDF bin in float64 for M={M}: {exc}"
            ) from exc

        n_u = cheap_counts[u]
        if n_u == 0:
            transitions[u] = norm_prior
        else:
            w_emp = n_u / (n_u + alpha)
            w_pri = alpha / (n_u + alpha)
            mixed_map: Dict[Tuple[int, ...], float] = {}
            for v, p_pri in norm_prior:
                if p_pri == 0.0:
                    mixed_map[v] = 0.0
                else:
                    p_emp = joint_counts[u].get(v, 0) / n_u
                    mixed_map[v] = w_emp * p_emp + w_pri * p_pri
            try:
                norm_dist = _normalize_and_validate_cdf_dist(
                    mixed_map,
                    all_pats,
                    f"transitions[{u}]",
                    require_unit_sum=False,
                    require_all_positive=(proxy_mode == "two_sided" and alpha > 0.0),
                )
            except ValueError as exc:
                raise ValueError(
                    f"prior_strength={prior_strength!r} produces an unsampleable/underflowed "
                    f"transition CDF bin in float64 for seen cheap pattern {u} (n_u={n_u}); "
                    f"use a larger positive prior_strength."
                ) from exc
            transitions[u] = norm_dist

    per_pat_prior = c_mass / len(all_pats)
    c_denom = N + c_mass
    cheap_map = {u: (cheap_counts[u] + per_pat_prior) / c_denom for u in all_pats}
    try:
        cheap_probs = _normalize_and_validate_cdf_dist(
            cheap_map,
            all_pats,
            "cheap_pattern_probs",
            require_unit_sum=False,
            require_all_positive=(c_mass > 0.0),
        )
    except ValueError as exc:
        raise ValueError(
            f"cheap_prior_total_mass={cheap_prior_total_mass!r} produces an unsampleable/underflowed "
            f"cheap-pattern CDF bin in float64 (N={N}, patterns={len(all_pats)}); use a larger positive mass."
        ) from exc

    dev_halting_rows: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = ()
    unhalted_pass_probs: Tuple[float, ...] = ()
    tri_state_marginals: Tuple[Tuple[float, float, float], ...] = ()
    if proxy_mode == "under_halting":
        assert hm is not None
        dev_halting_rows = tuple(sorted((ch[i], hm[i], fu[i]) for i in range(N)))
        unh_list: List[float] = []
        tri_list: List[Tuple[float, float, float]] = []
        for c in range(M):
            n_unh = sum(1 for i in range(N) if hm[i][c] == 0)
            f_unh1 = sum(1 for i in range(N) if hm[i][c] == 0 and fu[i][c] == 1)
            unh_list.append((f_unh1 + 0.5) / (n_unh + 1.0))
            n_h0 = sum(1 for i in range(N) if hm[i][c] == 1 and ch[i][c] == 0)
            n_h1 = sum(1 for i in range(N) if hm[i][c] == 1 and ch[i][c] == 1)
            denom3 = N + 1.5
            tri_list.append(((n_unh + 0.5) / denom3, (n_h0 + 0.5) / denom3, (n_h1 + 0.5) / denom3))
        unhalted_pass_probs = tuple(unh_list)
        tri_state_marginals = tuple(tri_list)

    fam_blocks: List[Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]] = []
    fam_rt_blocks: List[Tuple[Tuple[Optional[Fr], Optional[Fr]], ...]] = []
    has_dev_rt = (dev_pt_setup is not None) or (dev_pt_res is not None)
    if dev_family_ids is not None:
        if isinstance(dev_family_ids, (str, bytes)):
            raise ValueError("dev_family_ids must be a sequence of non-empty strings.")
        fids = tuple(dev_family_ids)
        if len(fids) != N or any(type(f) is not str or not f for f in fids):
            raise ValueError("dev_family_ids must be a length-N sequence of non-empty strings.")
        grouped: Dict[str, List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = {}
        grouped_rt: Dict[str, List[Tuple[Optional[Fr], Optional[Fr]]]] = {}
        for i, fid in enumerate(fids):
            grouped.setdefault(fid, []).append((ch[i], fu[i]))
            if has_dev_rt:
                grouped_rt.setdefault(fid, []).append(
                    (
                        dev_pt_setup[i] if dev_pt_setup is not None else None,
                        dev_pt_res[i] if dev_pt_res is not None else None,
                    )
                )
        for fid in sorted(grouped.keys()):
            blk = tuple(grouped[fid])
            if len(blk) != APPWORLD_FAMILY_SIZE:
                raise ValueError(
                    f"Dev family {fid!r} has {len(blk)} variants; expected exact intact family size {APPWORLD_FAMILY_SIZE}."
                )
            fam_blocks.append(blk)
            if has_dev_rt:
                fam_rt_blocks.append(tuple(grouped_rt[fid]))

    # Commit exact dev calibration inputs (preserving cond_bit_v3 byte-for-byte for two_sided!)
    fp_obj: Dict[str, Any] = {
        "version": "cond_bit_v3" if proxy_mode == "two_sided" else "cond_bit_v4",
        "ch": ch,
        "fu": fu,
        "alpha": alpha,
        "c_mass": c_mass,
        "family_blocks": fam_blocks,
    }
    if proxy_mode != "two_sided":
        fp_obj["proxy_mode"] = proxy_mode
    if hm is not None:
        fp_obj["hm"] = hm
    if fam_rt_blocks:
        fp_obj["family_runtime_blocks"] = [
            [
                [
                    None if s is None else _exact_rational_str(s),
                    None if r is None else _exact_rational_str(r),
                ]
                for s, r in rt_blk
            ]
            for rt_blk in fam_rt_blocks
        ]
    fp_payload = json.dumps(fp_obj, sort_keys=True)
    dev_fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()

    return ConditionalBitTransitionModel(
        M=M,
        n_dev_tasks=N,
        transitions=transitions,
        cheap_pattern_probs=cheap_probs,
        dev_family_blocks=tuple(fam_blocks),
        dev_fingerprint_sha256=dev_fp,
        prior_strength=alpha,
        cheap_prior_total_mass=c_mass,
        dev_family_runtime_blocks=tuple(fam_rt_blocks),
        proxy_mode=proxy_mode,
        dev_halting_rows=dev_halting_rows,
        unhalted_pass_probs=unhalted_pass_probs,
        tri_state_marginals=tri_state_marginals,
    )


@dataclass(frozen=True)
class ProspectiveSelectorModel:
    """Frozen dev-calibrated bundle consumed by Stage 0 and Stage 1 (zero held-out leakage)."""
    transition_model: ConditionalBitTransitionModel
    cost_model: ServingCostModel
    stage0_full_tie_margin: Any = Fr(1, 50)  # Exact 2% (1/50): route to Full unless P1 continuation saves > 2%

    def __post_init__(self) -> None:
        if not isinstance(self.transition_model, ConditionalBitTransitionModel):
            raise ValueError("transition_model must be ConditionalBitTransitionModel.")
        if not isinstance(self.cost_model, ServingCostModel):
            raise ValueError("cost_model must be ServingCostModel.")
        _validate_exact_unit_fr(self.stage0_full_tie_margin, "stage0_full_tie_margin")

    @property
    def model_fingerprint_sha256(self) -> str:
        """
        Full immutable fingerprint binding the ACTUAL frozen probability law (`canonical_law_sha256`),
        dev-source provenance hash, lossless exact-rational cost calibration, and tie margin.
        """
        payload = json.dumps(
            {
                "version": "prospective_selector_model_v4",
                "canonical_law_sha256": self.transition_model.canonical_law_sha256,
                "dev_source_sha256": self.transition_model.dev_fingerprint_sha256,
                "cost_model": self.cost_model.fingerprint_dict(),
                "stage0_full_tie_margin": _exact_rational_str(self.stage0_full_tie_margin),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Stage0Decision:
    action: str  # "full_forked_no_proxy" | "acquire_p1_proxy"
    predicted_full_continuation_ms: float
    predicted_p1_continuation_ms: float  # P1 + expected_stage1_selector_ms + E_C[E[L_{a_hat(C)} | C]]
    predicted_relative_saving: float
    predicted_diff_se_ms: Optional[float]  # None when n_outer_mc < 2 (unavailable SE, NOT 0.0!)
    selector_elapsed_ms: float  # Stage-0 elapsed time (common overhead on BOTH routes)
    n_outer_mc: int
    n_inner_select: int
    n_inner_eval: int
    selector_seed: int
    sampling_mode: str  # "family_block" | "iid_row"
    expected_post_p1_residency: float
    model_fingerprint_sha256: str


@dataclass(frozen=True)
class Stage1Decision:
    action: str  # "lazy_row" | "atomic_cell" | "complete_full"
    objective: str  # "wall_clock" | "cell_count_only"
    predicted_post_proxy_ms: Mapping[str, float]
    predicted_end_to_end_ms: Mapping[str, float]  # sunk_p1_ms + selector_elapsed_ms + post_proxy_ms
    predicted_mean_cells: Mapping[str, float]
    predicted_mean_tasks: Mapping[str, float]
    predicted_mean_waves: Mapping[str, float]
    best_vs_runner_up_se_ms: Optional[float]  # None when n_mc < 2 (unavailable SE, NOT 0.0!)
    sunk_p1_ms: float
    selector_elapsed_ms: float
    n_mc: int
    selector_seed: int
    sampling_mode: str
    model_fingerprint_sha256: str


def _run_certified_and_track_waves(
    arm: str,
    cheap_mat: Tuple[Tuple[int, ...], ...],
    sim_full: Tuple[Tuple[int, ...], ...],
    tie_ranks: Tuple[int, ...],
    delta: Fr,
    b_cells: int,
    eta: Fr,
    seed: int,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Tuple[Tuple[int, ...], ...]] = None,
) -> Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]:
    """Run certified Theorem 1 or Theorem 2 engine on synthetic matrix, recording wave sizes & opened tasks."""
    N = len(cheap_mat)
    M = len(cheap_mat[0])
    base_ora = make_matrix_oracle(sim_full, N, M)
    wave_sizes: List[int] = []
    opened_tasks: set[int] = set()

    def tracking_ora(req: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
        wave_sizes.append(len(req))
        for (i, _c) in req:
            opened_tasks.add(i)
        return base_ora(req)

    if arm == "lazy_row":
        if proxy_mode == "under_halting":
            assert halted_mask is not None
            res = run_row_cpps_halting(cheap_mat, halted_mask, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
        elif proxy_mode == "over_necessary":
            res = run_row_cpps_overapprox(cheap_mat, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
        else:
            res = run_row_cpps(cheap_mat, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
    elif arm == "atomic_cell":
        if proxy_mode == "under_halting":
            assert halted_mask is not None
            res = run_atomic_cell_cpps_halting(cheap_mat, halted_mask, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
        elif proxy_mode == "over_necessary":
            res = run_atomic_cell_cpps_overapprox(cheap_mat, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
        else:
            res = run_atomic_cell_cpps(cheap_mat, tracking_ora, tie_ranks, delta=delta, b_cells=b_cells, eta=eta, seed=seed)
    else:
        raise ValueError(f"Unknown audit arm {arm!r}.")
    return res.paid_cells, res.paid_tasks, tuple(wave_sizes), tuple(sorted(opened_tasks))


def post_p1_complete_full_cost_exact(
    cheap_mat: Tuple[Tuple[int, ...], ...],
    proxy_mode: str,
    halted_mask: Optional[Tuple[Tuple[int, ...], ...]],
    b_cells: int,
    cost_model: ServingCostModel,
    post_p1_residency: Any,
    per_task_cold_setup_ms: Optional[Tuple[Fr, ...]] = None,
    per_task_residency: Optional[Tuple[Fr, ...]] = None,
) -> Tuple[Fr, int, int, int]:
    """
    Exact-Fraction post-P1 `complete_full` cost, cell count, task count, and wave count:
      - For `two_sided`: full forked cohort over all N*M cells (100% identical to prior behavior).
      - For `under_halting` (CPPS-HC): executes ONLY the unknown unhalted cells (`H == 0`) on tasks
        with >= 1 unknown cell, avoiding double-billing already-settled halted cells!
      - For `over_necessary` (CPPS-OC): executes ONLY the unknown `S_hat == 1` cells on tasks
        with >= 1 unknown cell, avoiding double-billing already-settled `S_hat == 0` cells!
    Returns `(exact_cost_ms, paid_cells, paid_tasks, paid_waves)`.
    """
    N = len(cheap_mat)
    M = len(cheap_mat[0])
    if proxy_mode == "two_sided":
        cost = cost_model.predict_full_forked_wall_exact(
            N, M, b_cells, post_p1_residency,
            per_task_cold_setup_ms=per_task_cold_setup_ms,
            per_task_residency=per_task_residency,
        )
        return cost, N * M, N, (N * M + b_cells - 1) // b_cells

    if proxy_mode == "under_halting":
        if halted_mask is None:
            raise ValueError("post_p1_complete_full_cost_exact requires halted_mask for proxy_mode='under_halting'.")
        per_task_unk = [sum(1 for c in range(M) if halted_mask[i][c] == 0) for i in range(N)]
    elif proxy_mode == "over_necessary":
        per_task_unk = [sum(1 for c in range(M) if cheap_mat[i][c] == 1) for i in range(N)]
    else:
        raise ValueError(f"Unknown proxy_mode {proxy_mode!r}.")

    n_unk_cells = sum(per_task_unk)
    unk_tasks = tuple(i for i, cnt in enumerate(per_task_unk) if cnt > 0)
    if n_unk_cells == 0:
        return Fr(0), 0, 0, 0
    q, rem = divmod(n_unk_cells, b_cells)
    waves: Tuple[int, ...] = (b_cells,) * q + ((rem,) if rem > 0 else ())
    n_forked_tasks = sum(1 for cnt in per_task_unk if cnt >= 2)
    post_mult = Fr(cost_model.post_p1_rollout_multiplier)
    eff_rm = (Fr(cost_model.fork_discount_factor) * post_mult) if n_forked_tasks > 0 else post_mult
    base_cost = cost_model.predict_wave_sequence_wall_exact(
        waves,
        len(unk_tasks),
        post_p1_residency,
        rollout_multiplier=eff_rm,
        opened_task_indices=unk_tasks,
        per_task_cold_setup_ms=per_task_cold_setup_ms,
        per_task_residency=per_task_residency,
    )
    replay_cost = Fr(n_forked_tasks) * Fr(cost_model.fork_replay_ms_per_task)
    return base_cost + replay_cost, n_unk_cells, len(unk_tasks), len(waves)


def _simulate_stage1_draws(
    cheap_mat: Tuple[Tuple[int, ...], ...],
    tie_ranks: Tuple[int, ...],
    model: ProspectiveSelectorModel,
    delta: Fr,
    b_cells: int,
    eta: Fr,
    post_p1_residency: Any,
    n_mc: int,
    rng: random.Random,
    family_ids: Optional[Sequence[str]] = None,
    per_task_cold_setup_ms: Optional[Tuple[Fr, ...]] = None,
    per_task_post_p1_residency: Optional[Tuple[Fr, ...]] = None,
    halted_mask: Optional[Tuple[Tuple[int, ...], ...]] = None,
) -> Tuple[Dict[str, List[Fr]], Dict[str, int], Dict[str, int], Dict[str, int]]:
    """
    Run `n_mc` paired synthetic realizations for all three Stage-1 arms using EXACT-FRACTION
    wave-occupancy pricing (supporting both Theorem 1 two_sided and Theorem 2 CPPS-HC / CPPS-OC!).
    Post-P1 `complete_full` bills ONLY unknown cells under Theorem 2 (`H=0` or `S_hat=1`).
    Returns `(exact_arm_samples, total_cells_int, total_tasks_int, total_waves_int)`.
    """
    pm = model.transition_model.proxy_mode
    full_cost_exact, full_c, full_t, full_w = post_p1_complete_full_cost_exact(
        cheap_mat, pm, halted_mask, b_cells, model.cost_model, post_p1_residency,
        per_task_cold_setup_ms=per_task_cold_setup_ms,
        per_task_residency=per_task_post_p1_residency,
    )
    arm_samples: Dict[str, List[Fr]] = {"lazy_row": [], "atomic_cell": [], "complete_full": []}
    row_c = row_t = row_w = 0
    atm_c = atm_t = atm_w = 0

    for _ in range(n_mc):
        sim_full = model.transition_model.sample_full_matrix(
            cheap_mat,
            rng,
            family_ids=family_ids,
            per_task_cold_setup_ms=per_task_cold_setup_ms,
            per_task_post_p1_residency=per_task_post_p1_residency,
            halted_mask=halted_mask,
        )
        s_row = rng.randrange(1, 2**31 - 1)
        s_atm = rng.randrange(1, 2**31 - 1)
        rc, rt, r_waves, r_tasks = _run_certified_and_track_waves(
            "lazy_row", cheap_mat, sim_full, tie_ranks, delta, b_cells, eta, s_row,
            proxy_mode=pm, halted_mask=halted_mask,
        )
        ac, at, a_waves, a_tasks = _run_certified_and_track_waves(
            "atomic_cell", cheap_mat, sim_full, tie_ranks, delta, b_cells, eta, s_atm,
            proxy_mode=pm, halted_mask=halted_mask,
        )
        post_mult = Fr(model.cost_model.post_p1_rollout_multiplier)
        arm_samples["lazy_row"].append(
            model.cost_model.predict_wave_sequence_wall_exact(
                r_waves, rt, post_p1_residency,
                rollout_multiplier=post_mult,
                opened_task_indices=r_tasks,
                per_task_cold_setup_ms=per_task_cold_setup_ms,
                per_task_residency=per_task_post_p1_residency,
            )
        )
        arm_samples["atomic_cell"].append(
            model.cost_model.predict_wave_sequence_wall_exact(
                a_waves, at, post_p1_residency,
                rollout_multiplier=post_mult,
                opened_task_indices=a_tasks,
                per_task_cold_setup_ms=per_task_cold_setup_ms,
                per_task_residency=per_task_post_p1_residency,
            )
        )
        arm_samples["complete_full"].append(full_cost_exact)
        row_c += rc
        row_t += rt
        row_w += len(r_waves)
        atm_c += ac
        atm_t += at
        atm_w += len(a_waves)

    total_cells = {"lazy_row": row_c, "atomic_cell": atm_c, "complete_full": full_c * n_mc}
    total_tasks = {"lazy_row": row_t, "atomic_cell": atm_t, "complete_full": full_t * n_mc}
    total_waves = {"lazy_row": row_w, "atomic_cell": atm_w, "complete_full": full_w * n_mc}
    return arm_samples, total_cells, total_tasks, total_waves


def _sample_se(vals: Sequence[float]) -> Optional[float]:
    """
    Overflow-safe scaled sample standard error.
    Returns `None` (unavailable SE, never misleading 0.0!) when `len(vals) < 2`.
    """
    n = len(vals)
    if n < 2:
        return None
    fvals = [float(v) for v in vals]
    if any(not math.isfinite(x) for x in fvals):
        raise ValueError("Non-finite value passed to _sample_se.")
    scale = max(abs(x) for x in fvals)
    if scale == 0.0:
        return 0.0
    svals = [x / scale for x in fvals]
    mean = sum(svals) / n
    var = sum((x - mean) ** 2 for x in svals) / (n - 1)
    se = scale * math.sqrt(max(0.0, var) / n)
    if not math.isfinite(se):
        raise ValueError(f"Non-finite standard error: {se!r}.")
    return se


def _sample_se_exact(vals: Sequence[Fr]) -> Optional[float]:
    """
    Exact-rational sample standard error (zero catastrophic cancellation at 10^20+ scales!).
    Returns `None` when `len(vals) < 2`.
    """
    n = len(vals)
    if n < 2:
        return None
    mu = sum(vals, Fr(0)) / n
    var_se_fr = sum(((x - mu) * (x - mu) for x in vals), Fr(0)) / (n * (n - 1))
    if var_se_fr == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 80
        se_d = (Decimal(var_se_fr.numerator) / Decimal(var_se_fr.denominator)).sqrt()
        se_f = float(se_d)
        if se_f == 0.0:
            # Never report exact 0.0 for a strictly positive rational SE that underflows binary64!
            return math.nextafter(0.0, math.inf)
    if not math.isfinite(se_f):
        raise ValueError(f"Non-finite standard error: {se_f!r}.")
    return se_f


_STAGE1_TIE_PREF = {"complete_full": 0, "lazy_row": 1, "atomic_cell": 2}


def select_stage0_pre_proxy(
    N: int,
    M: int,
    tie_ranks: Sequence[int],
    model: ProspectiveSelectorModel,
    initial_residency: float,
    expected_post_p1_residency: Optional[float] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    n_outer_mc: int = 16,
    n_inner_select: int = 16,
    n_inner_eval: int = 4,
    selector_seed: int = 9001,
    use_family_blocks: bool = False,
) -> Stage0Decision:
    """
    Stage 0 (Pre-Proxy) blind decision estimating the TRUE blind continuation cost:
        E_C [ E_{S*, audit | C} [ L_{a_hat(C)} ] ]
    using split-sample inner simulations (separate `n_inner_select` draws to pick `a_hat(C)` and
    independent `n_inner_eval` draws to value `a_hat(C)` — zero Jensen or selection-optimism bias!).
    Uses `model.cost_model.expected_post_p1_residency` when `expected_post_p1_residency` is None.
    """
    t0 = time.perf_counter()
    if not isinstance(model, ProspectiveSelectorModel):
        raise ValueError("model must be ProspectiveSelectorModel.")
    if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M != model.transition_model.M:
        raise ValueError(f"Suite dimensions ({N}, {M}) incompatible with model M={model.transition_model.M}.")
    tr = _validate_tie_ranks(tie_ranks, M)
    d_fr = _to_strict_unit_fraction(delta, "delta")
    e_fr = _to_strict_unit_fraction(eta, "eta")
    if not _is_strict_int(b_cells) or b_cells < M:
        raise ValueError(f"b_cells must be strict int >= M ({M}), got {b_cells!r}.")
    for nm, val in (("n_outer_mc", n_outer_mc), ("n_inner_select", n_inner_select), ("n_inner_eval", n_inner_eval)):
        if not _is_strict_int(val) or val < 1:
            raise ValueError(f"{nm} must be positive strict int, got {val!r}.")
    if not _is_strict_int(selector_seed):
        raise ValueError("Explicit strict int selector_seed is mandatory.")
    if type(use_family_blocks) is not bool:
        raise ValueError("use_family_blocks must be strict bool.")
    init_res = _validate_exact_unit_fr(initial_residency, "initial_residency")
    eff_post_res = (
        _validate_exact_unit_fr(model.cost_model.expected_post_p1_residency, "expected_post_p1_residency")
        if expected_post_p1_residency is None
        else _validate_exact_unit_fr(expected_post_p1_residency, "expected_post_p1_residency")
    )

    pm = model.transition_model.proxy_mode
    if use_family_blocks and pm == "under_halting":
        raise ValueError("use_family_blocks=True is not supported with proxy_mode='under_halting'.")
    eff_fam_mode = use_family_blocks and bool(model.transition_model.dev_family_blocks)
    if eff_fam_mode and (N % APPWORLD_FAMILY_SIZE != 0):
        raise ValueError(
            f"Stage 0 family_block mode requires N to be a multiple of {APPWORLD_FAMILY_SIZE}, got N={N}."
        )

    rng = random.Random(selector_seed)
    use_joint_rt = eff_fam_mode and bool(model.transition_model.dev_family_runtime_blocks)
    full_cont_exact_static = model.cost_model.predict_full_forked_wall_exact(N, M, b_cells, init_res)
    p1_exact = Fr(N) * Fr(model.cost_model.p1_proxy_ms_per_task)
    future_s1_exact = Fr(model.cost_model.expected_stage1_selector_ms)

    outer_full_exact: List[Fr] = []
    outer_p1_exact: List[Fr] = []
    outer_p1_floats: List[float] = []

    for _ in range(n_outer_mc):
        sim_hm: Optional[Tuple[Tuple[int, ...], ...]] = None
        if pm == "under_halting":
            sim_cheap, sim_hm = model.transition_model.sample_cheap_and_halted_matrix(N, rng)
            sim_fids = None
            sim_pt_setup = None
            sim_pt_res = None
            cur_full_exact = full_cont_exact_static
        elif use_joint_rt:
            sim_cheap, sim_fids, sim_pt_setup, sim_pt_res_raw = (
                model.transition_model.sample_cheap_matrix_with_runtime(N, rng, use_family_blocks=True)
            )
            sim_pt_res = sim_pt_res_raw if expected_post_p1_residency is None else None
            cur_full_exact = model.cost_model.predict_full_forked_wall_exact(
                N, M, b_cells, init_res, per_task_cold_setup_ms=sim_pt_setup
            )
        else:
            sim_cheap, sim_fids = model.transition_model.sample_cheap_matrix(N, rng, use_family_blocks=eff_fam_mode)
            sim_pt_setup = None
            sim_pt_res = None
            cur_full_exact = full_cont_exact_static
        outer_full_exact.append(cur_full_exact)
        # 1. Inner selection draws: choose blind Stage-1 arm a_hat(sim_cheap) using EXACT rational totals
        sel_samples, _, _, _ = _simulate_stage1_draws(
            sim_cheap, tr, model, d_fr, b_cells, e_fr, eff_post_res,
            n_mc=n_inner_select, rng=rng, family_ids=sim_fids,
            per_task_cold_setup_ms=sim_pt_setup,
            per_task_post_p1_residency=sim_pt_res,
            halted_mask=sim_hm,
        )
        sel_exact_means = {arm: sum(vs, Fr(0)) / len(vs) for arm, vs in sel_samples.items()}
        chosen_arm = min(sel_exact_means.keys(), key=lambda arm: (sel_exact_means[arm], _STAGE1_TIE_PREF[arm]))

        # 2. Independent inner valuation draws: price ONLY `chosen_arm` (ZERO selection optimism!)
        eval_cost_exact = Fr(0)
        for _ in range(n_inner_eval):
            if chosen_arm == "complete_full":
                cf_cost, _, _, _ = post_p1_complete_full_cost_exact(
                    sim_cheap, pm, sim_hm, b_cells, model.cost_model, eff_post_res,
                    per_task_cold_setup_ms=sim_pt_setup,
                    per_task_residency=sim_pt_res,
                )
                eval_cost_exact += cf_cost
            else:
                eval_full = model.transition_model.sample_full_matrix(
                    sim_cheap, rng, family_ids=sim_fids,
                    per_task_cold_setup_ms=sim_pt_setup,
                    per_task_post_p1_residency=sim_pt_res,
                    halted_mask=sim_hm,
                )
                s_ev = rng.randrange(1, 2**31 - 1)
                _, ev_t, ev_waves, ev_tasks = _run_certified_and_track_waves(
                    chosen_arm, sim_cheap, eval_full, tr, d_fr, b_cells, e_fr, s_ev,
                    proxy_mode=pm, halted_mask=sim_hm,
                )
                eval_cost_exact += model.cost_model.predict_wave_sequence_wall_exact(
                    ev_waves, ev_t, eff_post_res,
                    rollout_multiplier=Fr(model.cost_model.post_p1_rollout_multiplier),
                    opened_task_indices=ev_tasks,
                    per_task_cold_setup_ms=sim_pt_setup,
                    per_task_residency=sim_pt_res,
                )
        outer_cost = p1_exact + future_s1_exact + (eval_cost_exact / n_inner_eval)
        outer_p1_exact.append(outer_cost)
        outer_p1_floats.append(_fraction_to_finite_float(outer_cost, "outer_p1_cost"))

    full_cont_exact = sum(outer_full_exact, Fr(0)) / len(outer_full_exact)
    full_cont_ms = _fraction_to_finite_float(full_cont_exact, "predicted_full_continuation_ms")
    p1_cont_exact = sum(outer_p1_exact, Fr(0)) / len(outer_p1_exact)
    p1_cont_ms = _fraction_to_finite_float(p1_cont_exact, "predicted_p1_continuation_ms")
    diff_se = _sample_se_exact([f - c for f, c in zip(outer_full_exact, outer_p1_exact)])

    if full_cont_exact > Fr(0):
        rel_saving_exact = (full_cont_exact - p1_cont_exact) / full_cont_exact
        try:
            rel_saving = float(rel_saving_exact)
        except OverflowError:
            rel_saving = -sys.float_info.max if rel_saving_exact < 0 else sys.float_info.max
        if not math.isfinite(rel_saving):
            rel_saving = -sys.float_info.max if rel_saving_exact < 0 else sys.float_info.max
        action = (
            "acquire_p1_proxy"
            if rel_saving_exact > Fr(model.stage0_full_tie_margin)
            else "full_forked_no_proxy"
        )
    else:
        rel_saving = 0.0
        action = "full_forked_no_proxy"

    fp_s0 = model.model_fingerprint_sha256
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return Stage0Decision(
        action=action,
        predicted_full_continuation_ms=full_cont_ms,
        predicted_p1_continuation_ms=p1_cont_ms,
        predicted_relative_saving=rel_saving,
        predicted_diff_se_ms=diff_se,
        selector_elapsed_ms=elapsed_ms,
        n_outer_mc=n_outer_mc,
        n_inner_select=n_inner_select,
        n_inner_eval=n_inner_eval,
        selector_seed=selector_seed,
        sampling_mode="family_block" if eff_fam_mode else "iid_row",
        expected_post_p1_residency=float(eff_post_res),
        model_fingerprint_sha256=fp_s0,
    )


def compare_stage1_selectors_paired(
    cheap: Sequence[Sequence[int]],
    tie_ranks: Sequence[int],
    model: ProspectiveSelectorModel,
    post_p1_residency: Any,
    sunk_p1_ms: Any,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    n_mc: int = 24,
    selector_seed: int = 9002,
    family_ids: Optional[Sequence[str]] = None,
    per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
    per_task_post_p1_residency: Optional[Sequence[Any]] = None,
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[Stage1Decision, Stage1Decision]:
    """
    Run ONE paired set of Stage-1 Monte Carlo simulations and return `(time_aware_decision,
    cell_count_only_decision)` evaluated on the EXACT SAME simulated realizations using EXACT
    rational totals (zero floating-point tie drift on proportional objectives!).
    Supports Theorem 1 (`two_sided`) and Theorem 2 (`under_halting` requiring `halted_mask`,
    `over_necessary` for CPPS-OC) plus optional per-task cold-setup and post-P1 residency vectors.
    """
    t0 = time.perf_counter()
    if not isinstance(model, ProspectiveSelectorModel):
        raise ValueError("model must be ProspectiveSelectorModel.")
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    if M != model.transition_model.M:
        raise ValueError(f"cheap width M={M} != model M={model.transition_model.M}.")
    pm = model.transition_model.proxy_mode
    hm_snap: Optional[Tuple[Tuple[int, ...], ...]] = None
    if pm == "under_halting":
        if halted_mask is None:
            raise ValueError("Stage 1 requires halted_mask when model.transition_model.proxy_mode='under_halting'.")
        hm_snap = _materialize_binary_matrix(halted_mask, "halted_mask", expected_N=N, expected_M=M)
        for i in range(N):
            for c in range(M):
                if hm_snap[i][c] == 0 and ch[i][c] != 0:
                    raise CausalProxyViolationError(
                        f"Stage 1 cell ({i}, {c}) violates conservative halting proxy: halted=0, cheap={ch[i][c]}."
                    )
        if family_ids is not None:
            raise ValueError("family_ids is not supported with proxy_mode='under_halting'.")
    elif halted_mask is not None:
        raise ValueError(f"halted_mask is only valid for proxy_mode='under_halting', got {pm!r}.")
    tr = _validate_tie_ranks(tie_ranks, M)
    d_fr = _to_strict_unit_fraction(delta, "delta")
    e_fr = _to_strict_unit_fraction(eta, "eta")
    if not _is_strict_int(b_cells) or b_cells < M:
        raise ValueError(f"b_cells must be strict int >= M ({M}), got {b_cells!r}.")
    if not _is_strict_int(n_mc) or n_mc < 1:
        raise ValueError(f"n_mc must be positive strict int, got {n_mc!r}.")
    if not _is_strict_int(selector_seed):
        raise ValueError("Explicit strict int selector_seed is mandatory.")
    post_res = _validate_exact_unit_fr(post_p1_residency, "post_p1_residency")
    sunk_fr = _validate_exact_nonneg_fr(sunk_p1_ms, "sunk_p1_ms")
    sunk_ms = _fraction_to_finite_float(sunk_fr, "sunk_p1_ms")

    pt_setup: Optional[Tuple[Fr, ...]] = None
    if per_task_cold_setup_ms is not None:
        if isinstance(per_task_cold_setup_ms, (str, bytes)) or len(per_task_cold_setup_ms) != N:
            raise ValueError(f"per_task_cold_setup_ms must have length N={N}.")
        pt_setup = tuple(
            _validate_exact_nonneg_fr(v, f"per_task_cold_setup_ms[{i}]")
            for i, v in enumerate(per_task_cold_setup_ms)
        )
    pt_res: Optional[Tuple[Fr, ...]] = None
    if per_task_post_p1_residency is not None:
        if isinstance(per_task_post_p1_residency, (str, bytes)) or len(per_task_post_p1_residency) != N:
            raise ValueError(f"per_task_post_p1_residency must have length N={N}.")
        pt_res = tuple(
            _validate_exact_unit_fr(v, f"per_task_post_p1_residency[{i}]")
            for i, v in enumerate(per_task_post_p1_residency)
        )

    rng = random.Random(selector_seed)
    eff_fam = (family_ids is not None) and bool(model.transition_model.dev_family_blocks)
    arm_samples_exact, tot_cells, tot_tasks, tot_waves = _simulate_stage1_draws(
        ch, tr, model, d_fr, b_cells, e_fr, post_res, n_mc=n_mc, rng=rng, family_ids=family_ids,
        per_task_cold_setup_ms=pt_setup, per_task_post_p1_residency=pt_res,
        halted_mask=hm_snap,
    )

    pred_post_exact = {arm: sum(vs, Fr(0)) / len(vs) for arm, vs in arm_samples_exact.items()}
    pred_post = {arm: _fraction_to_finite_float(v, f"pred_post[{arm}]") for arm, v in pred_post_exact.items()}
    mean_cells = {arm: tot_cells[arm] / n_mc for arm in tot_cells}
    mean_tasks = {arm: tot_tasks[arm] / n_mc for arm in tot_tasks}
    mean_waves = {arm: tot_waves[arm] / n_mc for arm in tot_waves}

    # Exact rational comparison guarantees ZERO float tie drift between wall_clock & cell_count_only!
    ranked_time = sorted(pred_post_exact.keys(), key=lambda arm: (pred_post_exact[arm], _STAGE1_TIE_PREF[arm]))
    chosen_time = ranked_time[0]
    runner_up = ranked_time[1]
    diff_se = _sample_se_exact(
        [b - a for a, b in zip(arm_samples_exact[chosen_time], arm_samples_exact[runner_up])]
    )

    # Exact integer cell totals for cell_count_only ranking (with its OWN best-vs-runner-up SE)!
    ranked_cells = sorted(tot_cells.keys(), key=lambda arm: (tot_cells[arm], _STAGE1_TIE_PREF[arm]))
    chosen_cells = ranked_cells[0]
    runner_up_cells = ranked_cells[1]
    diff_se_cells = _sample_se_exact(
        [b - a for a, b in zip(arm_samples_exact[chosen_cells], arm_samples_exact[runner_up_cells])]
    )

    frozen_post = MappingProxyType(pred_post)
    frozen_cells = MappingProxyType(mean_cells)
    frozen_tasks = MappingProxyType(mean_tasks)
    frozen_waves = MappingProxyType(mean_waves)
    mode_str = "family_block" if eff_fam else "iid_row"
    fp = model.model_fingerprint_sha256
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_e2e = {
        arm: _check_finite_result(sunk_ms + elapsed_ms + pt, f"pred_e2e[{arm}]")
        for arm, pt in pred_post.items()
    }
    frozen_e2e = MappingProxyType(pred_e2e)

    d_time = Stage1Decision(
        action=chosen_time,
        objective="wall_clock",
        predicted_post_proxy_ms=frozen_post,
        predicted_end_to_end_ms=frozen_e2e,
        predicted_mean_cells=frozen_cells,
        predicted_mean_tasks=frozen_tasks,
        predicted_mean_waves=frozen_waves,
        best_vs_runner_up_se_ms=diff_se,
        sunk_p1_ms=sunk_ms,
        selector_elapsed_ms=elapsed_ms,
        n_mc=n_mc,
        selector_seed=selector_seed,
        sampling_mode=mode_str,
        model_fingerprint_sha256=fp,
    )
    d_cells = Stage1Decision(
        action=chosen_cells,
        objective="cell_count_only",
        predicted_post_proxy_ms=frozen_post,
        predicted_end_to_end_ms=frozen_e2e,
        predicted_mean_cells=frozen_cells,
        predicted_mean_tasks=frozen_tasks,
        predicted_mean_waves=frozen_waves,
        best_vs_runner_up_se_ms=diff_se_cells,
        sunk_p1_ms=sunk_ms,
        selector_elapsed_ms=elapsed_ms,
        n_mc=n_mc,
        selector_seed=selector_seed,
        sampling_mode=mode_str,
        model_fingerprint_sha256=fp,
    )
    return d_time, d_cells


def select_stage1_post_proxy(
    cheap: Sequence[Sequence[int]],
    tie_ranks: Sequence[int],
    model: ProspectiveSelectorModel,
    post_p1_residency: Any,
    sunk_p1_ms: Any,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    n_mc: int = 24,
    selector_seed: int = 9002,
    family_ids: Optional[Sequence[str]] = None,
    per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
    per_task_post_p1_residency: Optional[Sequence[Any]] = None,
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> Stage1Decision:
    d_time, _ = compare_stage1_selectors_paired(
        cheap, tie_ranks, model, post_p1_residency, sunk_p1_ms, delta, b_cells, eta, n_mc, selector_seed,
        family_ids, per_task_cold_setup_ms=per_task_cold_setup_ms,
        per_task_post_p1_residency=per_task_post_p1_residency,
        halted_mask=halted_mask,
    )
    return d_time


def select_stage1_cell_count_only(
    cheap: Sequence[Sequence[int]],
    tie_ranks: Sequence[int],
    model: ProspectiveSelectorModel,
    post_p1_residency: Any,
    sunk_p1_ms: Any,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    n_mc: int = 24,
    selector_seed: int = 9002,
    family_ids: Optional[Sequence[str]] = None,
    per_task_cold_setup_ms: Optional[Sequence[Any]] = None,
    per_task_post_p1_residency: Optional[Sequence[Any]] = None,
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> Stage1Decision:
    _, d_cells = compare_stage1_selectors_paired(
        cheap, tie_ranks, model, post_p1_residency, sunk_p1_ms, delta, b_cells, eta, n_mc, selector_seed,
        family_ids, per_task_cold_setup_ms=per_task_cold_setup_ms,
        per_task_post_p1_residency=per_task_post_p1_residency,
        halted_mask=halted_mask,
    )
    return d_cells
