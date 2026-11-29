"""
Certified exact-rational, immutable-boundary, lazy-oracle GateAudit engine.

Guarantees & API invariants:
  1. Certified public API uses exact rational wealth (fractions.Fraction) exclusively.
  2. Strict pre-coercion validation in make_matrix_oracle, exact_winner, cpps_step_exact,
     prop3_breakeven_exact, summarize_records_direct, and the single oracle boundary.
  3. All caller-owned containers (tie_ranks, row_weights, cheap, full) are materialized once
     into immutable tuples before validating shape/values; callbacks cannot mutate committed inputs.
  4. Public certified functions always draw fresh successive PPS-WOR / uniform-WOR orders from an
     explicit integer seed (no public forced-order bypass). Note: a seed provides replayability,
     not independence from committed data, and custom oracles are trusted to reflect a fixed matrix.
  5. Strict deterministic precedence: after every wave, global exact winner and wave-entry survivor
     exact winner precede new statistical eliminations; deterministic pairwise eliminations precede
     statistical ones; and any proposed winner that is deterministically impossible globally is
     vetoed (falling back to deterministic completion over still-possible candidates if needed).
  6. Exact integer-arithmetic half-up rounding in summarize_records_direct (zero Decimal context
     double-rounding) and atomic strict-JSON writing (allow_nan=False).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction as Fr
import json
import math
import os
import pathlib
import random
import secrets
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class AuditResult:
    winner: int
    globally_determined: bool
    determined_among_survivors: bool
    relies_on_statistical_elimination: bool
    early_certificate: bool
    used_completion: bool
    paid_cells: int
    paid_tasks: int
    paid_waves: int
    max_executed_batch: int

    @property
    def paid_docs(self) -> int:
        """Backwards-compatible alias for paid_tasks."""
        return self.paid_tasks


OracleFn = Callable[[List[Tuple[int, int]]], Dict[Tuple[int, int], int]]

VALID_PROXY_MODES: Tuple[str, ...] = ("two_sided", "under_halting", "over_necessary")

# Exact-rational 4-point uniform mixture betting grid (no hyperparameter tuning; convex combination
# of exact nonnegative supermartingales remains an exact nonnegative supermartingale).
DEFAULT_MIXTURE_ETA_GRID: Tuple[Fr, ...] = (Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(17, 20))


class CausalProxyViolationError(ValueError):
    """Raised fail-closed when a proxy input or revealed oracle cell violates an F_0-certified directional/halting bound."""



def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def _is_strict_bool(v: Any) -> bool:
    return type(v) is bool


def _is_strict_binary(v: Any) -> bool:
    return type(v) is int and v in (0, 1)


def _to_exact_fraction(v: Any, name: str) -> Fr:
    """Accept ONLY strict int or base fractions.Fraction; reject float, bool, and subclasses."""
    if type(v) is int:
        return Fr(v, 1)
    if type(v) is Fr:
        return Fr(v.numerator, v.denominator)
    raise ValueError(f"{name} must be strict int or fractions.Fraction, got {v!r} ({type(v).__name__}).")


def _to_strict_unit_fraction(val: Any, name: str) -> Fr:
    """Convert strict int / finite float / base Fraction into canonical base Fraction in (0, 1)."""
    if type(val) is Fr:
        fr = Fr(val.numerator, val.denominator)
    elif type(val) is int:
        fr = Fr(val, 1)
    elif type(val) is float:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}.")
        fr = Fr(str(val))
    else:
        raise ValueError(f"Invalid {name} {val!r} ({type(val).__name__}).")
    if not (Fr(0, 1) < fr < Fr(1, 1)):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {val!r}.")
    return fr


def _materialize_binary_matrix(
    mat: Any, name: str, expected_N: Optional[int] = None, expected_M: Optional[int] = None
) -> Tuple[Tuple[int, ...], ...]:
    """
    Materialize a 2D binary matrix once by copying & validating EACH row immediately as yielded
    (immune to reused mutable row buffers and inconsistent __len__/__iter__ containers).
    """
    if isinstance(mat, (str, bytes)):
        raise ValueError(f"{name} must be a 2D sequence of binary ints, not {type(mat).__name__}.")
    declared_len = len(mat) if hasattr(mat, "__len__") else None
    try:
        it = iter(mat)
    except TypeError as exc:
        raise ValueError(f"{name} must be iterable.") from exc

    rows: List[Tuple[int, ...]] = []
    width: Optional[int] = expected_M
    for i, row in enumerate(it):
        if isinstance(row, (str, bytes)):
            raise ValueError(f"{name} row {i} must be a sequence of binary ints, not {type(row).__name__}.")
        declared_row_len = len(row) if hasattr(row, "__len__") else None
        try:
            rt = tuple(row)
        except TypeError as exc:
            raise ValueError(f"{name} row {i} must be iterable.") from exc
        if declared_row_len is not None and declared_row_len != len(rt):
            raise ValueError(f"{name} row {i} reported len={declared_row_len} but yielded {len(rt)} entries.")
        if width is None:
            if len(rt) < 2:
                raise ValueError(f"{name} must have at least 2 columns, got {len(rt)}.")
            width = len(rt)
        elif len(rt) != width:
            raise ValueError(f"{name} row {i} width {len(rt)} != expected M={width}.")
        for c, v in enumerate(rt):
            if not _is_strict_binary(v):
                raise ValueError(
                    f"{name} entry ({i}, {c}) must be strict binary int in {{0, 1}}, "
                    f"got {v!r} ({type(v).__name__})."
                )
        rows.append(rt)

    if declared_len is not None and declared_len != len(rows):
        raise ValueError(f"{name} reported len={declared_len} but yielded {len(rows)} rows.")
    if not rows:
        raise ValueError(f"{name} must be a non-empty 2D binary matrix.")
    if expected_N is not None and len(rows) != expected_N:
        raise ValueError(f"{name} row count {len(rows)} != expected N={expected_N}.")
    return tuple(rows)


def make_matrix_oracle(full: Sequence[Sequence[int]], expected_N: int, expected_M: int) -> OracleFn:
    """Create a validated, immutable lazy oracle backed by a committed binary N x M matrix."""
    if not _is_strict_int(expected_N) or expected_N < 1 or not _is_strict_int(expected_M) or expected_M < 2:
        raise ValueError(f"Invalid expected dimensions ({expected_N!r}, {expected_M!r}).")
    snap_full = _materialize_binary_matrix(full, "full", expected_N=expected_N, expected_M=expected_M)

    def score_batch(cell_ids: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
        out: Dict[Tuple[int, int], int] = {}
        for item in cell_ids:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError(f"Invalid cell coordinate {item!r}.")
            i, c = item
            if not _is_strict_int(i) or not _is_strict_int(c) or not (0 <= i < expected_N and 0 <= c < expected_M):
                raise ValueError(f"Cell {(i, c)} out of bounds ({expected_N}, {expected_M}).")
            out[(i, c)] = snap_full[i][c]
        return out

    return score_batch


def _call_oracle_strict(
    oracle: OracleFn, req: List[Tuple[int, int]], N: int, M: int, b_cells: int
) -> Dict[Tuple[int, int], int]:
    """Single strict validation boundary checking plain tuple int keys, key set, and binary int values."""
    if not req:
        raise ValueError("Refusing empty oracle request.")
    if len(req) > b_cells:
        raise ValueError(f"Oracle request size {len(req)} exceeds committed b_cells={b_cells}.")
    if len(set(req)) != len(req):
        raise ValueError("Duplicate cell IDs in oracle request.")
    for (i, c) in req:
        if not _is_strict_int(i) or not _is_strict_int(c) or not (0 <= i < N and 0 <= c < M):
            raise ValueError(f"Invalid cell ID {(i, c)} for ({N}, {M}).")
    res = oracle(list(req))
    if type(res) is not dict or len(res) != len(req):
        raise ValueError("Oracle callback must return a plain dict with exact requested key count.")
    clean: Dict[Tuple[int, int], int] = {}
    req_set = set(req)
    for k, v in res.items():
        if type(k) is not tuple or len(k) != 2 or not _is_strict_int(k[0]) or not _is_strict_int(k[1]):
            raise ValueError(f"Oracle returned non-plain-int-tuple key {k!r} ({type(k).__name__}).")
        plain_k = (k[0], k[1])
        if plain_k not in req_set:
            raise ValueError(f"Oracle returned unexpected key {plain_k!r}.")
        if not _is_strict_binary(v):
            raise ValueError(f"Oracle returned non-binary int {v!r} (type {type(v).__name__}) at {plain_k}.")
        clean[plain_k] = v
    if len(clean) != len(req):
        raise ValueError("Oracle callback missing requested keys.")
    return clean


def _snapshot_and_validate(
    N: int,
    M: int,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]],
    delta: Any,
    eta: Any,
    b_cells: int,
    seed: Optional[int],
    cheap: Optional[Sequence[Sequence[int]]] = None,
    require_row_wave_fit: bool = False,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Optional[Tuple[Tuple[int, ...], ...]], Fr, Fr, random.Random]:
    """Materialize and strictly validate all caller-owned inputs into immutable tuples."""
    if not _is_strict_int(N) or N < 1 or not _is_strict_int(M) or M < 2:
        raise ValueError(f"Invalid dimensions N={N!r}, M={M!r}.")
    if isinstance(tie_ranks, (str, bytes)):
        raise ValueError("tie_ranks must be a sequence of ints.")
    tr_snap = tuple(tie_ranks)
    if len(tr_snap) != M or any(not _is_strict_int(x) for x in tr_snap) or set(tr_snap) != set(range(M)):
        raise ValueError(f"tie_ranks[c] must be a strict permutation of 0..{M-1} (0=best), got {tr_snap}.")
    d_fr = _to_strict_unit_fraction(delta, "delta")
    e_fr = _to_strict_unit_fraction(eta, "eta")
    if not _is_strict_int(b_cells) or b_cells < 1:
        raise ValueError(f"b_cells must be a positive strict int, got {b_cells!r}.")
    if require_row_wave_fit and b_cells < M:
        raise ValueError(f"Row-level wave execution requires b_cells >= M ({M}), got {b_cells}.")
    if seed is not None and not _is_strict_int(seed):
        raise ValueError("Audit seed must be None (fresh OS SystemRandom per draw) or strict int (deterministic replay).")

    if row_weights is None:
        rw_snap = tuple(1 for _ in range(N))
    else:
        if isinstance(row_weights, (str, bytes)):
            raise ValueError("row_weights must be a sequence of positive ints.")
        rw_snap = tuple(row_weights)
        if len(rw_snap) != N or any((not _is_strict_int(w) or w < 1) for w in rw_snap):
            raise ValueError("row_weights must be a length-N sequence of positive strict integers.")

    cheap_snap: Optional[Tuple[Tuple[int, ...], ...]] = None
    if cheap is not None:
        cheap_snap = _materialize_binary_matrix(cheap, "cheap", expected_N=N, expected_M=M)

    rng: random.Random = secrets.SystemRandom() if seed is None else random.Random(seed)
    return tr_snap, rw_snap, cheap_snap, d_fr, e_fr, rng


def tie_better(a: int, b: int, tie_ranks: Tuple[int, ...]) -> bool:
    return tie_ranks[a] < tie_ranks[b]


def exact_winner(totals: Sequence[int], tie_ranks: Sequence[int]) -> int:
    """Return exact tie-broken argmax over strict integer totals (negative sentinels allowed)."""
    if isinstance(totals, (str, bytes)) or isinstance(tie_ranks, (str, bytes)):
        raise ValueError("totals and tie_ranks must be sequences of strict integers.")
    tots_snap = tuple(totals)
    tr_snap = tuple(tie_ranks)
    if len(tots_snap) < 2 or len(tots_snap) != len(tr_snap):
        raise ValueError("totals and tie_ranks must have matching length >= 2.")
    if any(not _is_strict_int(v) for v in tots_snap):
        raise ValueError("Every entry in totals must be a strict int.")
    if any(not _is_strict_int(x) for x in tr_snap) or set(tr_snap) != set(range(len(tr_snap))):
        raise ValueError(f"tie_ranks must be a strict permutation of 0..{len(tr_snap)-1}.")
    best = 0
    for c in range(1, len(tots_snap)):
        if tots_snap[c] > tots_snap[best] or (tots_snap[c] == tots_snap[best] and tie_better(c, best, tr_snap)):
            best = c
    return best


def pps_draw_ordered_batch(items: List[Any], weights: Dict[Any, int], k: int, rng: random.Random) -> List[Any]:
    """Exact integer-ticket successive PPS-WOR draw; zero-weight items strictly excluded."""
    snap = [x for x in items if weights[x] > 0]
    out: List[Any] = []
    total_w = sum(weights[x] for x in snap)
    for _ in range(min(k, len(snap))):
        ticket = rng.randrange(total_w)
        acc = 0
        pick = 0
        for pos, x in enumerate(snap):
            acc += weights[x]
            if ticket < acc:
                pick = pos
                break
        chosen = snap.pop(pick)
        total_w -= weights[chosen]
        out.append(chosen)
    return out


def _validate_eta_grid(eta_grid: Sequence[Any]) -> Tuple[Fr, ...]:
    """Validate a non-empty sequence of exact betting fractions strictly in (0, 1)."""
    if isinstance(eta_grid, (str, bytes)):
        raise ValueError("eta_grid must be a non-empty sequence of betting fractions in (0, 1).")
    grid_snap = tuple(_to_strict_unit_fraction(e, "eta_grid entry") for e in eta_grid)
    if not grid_snap:
        raise ValueError("eta_grid must be non-empty.")
    return grid_snap


def _cpps_step_fast(
    wealth: Fr, b_val: int, w_act: int, w_i: int, D: int, eta: Fr, thresh: Fr
) -> Tuple[Fr, bool]:
    """
    Validated hot-loop exact-rational transition (Theorem 1).
    Edge contract: returns `crossed=True` when `D < 0` (deterministic refutation); callers MUST
    guard statistical-latch assignments with `D_val > 0` so deterministic refutations never set
    statistical latch flags.
    """
    if D < 0:
        return wealth, True
    if D == 0:
        return wealth, (b_val > 0)
    fac = (Fr(1, 1) - eta) + eta * Fr(w_act * b_val, w_i * D)
    nw = wealth * fac
    return nw, (nw >= thresh)


def _cpps_mixture_step_fast(
    wealths: List[Fr],
    b_val: int,
    w_act: int,
    w_i: int,
    D: int,
    eta_grid: Tuple[Fr, ...],
    thresh: Fr,
) -> Tuple[List[Fr], bool]:
    """
    Validated hot-loop exact-rational uniform discrete mixture supermartingale transition.
    Because each component M_s^{(eta_l)} is an exact nonnegative supermartingale with M_0 = 1,
    their uniform average M_s^mix = (1/L) * sum_l M_s^{(eta_l)} is an exact nonnegative
    supermartingale with M_0^mix = 1, satisfying P(exists s: M_s^mix >= thresh) <= 1 / thresh.
    Edge contract: returns `crossed=True` when `D < 0`; callers MUST guard statistical latches
    with `D_val > 0`.
    """
    if D < 0:
        return wealths, True
    if D == 0:
        return wealths, (b_val > 0)
    ratio = Fr(w_act * b_val, w_i * D)
    new_w = [w * ((Fr(1, 1) - e) + e * ratio) for w, e in zip(wealths, eta_grid)]
    return new_w, (sum(new_w, Fr(0, 1)) >= thresh * len(eta_grid))


def cpps_mixture_step_exact(
    wealths: Sequence[Fr],
    b_val: int,
    w_act: int,
    w_i: int,
    D: int,
    eta_grid: Sequence[Fr],
    thresh: Fr,
) -> Tuple[Tuple[Fr, ...], bool]:
    """
    Canonical checked exact-rational discrete mixture supermartingale transition.
    Accepts strict int / Fraction inputs only; preserves Theorem 1 & 2 exact Ville guarantees.
    """
    if isinstance(wealths, (str, bytes)) or isinstance(eta_grid, (str, bytes)):
        raise ValueError("wealths and eta_grid must be non-empty sequences of exact Fractions.")
    w_snap = [_to_exact_fraction(w, "wealths entry") for w in wealths]
    e_snap = tuple(_to_exact_fraction(e, "eta_grid entry") for e in eta_grid)
    th_fr = _to_exact_fraction(thresh, "thresh")
    if not w_snap or len(w_snap) != len(e_snap):
        raise ValueError("wealths and eta_grid must be non-empty sequences of identical length.")
    if any(w <= 0 for w in w_snap):
        raise ValueError("Every component wealth must be strictly positive.")
    if any(not (Fr(0, 1) < e < Fr(1, 1)) for e in e_snap):
        raise ValueError("Every eta_grid entry must lie strictly in (0, 1).")
    if th_fr <= 0:
        raise ValueError(f"thresh must be strictly positive, got {thresh!r}.")
    if not _is_strict_int(b_val) or b_val < 0:
        raise ValueError(f"b_val must be a nonnegative strict int, got {b_val!r}.")
    if not _is_strict_int(D):
        raise ValueError(f"D must be a strict int, got {D!r}.")
    if not _is_strict_int(w_act) or not _is_strict_int(w_i):
        raise ValueError(f"w_act and w_i must be strict ints, got {w_act!r}, {w_i!r}.")
    if D > 0 and (w_act <= 0 or w_i <= 0 or w_i > w_act):
        raise ValueError(f"Invalid active weights w_act={w_act}, w_i={w_i} for D > 0.")
    nw, crossed = _cpps_mixture_step_fast(w_snap, b_val, w_act, w_i, D, e_snap, th_fr)
    return tuple(nw), crossed


def cpps_step_exact(
    wealth: Fr, b_val: int, w_act: int, w_i: int, D: int, eta: Fr, thresh: Fr
) -> Tuple[Fr, bool]:
    """
    Canonical checked exact-rational supermartingale transition (Theorem 1):
      - Strict int / Fraction inputs only (rejects floats, bools, subclasses).
      - Validates wealth > 0, 0 < eta < 1, thresh > 0, b_val >= 0, w_act >= w_i > 0 (when D > 0).
      - D < 0: deterministic refutation
      - D == 0 and b_val > 0: deterministic refutation
      - D == 0 and b_val == 0: no-bet (F_t = 1)
      - D > 0: F_t = 1 - eta + eta * (w_act * b_val) / (w_i * D) >= 1 - eta > 0
    """
    w_fr = _to_exact_fraction(wealth, "wealth")
    e_fr = _to_exact_fraction(eta, "eta")
    th_fr = _to_exact_fraction(thresh, "thresh")
    if w_fr <= 0:
        raise ValueError(f"wealth must be strictly positive, got {wealth!r}.")
    if not (Fr(0, 1) < e_fr < Fr(1, 1)):
        raise ValueError(f"eta must lie strictly in (0, 1), got {eta!r}.")
    if th_fr <= 0:
        raise ValueError(f"thresh must be strictly positive, got {thresh!r}.")
    if not _is_strict_int(b_val) or b_val < 0:
        raise ValueError(f"b_val must be a nonnegative strict int, got {b_val!r}.")
    if not _is_strict_int(D):
        raise ValueError(f"D must be a strict int, got {D!r}.")
    if not _is_strict_int(w_act) or not _is_strict_int(w_i):
        raise ValueError(f"w_act and w_i must be strict ints, got {w_act!r}, {w_i!r}.")
    if D > 0 and (w_act <= 0 or w_i <= 0 or w_i > w_act):
        raise ValueError(f"Invalid active weights w_act={w_act}, w_i={w_i} for D > 0.")
    return _cpps_step_fast(w_fr, b_val, w_act, w_i, D, e_fr, th_fr)


# ---------------------------------------------------------------------------
# 2. Incremental Exact Bounds & Strict Deterministic Precedence Helpers
# ---------------------------------------------------------------------------

class _ScoreBounds:
    """Maintains exact per-candidate lower/upper bounds incrementally in O(1) per known/revealed cell."""

    __slots__ = ("M", "tr", "lb", "ub", "known_cells")

    def __init__(self, M: int, total_weight: int, tie_ranks: Tuple[int, ...]) -> None:
        self.M = M
        self.tr = tie_ranks
        self.lb = [0] * M
        self.ub = [total_weight] * M
        self.known_cells: Dict[Tuple[int, int], int] = {}

    def record(self, c: int, wi: int, val: int) -> None:
        if val == 1:
            self.lb[c] += wi
        else:
            self.ub[c] -= wi

    def record_cell(self, i: int, c: int, wi: int, val: int) -> None:
        prev = self.known_cells.get((i, c))
        if prev is not None:
            if prev != val:
                raise CausalProxyViolationError(
                    f"Oracle value {val} at cell ({i}, {c}) contradicts F_0-certified value {prev}."
                )
            return
        self.known_cells[(i, c)] = val
        self.record(c, wi, val)

    def beats_deterministically(self, c: int, a: int) -> bool:
        """True iff candidate c is guaranteed to beat candidate a under EVERY completion."""
        if c == a:
            return False
        if tie_better(c, a, self.tr):
            return self.lb[c] >= self.ub[a]
        return self.lb[c] > self.ub[a]

    def is_globally_possible(self, c: int) -> bool:
        """True iff no candidate a in 0..M-1 already beats c deterministically."""
        for a in range(self.M):
            if a != c and self.beats_deterministically(a, c):
                return False
        return True

    def possible_candidates(self) -> List[int]:
        return [c for c in range(self.M) if self.is_globally_possible(c)]

    def exact_winner_among(self, cands: Sequence[int]) -> Optional[int]:
        """Return candidate c in cands guaranteed to beat every other a in cands AND globally possible."""
        if len(cands) < 2:
            return None
        for c in cands:
            if not self.is_globally_possible(c):
                continue
            if all((a == c or self.beats_deterministically(c, a)) for a in cands):
                return c
        return None

    def global_exact_winner(self) -> Optional[int]:
        for c in range(self.M):
            if all((a == c or self.beats_deterministically(c, a)) for a in range(self.M)):
                return c
        return None


def _count_tasks(revealed: Dict[Tuple[int, int], int]) -> int:
    return len({i for (i, _) in revealed.keys()})


def _prepare_directional_proxy_bounds(
    *,
    proxy_mode: Any,
    ch: Tuple[Tuple[int, ...], ...],
    halted_mask: Optional[Sequence[Sequence[int]]],
    rw: Tuple[int, ...],
    N: int,
    M: int,
    tr: Tuple[int, ...],
) -> Tuple[Optional[Tuple[Tuple[int, ...], ...]], _ScoreBounds, Callable[[int, int, int], None]]:
    """
    Validate Theorem 2 directional/halting proxy preconditions, pre-seed F_0-determined cells in
    `_ScoreBounds`, and return `(hm_snap, bounds, validate_revealed_cell_fn)`.
    """
    if type(proxy_mode) is not str or proxy_mode not in VALID_PROXY_MODES:
        raise ValueError(f"proxy_mode must be one of {VALID_PROXY_MODES}, got {proxy_mode!r}.")
    bounds = _ScoreBounds(M, sum(rw), tr)
    hm_snap: Optional[Tuple[Tuple[int, ...], ...]] = None
    if proxy_mode == "under_halting":
        if halted_mask is None:
            raise ValueError("proxy_mode='under_halting' requires binary halted_mask.")
        hm_snap = _materialize_binary_matrix(halted_mask, "halted_mask", expected_N=N, expected_M=M)
        for i in range(N):
            for c in range(M):
                if hm_snap[i][c] == 0 and ch[i][c] != 0:
                    raise CausalProxyViolationError(
                        f"halted_mask[{i}][{c}]=0 requires conservative proxy cheap[{i}][{c}]=0, got {ch[i][c]}."
                    )
                if hm_snap[i][c] == 1:
                    bounds.record_cell(i, c, rw[i], ch[i][c])

        def _validate_hc(i: int, c: int, val: int) -> None:
            assert hm_snap is not None
            if hm_snap[i][c] == 1 and val != ch[i][c]:
                raise CausalProxyViolationError(
                    f"Halting invariance violated at cell ({i}, {c}): halted proxy={ch[i][c]} != oracle={val}."
                )
            if val < ch[i][c]:
                raise CausalProxyViolationError(
                    f"Under-approximation violated at cell ({i}, {c}): proxy={ch[i][c]} > oracle={val}."
                )

        return hm_snap, bounds, _validate_hc

    if halted_mask is not None:
        raise ValueError(f"halted_mask is only valid for proxy_mode='under_halting', got proxy_mode={proxy_mode!r}.")

    if proxy_mode == "over_necessary":
        for i in range(N):
            for c in range(M):
                if ch[i][c] == 0:
                    bounds.record_cell(i, c, rw[i], 0)

        def _validate_oc(i: int, c: int, val: int) -> None:
            if val > ch[i][c]:
                raise CausalProxyViolationError(
                    f"Over-approximation violated at cell ({i}, {c}): proxy={ch[i][c]} < oracle={val}."
                )

        return None, bounds, _validate_oc

    def _validate_two_sided(_i: int, _c: int, _val: int) -> None:
        return None

    return None, bounds, _validate_two_sided


def _chunked_survivor_completion(
    oracle: OracleFn,
    revealed: Dict[Tuple[int, int], int],
    bounds: _ScoreBounds,
    N: int,
    M: int,
    rw: Tuple[int, ...],
    tie_ranks: Tuple[int, ...],
    survivors: List[int],
    b_cells: int,
    paid_cells: int,
    paid_waves: int,
    max_batch: int,
    used_stat_elim: bool,
    validate_cell_fn: Optional[Callable[[int, int, int], None]] = None,
) -> AuditResult:
    # Retain entry survivors so deterministic resolution among the completion wave's entry set
    # is always tested BEFORE pruning to a singleton (preserving accurate determined_among_survivors).
    entry_surv = list(survivors)
    did_complete = False
    while True:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            if paid_cells == 0:
                return AuditResult(g_win, False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                g_win, True, True, False, False, did_complete,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_entry = bounds.exact_winner_among(entry_surv)
        if s_win_entry is not None:
            if paid_cells == 0:
                return AuditResult(s_win_entry, False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                s_win_entry, False, True, used_stat_elim, False, did_complete,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        active_surv = [c for c in entry_surv if bounds.is_globally_possible(c)]
        if not active_surv:
            active_surv = bounds.possible_candidates()
            used_stat_elim = False
            entry_surv = list(active_surv)
            continue
        if len(active_surv) == 1:
            if paid_cells == 0:
                return AuditResult(active_surv[0], False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                active_surv[0], False, False, used_stat_elim, not did_complete, did_complete,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        entry_surv = list(active_surv)
        missing = [
            (i, c)
            for i in range(N)
            for c in entry_surv
            if (i, c) not in revealed and (i, c) not in bounds.known_cells
        ]
        if not missing:
            break
        did_complete = True
        chunk = missing[:b_cells]
        res = _call_oracle_strict(oracle, chunk, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(chunk))
        for cell, v in res.items():
            if validate_cell_fn is not None:
                validate_cell_fn(cell[0], cell[1], v)
            revealed[cell] = v
            bounds.record_cell(cell[0], cell[1], rw[cell[0]], v)
            paid_cells += 1

    g_win = bounds.global_exact_winner()
    if g_win is not None:
        if paid_cells == 0:
            return AuditResult(g_win, False, False, False, False, False, 0, 0, 0, 0)
        return AuditResult(
            g_win, True, True, False, False, did_complete,
            paid_cells, _count_tasks(revealed), paid_waves, max_batch,
        )
    min_sentinel = -(1 + sum(rw))
    tots = [
        sum(rw[i] * (revealed[(i, c)] if (i, c) in revealed else bounds.known_cells[(i, c)]) for i in range(N))
        if c in entry_surv
        else min_sentinel
        for c in range(M)
    ]
    w_fin = exact_winner(tots, tie_ranks)
    if not bounds.is_globally_possible(w_fin):
        return _chunked_survivor_completion(
            oracle, revealed, bounds, N, M, rw, tie_ranks,
            bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            validate_cell_fn=validate_cell_fn,
        )
    if paid_cells == 0:
        return AuditResult(w_fin, False, False, False, False, False, 0, 0, 0, 0)
    return AuditResult(
        w_fin, False, True, used_stat_elim, False, did_complete,
        paid_cells, _count_tasks(revealed), paid_waves, max_batch,
    )


# ---------------------------------------------------------------------------
# 3. Certified Exact-Rational Lazy-Oracle Algorithms
# ---------------------------------------------------------------------------

def _run_full_row_polling_with_order(
    N: int,
    M: int,
    oracle: OracleFn,
    tr: Tuple[int, ...],
    rw: Tuple[int, ...],
    d_fr: Fr,
    e_fr: Fr,
    b_cells: int,
    order: List[int],
) -> AuditResult:
    """Internal row-polling loop given a validated order; public certified API always samples freshly."""
    kap = [[1 if tie_better(c, a, tr) else 0 for a in range(M)] for c in range(M)]
    thresh = Fr(M - 1, 1) / d_fr
    hit_stat = [[False] * M for _ in range(M)]
    hit_exact = [[c == a for a in range(M)] for c in range(M)]
    w_q = [[Fr(1, 1)] * M for _ in range(M)]
    s = [[0] * M for _ in range(M)]
    eliminated = [False] * M
    used_stat_elim = False
    revealed: Dict[Tuple[int, int], int] = {}
    total_w = sum(rw)
    bounds = _ScoreBounds(M, total_w, tr)
    paid_cells = 0
    paid_waves = 0
    max_batch = 0
    rem_w_total = total_w
    pos = 0

    while pos < N:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
        if not live:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        if len(live) == 1:
            return AuditResult(
                live[0], False, False, used_stat_elim, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        wave_survivors = list(live)
        rows_per_wave = b_cells // len(wave_survivors)
        batch = order[pos : pos + rows_per_wave]
        pos += len(batch)
        req = [(r_idx, c) for r_idx in batch for c in wave_survivors if (r_idx, c) not in revealed]
        if req:
            res = _call_oracle_strict(oracle, req, N, M, b_cells)
            paid_waves += 1
            max_batch = max(max_batch, len(req))
            for cell, v in res.items():
                revealed[cell] = v
                bounds.record(cell[1], rw[cell[0]], v)
                paid_cells += 1

        # STRICT DETERMINISTIC PRECEDENCE BEFORE ANY NEW STATISTICAL ELIMINATION:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        for idx_in_b, r_idx in enumerate(batch):
            rem_rows = N - (pos - len(batch) + idx_in_b)
            wi = rw[r_idx]
            for c in wave_survivors:
                for a in wave_survivors:
                    if c == a or hit_exact[c][a] or hit_stat[c][a]:
                        continue
                    ds = wi * (revealed[(r_idx, c)] - revealed[(r_idx, a)])
                    num = rem_w_total - s[c][a] - kap[c][a]
                    if num < 2 * rem_w_total:
                        w_q[c][a], cr = _cpps_step_fast(w_q[c][a], wi + ds, rem_rows, 1, num, e_fr, thresh)
                    else:
                        cr = False
                    s[c][a] += ds
                    if s[c][a] - (rem_w_total - wi) > -kap[c][a]:
                        hit_exact[c][a] = True
                        hit_stat[c][a] = False
                    elif cr and num > 0:
                        hit_stat[c][a] = True
            rem_w_total -= wi

        # 1. Deterministic pairwise & global-impossibility eliminations FIRST:
        for a in range(M):
            if not eliminated[a]:
                if (not bounds.is_globally_possible(a)) or any(
                    hit_exact[c][a] for c in range(M) if c != a and not eliminated[c]
                ):
                    eliminated[a] = True

        # Check exact winner among still-uneliminated deterministic survivors before statistical latches:
        det_live = [c for c in range(M) if not eliminated[c]]
        if not det_live:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win_det = bounds.exact_winner_among(det_live)
        if s_win_det is not None:
            return AuditResult(
                s_win_det, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        # 2. Statistical eliminations ONLY from non-eliminated, non-inferior challengers:
        stat_elim_now: Set[int] = set()
        for a in det_live:
            if any(
                hit_stat[c][a] and not bounds.beats_deterministically(a, c)
                for c in det_live
                if c != a
            ):
                stat_elim_now.add(a)
        for a in stat_elim_now:
            eliminated[a] = True
            used_stat_elim = True

        live_after = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
        if not live_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win = bounds.exact_winner_among(live_after)
        if s_win is not None:
            return AuditResult(
                s_win, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        if len(live_after) == 1:
            return AuditResult(
                live_after[0], False, False, used_stat_elim, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

    live = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
    return _chunked_survivor_completion(
        oracle, revealed, bounds, N, M, rw, tr, live, b_cells, paid_cells, paid_waves, max_batch, used_stat_elim
    )


def run_full_row_polling(
    N: int,
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(3, 4),
    seed: Optional[int] = None,
) -> AuditResult:
    """No-proxy uniform-WOR row polling with (M - 1) Bonferroni threshold."""
    tr, rw, _, d_fr, e_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, eta, b_cells, seed, require_row_wave_fit=True
    )
    order = list(range(N))
    rng.shuffle(order)
    return _run_full_row_polling_with_order(N, M, oracle, tr, rw, d_fr, e_fr, b_cells, order)


def run_full_cell_polling(
    N: int,
    M: int,
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(3, 4),
    seed: Optional[int] = None,
) -> AuditResult:
    """No-proxy weighted PPS-WOR cell polling with (M - 1) Bonferroni threshold."""
    tr, rw, _, d_fr, e_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, eta, b_cells, seed
    )
    kap = [[1 if tie_better(c, a, tr) else 0 for a in range(M)] for c in range(M)]
    thresh = Fr(M - 1, 1) / d_fr
    W_tot = sum(rw)

    rem_by_col = [list(range(N)) for _ in range(M)]
    obs_wsum = [0] * M
    obs_wcnt = [0] * M
    rem_wcol = [W_tot] * M
    hit_stat = [[False] * M for _ in range(M)]
    hit_exact = [[c == a for a in range(M)] for c in range(M)]
    w_q = [[Fr(1, 1)] * M for _ in range(M)]
    eliminated = [False] * M
    used_stat_elim = False
    revealed: Dict[Tuple[int, int], int] = {}
    bounds = _ScoreBounds(M, W_tot, tr)
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    while True:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
        if not live:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        if len(live) == 1:
            return AuditResult(
                live[0], False, False, used_stat_elim, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        wave_survivors = list(live)
        pool = [(i, c) for c in wave_survivors for i in rem_by_col[c]]
        if not pool:
            break
        W_pool = {(i, c): rw[i] for (i, c) in pool}
        batch = pps_draw_ordered_batch(pool, W_pool, b_cells, rng)
        res = _call_oracle_strict(oracle, batch, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(batch))
        for cell, v in res.items():
            revealed[cell] = v
            bounds.record(cell[1], rw[cell[0]], v)
            paid_cells += 1

        # STRICT DETERMINISTIC PRECEDENCE BEFORE ANY NEW STATISTICAL ELIMINATION:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        for (i, c_draw) in batch:
            val = revealed[(i, c_draw)]
            wi = rw[i]
            for c in wave_survivors:
                for a in wave_survivors:
                    if c == a or hit_exact[c][a] or hit_stat[c][a]:
                        continue
                    if c_draw != c and c_draw != a:
                        continue
                    w_act = rem_wcol[c] + rem_wcol[a]
                    rem_cap = (W_tot - kap[c][a]) - (obs_wsum[c] + (obs_wcnt[a] - obs_wsum[a]))
                    b_val = wi * (val if c_draw == c else (1 - val))
                    if rem_cap < w_act:
                        w_q[c][a], cr = _cpps_step_fast(w_q[c][a], b_val, w_act, wi, rem_cap, e_fr, thresh)
                        if cr and rem_cap > 0:
                            hit_stat[c][a] = True
            rem_by_col[c_draw].remove(i)
            rem_wcol[c_draw] -= wi
            obs_wsum[c_draw] += wi * val
            obs_wcnt[c_draw] += wi
            for c in wave_survivors:
                for a in wave_survivors:
                    if c == a or hit_exact[c][a]:
                        continue
                    if obs_wsum[c] - (obs_wsum[a] + rem_wcol[a]) > -kap[c][a]:
                        hit_exact[c][a] = True
                        hit_stat[c][a] = False

        # 1. Deterministic pairwise & global-impossibility eliminations FIRST:
        for a in range(M):
            if not eliminated[a]:
                if (not bounds.is_globally_possible(a)) or any(
                    hit_exact[c][a] for c in range(M) if c != a and not eliminated[c]
                ):
                    eliminated[a] = True

        det_live = [c for c in range(M) if not eliminated[c]]
        if not det_live:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win_det = bounds.exact_winner_among(det_live)
        if s_win_det is not None:
            return AuditResult(
                s_win_det, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        # 2. Statistical eliminations ONLY from non-eliminated, non-inferior challengers:
        stat_elim_now: Set[int] = set()
        for a in det_live:
            if any(
                hit_stat[c][a] and not bounds.beats_deterministically(a, c)
                for c in det_live
                if c != a
            ):
                stat_elim_now.add(a)
        for a in stat_elim_now:
            eliminated[a] = True
            used_stat_elim = True

        live_after = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
        if not live_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
            )
        s_win = bounds.exact_winner_among(live_after)
        if s_win is not None:
            return AuditResult(
                s_win, False, True, used_stat_elim, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        if len(live_after) == 1:
            return AuditResult(
                live_after[0], False, False, used_stat_elim, True, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

    live = [c for c in range(M) if not eliminated[c] and bounds.is_globally_possible(c)]
    return _chunked_survivor_completion(
        oracle, revealed, bounds, N, M, rw, tr, live, b_cells, paid_cells, paid_waves, max_batch, used_stat_elim
    )


def run_row_cpps(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    active_cond: bool = True,
    unclipped: bool = True,
    seed: Optional[int] = None,
    *,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Lazy-Row CPPS-WOR audit (Theorems 1 & 2, exact rational wealth, no Bonferroni factor)."""
    if not _is_strict_bool(active_cond):
        raise ValueError(f"active_cond must be strict bool, got {active_cond!r}.")
    if not _is_strict_bool(unclipped):
        raise ValueError(f"unclipped must be strict bool, got {unclipped!r}.")
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, e_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, eta, b_cells, seed, require_row_wave_fit=True
    )
    e_grid: Tuple[Fr, ...] = (e_fr,) if eta_grid is None else _validate_eta_grid(eta_grid)
    use_mixture = len(e_grid) > 1
    hm_snap, bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
        proxy_mode=proxy_mode,
        ch=ch,
        halted_mask=halted_mask,
        rw=rw,
        N=N,
        M=M,
        tr=tr,
    )
    if proxy_mode != "two_sided" and (not active_cond or not unclipped):
        raise ValueError("Directional/halting proxy modes require active_cond=True and unclipped=True.")

    tots_c = [sum(rw[i] * ch[i][c] for i in range(N)) for c in range(M)]
    w_hat = exact_winner(tots_c, tr)
    rivals = [c for c in range(M) if c != w_hat]
    h_map = {rv: (tots_c[w_hat] - tots_c[rv]) + (0 if tie_better(rv, w_hat, tr) else 1) for rv in rivals}
    if proxy_mode == "under_halting":
        assert hm_snap is not None
        U_mat = {rv: [rw[i] * (1 - hm_snap[i][rv]) for i in range(N)] for rv in rivals}
    elif proxy_mode == "over_necessary":
        U_mat = {rv: [rw[i] * ch[i][w_hat] for i in range(N)] for rv in rivals}
    else:
        U_mat = {rv: [rw[i] * max(0, 1 + ch[i][w_hat] - ch[i][rv]) for i in range(N)] for rv in rivals}
    thresh = Fr(1, 1) / d_fr

    rem = list(range(N))
    w_q = {rv: Fr(1, 1) for rv in rivals}
    w_q_mix = {rv: [Fr(1, 1)] * len(e_grid) for rv in rivals}
    latched_exact: Set[int] = set()
    latched_stat: Set[int] = set()
    cum_e = {rv: 0 for rv in rivals}
    U_rem = {rv: sum(U_mat[rv]) for rv in rivals}
    for rv in rivals:
        if h_map[rv] - cum_e[rv] > U_rem[rv] or not bounds.is_globally_possible(rv):
            latched_exact.add(rv)
    revealed: Dict[Tuple[int, int], int] = {}
    paid_cells = 0
    paid_waves = 0
    max_batch = 0

    while rem:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            if paid_cells == 0:
                return AuditResult(g_win, False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        if not live:
            if bounds.is_globally_possible(w_hat):
                if paid_cells == 0:
                    return AuditResult(w_hat, False, False, False, False, False, 0, 0, 0, 0)
                return AuditResult(
                    w_hat, False, False, len(latched_stat) > 0, True, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
            )

        wave_survivors = [w_hat] + live
        rows_per_wave = b_cells // len(wave_survivors)
        W_t = {i: max(U_mat[rv][i] for rv in live) for i in rem}
        batch = pps_draw_ordered_batch(rem, W_t, rows_per_wave, rng)
        if not batch:
            break

        req = [
            (idx, c)
            for idx in batch
            for c in wave_survivors
            if (idx, c) not in revealed and (idx, c) not in bounds.known_cells
        ]
        wave_res: Dict[Tuple[int, int], int] = {}
        if req:
            wave_res = _call_oracle_strict(oracle, req, N, M, b_cells)
            paid_waves += 1
            max_batch = max(max_batch, len(req))

        latched_stat_before_wave = set(latched_stat)

        # Incremental active-weight totals for O(1) lookup per rival per draw in wave:
        w_all_rem = sum(W_t[j] for j in rem)
        w_act_rem = {rv: sum(W_t[j] for j in rem if U_mat[rv][j] > 0) for rv in live}

        # Strict F_t-adapted logical reveal loop: reveal ONE row at a time into `revealed` & `bounds`
        # so within-wave latch decisions NEVER peek at later rows in the same wave!
        for idx in batch:
            for c in wave_survivors:
                cell = (idx, c)
                if cell in wave_res:
                    v = wave_res[cell]
                    validate_cell_fn(idx, c, v)
                    revealed[cell] = v
                    bounds.record_cell(idx, c, rw[idx], v)
                    paid_cells += 1

            Wi = W_t[idx]
            val_w = revealed[(idx, w_hat)] if (idx, w_hat) in revealed else bounds.known_cells[(idx, w_hat)]
            for rv in list(live):
                if rv in latched_exact or rv in latched_stat:
                    continue
                ui = U_mat[rv][idx]
                val_rv = revealed[(idx, rv)] if (idx, rv) in revealed else bounds.known_cells[(idx, rv)]
                ei = rw[idx] * ((ch[idx][w_hat] - ch[idx][rv]) - (val_w - val_rv))
                rem_need = h_map[rv] - cum_e[rv]
                if rem_need > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
                elif Wi > 0:
                    b_val = (ui - ei) if unclipped else (ui - max(0, ei))
                    D_val = U_rem[rv] - rem_need
                    if active_cond:
                        if ui > 0:
                            if use_mixture:
                                w_q_mix[rv], cr = _cpps_mixture_step_fast(
                                    w_q_mix[rv], b_val, w_act_rem[rv], Wi, D_val, e_grid, thresh
                                )
                            else:
                                w_q[rv], cr = _cpps_step_fast(w_q[rv], b_val, w_act_rem[rv], Wi, D_val, e_grid[0], thresh)
                            if cr and D_val > 0 and not bounds.beats_deterministically(rv, w_hat):
                                latched_stat.add(rv)
                    else:
                        if use_mixture:
                            w_q_mix[rv], cr = _cpps_mixture_step_fast(
                                w_q_mix[rv], max(0, b_val), w_all_rem, Wi, D_val, e_grid, thresh
                            )
                        else:
                            w_q[rv], cr = _cpps_step_fast(
                                w_q[rv], max(0, b_val), w_all_rem, Wi, D_val, e_grid[0], thresh
                            )
                        if cr and D_val > 0 and not bounds.beats_deterministically(rv, w_hat):
                            latched_stat.add(rv)
                cum_e[rv] += ei
                U_rem[rv] -= ui
                if h_map[rv] - cum_e[rv] > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)
            rem.remove(idx)
            w_all_rem -= Wi
            for rv in live:
                if U_mat[rv][idx] > 0:
                    w_act_rem[rv] -= Wi

        # STRICT DETERMINISTIC PRECEDENCE AT WAVE END BEFORE RELYING ON ANY NEW STATISTICAL LATCHES:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, len(latched_stat_before_wave) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        # Also deterministically eliminate rivals already globally impossible:
        for rv in list(live):
            if not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                latched_stat.discard(rv)

        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live_after = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        surv_after = [c for c in ([w_hat] + live_after) if bounds.is_globally_possible(c)]
        if not surv_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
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
        oracle, revealed, bounds, N, M, rw, tr, survivors, b_cells, paid_cells, paid_waves, max_batch,
        len(latched_stat) > 0, validate_cell_fn=validate_cell_fn,
    )


def run_atomic_cell_cpps(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    seed: Optional[int] = None,
    *,
    proxy_mode: str = "two_sided",
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Atomic-Cell CPPS-WOR audit (Theorems 1 & 2, exact rational wealth, no Bonferroni factor)."""
    ch = _materialize_binary_matrix(cheap, "cheap")
    N = len(ch)
    M = len(ch[0])
    tr, rw, _, d_fr, e_fr, rng = _snapshot_and_validate(
        N, M, tie_ranks, row_weights, delta, eta, b_cells, seed
    )
    e_grid: Tuple[Fr, ...] = (e_fr,) if eta_grid is None else _validate_eta_grid(eta_grid)
    use_mixture = len(e_grid) > 1
    hm_snap, bounds, validate_cell_fn = _prepare_directional_proxy_bounds(
        proxy_mode=proxy_mode,
        ch=ch,
        halted_mask=halted_mask,
        rw=rw,
        N=N,
        M=M,
        tr=tr,
    )
    tots_c = [sum(rw[i] * ch[i][c] for i in range(N)) for c in range(M)]
    w_hat = exact_winner(tots_c, tr)
    rivals = [c for c in range(M) if c != w_hat]
    h_map = {rv: (tots_c[w_hat] - tots_c[rv]) + (0 if tie_better(rv, w_hat, tr) else 1) for rv in rivals}
    thresh = Fr(1, 1) / d_fr

    rem = [(i, c) for i in range(N) for c in range(M) if (i, c) not in bounds.known_cells]
    w_q = {rv: Fr(1, 1) for rv in rivals}
    w_q_mix = {rv: [Fr(1, 1)] * len(e_grid) for rv in rivals}
    latched_exact: Set[int] = set()
    latched_stat: Set[int] = set()
    cum_e = {rv: 0 for rv in rivals}

    # Exact O(N*M) initialization of U_rem[rv] (equivalent to summing U_cell[rv][cell] over rem),
    # with explicit fail-closed assertions verifying the known_cells / U_rem invariants (no under-counting).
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

    while rem or bounds.global_exact_winner() is not None:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            if paid_cells == 0:
                return AuditResult(g_win, False, False, False, False, False, 0, 0, 0, 0)
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        if not live:
            if bounds.is_globally_possible(w_hat):
                if paid_cells == 0:
                    return AuditResult(w_hat, False, False, False, False, False, 0, 0, 0, 0)
                return AuditResult(
                    w_hat, False, False, len(latched_stat) > 0, True, False,
                    paid_cells, _count_tasks(revealed), paid_waves, max_batch,
                )
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
            )

        wave_survivors = [w_hat] + live
        live_set = set(live)
        # Exact O(|rem|) construction of W_t[cell] = max_{rv in live} U_cell[rv][cell]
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
            break

        wave_res = _call_oracle_strict(oracle, batch, N, M, b_cells)
        paid_waves += 1
        max_batch = max(max_batch, len(batch))
        latched_stat_before_wave = set(latched_stat)

        # In all three modes, W_t[cell] == U_cell[rv][cell] == rw[i] on every active cell of rv,
        # so active remaining weight for rv equals U_rem[rv] identically before each draw.
        w_act_rem = {rv: U_rem[rv] for rv in live}

        # Strict F_t-adapted logical reveal loop: reveal ONE cell at a time into `revealed` & `bounds`
        # so within-wave latch decisions NEVER peek at later cells in the same wave!
        for (i, c_draw) in batch:
            val = wave_res[(i, c_draw)]
            validate_cell_fn(i, c_draw, val)
            revealed[(i, c_draw)] = val
            bounds.record_cell(i, c_draw, rw[i], val)
            paid_cells += 1

            Wi = W_t[(i, c_draw)]
            if c_draw == w_hat:
                affected_rivals = live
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
                    if use_mixture:
                        w_q_mix[rv], cr = _cpps_mixture_step_fast(
                            w_q_mix[rv], ui - gi, w_act_rem[rv], Wi, D_val, e_grid, thresh
                        )
                    else:
                        w_q[rv], cr = _cpps_step_fast(w_q[rv], ui - gi, w_act_rem[rv], Wi, D_val, e_grid[0], thresh)
                    if cr and D_val > 0 and not bounds.beats_deterministically(rv, w_hat):
                        latched_stat.add(rv)
                cum_e[rv] += gi
                U_rem[rv] -= ui
                if ui > 0:
                    w_act_rem[rv] -= Wi
                if h_map[rv] - cum_e[rv] > U_rem[rv]:
                    latched_exact.add(rv)
                    latched_stat.discard(rv)

        batch_set = set(batch)
        rem = [cell for cell in rem if cell not in batch_set]

        # STRICT DETERMINISTIC PRECEDENCE AT WAVE END BEFORE RELYING ON ANY NEW STATISTICAL LATCHES:
        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        s_win_pre = bounds.exact_winner_among(wave_survivors)
        if s_win_pre is not None:
            return AuditResult(
                s_win_pre, False, True, len(latched_stat_before_wave) > 0, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )

        for rv in list(live):
            if not bounds.is_globally_possible(rv):
                latched_exact.add(rv)
                latched_stat.discard(rv)

        g_win = bounds.global_exact_winner()
        if g_win is not None:
            return AuditResult(
                g_win, True, True, False, False, False,
                paid_cells, _count_tasks(revealed), paid_waves, max_batch,
            )
        live_after = [rv for rv in rivals if rv not in latched_exact and rv not in latched_stat]
        surv_after = [c for c in ([w_hat] + live_after) if bounds.is_globally_possible(c)]
        if not surv_after:
            return _chunked_survivor_completion(
                oracle, revealed, bounds, N, M, rw, tr,
                bounds.possible_candidates(), b_cells, paid_cells, paid_waves, max_batch, False,
                validate_cell_fn=validate_cell_fn,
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
        oracle, revealed, bounds, N, M, rw, tr, survivors, b_cells, paid_cells, paid_waves, max_batch,
        len(latched_stat) > 0, validate_cell_fn=validate_cell_fn,
    )


def run_row_cpps_halting(
    cheap: Sequence[Sequence[int]],
    halted_mask: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    seed: Optional[int] = None,
    *,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Theorem 2(a) Halting-Conditioned Lazy-Row CPPS-WOR (`CPPS-HC`)."""
    return run_row_cpps(
        cheap,
        oracle,
        tie_ranks,
        row_weights=row_weights,
        delta=delta,
        b_cells=b_cells,
        eta=eta,
        active_cond=True,
        unclipped=True,
        seed=seed,
        proxy_mode="under_halting",
        halted_mask=halted_mask,
        eta_grid=eta_grid,
    )


def run_atomic_cell_cpps_halting(
    cheap: Sequence[Sequence[int]],
    halted_mask: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    seed: Optional[int] = None,
    *,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Theorem 2(a) Halting-Conditioned Atomic-Cell CPPS-WOR (`CPPS-HC`)."""
    return run_atomic_cell_cpps(
        cheap,
        oracle,
        tie_ranks,
        row_weights=row_weights,
        delta=delta,
        b_cells=b_cells,
        eta=eta,
        seed=seed,
        proxy_mode="under_halting",
        halted_mask=halted_mask,
        eta_grid=eta_grid,
    )


def run_row_cpps_overapprox(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    seed: Optional[int] = None,
    *,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Theorem 2(b) Over-Approximating Necessary-Condition Lazy-Row CPPS-WOR (`CPPS-OC`)."""
    return run_row_cpps(
        cheap,
        oracle,
        tie_ranks,
        row_weights=row_weights,
        delta=delta,
        b_cells=b_cells,
        eta=eta,
        active_cond=True,
        unclipped=True,
        seed=seed,
        proxy_mode="over_necessary",
        eta_grid=eta_grid,
    )


def run_atomic_cell_cpps_overapprox(
    cheap: Sequence[Sequence[int]],
    oracle: OracleFn,
    tie_ranks: Sequence[int],
    row_weights: Optional[Sequence[int]] = None,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    seed: Optional[int] = None,
    *,
    eta_grid: Optional[Sequence[Any]] = None,
) -> AuditResult:
    """Theorem 2(b) Over-Approximating Necessary-Condition Atomic-Cell CPPS-WOR (`CPPS-OC`)."""
    return run_atomic_cell_cpps(
        cheap,
        oracle,
        tie_ranks,
        row_weights=row_weights,
        delta=delta,
        b_cells=b_cells,
        eta=eta,
        seed=seed,
        proxy_mode="over_necessary",
        eta_grid=eta_grid,
    )


# ---------------------------------------------------------------------------
# 4. Exact-Integer Direct Ledger Summarization & Break-Even Ratios
# ---------------------------------------------------------------------------

def _round_ratio(num: int, den: int, places: int) -> str:
    """
    Exact integer-arithmetic half-up decimal rounding of num / den to `places` decimal digits.
    Completely independent of Decimal ambient context precision (zero double-rounding).
    """
    if not _is_strict_int(num) or not _is_strict_int(den) or not _is_strict_int(places):
        raise ValueError("num, den, and places must be strict integers.")
    if den <= 0:
        raise ValueError(f"Denominator must be strictly positive, got {den}.")
    if places < 0:
        raise ValueError(f"places must be nonnegative, got {places}.")
    neg = num < 0
    scale = 10**places
    q, r = divmod(abs(num) * scale, den)
    if 2 * r >= den:
        q += 1
    sign = "-" if (neg and q > 0) else ""
    if places == 0:
        return f"{sign}{q}"
    int_part, frac_part = divmod(q, scale)
    return f"{sign}{int_part}.{frac_part:0{places}d}"


def summarize_records_direct(records: Iterable[Dict[str, Any]]) -> Dict[Tuple[int, str, str], Dict[str, Any]]:
    """
    Validate and accumulate raw per-seed integer records immediately as yielded (immune to
    post-yield dict mutation) and format using exact integer-arithmetic half-up rounding.
    """
    acc: Dict[Tuple[int, str, str], List[int]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError(f"Record must be a dict, got {type(rec).__name__}.")
        N = rec.get("N")
        regime = rec.get("regime")
        arm = rec.get("arm")
        winner = rec.get("winner")
        true_winner = rec.get("true_winner")
        paid_cells = rec.get("paid_cells")
        paid_waves = rec.get("paid_waves")
        early_cert = rec.get("early_certificate")
        used_comp = rec.get("used_completion")

        if not _is_strict_int(N) or N < 1:
            raise ValueError(f"Invalid record N={N!r}.")
        if type(regime) is not str or not regime:
            raise ValueError(f"Invalid record regime={regime!r}.")
        if type(arm) is not str or not arm:
            raise ValueError(f"Invalid record arm={arm!r}.")
        if not _is_strict_int(winner) or winner < 0:
            raise ValueError(f"Invalid record winner={winner!r}.")
        if not _is_strict_int(true_winner) or true_winner < 0:
            raise ValueError(f"Invalid record true_winner={true_winner!r}.")
        if not _is_strict_int(paid_cells) or paid_cells < 0:
            raise ValueError(f"Invalid record paid_cells={paid_cells!r}.")
        if not _is_strict_int(paid_waves) or paid_waves < 0:
            raise ValueError(f"Invalid record paid_waves={paid_waves!r}.")
        if not _is_strict_bool(early_cert):
            raise ValueError(f"Invalid record early_certificate={early_cert!r}.")
        if not _is_strict_bool(used_comp):
            raise ValueError(f"Invalid record used_completion={used_comp!r}.")
        if early_cert and used_comp:
            raise ValueError(
                "Impossible record flags: early_certificate=True and used_completion=True are mutually exclusive."
            )

        has_tasks = "paid_tasks" in rec
        has_docs = "paid_docs" in rec
        if not has_tasks and not has_docs:
            raise ValueError("Record must include paid_tasks (or legacy alias paid_docs).")
        if has_tasks and has_docs:
            if not _is_strict_int(rec["paid_tasks"]) or not _is_strict_int(rec["paid_docs"]):
                raise ValueError("paid_tasks and paid_docs must be strict ints.")
            if rec["paid_tasks"] != rec["paid_docs"]:
                raise ValueError(
                    f"Conflicting paid_tasks={rec['paid_tasks']} vs paid_docs={rec['paid_docs']}."
                )
            paid_tasks = rec["paid_tasks"]
        else:
            paid_tasks = rec["paid_tasks"] if has_tasks else rec["paid_docs"]
            if not _is_strict_int(paid_tasks):
                raise ValueError(f"Invalid record paid_tasks={paid_tasks!r}.")
        if paid_tasks < 0:
            raise ValueError(f"Invalid negative paid_tasks={paid_tasks}.")
        if paid_cells == 0:
            if paid_tasks != 0 or paid_waves != 0 or early_cert or used_comp:
                raise ValueError(
                    f"Impossible zero-cell record counters/flags: N={N}, cells=0, tasks={paid_tasks}, "
                    f"waves={paid_waves}, early_certificate={early_cert}, used_completion={used_comp}."
                )
        else:
            if paid_tasks < 1 or paid_tasks > paid_cells or paid_tasks > N or paid_waves < 1 or paid_waves > paid_cells:
                raise ValueError(
                    f"Impossible record counters: N={N}, cells={paid_cells}, tasks={paid_tasks}, waves={paid_waves}."
                )
        if "max_executed_batch" in rec:
            max_batch = rec["max_executed_batch"]
            if not _is_strict_int(max_batch) or max_batch < 0:
                raise ValueError(f"Invalid record max_executed_batch={max_batch!r}.")
            if paid_cells == 0:
                if max_batch != 0:
                    raise ValueError(
                        f"Impossible zero-cell max_executed_batch={max_batch} with paid_cells=0."
                    )
            else:
                if (
                    max_batch < 1
                    or max_batch > paid_cells
                    or paid_cells < max_batch + (paid_waves - 1)
                    or paid_waves * max_batch < paid_cells
                ):
                    raise ValueError(
                        f"Impossible wave-shape counters: cells={paid_cells}, waves={paid_waves}, "
                        f"max_executed_batch={max_batch}."
                    )
        glob_det: Optional[bool] = None
        if "globally_determined" in rec:
            glob_det = rec["globally_determined"]
            if not _is_strict_bool(glob_det):
                raise ValueError(f"Invalid record globally_determined={glob_det!r}.")
        det_surv: Optional[bool] = None
        if "determined_among_survivors" in rec:
            det_surv = rec["determined_among_survivors"]
            if not _is_strict_bool(det_surv):
                raise ValueError(f"Invalid record determined_among_survivors={det_surv!r}.")
        relies_stat: Optional[bool] = None
        if "relies_on_statistical_elimination" in rec:
            relies_stat = rec["relies_on_statistical_elimination"]
            if not _is_strict_bool(relies_stat):
                raise ValueError(
                    f"Invalid record relies_on_statistical_elimination={relies_stat!r}."
                )
        v2_flags = (glob_det, det_surv, relies_stat)
        if any(x is not None for x in v2_flags) and any(x is None for x in v2_flags):
            raise ValueError(
                "Partial v2 stopping flags in record: globally_determined, determined_among_survivors, "
                "and relies_on_statistical_elimination must be all-present or all-omitted."
            )
        if paid_cells == 0:
            if glob_det is True or det_surv is True or relies_stat is True:
                raise ValueError(
                    f"Contradictory zero-cell record flags: paid_cells=0 cannot set "
                    f"globally_determined={glob_det}, determined_among_survivors={det_surv}, "
                    f"or relies_on_statistical_elimination={relies_stat}."
                )
        if glob_det is True:
            if winner != true_winner:
                raise ValueError(
                    f"Contradictory record: globally_determined=True requires winner==true_winner "
                    f"(got winner={winner}, true_winner={true_winner})."
                )
            if early_cert:
                raise ValueError(
                    "Contradictory record: globally_determined=True cannot set early_certificate=True."
                )
            if det_surv is False:
                raise ValueError(
                    "Contradictory record: globally_determined=True requires determined_among_survivors=True."
                )
            if relies_stat is True:
                raise ValueError(
                    "Contradictory record: globally_determined=True cannot set relies_on_statistical_elimination=True."
                )
        if relies_stat is False and winner != true_winner:
            raise ValueError(
                f"Contradictory record: relies_on_statistical_elimination=False (pure deterministic stopping) "
                f"requires winner==true_winner (got winner={winner}, true_winner={true_winner})."
            )
        if early_cert:
            if det_surv is True:
                raise ValueError(
                    "Contradictory record: early_certificate=True cannot set determined_among_survivors=True."
                )
            if relies_stat is False:
                raise ValueError(
                    "Contradictory record: early_certificate=True requires relies_on_statistical_elimination=True."
                )
        if used_comp and paid_waves < 2:
            raise ValueError(
                f"Contradictory ledger record: used_completion=True requires paid_waves >= 2 "
                f"(at least one main-loop wave plus one completion wave), got paid_waves={paid_waves}."
            )
        if paid_cells > 0:
            if (det_surv is False or (glob_det is False and relies_stat is False)) and not early_cert and not used_comp:
                raise ValueError(
                    "Contradictory positive-purchase record: no stopping reason "
                    "(globally_determined, determined_among_survivors, early_certificate, and used_completion are all False)."
                )
            if relies_stat is False and (glob_det is False or det_surv is False):
                raise ValueError(
                    "Contradictory positive-purchase record: relies_on_statistical_elimination=False "
                    "(pure deterministic stopping) requires globally_determined=True and determined_among_survivors=True."
                )
            if det_surv is True and glob_det is False and relies_stat is False:
                raise ValueError(
                    "Contradictory record: determined_among_survivors=True with globally_determined=False "
                    "requires relies_on_statistical_elimination=True."
                )

        key = (N, regime, arm)
        bucket = acc.get(key)
        if bucket is None:
            bucket = [0, 0, 0, 0, 0, 0, 0]  # n, cells, tasks, waves, cert, comp, err
            acc[key] = bucket
        bucket[0] += 1
        bucket[1] += paid_cells
        bucket[2] += paid_tasks
        bucket[3] += paid_waves
        bucket[4] += int(early_cert)
        bucket[5] += int(used_comp)
        bucket[6] += int(winner != true_winner)

    summary: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    for key, (n, sum_c, sum_t, sum_w, sum_cert, sum_comp, sum_err) in acc.items():
        summary[key] = {
            "n": n,
            "mean_cells": Fr(sum_c, n),
            "mean_tasks": Fr(sum_t, n),
            "mean_waves": Fr(sum_w, n),
            "cert_rate": Fr(sum_cert, n),
            "comp_rate": Fr(sum_comp, n),
            "err_rate": Fr(sum_err, n),
            "fmt_cells_1dp": _round_ratio(sum_c, n, 1),
            "fmt_tasks_1dp": _round_ratio(sum_t, n, 1),
            "fmt_waves_1dp": _round_ratio(sum_w, n, 1),
            "fmt_cert_pct_0dp": _round_ratio(100 * sum_cert, n, 0),
            "fmt_comp_pct_0dp": _round_ratio(100 * sum_comp, n, 0),
            "fmt_err_pct_1dp": _round_ratio(100 * sum_err, n, 1),
        }
    return summary


def prop3_breakeven_exact(row_stats: Dict[str, Any], atom_stats: Dict[str, Any]) -> Tuple[Fr, Fr]:
    """Return exact rational (alpha, beta) for p/m > alpha + beta*(q/m) from exact ledger means."""
    r_tasks = _to_exact_fraction(row_stats["mean_tasks"], "row_stats['mean_tasks']")
    a_tasks = _to_exact_fraction(atom_stats["mean_tasks"], "atom_stats['mean_tasks']")
    r_cells = _to_exact_fraction(row_stats["mean_cells"], "row_stats['mean_cells']")
    a_cells = _to_exact_fraction(atom_stats["mean_cells"], "atom_stats['mean_cells']")
    r_waves = _to_exact_fraction(row_stats["mean_waves"], "row_stats['mean_waves']")
    a_waves = _to_exact_fraction(atom_stats["mean_waves"], "atom_stats['mean_waves']")
    for name, val in (
        ("row_stats['mean_tasks']", r_tasks),
        ("atom_stats['mean_tasks']", a_tasks),
        ("row_stats['mean_cells']", r_cells),
        ("atom_stats['mean_cells']", a_cells),
        ("row_stats['mean_waves']", r_waves),
        ("atom_stats['mean_waves']", a_waves),
    ):
        if val < 0:
            raise ValueError(f"{name} must be nonnegative, got {val}.")
    dd = a_tasks - r_tasks
    if dd <= 0:
        raise ValueError(f"Expected Atomic-Cell to open more tasks than Lazy-Row, got delta_tasks={dd}.")
    return (r_cells - a_cells) / dd, (r_waves - a_waves) / dd


def emit_record_dict(N: int, regime: str, arm: str, seed: int, true_winner: int, res: AuditResult) -> Dict[str, Any]:
    if not _is_strict_int(N) or N < 1:
        raise ValueError(f"N must be positive strict int, got {N!r}.")
    if type(regime) is not str or not regime:
        raise ValueError(f"regime must be non-empty str, got {regime!r}.")
    if type(arm) is not str or not arm:
        raise ValueError(f"arm must be non-empty str, got {arm!r}.")
    if not _is_strict_int(seed):
        raise ValueError(f"seed must be strict int, got {seed!r}.")
    if not _is_strict_int(true_winner) or true_winner < 0:
        raise ValueError(f"true_winner must be nonnegative strict int, got {true_winner!r}.")
    if not isinstance(res, AuditResult):
        raise ValueError(f"res must be AuditResult, got {type(res).__name__}.")
    return {
        "N": N,
        "regime": regime,
        "arm": arm,
        "seed": seed,
        "true_winner": true_winner,
        **asdict(res),
    }


def write_jsonl(path: pathlib.Path, records: Iterable[Dict[str, Any]]) -> int:
    """Atomically write strict JSON Lines (allow_nan=False) via temp file + os.replace."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            for rec in records:
                fp.write(json.dumps(rec, allow_nan=False) + "\n")
                count += 1
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return count
