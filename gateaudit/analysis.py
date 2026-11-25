"""
Executable preregistration, locked best-fixed estimand, scale-invariant simultaneous paired
cohort-cluster bootstrap inference, Regime-B utility noninferiority, hypotheses H & X evaluators,
exact 5-row decision precedence, and provenance-bound confirmatory gating for GateAudit
(`docs/paper_spec_decaudit.md` §4.4–4.5).

Statistical & engineering guarantees:
  1. Exact decimal/rational boundary arithmetic (`fractions.Fraction`) including exact-Fraction
     bootstrap fallback whenever float conversion loses sub-ULP precision near decision cutoffs
     (eliminating flips at 0.80, 0.90, 0.95, utility NI -0.01, H 5%, and X 5% without tolerances).
  2. Scale-invariant, overflow- & underflow-safe paired bootstrap: scales costs before summation
     (handling 5e-324 through 1e308 identically), detects exact mathematical constancy without
     suppressing genuine small variance, and rejects non-finite intermediates.
  3. Honest approximate simultaneous inference: log-scale sup-t paired cohort-cluster bootstrap
     across ALL fixed arms (supporting BOTH `stratified_fixed_mixture` resampling that preserves
     locked stratum weights AND `random_cohort_pairs`). Explicitly documented as an approximate
     paired-cohort simultaneous procedure, NOT an exact finite-sample distribution-free guarantee.
  4. Cross-consistent confirmatory decision gate (`evaluate_confirmatory_preregistered_decision`):
     verifies exact cryptographic identity of weights, strata, family partitions, prospective
     observations, locked comparator menus, committed Regime-B margin, 95% alpha, menu-derived H,
     precommitted/cross-arm-verified X, and `timing_provenance == "measured_wall"`. Only this
     verified gate can set `authorize_gpu_expansion=True`; bare `evaluate_decision_precedence`
     is purely descriptive (`authorize_gpu_expansion=False`).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal, localcontext
from fractions import Fraction as Fr
import gc
import hashlib
import json
import math
import random
import re
import sys
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from gateaudit.certifier import _is_strict_int


MIN_INDEPENDENT_COHORTS = 6
MAX_PREREGISTERED_UTILITY_MARGIN = Fr(1, 100)  # 0.01 TGC points (§4.5)
PREREGISTERED_ALPHA = Fr(1, 20)  # 95% CI (§4.5)
PREREGISTERED_MIN_EFFECT = Fr(1, 20)  # 5% (§4.5)

CANONICAL_REQUIRED_FIXED_ARMS: FrozenSet[str] = frozenset({
    "fixed_lazy_row",
    "fixed_atomic_cell",
    "fixed_full_no_proxy",
})

VALID_X_EVIDENCE_KINDS: FrozenSet[str] = frozenset({
    "native_regime_a",
    "same_matrix_intervention",
    "constructed_stress",
})
VALID_TIMING_PROVENANCE: FrozenSet[str] = frozenset({"simulated_model", "measured_wall"})
VALID_REGIMES: FrozenSet[str] = frozenset({"A_same_oracle_deterministic", "B_deployment_normal"})
VALID_RESAMPLING_DESIGNS: FrozenSet[str] = frozenset({"stratified_fixed_mixture", "random_cohort_pairs"})

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

NumericInput = Union[int, float, Fr, Decimal]


_MAX_FINITE_FR = Fr(sys.float_info.max)
_MIN_SUBNORMAL_FLOAT = math.nextafter(0.0, 1.0)


def _fr_str(f: Fr) -> str:
    if f.numerator.bit_length() > 14000 or f.denominator.bit_length() > 14000:
        return f"0x{f.numerator:x}/0x{f.denominator:x}"
    return f"{f.numerator}/{f.denominator}"


def _fr_to_pos_display_float(f: Fr, *, allow_zero_underflow: bool = False) -> float:
    """Convert strictly positive exact Fraction to finite binary64 display float (clamping overflow/underflow cleanly)."""
    if f > _MAX_FINITE_FR:
        return sys.float_info.max
    try:
        v = float(f)
    except OverflowError:
        return sys.float_info.max
    if not math.isfinite(v):
        return sys.float_info.max
    if v == 0.0 and f > 0 and not allow_zero_underflow:
        return _MIN_SUBNORMAL_FLOAT
    return v


def _is_intact_fr(x: Any) -> bool:
    """Return True iff `x` is an exact, undamaged, reduced `Fraction` with intact `_numerator` & positive `_denominator`."""
    if type(x) is not Fr:
        return False
    try:
        num = object.__getattribute__(x, "_numerator")
        den = object.__getattribute__(x, "_denominator")
        return type(num) is int and type(den) is int and den > 0 and math.gcd(num, den) == 1
    except Exception:
        return False


def _fr_to_signed_display_float(f: Fr) -> float:
    """Convert exact signed Fraction to finite binary64 display float (clamping > float_max to +-float_max)."""
    if f == 0:
        return 0.0
    if f > _MAX_FINITE_FR:
        return sys.float_info.max
    if f < -_MAX_FINITE_FR:
        return -sys.float_info.max
    try:
        v = float(f)
    except OverflowError:
        return sys.float_info.max if f > 0 else -sys.float_info.max
    if not math.isfinite(v):
        return sys.float_info.max if f > 0 else -sys.float_info.max
    return v


def _signed_float_matches_exact_clamped(fval: Any, exact: Fr) -> bool:
    if type(fval) is bool or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
        return False
    return float(fval) == _fr_to_signed_display_float(exact)


def _pos_float_matches_exact_clamped(fval: Any, exact: Fr, *, allow_zero_underflow: bool = False) -> bool:
    if type(fval) is bool or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
        return False
    return float(fval) == _fr_to_pos_display_float(exact, allow_zero_underflow=allow_zero_underflow)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _to_exact_fr(x: Any, name: str, *, binary64_exact: bool = False) -> Fr:
    """
    Convert strict numeric input (exact int | float | Fraction | Decimal; never bool or subclasses)
    to exact Fraction.
    - For measurement vectors (`binary64_exact=True`), Python binary64 floats convert via exact IEEE-754
      `Fr(x)` (preserving exact subnormal/dyadic ratios such as `12*ulp(0) / 15*ulp(0) == 4/5` without
      per-float shortest-decimal distortion!).
    - For preregistered decimal scalar thresholds (`binary64_exact=False`, e.g. `alpha=0.05`, `margin=0.01`),
      Python float defaults convert via `Fr(str(x))`.
    """
    tx = type(x)
    if tx is Fr:
        if not _is_intact_fr(x):
            raise ValueError(f"{name} is a damaged Fraction instance.")
        return x
    if tx is int:
        return Fr(x)
    if tx is Decimal:
        if not x.is_finite():
            raise ValueError(f"{name} must be finite Decimal, got {x!r}.")
        return Fr(x)
    if tx is float:
        if not math.isfinite(x):
            raise ValueError(f"{name} must be finite float, got {x!r}.")
        return Fr(x) if binary64_exact else Fr(str(x))
    raise ValueError(f"{name} must be exact finite numeric (int/float/Fraction/Decimal), got {tx.__name__}.")


def _try_exact_pos_fr(x: Any) -> Optional[Fr]:
    """Fail-closed helper returning exact positive Fraction or None (never raising on subclasses/unreadable)."""
    try:
        f = _to_exact_fr(x, "value")
        return f if f > 0 else None
    except Exception:
        return None


def _validate_positive_fr(x: Any, name: str, *, binary64_exact: bool = False) -> Fr:
    f = _to_exact_fr(x, name, binary64_exact=binary64_exact)
    if f <= 0:
        raise ValueError(f"{name} must be strictly positive, got {x!r}.")
    return f


def _validate_nonneg_fr(x: Any, name: str, *, binary64_exact: bool = False) -> Fr:
    f = _to_exact_fr(x, name, binary64_exact=binary64_exact)
    if f < 0:
        raise ValueError(f"{name} must be nonnegative, got {x!r}.")
    return f


def _validate_unit_fr(x: Any, name: str, *, binary64_exact: bool = False) -> Fr:
    f = _validate_nonneg_fr(x, name, binary64_exact=binary64_exact)
    if f > 1:
        raise ValueError(f"{name} must lie in [0, 1], got {x!r}.")
    return f


def _validate_alpha_fr(alpha: Any) -> Fr:
    f = _validate_positive_fr(alpha, "alpha")
    if f >= Fr(1, 2):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha!r}.")
    return f


def _fr_to_float_checked(f: Fr, name: str) -> float:
    try:
        v = float(f)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range.") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} produced non-finite float {v!r}.")
    return v


def _exact_pos_fr_log(f: Fr) -> float:
    """Overflow/underflow-free natural log of any strictly positive Fraction (even 1e308 or 5e-324!)."""
    if f <= 0:
        raise ValueError(f"Cannot take log of non-positive Fraction {f!r}.")
    return math.log(f.numerator) - math.log(f.denominator)


def _validate_cohorts_weights_and_strata(
    cohort_ids: Sequence[str],
    weights: Mapping[str, NumericInput],
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    min_cohorts: int = 2,
) -> Tuple[
    Tuple[str, ...],
    Tuple[Fr, ...],
    bool,
    Optional[Tuple[Tuple[str, Tuple[int, ...], Tuple[Fr, ...], Fr], ...]],
    str,  # weights_sha256
    str,  # strata_sha256
    Optional[str],  # family_partition_sha256
]:
    if isinstance(cohort_ids, (str, bytes)):
        raise ValueError("cohort_ids must be a sequence of non-empty strings.")
    cids = tuple(cohort_ids)
    if len(cids) < min_cohorts:
        raise ValueError(f"Need at least {min_cohorts} unique cohorts, got {len(cids)}.")
    if any(type(c) is not str or not c for c in cids):
        raise ValueError("Every cohort_id must be a non-empty strict str.")
    if len(set(cids)) != len(cids):
        raise ValueError("Duplicate cohort_ids detected (double-counting cohorts is prohibited).")
    if not isinstance(weights, Mapping) or set(weights.keys()) != set(cids):
        raise ValueError("weights must be a Mapping matching cohort_ids exactly.")

    w_frs = tuple(_validate_positive_fr(weights[c], f"weights[{c!r}]", binary64_exact=True) for c in cids)
    w_sum = sum(w_frs, Fr(0))
    if abs(_fr_to_float_checked(w_sum, "sum(weights)") - 1.0) > 1e-9:
        raise ValueError(f"Locked cohort mixture weights must sum to 1.0 (got {float(w_sum):.12f}).")

    # Normalized exact weights digest (canonical across cohort order!)
    norm_w = {c: _fr_str(w / w_sum) for c, w in zip(cids, w_frs)}
    weights_sha = _sha256_json(sorted(norm_w.items()))

    fam_disjoint_verified = False
    fam_partition_sha: Optional[str] = None
    if cohort_family_ids is not None:
        if not isinstance(cohort_family_ids, Mapping) or set(cohort_family_ids.keys()) != set(cids):
            raise ValueError("cohort_family_ids keys must match cohort_ids exactly.")
        seen_fams: set[str] = set()
        fam_norm: List[Tuple[str, List[str]]] = []
        for c in sorted(cids):
            raw_f = cohort_family_ids[c]
            if isinstance(raw_f, (str, bytes)):
                raise ValueError(f"cohort_family_ids[{c!r}] must be a sequence of family IDs.")
            fset = set(raw_f)
            if not fset or any(type(f) is not str or not f for f in fset):
                raise ValueError(f"cohort_family_ids[{c!r}] must contain non-empty family strings.")
            overlap = seen_fams.intersection(fset)
            if overlap:
                raise ValueError(
                    f"Overlapping families across cohorts detected ({sorted(overlap)[:3]}): "
                    f"cohorts must be strictly disjoint (never mix aggregate and sub-cohorts!)."
                )
            seen_fams.update(fset)
            fam_norm.append((c, sorted(fset)))
        fam_disjoint_verified = True
        fam_partition_sha = _sha256_json(fam_norm)

    strata_spec: Optional[Tuple[Tuple[str, Tuple[int, ...], Tuple[Fr, ...], Fr], ...]] = None
    if cohort_strata is not None:
        if not isinstance(cohort_strata, Mapping) or set(cohort_strata.keys()) != set(cids):
            raise ValueError("cohort_strata keys must match cohort_ids exactly.")
        grouped: Dict[str, List[int]] = {}
        strata_snap: Dict[str, str] = {}
        for idx, c in enumerate(cids):
            sname = cohort_strata[c]
            if type(sname) is not str or not sname:
                raise ValueError(f"cohort_strata[{c!r}] must be non-empty strict str.")
            strata_snap[c] = sname
            grouped.setdefault(sname, []).append(idx)
        built: List[Tuple[str, Tuple[int, ...], Tuple[Fr, ...], Fr]] = []
        for sname in sorted(grouped.keys()):
            idxs = tuple(grouped[sname])
            if len(idxs) < 2:
                raise ValueError(
                    f"Stratum {sname!r} has only {len(idxs)} cohort; stratified resampling requires >= 2 cohorts per stratum."
                )
            s_w = tuple(w_frs[i] for i in idxs)
            s_mass = sum(s_w, Fr(0))
            built.append((sname, idxs, s_w, s_mass))
        strata_spec = tuple(built)
        strata_sha = _sha256_json(sorted((c, strata_snap[c]) for c in cids))
    else:
        strata_sha = _sha256_json({"design": "random_cohort_pairs", "cohorts": sorted(cids)})

    return cids, w_frs, fam_disjoint_verified, strata_spec, weights_sha, strata_sha, fam_partition_sha


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _quantile_sorted_exact(sorted_vals: Sequence[Fr], q_fr: Fr) -> Fr:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q_fr * (n - 1)
    lo = pos.numerator // pos.denominator
    hi = (pos.numerator + pos.denominator - 1) // pos.denominator
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _upper_order_stat_exact(sorted_vals: Sequence[Any], level_fr: Fr) -> Any:
    """Exact rational upper order statistic index ceil(level * (n + 1)) - 1 (no float rounding!)."""
    n = len(sorted_vals)
    prod = level_fr * (n + 1)
    ceil_val = (prod.numerator + prod.denominator - 1) // prod.denominator
    idx = min(n, max(1, ceil_val)) - 1
    return sorted_vals[idx]


def _bootstrap_weighted_mean(
    vals_f: Sequence[float],
    w_f: Sequence[float],
    strata_spec: Optional[Tuple[Tuple[str, Tuple[int, ...], Tuple[Fr, ...], Fr], ...]],
    rng: random.Random,
) -> float:
    if strata_spec is None:
        G = len(vals_f)
        idxs = [rng.randrange(G) for _ in range(G)]
        w_tot = sum(w_f[j] for j in idxs)
        if not math.isfinite(w_tot) or w_tot <= 0.0:
            raise ValueError("Non-finite or non-positive bootstrap weight sum.")
        acc = sum((w_f[j] / w_tot) * vals_f[j] for j in idxs)
        if not math.isfinite(acc):
            raise ValueError("Non-finite bootstrap weighted mean.")
        return acc

    total_mass = sum(float(s_mass) for _, _, _, s_mass in strata_spec)
    acc = 0.0
    for _, s_idxs, _, s_mass in strata_spec:
        n_s = len(s_idxs)
        draws = [s_idxs[rng.randrange(n_s)] for _ in range(n_s)]
        sw_tot = sum(w_f[j] for j in draws)
        if not math.isfinite(sw_tot) or sw_tot <= 0.0:
            raise ValueError("Non-finite or non-positive within-stratum weight sum.")
        s_mean = sum((w_f[j] / sw_tot) * vals_f[j] for j in draws)
        acc += (float(s_mass) / total_mass) * s_mean
    if not math.isfinite(acc):
        raise ValueError("Non-finite stratified bootstrap weighted mean.")
    return acc


def _exact_bootstrap_weighted_mean_ci(
    vals_fr: Sequence[Fr],
    w_frs: Sequence[Fr],
    strata_spec: Optional[Tuple[Tuple[str, Tuple[int, ...], Tuple[Fr, ...], Fr], ...]],
    alpha_fr: Fr,
    n_bootstrap: int,
    rng: random.Random,
) -> Tuple[Fr, Fr]:
    """
    100% exact integer-LCM-scaled paired cohort-cluster bootstrap CI for weighted means.
    Eliminates ALL binary64 weight/summation/quantile rounding drift (e.g., at -0.01 or 0)!
    """
    G = len(vals_fr)
    w_lcm = math.lcm(*(w.denominator for w in w_frs))
    w_int = [int(w * w_lcm) for w in w_frs]
    v_lcm = math.lcm(*(v.denominator for v in vals_fr))
    v_int = [int(v * v_lcm) for v in vals_fr]
    wv_int = [w_int[i] * v_int[i] for i in range(G)]

    q_lo = alpha_fr / 2
    q_hi = Fr(1) - alpha_fr / 2

    if strata_spec is None:
        if len(set(w_int)) == 1:
            # Fast exact integer path for equal cohort weights (constant denominator!)
            denom = G * w_int[0] * v_lcm
            nums = [sum(wv_int[rng.randrange(G)] for _ in range(G)) for _ in range(n_bootstrap)]
            nums.sort()
            pos_lo = q_lo * (n_bootstrap - 1)
            lo_i = pos_lo.numerator // pos_lo.denominator
            hi_i = (pos_lo.numerator + pos_lo.denominator - 1) // pos_lo.denominator
            if lo_i == hi_i:
                ci_lo = Fr(nums[lo_i], denom)
            else:
                ci_lo = Fr(nums[lo_i], denom) + (pos_lo - lo_i) * Fr(nums[hi_i] - nums[lo_i], denom)

            pos_hi = q_hi * (n_bootstrap - 1)
            lo_j = pos_hi.numerator // pos_hi.denominator
            hi_j = (pos_hi.numerator + pos_hi.denominator - 1) // pos_hi.denominator
            if lo_j == hi_j:
                ci_hi = Fr(nums[lo_j], denom)
            else:
                ci_hi = Fr(nums[lo_j], denom) + (pos_hi - lo_j) * Fr(nums[hi_j] - nums[lo_j], denom)
            return ci_lo, ci_hi

        reps: List[Fr] = []
        for _ in range(n_bootstrap):
            idxs = [rng.randrange(G) for _ in range(G)]
            num = sum(wv_int[j] for j in idxs)
            den = sum(w_int[j] for j in idxs)
            reps.append(Fr(num, den * v_lcm))
        reps.sort()
        return _quantile_sorted_exact(reps, q_lo), _quantile_sorted_exact(reps, q_hi)

    total_mass = sum((s_mass for _, _, _, s_mass in strata_spec), Fr(0))
    m_fracs = [s_mass / total_mass for _, _, _, s_mass in strata_spec]
    # Check if every stratum has equal internal weights -> exact integer fast path!
    all_strata_equal_w = all(len({w_int[i] for i in s_idxs}) == 1 for _, s_idxs, _, _ in strata_spec)
    if all_strata_equal_w:
        # Each stratum mean = sum(v_int[j]) / (n_s * v_lcm), weighted by m_fracs[k]
        m_lcm = math.lcm(*(m.denominator for m in m_fracs))
        n_lcm = math.lcm(*(len(s_idxs) for _, s_idxs, _, _ in strata_spec))
        s_mults = [int(m_fracs[k] * m_lcm) * (n_lcm // len(s_idxs)) for k, (_, s_idxs, _, _) in enumerate(strata_spec)]
        denom = m_lcm * n_lcm * v_lcm
        nums_s: List[int] = []
        for _ in range(n_bootstrap):
            acc_int = 0
            for k, (_, s_idxs, _, _) in enumerate(strata_spec):
                n_s = len(s_idxs)
                mult = s_mults[k]
                acc_int += mult * sum(v_int[s_idxs[rng.randrange(n_s)]] for _ in range(n_s))
            nums_s.append(acc_int)
        nums_s.sort()
        pos_lo = q_lo * (n_bootstrap - 1)
        lo_i = pos_lo.numerator // pos_lo.denominator
        hi_i = (pos_lo.numerator + pos_lo.denominator - 1) // pos_lo.denominator
        ci_lo = Fr(nums_s[lo_i], denom) if lo_i == hi_i else Fr(nums_s[lo_i], denom) + (pos_lo - lo_i) * Fr(nums_s[hi_i] - nums_s[lo_i], denom)
        pos_hi = q_hi * (n_bootstrap - 1)
        lo_j = pos_hi.numerator // pos_hi.denominator
        hi_j = (pos_hi.numerator + pos_hi.denominator - 1) // pos_hi.denominator
        ci_hi = Fr(nums_s[lo_j], denom) if lo_j == hi_j else Fr(nums_s[lo_j], denom) + (pos_hi - lo_j) * Fr(nums_s[hi_j] - nums_s[lo_j], denom)
        return ci_lo, ci_hi

    reps_s: List[Fr] = []
    for _ in range(n_bootstrap):
        acc = Fr(0)
        for k, (_, s_idxs, _, _) in enumerate(strata_spec):
            n_s = len(s_idxs)
            draws = [s_idxs[rng.randrange(n_s)] for _ in range(n_s)]
            acc += m_fracs[k] * Fr(sum(wv_int[j] for j in draws), sum(w_int[j] for j in draws))
        reps_s.append(acc / v_lcm)
    reps_s.sort()
    return _quantile_sorted_exact(reps_s, q_lo), _quantile_sorted_exact(reps_s, q_hi)


def _float_matches_exact(fval: Any, exact: Fr) -> bool:
    """Verify a displayed float summary equals its exact IEEE-754 binary64 rounded rational counterpart."""
    if type(fval) is bool or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
        return False
    fv = float(fval)
    if exact == 0:
        return fv == 0.0
    try:
        exp_f = _fr_to_float_checked(exact, "exact")
    except (ValueError, OverflowError):
        return False
    return fv == exp_f


def _float_preimage_interval(x: float) -> Tuple[Fr, bool, Fr, bool]:
    """Exact IEEE-754 binary64 round-to-nearest-even pre-image interval of positive finite float `x`."""
    x_prev = math.nextafter(x, 0.0)
    lo = (Fr(x_prev) + Fr(x)) / 2
    lo_closed = (lo > 0) and (float(lo) == x)
    x_next = math.nextafter(x, math.inf)
    if math.isfinite(x_next):
        hi = (Fr(x) + Fr(x_next)) / 2
        hi_closed = float(hi) == x
    else:
        # Largest finite binary64 (`sys.float_info.max`): finite inputs strictly < max + ulp/2 round to max
        hi = Fr(x) + Fr(math.ulp(x)) / 2
        hi_closed = False
    return lo, lo_closed, hi, hi_closed


def _unit_float_preimage_interval(x: float) -> Tuple[Fr, bool, Fr, bool]:
    """
    Exact IEEE-754 binary64 round-to-nearest-even pre-image interval of a finite unit-interval
    float `x in [0.0, 1.0]`, clamped cleanly to `[0, 1]` with exact closed/open endpoint flags.
    """
    if x == 0.0:
        hi = Fr(math.nextafter(0.0, math.inf)) / 2
        return Fr(0), True, hi, (float(hi) == 0.0)
    lo, c_lo, hi, c_hi = _float_preimage_interval(x)
    if lo < 0:
        lo, c_lo = Fr(0), True
    elif lo == 0:
        c_lo = True
    if hi > 1:
        hi, c_hi = Fr(1), True
    elif hi == 1:
        c_hi = True
    return lo, c_lo, hi, c_hi


def _positive_float_ratio_matches(num: float, den: float, expected_ratio: Fr) -> bool:
    """
    Exact IEEE-754 binary64 round-to-nearest-even pre-image ratio check for an EXACT rational
    `expected_ratio` (normal & subnormal, zero padding): tests `expected_ratio ∈ I(num) / I(den)`.
    """
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return False
    if expected_ratio <= 0:
        return False
    num_lo, num_lo_cl, num_hi, num_hi_cl = _float_preimage_interval(num)
    den_lo, den_lo_cl, den_hi, den_hi_cl = _float_preimage_interval(den)
    ratio_lo = num_lo / den_hi
    ratio_hi = num_hi / den_lo
    lo_ok = (expected_ratio >= ratio_lo) if (num_lo_cl and den_hi_cl) else (expected_ratio > ratio_lo)
    hi_ok = (expected_ratio <= ratio_hi) if (num_hi_cl and den_lo_cl) else (expected_ratio < ratio_hi)
    return lo_ok and hi_ok


def _positive_float_rounded_ratio_matches(num: float, den: float, ratio_f: float) -> bool:
    """
    Exact IEEE-754 binary64 pre-image intersection check for a DISPLAYED binary64-rounded ratio `ratio_f`:
    necessary and sufficient condition that `∃ p ∈ I(num), a ∈ I(den)` with `float(p / a) == ratio_f`,
    namely `I(ratio_f) ∩ (I(num) / I(den)) != ∅` (zero arbitrary padding!).
    """
    if not (math.isfinite(num) and math.isfinite(den) and math.isfinite(ratio_f)):
        return False
    if num <= 0.0 or den <= 0.0 or ratio_f <= 0.0:
        return False
    num_lo, num_lo_cl, num_hi, num_hi_cl = _float_preimage_interval(num)
    den_lo, den_lo_cl, den_hi, den_hi_cl = _float_preimage_interval(den)
    ratio_lo = num_lo / den_hi
    ratio_lo_cl = num_lo_cl and den_hi_cl
    ratio_hi = num_hi / den_lo
    ratio_hi_cl = num_hi_cl and den_lo_cl
    r_lo, r_lo_cl, r_hi, r_hi_cl = _float_preimage_interval(ratio_f)
    left_ok = (ratio_lo < r_hi) or (ratio_lo == r_hi and ratio_lo_cl and r_hi_cl)
    right_ok = (r_lo < ratio_hi) or (r_lo == ratio_hi and r_lo_cl and ratio_hi_cl)
    return left_ok and right_ok


@dataclass(frozen=True)
class BestFixedComparisonResult:
    """
    Locked best-fixed estimand and approximate simultaneous paired cohort-cluster bootstrap CI [L_B, U_B].
    Includes cryptographic cross-consistency digests (`weights_sha256`, `strata_sha256`,
    `family_partition_sha256`, `prospective_costs_sha256`, `locked_menu_sha256`).
    """
    cohort_ids: Tuple[str, ...]
    n_cohorts: int
    regime: str
    timing_provenance: str
    resampling_design: str  # "stratified_fixed_mixture" | "random_cohort_pairs"
    family_disjointness_verified: bool
    weights_sha256: str
    strata_sha256: str
    family_partition_sha256: Optional[str]
    cohort_family_digests: Mapping[str, str]
    prospective_costs_sha256: str
    locked_menu_sha256: str
    best_fixed_arm: str
    prospective_mixture_cost: float
    best_fixed_mixture_cost: float
    fixed_arm_mixture_costs: Mapping[str, float]
    point_ratio: float
    point_ratio_exact: Fr
    ci_low: float
    ci_high: float
    ci_low_exact: Fr
    ci_high_exact: Fr
    per_arm_point_ratio: Mapping[str, float]
    per_arm_simultaneous_ci: Mapping[str, Tuple[float, float]]
    simultaneous_critical_value: float
    alpha: float
    alpha_exact: Fr
    n_bootstrap: int
    seed: int
    prospective_mixture_cost_exact: Optional[Fr] = None
    best_fixed_mixture_cost_exact: Optional[Fr] = None
    fixed_arm_mixture_costs_exact: Optional[Mapping[str, Fr]] = None
    per_arm_point_ratio_exact: Optional[Mapping[str, Fr]] = None
    per_arm_simultaneous_ci_exact: Optional[Mapping[str, Tuple[Fr, Fr]]] = None
    locked_menu_oracle_min_sha256: Optional[str] = None
    locked_menu_oracle_mixture_cost_exact: Optional[Fr] = None

    def __post_init__(self) -> None:
        if type(self) is not BestFixedComparisonResult:
            raise TypeError("BestFixedComparisonResult subclasses are not permitted.")
        if not _is_strict_int(self.n_bootstrap) or self.n_bootstrap < 100 or self.n_bootstrap > 10_000_000:
            raise ValueError("BestFixedComparisonResult.n_bootstrap must be strict int in [100, 10_000_000].")
        if not _is_strict_int(self.seed) or self.seed.bit_length() > 64:
            raise ValueError("BestFixedComparisonResult.seed must be strict int within 64 bits.")
        if (
            type(self.simultaneous_critical_value) is bool
            or not isinstance(self.simultaneous_critical_value, (int, float))
            or not math.isfinite(float(self.simultaneous_critical_value))
            or float(self.simultaneous_critical_value) < 0.0
        ):
            raise ValueError(
                f"BestFixedComparisonResult.simultaneous_critical_value must be finite nonnegative float, "
                f"got {self.simultaneous_critical_value!r}."
            )
        if self.regime not in VALID_REGIMES:
            raise ValueError(f"BestFixedComparisonResult.regime must be in {sorted(VALID_REGIMES)}, got {self.regime!r}.")
        if self.timing_provenance not in VALID_TIMING_PROVENANCE:
            raise ValueError(
                f"BestFixedComparisonResult.timing_provenance must be in {sorted(VALID_TIMING_PROVENANCE)}, "
                f"got {self.timing_provenance!r}."
            )
        if self.resampling_design not in VALID_RESAMPLING_DESIGNS:
            raise ValueError(
                f"BestFixedComparisonResult.resampling_design must be in {sorted(VALID_RESAMPLING_DESIGNS)}, "
                f"got {self.resampling_design!r}."
            )
        if type(self.family_disjointness_verified) is not bool:
            raise ValueError(
                f"BestFixedComparisonResult.family_disjointness_verified must be strict bool, "
                f"got {self.family_disjointness_verified!r}."
            )
        if (
            type(self.cohort_ids) is not tuple
            or not _is_strict_int(self.n_cohorts)
            or self.n_cohorts != len(self.cohort_ids)
            or self.n_cohorts < 2
            or any(type(c) is not str or not c for c in self.cohort_ids)
            or len(set(self.cohort_ids)) != len(self.cohort_ids)
        ):
            raise ValueError("Contradictory BestFixedComparisonResult cohort_ids (must be unique non-empty strings matching n_cohorts >= 2).")
        for d_name, d_val in (
            ("weights_sha256", self.weights_sha256),
            ("strata_sha256", self.strata_sha256),
            ("prospective_costs_sha256", self.prospective_costs_sha256),
            ("locked_menu_sha256", self.locked_menu_sha256),
        ):
            if type(d_val) is not str or not _SHA256_RE.match(d_val):
                raise ValueError(f"BestFixedComparisonResult.{d_name} must be a valid 64-hex SHA-256 string, got {d_val!r}.")
        for opt_name, opt_val in (
            ("family_partition_sha256", self.family_partition_sha256),
            ("locked_menu_oracle_min_sha256", self.locked_menu_oracle_min_sha256),
        ):
            if opt_val is not None and (type(opt_val) is not str or not _SHA256_RE.match(opt_val)):
                raise ValueError(f"BestFixedComparisonResult.{opt_name} must be None or a valid 64-hex SHA-256 string, got {opt_val!r}.")
        if (
            not isinstance(self.cohort_family_digests, Mapping)
            or any(k not in set(self.cohort_ids) for k in self.cohort_family_digests.keys())
            or any(type(v) is not str or not _SHA256_RE.match(v) for v in self.cohort_family_digests.values())
        ):
            raise ValueError("BestFixedComparisonResult.cohort_family_digests must map cohort_ids to strict 64-hex SHA-256 digests.")
        if self.family_disjointness_verified:
            if (
                set(self.cohort_family_digests.keys()) != set(self.cohort_ids)
                or len(set(self.cohort_family_digests.values())) != len(self.cohort_ids)
                or type(self.family_partition_sha256) is not str
                or not _SHA256_RE.match(self.family_partition_sha256)
            ):
                raise ValueError("Contradictory BestFixedComparisonResult family_disjointness_verified vs cohort_family_digests.")
        elif self.family_partition_sha256 is not None or len(self.cohort_family_digests) != 0:
            raise ValueError(
                "Contradictory BestFixedComparisonResult: family_partition_sha256 / cohort_family_digests set when family_disjointness_verified=False."
            )
        if not (
            _is_intact_fr(self.ci_low_exact)
            and _is_intact_fr(self.point_ratio_exact)
            and _is_intact_fr(self.ci_high_exact)
            and _is_intact_fr(self.alpha_exact)
        ):
            raise ValueError("BestFixedComparisonResult exact ratio/CI/alpha fields must be Fraction.")
        if not (Fr(0) < self.ci_low_exact <= self.point_ratio_exact <= self.ci_high_exact):
            raise ValueError(
                f"Contradictory BestFixedComparisonResult bounds: "
                f"ci_low={self.ci_low_exact}, point={self.point_ratio_exact}, ci_high={self.ci_high_exact}."
            )
        if self.ci_low_exact < self.ci_high_exact and float(self.simultaneous_critical_value) <= 0.0:
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: non-degenerate CI [{self.ci_low_exact}, {self.ci_high_exact}] "
                f"requires simultaneous_critical_value > 0, got {self.simultaneous_critical_value!r}."
            )
        if not (Fr(0) < self.alpha_exact < Fr(1, 2)) or not _float_matches_exact(self.alpha, self.alpha_exact):
            raise ValueError("Contradictory BestFixedComparisonResult alpha.")
        if not (
            _pos_float_matches_exact_clamped(self.point_ratio, self.point_ratio_exact)
            and _pos_float_matches_exact_clamped(self.ci_low, self.ci_low_exact)
            and _pos_float_matches_exact_clamped(self.ci_high, self.ci_high_exact)
            and float(self.ci_low) <= float(self.point_ratio) <= float(self.ci_high)
        ):
            raise ValueError("Contradictory BestFixedComparisonResult float vs exact ratio/CI summaries.")
        if (
            self.best_fixed_arm not in self.fixed_arm_mixture_costs
            or set(self.fixed_arm_mixture_costs.keys()) != set(self.per_arm_point_ratio.keys())
            or set(self.fixed_arm_mixture_costs.keys()) != set(self.per_arm_simultaneous_ci.keys())
        ):
            raise ValueError("Contradictory BestFixedComparisonResult arm keys across summary maps.")
        if (
            type(self.prospective_mixture_cost) is bool
            or type(self.best_fixed_mixture_cost) is bool
            or not isinstance(self.prospective_mixture_cost, (int, float))
            or not isinstance(self.best_fixed_mixture_cost, (int, float))
            or not math.isfinite(float(self.prospective_mixture_cost))
            or not math.isfinite(float(self.best_fixed_mixture_cost))
            or float(self.prospective_mixture_cost) < 0.0
            or float(self.best_fixed_mixture_cost) < 0.0
        ):
            raise ValueError("Invalid mixture costs in BestFixedComparisonResult.")

        prosp_f = float(self.prospective_mixture_cost)
        best_f = float(self.best_fixed_mixture_cost)
        arm_costs_f: Dict[str, float] = {}
        arm_ratios_f: Dict[str, float] = {}
        arm_cis_f: Dict[str, Tuple[float, float]] = {}
        for arm in self.fixed_arm_mixture_costs:
            cv = self.fixed_arm_mixture_costs[arm]
            rv = self.per_arm_point_ratio[arm]
            ci_v = self.per_arm_simultaneous_ci[arm]
            if (
                type(cv) is bool
                or not isinstance(cv, (int, float))
                or not math.isfinite(float(cv))
                or float(cv) < 0.0
                or type(rv) is bool
                or not isinstance(rv, (int, float))
                or not math.isfinite(float(rv))
                or float(rv) <= 0.0
                or not (type(ci_v) is tuple and len(ci_v) == 2)
                or type(ci_v[0]) is bool
                or type(ci_v[1]) is bool
                or not isinstance(ci_v[0], (int, float))
                or not isinstance(ci_v[1], (int, float))
                or not math.isfinite(float(ci_v[0]))
                or not math.isfinite(float(ci_v[1]))
                or not (0.0 < float(ci_v[0]) <= float(rv) <= float(ci_v[1]))
            ):
                raise ValueError(f"Contradictory BestFixedComparisonResult per-arm summary for {arm!r}.")
            arm_costs_f[arm] = float(cv)
            arm_ratios_f[arm] = float(rv)
            arm_cis_f[arm] = (float(ci_v[0]), float(ci_v[1]))

        min_arm_c = min(arm_costs_f.values())
        if best_f != min_arm_c:
            raise ValueError("best_fixed_mixture_cost disagrees with min(fixed_arm_mixture_costs).")
        if arm_costs_f[self.best_fixed_arm] != best_f:
            raise ValueError("fixed_arm_mixture_costs[best_fixed_arm] disagrees with best_fixed_mixture_cost.")

        # Reconcile mixture cost ratios down to ALL positive float64 values (including 1e-301 / 1e-320 subnormals!).
        # Float 0.0 is ONLY valid as binary64 underflow of a strictly positive exact Fraction cost; when exact
        # mixture-cost receipts are absent, zero numerator or denominator mixture costs are strictly rejected!
        if prosp_f == 0.0 or best_f == 0.0 or any(ac_f == 0.0 for ac_f in arm_costs_f.values()):
            if (
                self.prospective_mixture_cost_exact is None
                or self.best_fixed_mixture_cost_exact is None
                or self.fixed_arm_mixture_costs_exact is None
            ):
                raise ValueError(
                    "Contradictory BestFixedComparisonResult: zero float mixture cost (numerator or denominator) "
                    "is forbidden unless verified as binary64 underflow of strictly positive exact Fraction receipts."
                )
        has_all_exact_mix = (
            self.prospective_mixture_cost_exact is not None
            and self.best_fixed_mixture_cost_exact is not None
            and self.fixed_arm_mixture_costs_exact is not None
            and self.per_arm_point_ratio_exact is not None
            and self.per_arm_simultaneous_ci_exact is not None
        )
        any_display_clamped = has_all_exact_mix and (
            prosp_f == sys.float_info.max
            or best_f == sys.float_info.max
            or any(ac_f == sys.float_info.max for ac_f in arm_costs_f.values())
            or any(rv in (sys.float_info.max, _MIN_SUBNORMAL_FLOAT) for rv in arm_ratios_f.values())
            or float(self.point_ratio) in (sys.float_info.max, _MIN_SUBNORMAL_FLOAT)
        )
        if not any_display_clamped:
            if prosp_f > 0.0 and best_f > 0.0:
                if not _positive_float_ratio_matches(prosp_f, best_f, self.point_ratio_exact):
                    raise ValueError(
                        f"Contradictory BestFixedComparisonResult: prospective/best_fixed mixture ratio "
                        f"({prosp_f}/{best_f}) disagrees with point_ratio_exact={_fr_to_pos_display_float(self.point_ratio_exact)}."
                    )
                if not _positive_float_rounded_ratio_matches(prosp_f, best_f, float(self.point_ratio)):
                    raise ValueError(
                        f"Contradictory BestFixedComparisonResult: displayed point_ratio={float(self.point_ratio)} "
                        f"disagrees with prospective/best_fixed mixture cost ({prosp_f}/{best_f})."
                    )
            # Joint shared-numerator binary64 pre-image consistency across ALL arms:
            # a single exact prospective cost `p in I(prosp_f)` must simultaneously satisfy
            # `p in point_ratio_exact * I(best_f)` AND `p in I(per_arm_point_ratio[arm]) * I(arm_cost[arm])`
            # (plus any attached `per_arm_point_ratio_exact[arm] * I(arm_cost[arm])`) for every arm!
            if prosp_f > 0.0:
                p_lo, p_lo_cl, p_hi, p_hi_cl = _float_preimage_interval(prosp_f)

                def _intersect_p(q_lo: Fr, q_lo_cl: bool, q_hi: Fr, q_hi_cl: bool) -> bool:
                    nonlocal p_lo, p_lo_cl, p_hi, p_hi_cl
                    if q_lo > p_lo:
                        p_lo, p_lo_cl = q_lo, q_lo_cl
                    elif q_lo == p_lo:
                        p_lo_cl = p_lo_cl and q_lo_cl
                    if q_hi < p_hi:
                        p_hi, p_hi_cl = q_hi, q_hi_cl
                    elif q_hi == p_hi:
                        p_hi_cl = p_hi_cl and q_hi_cl
                    return (p_lo < p_hi) or (p_lo == p_hi and p_lo_cl and p_hi_cl)

                if best_f > 0.0:
                    b_lo, b_lo_cl, b_hi, b_hi_cl = _float_preimage_interval(best_f)
                    if not _intersect_p(self.point_ratio_exact * b_lo, b_lo_cl, self.point_ratio_exact * b_hi, b_hi_cl):
                        raise ValueError(
                            "Contradictory BestFixedComparisonResult: no shared exact prospective cost satisfies "
                            "prospective_mixture_cost and best_fixed point_ratio_exact."
                        )
            for arm, ac_f in arm_costs_f.items():
                if prosp_f > 0.0 and ac_f > 0.0:
                    a_lo, a_lo_cl, a_hi, a_hi_cl = _float_preimage_interval(ac_f)
                    if (
                        self.per_arm_point_ratio_exact is not None
                        and isinstance(self.per_arm_point_ratio_exact, Mapping)
                        and arm in self.per_arm_point_ratio_exact
                        and _is_intact_fr(self.per_arm_point_ratio_exact[arm])
                    ):
                        r_arm_ex = self.per_arm_point_ratio_exact[arm]
                        if not _positive_float_ratio_matches(prosp_f, ac_f, r_arm_ex):
                            raise ValueError(
                                f"Contradictory BestFixedComparisonResult: per_arm_point_ratio_exact[{arm!r}]="
                                f"{r_arm_ex} disagrees with prospective/arm mixture cost ({prosp_f}/{ac_f})."
                            )
                        if not _intersect_p(r_arm_ex * a_lo, a_lo_cl, r_arm_ex * a_hi, a_hi_cl):
                            raise ValueError(
                                f"Contradictory BestFixedComparisonResult: no shared exact prospective cost satisfies "
                                f"all per-arm exact ratios (failed at arm {arm!r})."
                            )
                    if not _positive_float_rounded_ratio_matches(prosp_f, ac_f, arm_ratios_f[arm]):
                        raise ValueError(
                            f"Contradictory BestFixedComparisonResult: per_arm_point_ratio[{arm!r}]={arm_ratios_f[arm]} "
                            f"disagrees with prospective/arm mixture cost ({prosp_f}/{ac_f})."
                        )
                    r_lo, r_lo_cl, r_hi, r_hi_cl = _float_preimage_interval(arm_ratios_f[arm])
                    if not _intersect_p(r_lo * a_lo, r_lo_cl and a_lo_cl, r_hi * a_hi, r_hi_cl and a_hi_cl):
                        raise ValueError(
                            f"Contradictory BestFixedComparisonResult: no shared exact prospective cost satisfies "
                            f"joint binary64 pre-images across arms (conflict at arm {arm!r})."
                        )

        pr_f = _fr_to_pos_display_float(self.point_ratio_exact)
        cl_f = _fr_to_pos_display_float(self.ci_low_exact)
        ch_f = _fr_to_pos_display_float(self.ci_high_exact)
        max_arm_r = max(arm_ratios_f.values())
        if max_arm_r != pr_f:
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: max(per_arm_point_ratio)={max_arm_r!r} "
                f"disagrees with point_ratio_exact ({pr_f!r})."
            )
        if arm_ratios_f[self.best_fixed_arm] != pr_f:
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: per_arm_point_ratio[best_fixed_arm]="
                f"{arm_ratios_f[self.best_fixed_arm]!r} disagrees with point_ratio_exact ({pr_f!r})."
            )
        max_arm_lo = max(lo for lo, _ in arm_cis_f.values())
        max_arm_hi = max(hi for _, hi in arm_cis_f.values())
        if max_arm_lo != cl_f or max_arm_hi != ch_f:
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: per_arm_simultaneous_ci max "
                f"({max_arm_lo!r}, {max_arm_hi!r}) disagrees with [ci_low, ci_high]=({cl_f!r}, {ch_f!r})."
            )
        if (
            self.ci_low_exact < self.ci_high_exact
            or any(lo < hi for lo, hi in arm_cis_f.values())
            or (
                self.per_arm_simultaneous_ci_exact is not None
                and any(
                    type(v) is tuple and len(v) == 2 and _is_intact_fr(v[0]) and _is_intact_fr(v[1]) and v[0] < v[1]
                    for v in self.per_arm_simultaneous_ci_exact.values()
                )
            )
        ) and float(self.simultaneous_critical_value) <= 0.0:
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: non-degenerate simultaneous CI requires "
                f"simultaneous_critical_value > 0, got {self.simultaneous_critical_value!r}."
            )
        # Exact converse: whenever exact per-arm simultaneous CIs are attached and EVERY arm is
        # degenerate (lo == hi), no variable arm exists (`variable_arms == []`), forcing crit == 0.0!
        if (
            self.per_arm_simultaneous_ci_exact is not None
            and isinstance(self.per_arm_simultaneous_ci_exact, Mapping)
            and len(self.per_arm_simultaneous_ci_exact) > 0
            and float(self.simultaneous_critical_value) > 0.0
            and all(
                type(v) is tuple and len(v) == 2 and _is_intact_fr(v[0]) and _is_intact_fr(v[1]) and v[0] == v[1]
                for v in self.per_arm_simultaneous_ci_exact.values()
            )
        ):
            raise ValueError(
                f"Contradictory BestFixedComparisonResult: all exact per-arm simultaneous CIs are "
                f"degenerate, requiring simultaneous_critical_value == 0.0, got {self.simultaneous_critical_value!r}."
            )

        # Exact rational reconciliation whenever exact mixture/arm fields are attached!
        exact_fields = (
            self.prospective_mixture_cost_exact,
            self.best_fixed_mixture_cost_exact,
            self.fixed_arm_mixture_costs_exact,
            self.per_arm_point_ratio_exact,
            self.per_arm_simultaneous_ci_exact,
        )
        if any(x is not None for x in exact_fields):
            if any(x is None for x in exact_fields):
                raise ValueError("BestFixedComparisonResult exact mixture/arm fields must all be present or all None.")
            assert self.prospective_mixture_cost_exact is not None
            assert self.best_fixed_mixture_cost_exact is not None
            assert self.fixed_arm_mixture_costs_exact is not None
            assert self.per_arm_point_ratio_exact is not None
            assert self.per_arm_simultaneous_ci_exact is not None
            p_ex = self.prospective_mixture_cost_exact
            b_ex = self.best_fixed_mixture_cost_exact
            if (
                not _is_intact_fr(p_ex)
                or not _is_intact_fr(b_ex)
                or p_ex <= 0
                or b_ex <= 0
                or not _pos_float_matches_exact_clamped(prosp_f, p_ex, allow_zero_underflow=True)
                or not _pos_float_matches_exact_clamped(best_f, b_ex, allow_zero_underflow=True)
                or not isinstance(self.fixed_arm_mixture_costs_exact, Mapping)
                or not isinstance(self.per_arm_point_ratio_exact, Mapping)
                or not isinstance(self.per_arm_simultaneous_ci_exact, Mapping)
                or set(self.fixed_arm_mixture_costs_exact.keys()) != set(arm_costs_f.keys())
                or set(self.per_arm_point_ratio_exact.keys()) != set(arm_costs_f.keys())
                or set(self.per_arm_simultaneous_ci_exact.keys()) != set(arm_costs_f.keys())
            ):
                raise ValueError("Contradictory BestFixedComparisonResult exact mixture/arm metadata.")
            for arm in arm_costs_f:
                ac_ex = self.fixed_arm_mixture_costs_exact[arm]
                ar_ex = self.per_arm_point_ratio_exact[arm]
                aci_ex = self.per_arm_simultaneous_ci_exact[arm]
                if (
                    not _is_intact_fr(ac_ex)
                    or ac_ex <= 0
                    or not _is_intact_fr(ar_ex)
                    or ar_ex != (p_ex / ac_ex)
                    or not (type(aci_ex) is tuple and len(aci_ex) == 2 and _is_intact_fr(aci_ex[0]) and _is_intact_fr(aci_ex[1]))
                    or not (Fr(0) < aci_ex[0] <= ar_ex <= aci_ex[1])
                    or not _pos_float_matches_exact_clamped(arm_costs_f[arm], ac_ex, allow_zero_underflow=True)
                    or not _pos_float_matches_exact_clamped(arm_ratios_f[arm], ar_ex)
                    or not _pos_float_matches_exact_clamped(arm_cis_f[arm][0], aci_ex[0])
                    or not _pos_float_matches_exact_clamped(arm_cis_f[arm][1], aci_ex[1])
                ):
                    raise ValueError(f"Contradictory BestFixedComparisonResult exact vs float values for arm {arm!r}.")
            if (
                b_ex != min(self.fixed_arm_mixture_costs_exact.values())
                or b_ex != self.fixed_arm_mixture_costs_exact[self.best_fixed_arm]
                or self.point_ratio_exact != (p_ex / b_ex)
                or self.point_ratio_exact != self.per_arm_point_ratio_exact[self.best_fixed_arm]
                or self.ci_low_exact != max(lo for lo, _ in self.per_arm_simultaneous_ci_exact.values())
                or self.ci_high_exact != max(hi for _, hi in self.per_arm_simultaneous_ci_exact.values())
            ):
                raise ValueError("Contradictory BestFixedComparisonResult exact aggregate vs per-arm identities.")
        if self.locked_menu_oracle_mixture_cost_exact is not None:
            om_ex = self.locked_menu_oracle_mixture_cost_exact
            if not _is_intact_fr(om_ex) or om_ex <= Fr(0):
                raise ValueError(
                    f"BestFixedComparisonResult.locked_menu_oracle_mixture_cost_exact must be positive Fraction, got {om_ex!r}."
                )
            if self.locked_menu_oracle_min_sha256 is None:
                raise ValueError(
                    "Contradictory BestFixedComparisonResult: locked_menu_oracle_mixture_cost_exact requires locked_menu_oracle_min_sha256."
                )
            if self.best_fixed_mixture_cost_exact is not None and om_ex > self.best_fixed_mixture_cost_exact:
                raise ValueError(
                    f"Contradictory BestFixedComparisonResult: oracle mixture cost {om_ex} exceeds "
                    f"best-fixed mixture cost {self.best_fixed_mixture_cost_exact}."
                )


def evaluate_policy_vs_best_fixed(
    cohort_ids: Sequence[str],
    prospective_costs: Mapping[str, NumericInput],
    fixed_arm_costs: Mapping[str, Mapping[str, NumericInput]],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    regime: str = "B_deployment_normal",
    timing_provenance: str = "simulated_model",
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202701,
) -> BestFixedComparisonResult:
    """
    Evaluate prospective policy against the locked best-fixed comparator:
        T_best_fixed = min_{a in A} sum_g omega_g T_{g, a}
        R = T_prospective / T_best_fixed = max_{a in A} (sum_g omega_g T_{g, prosp} / sum_g omega_g T_{g, a}).
    Constructs an approximate simultaneous (1 - alpha) paired cohort-cluster bootstrap CI [L_B, U_B]
    via log-scale sup-t simultaneous bands across ALL fixed arms (100% scale-invariant across
    arbitrary positive units, exact-Fraction constancy & sub-ULP fallback, stratified or paired).
    """
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}.")
    if timing_provenance not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Unknown timing_provenance {timing_provenance!r}.")
    if isinstance(cohort_ids, (str, bytes)):
        raise ValueError("cohort_ids must be a sequence of non-empty strings.")
    cids_pre = tuple(cohort_ids)
    fam_snap: Optional[Dict[str, Tuple[str, ...]]] = None
    if cohort_family_ids is not None:
        if not isinstance(cohort_family_ids, Mapping) or set(cohort_family_ids.keys()) != set(cids_pre):
            raise ValueError("cohort_family_ids keys must match cohort_ids exactly.")
        fam_snap = {}
        for c in cids_pre:
            raw_f = cohort_family_ids[c]
            if isinstance(raw_f, (str, bytes)):
                raise ValueError(f"cohort_family_ids[{c!r}] must be a sequence of family IDs.")
            fam_snap[c] = tuple(raw_f)
    cids, w_frs, fam_ok, strata_spec, w_sha, s_sha, fam_sha = _validate_cohorts_weights_and_strata(
        cids_pre, weights, fam_snap, cohort_strata, min_cohorts=2
    )
    alpha_fr = _validate_alpha_fr(alpha)
    alpha_f = float(alpha_fr)
    if not _is_strict_int(n_bootstrap) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be strict int >= 100, got {n_bootstrap!r}.")
    if not _is_strict_int(seed):
        raise ValueError("seed must be strict int.")
    if not isinstance(prospective_costs, Mapping) or set(prospective_costs.keys()) != set(cids):
        raise ValueError("prospective_costs keys must match cohort_ids exactly.")
    if not isinstance(fixed_arm_costs, Mapping) or len(fixed_arm_costs) < 1:
        raise ValueError("fixed_arm_costs must map at least 1 fixed arm name to cohort costs.")

    G = len(cids)
    prosp_frs = tuple(_validate_positive_fr(prospective_costs[c], f"prospective_costs[{c!r}]", binary64_exact=True) for c in cids)
    arm_names = tuple(sorted(fixed_arm_costs.keys()))
    if any(type(a) is not str or not a for a in arm_names):
        raise ValueError("Fixed arm names must be non-empty strict strings.")

    arm_frs: Dict[str, Tuple[Fr, ...]] = {}
    for arm in arm_names:
        amap = fixed_arm_costs[arm]
        if not isinstance(amap, Mapping) or set(amap.keys()) != set(cids):
            raise ValueError(f"fixed_arm_costs[{arm!r}] keys must match cohort_ids exactly.")
        arm_frs[arm] = tuple(
            _validate_positive_fr(amap[c], f"fixed_arm_costs[{arm!r}][{c!r}]", binary64_exact=True) for c in cids
        )

    prosp_sha = _sha256_json(sorted((c, _fr_str(p)) for c, p in zip(cids, prosp_frs)))
    menu_sha = _sha256_json(
        [(arm, sorted((c, _fr_str(v)) for c, v in zip(cids, arm_frs[arm]))) for arm in arm_names]
    )
    menu_oracle_min_sha = _sha256_json(
        sorted((c, _fr_str(min(arm_frs[arm][i] for arm in arm_names))) for i, c in enumerate(cids))
    )

    w_tot_fr = sum(w_frs, Fr(0))
    prosp_mix_fr = sum((w_frs[i] * prosp_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    menu_oracle_mix_fr = (
        sum((w_frs[i] * min(arm_frs[arm][i] for arm in arm_names) for i in range(G)), Fr(0)) / w_tot_fr
    )
    arm_mix_fr = {arm: sum((w_frs[i] * arm_frs[arm][i] for i in range(G)), Fr(0)) / w_tot_fr for arm in arm_names}
    best_arm = min(arm_names, key=lambda a: (arm_mix_fr[a], a))
    best_mix_fr = arm_mix_fr[best_arm]

    point_ratios_fr = {arm: prosp_mix_fr / arm_mix_fr[arm] for arm in arm_names}
    point_max_ratio_fr = prosp_mix_fr / best_mix_fr
    point_log = {arm: _exact_pos_fr_log(point_ratios_fr[arm]) for arm in arm_names}

    # Exact scale invariance: normalize ALL exact costs by cost_scale_fr ONCE so multiplying every
    # cost by ANY positive scalar k > 0 (10, 1e308, 5e-324, etc.) yields BIT-FOR-BIT identical math!
    all_costs_fr = list(prosp_frs) + [v for vec in arm_frs.values() for v in vec]
    cost_scale_fr = max(all_costs_fr)
    norm_prosp_frs = tuple(p / cost_scale_fr for p in prosp_frs)
    norm_arm_frs = {arm: tuple(v / cost_scale_fr for v in arm_frs[arm]) for arm in arm_names}

    def _is_arm_exact_constant(arm: str) -> bool:
        av = norm_arm_frs[arm]
        r_mix = point_ratios_fr[arm]
        if all((norm_prosp_frs[i] - r_mix * av[i]) == 0 for i in range(G)):
            return True
        if strata_spec is not None:
            # Necessary & sufficient algebraic condition for every stratified resample to yield the
            # exact same ratio r_mix: residual (p_i - r_mix * a_i) is constant within every stratum s
            # (since sum_s s_mass * d_s == P_mix - r_mix * A_mix == 0 identically!).
            return all(
                all(
                    (norm_prosp_frs[i] - r_mix * av[i])
                    == (norm_prosp_frs[s_idxs[0]] - r_mix * av[s_idxs[0]])
                    for i in s_idxs[1:]
                )
                for _, s_idxs, _, _ in strata_spec
            )
        return False

    is_const_arm = {arm: _is_arm_exact_constant(arm) for arm in arm_names}

    # Precompute exact integer-LCM scaled weights & costs for fast, 100% exact rational ratios!
    w_lcm = math.lcm(*(w.denominator for w in w_frs))
    w_int = [int(w * w_lcm) for w in w_frs]
    c_lcm = math.lcm(
        *(p.denominator for p in norm_prosp_frs),
        *(v.denominator for arm in arm_names for v in norm_arm_frs[arm]),
    )
    wp_int = [w_int[i] * int(norm_prosp_frs[i] * c_lcm) for i in range(G)]
    wa_int = {arm: [w_int[i] * int(norm_arm_frs[arm][i] * c_lcm) for i in range(G)] for arm in arm_names}

    # Compute dynamic Decimal precision directly from weight span, cost span, ratio/cost gaps, and
    # decision-threshold proximity so ALL variable arms (including sub-ULP arms like 1 +/- 1e-14
    # and extreme 10^-100 stratum weights) participate in ONE unified joint sup-t distribution!
    def _mag10_pos_fr(q: Fr) -> int:
        return int((q.numerator.bit_length() - q.denominator.bit_length()) * 0.30103)

    def _min_gap_digits(vals: Sequence[Fr]) -> int:
        uniq = sorted(set(vals))
        if len(uniq) < 2:
            return 0
        min_gap = min(uniq[k + 1] - uniq[k] for k in range(len(uniq) - 1))
        return max(0, _mag10_pos_fr(uniq[-1]) - _mag10_pos_fr(min_gap)) + 4

    w_mags: List[int] = [_mag10_pos_fr(w) for w in w_frs]
    if strata_spec is not None:
        for _, _, _, s_mass in strata_spec:
            w_mags.append(_mag10_pos_fr(s_mass))
            if s_mass < Fr(1):
                w_mags.append(_mag10_pos_fr(Fr(1) - s_mass))
    weight_span_digits = (max(w_mags) - min(w_mags)) + 4

    all_c_mags = [_mag10_pos_fr(v) for v in norm_prosp_frs]
    for arm in arm_names:
        all_c_mags.extend(_mag10_pos_fr(v) for v in norm_arm_frs[arm])
    cost_span_digits = (max(all_c_mags) - min(all_c_mags)) + 4

    max_gap_digits = _min_gap_digits(norm_prosp_frs)
    max_thresh_digits = 0
    p_ref_mag = _mag10_pos_fr(max(norm_prosp_frs))
    for arm in arm_names:
        if not is_const_arm[arm]:
            av = norm_arm_frs[arm]
            r_mix = point_ratios_fr[arm]
            res_vals = [norm_prosp_frs[i] - r_mix * av[i] for i in range(G)]
            max_gap_digits = max(
                max_gap_digits,
                _min_gap_digits(av),
                _min_gap_digits([norm_prosp_frs[i] / av[i] for i in range(G)]),
            )
            if strata_spec is None:
                res_nz = [abs(x) for x in res_vals if x != 0]
                if res_nz:
                    max_gap_digits = max(
                        max_gap_digits,
                        max(0, p_ref_mag - _mag10_pos_fr(min(res_nz))) + 8,
                    )
            else:
                for _, s_idxs, _, s_mass in strata_spec:
                    s_res = sorted(set(res_vals[i] for i in s_idxs))
                    if len(s_res) >= 2:
                        min_s_gap = min(s_res[k + 1] - s_res[k] for k in range(len(s_res) - 1))
                        sig_mag = _mag10_pos_fr(s_mass * min_s_gap)
                        max_gap_digits = max(max_gap_digits, max(0, p_ref_mag - sig_mag) + 8)
        pr = point_ratios_fr[arm]
        for thresh in (Fr(4, 5), Fr(9, 10), Fr(19, 20)):
            if pr != thresh:
                max_thresh_digits = max(max_thresh_digits, max(0, -_mag10_pos_fr(abs(pr - thresh))) + 4)

    dynamic_prec = max(80, 2 * (weight_span_digits + cost_span_digits + max_gap_digits + max_thresh_digits) + 80)

    rng = random.Random(seed)
    boot_ratios_exact: Dict[str, List[Fr]] = {}

    # Unified high-precision dynamic Decimal simultaneous sup-t log-scale bootstrap with outward rounding:
    # EVERY non-constant arm (ordinary AND sub-ULP alike) shares ONE joint sup-t critical value so
    # empirical bootstrap calibration across the resampled distribution achieves >= 1 - alpha simultaneous
    # bootstrap-quantile coverage (approximate finite-sample CI, not a finite-sample population guarantee)
    # with zero alpha double-spending.
    with localcontext() as ctx:
        ctx.prec = dynamic_prec
        point_log_dec: Dict[str, Decimal] = {
            arm: (Decimal(point_ratios_fr[arm].numerator) / Decimal(point_ratios_fr[arm].denominator)).ln()
            for arm in arm_names
        }
        boot_logs_dec: Dict[str, List[Decimal]] = {arm: [] for arm in arm_names}

        if strata_spec is None:
            for _ in range(n_bootstrap):
                idxs = [rng.randrange(G) for _ in range(G)]
                p_num = sum(wp_int[j] for j in idxs)
                p_dec = Decimal(p_num)
                for arm in arm_names:
                    if is_const_arm[arm]:
                        boot_logs_dec[arm].append(point_log_dec[arm])
                    else:
                        a_num = sum(wa_int[arm][j] for j in idxs)
                        boot_logs_dec[arm].append((p_dec / Decimal(a_num)).ln())
        else:
            s_mass_dec = [Decimal(s_mass.numerator) / Decimal(s_mass.denominator) for _, _, _, s_mass in strata_spec]
            for _ in range(n_bootstrap):
                per_s_draws = [
                    [s_idxs[rng.randrange(len(s_idxs))] for _ in range(len(s_idxs))]
                    for _, s_idxs, _, _ in strata_spec
                ]
                sw_list = [sum(w_int[j] for j in draws) for draws in per_s_draws]
                p_mix_dec = Decimal(0)
                for k, draws in enumerate(per_s_draws):
                    sp = sum(wp_int[j] for j in draws)
                    sw = sw_list[k]
                    p_mix_dec += s_mass_dec[k] * (Decimal(sp) / Decimal(sw))
                for arm in arm_names:
                    if is_const_arm[arm]:
                        boot_logs_dec[arm].append(point_log_dec[arm])
                    else:
                        a_mix_dec = Decimal(0)
                        wa_cur = wa_int[arm]
                        for k, draws in enumerate(per_s_draws):
                            a_mix_dec += s_mass_dec[k] * (Decimal(sum(wa_cur[j] for j in draws)) / Decimal(sw_list[k]))
                        boot_logs_dec[arm].append((p_mix_dec / a_mix_dec).ln())

        arm_sd_dec: Dict[str, Decimal] = {}
        d_n = Decimal(n_bootstrap)
        d_nm1 = Decimal(n_bootstrap - 1)
        for arm in arm_names:
            if is_const_arm[arm]:
                arm_sd_dec[arm] = Decimal(0)
                continue
            vals_d = boot_logs_dec[arm]
            mu_d = sum(vals_d, Decimal(0)) / d_n
            var_d = sum(((x - mu_d) ** 2 for x in vals_d), Decimal(0)) / d_nm1
            arm_sd_dec[arm] = var_d.sqrt() if var_d > 0 else Decimal(0)

        # Safety net: if ANY non-constant arm produced arm_sd_dec == 0 OR dangerously close to the
        # Decimal rounding floor (within half the working precision), replay its EXACT rational
        # bootstrap distribution from `seed` to separate genuine identical-sample draws (SD == 0)
        # from near-constant cancellation, and escalate ctx.prec so every variable arm has 60+ clean digits!
        arm_prec: Dict[str, int] = {arm: dynamic_prec for arm in arm_names}
        noise_floor_dec = Decimal(10) ** (-(max(20, (ctx.prec // 2) - 20)))
        suspect_nonconst = [
            arm for arm in arm_names
            if (not is_const_arm[arm]) and arm_sd_dec[arm] < noise_floor_dec
        ]
        if suspect_nonconst:
            rng_check = random.Random(seed)
            for arm in suspect_nonconst:
                boot_ratios_exact[arm] = []
            if strata_spec is None:
                for _ in range(n_bootstrap):
                    idxs = [rng_check.randrange(G) for _ in range(G)]
                    p_num = sum(wp_int[j] for j in idxs)
                    for arm in suspect_nonconst:
                        a_num = sum(wa_int[arm][j] for j in idxs)
                        boot_ratios_exact[arm].append(Fr(p_num, a_num))
            else:
                for _ in range(n_bootstrap):
                    per_s_draws = [
                        [s_idxs[rng_check.randrange(len(s_idxs))] for _ in range(len(s_idxs))]
                        for _, s_idxs, _, _ in strata_spec
                    ]
                    sw_list = [sum(w_int[j] for j in draws) for draws in per_s_draws]
                    p_mix_fr = sum(
                        (strata_spec[k][3] * Fr(sum(wp_int[j] for j in draws), sw_list[k]) for k, draws in enumerate(per_s_draws)),
                        Fr(0),
                    )
                    for arm in suspect_nonconst:
                        wa_cur = wa_int[arm]
                        a_mix_fr = sum(
                            (strata_spec[k][3] * Fr(sum(wa_cur[j] for j in draws), sw_list[k]) for k, draws in enumerate(per_s_draws)),
                            Fr(0),
                        )
                        boot_ratios_exact[arm].append(p_mix_fr / a_mix_fr)
            needed_prec = ctx.prec
            varying_escalated: List[str] = []
            for arm in suspect_nonconst:
                uniq_r = sorted(set(boot_ratios_exact[arm]))
                if len(uniq_r) < 2:
                    arm_sd_dec[arm] = Decimal(0)
                else:
                    varying_escalated.append(arm)
                    r_hi = uniq_r[-1]
                    min_r_gap = min(uniq_r[k + 1] - uniq_r[k] for k in range(len(uniq_r) - 1))
                    span_dig = max(0, _mag10_pos_fr(r_hi) - _mag10_pos_fr(min_r_gap)) + 16
                    needed_prec = max(needed_prec, 2 * span_dig + 120)
            if varying_escalated:
                ctx.prec = needed_prec
                for arm in varying_escalated:
                    arm_prec[arm] = needed_prec
                    point_log_dec[arm] = (
                        Decimal(point_ratios_fr[arm].numerator) / Decimal(point_ratios_fr[arm].denominator)
                    ).ln()
                    vals_d = [
                        (Decimal(r_fr.numerator) / Decimal(r_fr.denominator)).ln()
                        for r_fr in boot_ratios_exact[arm]
                    ]
                    boot_logs_dec[arm] = vals_d
                    mu_d = sum(vals_d, Decimal(0)) / d_n
                    var_d = sum(((x - mu_d) ** 2 for x in vals_d), Decimal(0)) / d_nm1
                    arm_sd_dec[arm] = var_d.sqrt() if var_d > 0 else Decimal(0)

        variable_arms = [arm for arm in arm_names if arm_sd_dec[arm] > 0]
        if not variable_arms:
            crit_dec = Decimal(0)
        else:
            sup_stats_dec: List[Decimal] = []
            for b in range(n_bootstrap):
                m_b = max(abs(boot_logs_dec[arm][b] - point_log_dec[arm]) / arm_sd_dec[arm] for arm in variable_arms)
                sup_stats_dec.append(m_b)
            sup_stats_dec.sort()
            crit_dec = _upper_order_stat_exact(sup_stats_dec, Fr(1) - alpha_fr)

        crit = float(crit_dec)
        per_arm_ci_fr: Dict[str, Tuple[Fr, Fr]] = {}
        per_arm_ci_f: Dict[str, Tuple[float, float]] = {}
        for arm in arm_names:
            outward_eps = Decimal(10) ** (-(arm_prec[arm] - 20))
            if is_const_arm[arm]:
                exact_r = point_ratios_fr[arm]
                rf = _fr_to_pos_display_float(exact_r)
                per_arm_ci_fr[arm] = (exact_r, exact_r)
                per_arm_ci_f[arm] = (rf, rf)
            elif arm_sd_dec[arm] == 0 or crit_dec == 0:
                # All n_bootstrap resamples for this arm landed on a single identical rational value
                # (100% empirical bootstrap inclusion with 0 alpha spent!).
                if arm in boot_ratios_exact and boot_ratios_exact[arm]:
                    lo_ex = min(point_ratios_fr[arm], min(boot_ratios_exact[arm]))
                    hi_ex = max(point_ratios_fr[arm], max(boot_ratios_exact[arm]))
                else:
                    lo_ex = point_ratios_fr[arm]
                    hi_ex = point_ratios_fr[arm]
                per_arm_ci_fr[arm] = (lo_ex, hi_ex)
                per_arm_ci_f[arm] = (_fr_to_pos_display_float(lo_ex), _fr_to_pos_display_float(hi_ex))
            else:
                half_d = crit_dec * arm_sd_dec[arm]
                lo_d = (point_log_dec[arm] - half_d).exp() * (Decimal(1) - outward_eps)
                hi_d = (point_log_dec[arm] + half_d).exp() * (Decimal(1) + outward_eps)
                if not (lo_d.is_finite() and hi_d.is_finite() and lo_d > 0):
                    raise ValueError(f"Non-finite CI endpoint for arm {arm!r}.")
                lo_ex = min(point_ratios_fr[arm], Fr(lo_d))
                hi_ex = max(point_ratios_fr[arm], Fr(hi_d))
                per_arm_ci_fr[arm] = (lo_ex, hi_ex)
                per_arm_ci_f[arm] = (_fr_to_pos_display_float(lo_ex), _fr_to_pos_display_float(hi_ex))

    ci_low_fr = max(per_arm_ci_fr[arm][0] for arm in arm_names)
    ci_high_fr = max(per_arm_ci_fr[arm][1] for arm in arm_names)

    cohort_fam_digests: Dict[str, str] = {}
    if fam_snap is not None:
        for c in cids:
            cohort_fam_digests[c] = _sha256_json(sorted(set(fam_snap[c])))

    return BestFixedComparisonResult(
        cohort_ids=cids,
        n_cohorts=G,
        regime=regime,
        timing_provenance=timing_provenance,
        resampling_design="stratified_fixed_mixture" if strata_spec is not None else "random_cohort_pairs",
        family_disjointness_verified=fam_ok,
        weights_sha256=w_sha,
        strata_sha256=s_sha,
        family_partition_sha256=fam_sha,
        cohort_family_digests=MappingProxyType(cohort_fam_digests),
        prospective_costs_sha256=prosp_sha,
        locked_menu_sha256=menu_sha,
        best_fixed_arm=best_arm,
        prospective_mixture_cost=_fr_to_pos_display_float(prosp_mix_fr, allow_zero_underflow=True),
        best_fixed_mixture_cost=_fr_to_pos_display_float(best_mix_fr, allow_zero_underflow=True),
        fixed_arm_mixture_costs=MappingProxyType(
            {arm: _fr_to_pos_display_float(arm_mix_fr[arm], allow_zero_underflow=True) for arm in arm_names}
        ),
        point_ratio=_fr_to_pos_display_float(point_max_ratio_fr),
        point_ratio_exact=point_max_ratio_fr,
        ci_low=_fr_to_pos_display_float(ci_low_fr),
        ci_high=_fr_to_pos_display_float(ci_high_fr),
        ci_low_exact=ci_low_fr,
        ci_high_exact=ci_high_fr,
        per_arm_point_ratio=MappingProxyType(
            {arm: _fr_to_pos_display_float(point_ratios_fr[arm]) for arm in arm_names}
        ),
        per_arm_simultaneous_ci=MappingProxyType(per_arm_ci_f),
        simultaneous_critical_value=crit,
        alpha=alpha_f,
        alpha_exact=alpha_fr,
        n_bootstrap=n_bootstrap,
        seed=seed,
        prospective_mixture_cost_exact=prosp_mix_fr,
        best_fixed_mixture_cost_exact=best_mix_fr,
        fixed_arm_mixture_costs_exact=MappingProxyType(dict(arm_mix_fr)),
        per_arm_point_ratio_exact=MappingProxyType(dict(point_ratios_fr)),
        per_arm_simultaneous_ci_exact=MappingProxyType(dict(per_arm_ci_fr)),
        locked_menu_oracle_min_sha256=menu_oracle_min_sha,
        locked_menu_oracle_mixture_cost_exact=menu_oracle_mix_fr,
    )


@dataclass(frozen=True)
class UtilityNoninferiorityResult:
    """Paired cohort-cluster noninferiority test for Regime-B utility matching."""
    cohort_ids: Tuple[str, ...]
    n_cohorts: int
    regime: str
    timing_provenance: str
    resampling_design: str
    family_disjointness_verified: bool
    weights_sha256: str
    strata_sha256: str
    family_partition_sha256: Optional[str]
    prospective_mean_utility: float
    reference_mean_utility: float
    point_delta: float
    point_delta_exact: Fr
    ci_low: float
    ci_high: float
    ci_low_exact: Fr
    ci_high_exact: Fr
    noninferiority_margin: float
    noninferiority_margin_exact: Fr
    passed: bool
    alpha: float
    alpha_exact: Fr
    n_bootstrap: int
    seed: int
    prospective_mean_utility_exact: Optional[Fr] = None
    reference_mean_utility_exact: Optional[Fr] = None

    def __post_init__(self) -> None:
        if type(self) is not UtilityNoninferiorityResult:
            raise TypeError("UtilityNoninferiorityResult subclasses are not permitted.")
        if not _is_strict_int(self.n_bootstrap) or self.n_bootstrap < 100 or self.n_bootstrap > 10_000_000:
            raise ValueError("UtilityNoninferiorityResult.n_bootstrap must be strict int in [100, 10_000_000].")
        if not _is_strict_int(self.seed) or self.seed.bit_length() > 64:
            raise ValueError("UtilityNoninferiorityResult.seed must be strict int within 64 bits.")
        if self.regime not in VALID_REGIMES:
            raise ValueError(f"UtilityNoninferiorityResult.regime must be in {sorted(VALID_REGIMES)}, got {self.regime!r}.")
        if self.timing_provenance not in VALID_TIMING_PROVENANCE:
            raise ValueError(
                f"UtilityNoninferiorityResult.timing_provenance must be in {sorted(VALID_TIMING_PROVENANCE)}, "
                f"got {self.timing_provenance!r}."
            )
        if self.resampling_design not in VALID_RESAMPLING_DESIGNS:
            raise ValueError(
                f"UtilityNoninferiorityResult.resampling_design must be in {sorted(VALID_RESAMPLING_DESIGNS)}, "
                f"got {self.resampling_design!r}."
            )
        if type(self.family_disjointness_verified) is not bool:
            raise ValueError(
                f"UtilityNoninferiorityResult.family_disjointness_verified must be strict bool, "
                f"got {self.family_disjointness_verified!r}."
            )
        if (
            type(self.cohort_ids) is not tuple
            or not _is_strict_int(self.n_cohorts)
            or self.n_cohorts != len(self.cohort_ids)
            or self.n_cohorts < 2
            or any(type(c) is not str or not c for c in self.cohort_ids)
            or len(set(self.cohort_ids)) != len(self.cohort_ids)
        ):
            raise ValueError("Contradictory UtilityNoninferiorityResult cohort_ids (must be unique non-empty strings matching n_cohorts >= 2).")
        for d_name, d_val in (
            ("weights_sha256", self.weights_sha256),
            ("strata_sha256", self.strata_sha256),
        ):
            if type(d_val) is not str or not _SHA256_RE.match(d_val):
                raise ValueError(f"UtilityNoninferiorityResult.{d_name} must be a valid 64-hex SHA-256 string, got {d_val!r}.")
        if self.family_partition_sha256 is not None and (
            type(self.family_partition_sha256) is not str or not _SHA256_RE.match(self.family_partition_sha256)
        ):
            raise ValueError(f"UtilityNoninferiorityResult.family_partition_sha256 must be None or 64-hex SHA-256, got {self.family_partition_sha256!r}.")
        if self.family_disjointness_verified and self.family_partition_sha256 is None:
            raise ValueError("Contradictory UtilityNoninferiorityResult: family_disjointness_verified=True requires family_partition_sha256.")
        if not self.family_disjointness_verified and self.family_partition_sha256 is not None:
            raise ValueError("Contradictory UtilityNoninferiorityResult: family_partition_sha256 set when family_disjointness_verified=False.")
        if not (
            _is_intact_fr(self.point_delta_exact)
            and _is_intact_fr(self.ci_low_exact)
            and _is_intact_fr(self.ci_high_exact)
            and _is_intact_fr(self.noninferiority_margin_exact)
            and _is_intact_fr(self.alpha_exact)
        ):
            raise ValueError("UtilityNoninferiorityResult exact fields must be Fraction.")
        # TGC utilities lie in [0, 1], so EVERY paired cohort difference & bootstrap replicate lies in [-1, 1]!
        if (
            self.point_delta_exact < Fr(-1)
            or self.point_delta_exact > Fr(1)
            or self.ci_low_exact < Fr(-1)
            or self.ci_high_exact > Fr(1)
            or self.ci_low_exact > self.ci_high_exact
            or not (Fr(0) < self.noninferiority_margin_exact <= Fr(1))
            or not (Fr(0) < self.alpha_exact < Fr(1, 2))
        ):
            raise ValueError("Contradictory UtilityNoninferiorityResult CI, domain bounds [-1, 1], margin, or alpha.")
        if not (self.ci_low_exact <= self.point_delta_exact <= self.ci_high_exact):
            raise ValueError(
                f"Contradictory UtilityNoninferiorityResult: point_delta_exact={self.point_delta_exact} "
                f"lies outside CI [{self.ci_low_exact}, {self.ci_high_exact}]."
            )
        if not (
            _float_matches_exact(self.point_delta, self.point_delta_exact)
            and _float_matches_exact(self.ci_low, self.ci_low_exact)
            and _float_matches_exact(self.ci_high, self.ci_high_exact)
            and _float_matches_exact(self.noninferiority_margin, self.noninferiority_margin_exact)
            and _float_matches_exact(self.alpha, self.alpha_exact)
            and float(self.ci_low) <= float(self.point_delta) <= float(self.ci_high)
        ):
            raise ValueError("Contradictory UtilityNoninferiorityResult float vs exact summary fields.")
        if (
            type(self.prospective_mean_utility) is bool
            or type(self.reference_mean_utility) is bool
            or not isinstance(self.prospective_mean_utility, (int, float))
            or not isinstance(self.reference_mean_utility, (int, float))
            or not math.isfinite(float(self.prospective_mean_utility))
            or not math.isfinite(float(self.reference_mean_utility))
            or not (0.0 <= float(self.prospective_mean_utility) <= 1.0)
            or not (0.0 <= float(self.reference_mean_utility) <= 1.0)
        ):
            raise ValueError("Contradictory UtilityNoninferiorityResult mean utilities.")
        u_p_f = float(self.prospective_mean_utility)
        u_r_f = float(self.reference_mean_utility)
        # Exact binary64 pre-image difference interval: any p in [0, 1] rounding to u_p_f and
        # any r in [0, 1] rounding to u_r_f MUST satisfy (p - r) in [lo_p - hi_r, hi_p - lo_r]!
        cl_lo_p, c_cl_lo_p, cl_hi_p, c_cl_hi_p = _unit_float_preimage_interval(u_p_f)
        cl_lo_r, c_cl_lo_r, cl_hi_r, c_cl_hi_r = _unit_float_preimage_interval(u_r_f)
        diff_lo = cl_lo_p - cl_hi_r
        diff_hi = cl_hi_p - cl_lo_r
        ok_diff_lo = (self.point_delta_exact >= diff_lo) if (c_cl_lo_p and c_cl_hi_r) else (self.point_delta_exact > diff_lo)
        ok_diff_hi = (self.point_delta_exact <= diff_hi) if (c_cl_hi_p and c_cl_lo_r) else (self.point_delta_exact < diff_hi)
        if not (ok_diff_lo and ok_diff_hi):
            raise ValueError("Contradictory UtilityNoninferiorityResult mean utilities vs point_delta.")
        if (self.prospective_mean_utility_exact is not None) or (self.reference_mean_utility_exact is not None):
            if not (_is_intact_fr(self.prospective_mean_utility_exact) and _is_intact_fr(self.reference_mean_utility_exact)):
                raise ValueError("UtilityNoninferiorityResult exact mean utility fields must both be Fraction or both None.")
            if (
                not (Fr(0) <= self.prospective_mean_utility_exact <= Fr(1))
                or not (Fr(0) <= self.reference_mean_utility_exact <= Fr(1))
                or self.point_delta_exact != (self.prospective_mean_utility_exact - self.reference_mean_utility_exact)
                or not _float_matches_exact(u_p_f, self.prospective_mean_utility_exact)
                or not _float_matches_exact(u_r_f, self.reference_mean_utility_exact)
            ):
                raise ValueError("Contradictory UtilityNoninferiorityResult exact mean utilities vs point_delta_exact.")
        if type(self.passed) is not bool or self.passed != (self.ci_low_exact >= -self.noninferiority_margin_exact):
            raise ValueError(
                f"Contradictory UtilityNoninferiorityResult: passed={self.passed} disagrees with "
                f"ci_low_exact={self.ci_low_exact} vs -margin={-self.noninferiority_margin_exact}."
            )


def check_regime_b_utility_noninferiority(
    cohort_ids: Sequence[str],
    prospective_utilities: Mapping[str, NumericInput],
    reference_utilities: Mapping[str, NumericInput],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    regime: str = "B_deployment_normal",
    timing_provenance: str = "simulated_model",
    noninferiority_margin: NumericInput = Fr(1, 100),
    enforce_preregistered_margin: bool = True,
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202702,
) -> UtilityNoninferiorityResult:
    """
    Paired cohort-cluster bootstrap noninferiority test on weighted TGC utility difference
    Delta = sum_g omega_g (U_{g, prospective} - U_{g, reference}).
    Automatically switches to exact-Fraction bootstrap replicates whenever float conversion would
    collapse sub-ULP utility differences near the boundary (e.g. 49/100 - 1e-32 vs 1/2)!
    """
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}.")
    if timing_provenance not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Unknown timing_provenance {timing_provenance!r}.")
    if type(enforce_preregistered_margin) is not bool:
        raise ValueError("enforce_preregistered_margin must be strict bool.")
    cids, w_frs, fam_ok, strata_spec, w_sha, s_sha, fam_sha = _validate_cohorts_weights_and_strata(
        cohort_ids, weights, cohort_family_ids, cohort_strata, min_cohorts=2
    )
    margin_fr = _validate_unit_fr(noninferiority_margin, "noninferiority_margin")
    if margin_fr <= 0:
        raise ValueError("noninferiority_margin must be strictly positive.")
    if enforce_preregistered_margin and margin_fr > MAX_PREREGISTERED_UTILITY_MARGIN:
        raise ValueError(
            f"Preregistered §4.5 limits Regime-B utility noninferiority margin to <= 0.01, "
            f"got {float(margin_fr)!r}."
        )
    alpha_fr = _validate_alpha_fr(alpha)
    alpha_f = float(alpha_fr)
    if not _is_strict_int(n_bootstrap) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be strict int >= 100, got {n_bootstrap!r}.")
    if not _is_strict_int(seed):
        raise ValueError("seed must be strict int.")
    if not isinstance(prospective_utilities, Mapping) or set(prospective_utilities.keys()) != set(cids):
        raise ValueError("prospective_utilities keys must match cohort_ids exactly.")
    if not isinstance(reference_utilities, Mapping) or set(reference_utilities.keys()) != set(cids):
        raise ValueError("reference_utilities keys must match cohort_ids exactly.")

    G = len(cids)
    u_p_frs = tuple(_validate_unit_fr(prospective_utilities[c], f"prospective_utilities[{c!r}]", binary64_exact=True) for c in cids)
    u_r_frs = tuple(_validate_unit_fr(reference_utilities[c], f"reference_utilities[{c!r}]", binary64_exact=True) for c in cids)
    diff_frs = tuple(u_p_frs[i] - u_r_frs[i] for i in range(G))

    w_tot_fr = sum(w_frs, Fr(0))
    mean_p_fr = sum((w_frs[i] * u_p_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    mean_r_fr = sum((w_frs[i] * u_r_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    point_delta_fr = mean_p_fr - mean_r_fr

    if strata_spec is None:
        is_const = all(diff_frs[i] == diff_frs[0] for i in range(1, G))
    else:
        is_const = all(
            all(diff_frs[i] == diff_frs[s_idxs[0]] for i in s_idxs[1:])
            for _, s_idxs, _, _ in strata_spec
        )

    if is_const:
        ci_low_fr = point_delta_fr
        ci_high_fr = point_delta_fr
    else:
        rng = random.Random(seed)
        ci_low_fr, ci_high_fr = _exact_bootstrap_weighted_mean_ci(
            diff_frs, w_frs, strata_spec, alpha_fr, n_bootstrap, rng
        )
        ci_low_fr = min(ci_low_fr, point_delta_fr)
        ci_high_fr = max(ci_high_fr, point_delta_fr)

    return UtilityNoninferiorityResult(
        cohort_ids=cids,
        n_cohorts=G,
        regime=regime,
        timing_provenance=timing_provenance,
        resampling_design="stratified_fixed_mixture" if strata_spec is not None else "random_cohort_pairs",
        family_disjointness_verified=fam_ok,
        weights_sha256=w_sha,
        strata_sha256=s_sha,
        family_partition_sha256=fam_sha,
        prospective_mean_utility=float(mean_p_fr),
        reference_mean_utility=float(mean_r_fr),
        point_delta=float(point_delta_fr),
        point_delta_exact=point_delta_fr,
        ci_low=float(ci_low_fr),
        ci_high=float(ci_high_fr),
        ci_low_exact=ci_low_fr,
        ci_high_exact=ci_high_fr,
        noninferiority_margin=float(margin_fr),
        noninferiority_margin_exact=margin_fr,
        passed=(ci_low_fr >= -margin_fr),
        alpha=alpha_f,
        alpha_exact=alpha_fr,
        n_bootstrap=n_bootstrap,
        seed=seed,
        prospective_mean_utility_exact=mean_p_fr,
        reference_mean_utility_exact=mean_r_fr,
    )


@dataclass(frozen=True)
class HypothesisHResult:
    """Preregistered predictor-regret reduction vs. cell-count-only selector (H)."""
    cohort_ids: Tuple[str, ...]
    n_cohorts: int
    timing_provenance: str
    resampling_design: str
    family_disjointness_verified: bool
    weights_sha256: str
    strata_sha256: str
    family_partition_sha256: Optional[str]
    prospective_costs_sha256: str
    locked_menu_sha256: Optional[str]
    oracle_derived_from_menu: bool
    prospective_regret_ms: float
    naive_cell_only_regret_ms: float
    regret_diff_ms: float
    regret_diff_ci_low_ms: float
    regret_diff_ci_high_ms: float
    regret_diff_ci_high_exact: Fr
    relative_regret_reduction: Optional[float]
    relative_regret_reduction_exact: Optional[Fr]
    min_relative_reduction: float
    min_relative_reduction_exact: Fr
    holds: bool
    alpha: float
    alpha_exact: Fr
    n_bootstrap: int
    seed: int
    regret_diff_ci_low_exact: Optional[Fr] = None
    prospective_regret_exact: Optional[Fr] = None
    naive_cell_only_regret_exact: Optional[Fr] = None
    regret_diff_exact: Optional[Fr] = None
    oracle_costs_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self) is not HypothesisHResult:
            raise TypeError("HypothesisHResult subclasses are not permitted.")
        if not _is_strict_int(self.n_bootstrap) or self.n_bootstrap < 100 or self.n_bootstrap > 10_000_000:
            raise ValueError("HypothesisHResult.n_bootstrap must be strict int in [100, 10_000_000].")
        if not _is_strict_int(self.seed) or self.seed.bit_length() > 64:
            raise ValueError("HypothesisHResult.seed must be strict int within 64 bits.")
        if self.timing_provenance not in VALID_TIMING_PROVENANCE:
            raise ValueError(
                f"HypothesisHResult.timing_provenance must be in {sorted(VALID_TIMING_PROVENANCE)}, "
                f"got {self.timing_provenance!r}."
            )
        if self.resampling_design not in VALID_RESAMPLING_DESIGNS:
            raise ValueError(
                f"HypothesisHResult.resampling_design must be in {sorted(VALID_RESAMPLING_DESIGNS)}, "
                f"got {self.resampling_design!r}."
            )
        if type(self.family_disjointness_verified) is not bool:
            raise ValueError(
                f"HypothesisHResult.family_disjointness_verified must be strict bool, "
                f"got {self.family_disjointness_verified!r}."
            )
        if type(self.oracle_derived_from_menu) is not bool:
            raise ValueError(
                f"HypothesisHResult.oracle_derived_from_menu must be strict bool, "
                f"got {self.oracle_derived_from_menu!r}."
            )
        if (
            type(self.cohort_ids) is not tuple
            or not _is_strict_int(self.n_cohorts)
            or self.n_cohorts != len(self.cohort_ids)
            or self.n_cohorts < 2
            or any(type(c) is not str or not c for c in self.cohort_ids)
            or len(set(self.cohort_ids)) != len(self.cohort_ids)
        ):
            raise ValueError("Contradictory HypothesisHResult cohort_ids (must be unique non-empty strings matching n_cohorts >= 2).")
        for d_name, d_val in (
            ("weights_sha256", self.weights_sha256),
            ("strata_sha256", self.strata_sha256),
            ("prospective_costs_sha256", self.prospective_costs_sha256),
        ):
            if type(d_val) is not str or not _SHA256_RE.match(d_val):
                raise ValueError(f"HypothesisHResult.{d_name} must be a valid 64-hex SHA-256 string, got {d_val!r}.")
        for opt_name, opt_val in (
            ("family_partition_sha256", self.family_partition_sha256),
            ("locked_menu_sha256", self.locked_menu_sha256),
            ("oracle_costs_sha256", self.oracle_costs_sha256),
        ):
            if opt_val is not None and (type(opt_val) is not str or not _SHA256_RE.match(opt_val)):
                raise ValueError(f"HypothesisHResult.{opt_name} must be None or a valid 64-hex SHA-256 string, got {opt_val!r}.")
        if self.family_disjointness_verified and self.family_partition_sha256 is None:
            raise ValueError("Contradictory HypothesisHResult: family_disjointness_verified=True requires family_partition_sha256.")
        if not self.family_disjointness_verified and self.family_partition_sha256 is not None:
            raise ValueError("Contradictory HypothesisHResult: family_partition_sha256 set when family_disjointness_verified=False.")
        if self.oracle_derived_from_menu and self.locked_menu_sha256 is None:
            raise ValueError("Contradictory HypothesisHResult: oracle_derived_from_menu=True requires locked_menu_sha256.")
        if not (
            _is_intact_fr(self.regret_diff_ci_high_exact)
            and _is_intact_fr(self.min_relative_reduction_exact)
            and _is_intact_fr(self.alpha_exact)
        ):
            raise ValueError("HypothesisHResult exact fields must be Fraction.")
        if not (Fr(0) <= self.min_relative_reduction_exact <= Fr(1)) or not (Fr(0) < self.alpha_exact < Fr(1, 2)):
            raise ValueError("Contradictory HypothesisHResult threshold or alpha.")
        if (
            type(self.regret_diff_ci_low_ms) is bool
            or not isinstance(self.regret_diff_ci_low_ms, (int, float))
            or not math.isfinite(float(self.regret_diff_ci_low_ms))
            or type(self.regret_diff_ci_high_ms) is bool
            or not isinstance(self.regret_diff_ci_high_ms, (int, float))
            or not math.isfinite(float(self.regret_diff_ci_high_ms))
            or float(self.regret_diff_ci_low_ms) > float(self.regret_diff_ci_high_ms)
        ):
            raise ValueError("Contradictory HypothesisHResult float regret CI bounds.")
        if self.regret_diff_ci_low_exact is not None:
            if not _is_intact_fr(self.regret_diff_ci_low_exact) or self.regret_diff_ci_low_exact > self.regret_diff_ci_high_exact:
                raise ValueError("Contradictory HypothesisHResult regret CI bounds.")
            if not _signed_float_matches_exact_clamped(self.regret_diff_ci_low_ms, self.regret_diff_ci_low_exact):
                raise ValueError("Contradictory HypothesisHResult float vs exact regret_diff_ci_low.")
        if not (
            _signed_float_matches_exact_clamped(self.regret_diff_ci_high_ms, self.regret_diff_ci_high_exact)
            and _float_matches_exact(self.min_relative_reduction, self.min_relative_reduction_exact)
            and _float_matches_exact(self.alpha, self.alpha_exact)
        ):
            raise ValueError("Contradictory HypothesisHResult float vs exact summary fields.")
        if (
            type(self.prospective_regret_ms) is bool
            or type(self.naive_cell_only_regret_ms) is bool
            or type(self.regret_diff_ms) is bool
            or not isinstance(self.prospective_regret_ms, (int, float))
            or not isinstance(self.naive_cell_only_regret_ms, (int, float))
            or not isinstance(self.regret_diff_ms, (int, float))
            or not math.isfinite(float(self.prospective_regret_ms))
            or not math.isfinite(float(self.naive_cell_only_regret_ms))
            or not math.isfinite(float(self.regret_diff_ms))
            or float(self.prospective_regret_ms) < 0.0
            or float(self.naive_cell_only_regret_ms) < 0.0
        ):
            raise ValueError("Invalid regret fields in HypothesisHResult.")

        p_f = float(self.prospective_regret_ms)
        n_f = float(self.naive_cell_only_regret_ms)
        d_f = float(self.regret_diff_ms)
        ci_lo_f = float(self.regret_diff_ci_low_ms)
        ci_hi_f = float(self.regret_diff_ci_high_ms)
        if not (ci_lo_f <= d_f <= ci_hi_f):
            raise ValueError(
                f"Contradictory HypothesisHResult: regret_diff_ms={d_f} lies outside float CI [{ci_lo_f}, {ci_hi_f}]."
            )
        # Exact binary64 pre-image reconciliation for (p_f, n_f, d_f) and relative_regret_reduction_exact:
        # ZERO arbitrary padding (e.g. rejects p=95, n=100, rel=1/20, d=-5.000005 while accepting valid
        # subnormal and clamped-maxfloat triplets)!
        _max_u_h = Fr(math.nextafter(0.0, 1.0)) / 2

        def _nonneg_preimage_opt_hi(xf: float) -> Tuple[Fr, bool, Optional[Fr], bool]:
            if xf == 0.0:
                return Fr(0), True, _max_u_h, True
            lo_x, lo_cl_x, hi_x, hi_cl_x = _float_preimage_interval(xf)
            if xf == sys.float_info.max:
                return lo_x, lo_cl_x, None, False
            return lo_x, lo_cl_x, hi_x, hi_cl_x

        def _intersect_opt_hi(
            a: Tuple[Fr, bool, Optional[Fr], bool],
            b: Tuple[Fr, bool, Optional[Fr], bool],
        ) -> Optional[Tuple[Fr, bool, Optional[Fr], bool]]:
            a_lo, a_lcl, a_hi, a_hcl = a
            b_lo, b_lcl, b_hi, b_hcl = b
            if a_lo > b_lo:
                lo_r, lcl_r = a_lo, a_lcl
            elif b_lo > a_lo:
                lo_r, lcl_r = b_lo, b_lcl
            else:
                lo_r, lcl_r = a_lo, (a_lcl and b_lcl)
            if a_hi is None:
                hi_r, hcl_r = b_hi, b_hcl
            elif b_hi is None:
                hi_r, hcl_r = a_hi, a_hcl
            elif a_hi < b_hi:
                hi_r, hcl_r = a_hi, a_hcl
            elif b_hi < a_hi:
                hi_r, hcl_r = b_hi, b_hcl
            else:
                hi_r, hcl_r = a_hi, (a_hcl and b_hcl)
            if hi_r is not None and (lo_r > hi_r or (lo_r == hi_r and not (lcl_r and hcl_r))):
                return None
            return lo_r, lcl_r, hi_r, hcl_r

        def _scale_opt_hi(
            iv: Tuple[Fr, bool, Optional[Fr], bool], factor: Fr
        ) -> Tuple[Fr, bool, Optional[Fr], bool]:
            lo_i, lcl_i, hi_i, hcl_i = iv
            return lo_i * factor, lcl_i, (None if hi_i is None else hi_i * factor), hcl_i

        # First verify pairwise difference pre-image `d_f in float(I_nonneg(p_f) - I_nonneg(n_f))`:
        p_iv_raw = _nonneg_preimage_opt_hi(p_f)
        n_iv_raw = _nonneg_preimage_opt_hi(n_f)
        if d_f == 0.0:
            d_iv_signed: Tuple[Optional[Fr], bool, Optional[Fr], bool] = (-_max_u_h, True, _max_u_h, True)
        elif d_f > 0.0:
            d_lo_p, d_lcl_p, d_hi_p, d_hcl_p = _nonneg_preimage_opt_hi(d_f)
            d_iv_signed = (d_lo_p, d_lcl_p, d_hi_p, d_hcl_p)
        else:
            d_lo_n, d_lcl_n, d_hi_n, d_hcl_n = _nonneg_preimage_opt_hi(-d_f)
            d_iv_signed = (None if d_hi_n is None else -d_hi_n, d_hcl_n, -d_lo_n, d_lcl_n)
        # Difference interval `I(p) - I(n)` has lo = p_lo - n_hi (or -inf if n_hi is None) and hi = p_hi - n_lo (or +inf if p_hi is None):
        diff_lo = None if n_iv_raw[2] is None else (p_iv_raw[0] - n_iv_raw[2])
        diff_lcl = p_iv_raw[1] and n_iv_raw[3]
        diff_hi = None if p_iv_raw[2] is None else (p_iv_raw[2] - n_iv_raw[0])
        diff_hcl = p_iv_raw[3] and n_iv_raw[1]
        if d_iv_signed[0] is not None and diff_hi is not None:
            if d_iv_signed[0] > diff_hi or (d_iv_signed[0] == diff_hi and not (d_iv_signed[1] and diff_hcl)):
                raise ValueError("Contradictory HypothesisHResult regret_diff_ms vs prospective - naive regrets.")
        if diff_lo is not None and d_iv_signed[2] is not None:
            if diff_lo > d_iv_signed[2] or (diff_lo == d_iv_signed[2] and not (diff_lcl and d_iv_signed[3])):
                raise ValueError("Contradictory HypothesisHResult regret_diff_ms vs prospective - naive regrets.")

        if self.relative_regret_reduction_exact is None:
            if self.relative_regret_reduction is not None or n_f > 0.0 or d_f != p_f:
                raise ValueError("Contradictory HypothesisHResult None relative_regret_reduction_exact.")
            if self.regret_diff_ci_high_exact < p_iv_raw[0] or (
                self.regret_diff_ci_high_exact == p_iv_raw[0] and not p_iv_raw[1]
            ):
                raise ValueError("Contradictory HypothesisHResult regret_diff_ci_high_exact vs prospective regret pre-image.")
            if (
                self.regret_diff_ci_low_exact is not None
                and p_iv_raw[2] is not None
                and (
                    self.regret_diff_ci_low_exact > p_iv_raw[2]
                    or (self.regret_diff_ci_low_exact == p_iv_raw[2] and not p_iv_raw[3])
                )
            ):
                raise ValueError("Contradictory HypothesisHResult regret_diff_ci_low_exact vs prospective regret pre-image.")
        else:
            if not _is_intact_fr(self.relative_regret_reduction_exact):
                raise ValueError("relative_regret_reduction_exact must be None or intact exact Fraction.")
            if self.relative_regret_reduction_exact > Fr(1):
                raise ValueError("Contradictory HypothesisHResult: relative_regret_reduction cannot exceed 1.")
            _rel_ex = self.relative_regret_reduction_exact
            _rel_clamped = abs(_rel_ex) > Fr(sys.float_info.max)
            if _rel_clamped:
                _exp_rel_disp = -sys.float_info.max if _rel_ex < 0 else sys.float_info.max
                if (
                    type(self.relative_regret_reduction) is bool
                    or not isinstance(self.relative_regret_reduction, (int, float))
                    or float(self.relative_regret_reduction) != _exp_rel_disp
                ):
                    raise ValueError("Contradictory HypothesisHResult clamped display vs exact relative_regret_reduction.")
            elif not _float_matches_exact(self.relative_regret_reduction, _rel_ex):
                raise ValueError("Contradictory HypothesisHResult float vs exact relative_regret_reduction.")
            # Joint binary64 pre-image intersection for scalar `n_true > 0` across ALL THREE
            # displayed floats `(n_f, p_f, d_f)` coupled by `p_true = (1 - _rel_ex) * n_true` and
            # `d_true = -_rel_ex * n_true`!
            ratio_pn_ex = Fr(1) - _rel_ex
            if ratio_pn_ex < 0:
                raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            n_joint: Optional[Tuple[Fr, bool, Optional[Fr], bool]] = (
                n_iv_raw if n_f > 0.0 else (Fr(0), False, _max_u_h, True)
            )
            if ratio_pn_ex == 0:
                if p_f != 0.0:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            else:
                n_joint = _intersect_opt_hi(n_joint, _scale_opt_hi(p_iv_raw, Fr(1) / ratio_pn_ex))
                if n_joint is None:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            if _rel_ex == 0:
                if d_f != 0.0:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            elif _rel_ex > 0:
                if d_f > 0.0:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
                d_mag_iv = _nonneg_preimage_opt_hi(-d_f)
                n_joint = _intersect_opt_hi(n_joint, _scale_opt_hi(d_mag_iv, Fr(1) / _rel_ex))
                if n_joint is None:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            else:
                if d_f < 0.0:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
                d_mag_iv = _nonneg_preimage_opt_hi(d_f)
                n_joint = _intersect_opt_hi(n_joint, _scale_opt_hi(d_mag_iv, Fr(1) / (-_rel_ex)))
                if n_joint is None:
                    raise ValueError("Contradictory HypothesisHResult regrets vs relative_regret_reduction_exact.")
            # Exact joint CI vs feasible `d_true = -_rel_ex * n_true` interval check (closes detached-exact CI gaps!):
            nj_lo, nj_lcl, nj_hi, nj_hcl = n_joint
            if _rel_ex == 0:
                dj_lo: Optional[Fr] = Fr(0)
                dj_lcl = True
                dj_hi: Optional[Fr] = Fr(0)
                dj_hcl = True
            elif _rel_ex > 0:
                dj_lo = None if nj_hi is None else (-_rel_ex * nj_hi)
                dj_lcl = nj_hcl
                dj_hi = -_rel_ex * nj_lo
                dj_hcl = nj_lcl
            else:
                dj_lo = (-_rel_ex) * nj_lo
                dj_lcl = nj_lcl
                dj_hi = None if nj_hi is None else ((-_rel_ex) * nj_hi)
                dj_hcl = nj_hcl
            if dj_lo is not None and (
                self.regret_diff_ci_high_exact < dj_lo
                or (self.regret_diff_ci_high_exact == dj_lo and not dj_lcl)
            ):
                raise ValueError(
                    "Contradictory HypothesisHResult: regret_diff_ci_high_exact lies below feasible exact regret difference pre-image."
                )
            if (
                self.regret_diff_ci_low_exact is not None
                and dj_hi is not None
                and (
                    self.regret_diff_ci_low_exact > dj_hi
                    or (self.regret_diff_ci_low_exact == dj_hi and not dj_hcl)
                )
            ):
                raise ValueError(
                    "Contradictory HypothesisHResult: regret_diff_ci_low_exact lies above feasible exact regret difference pre-image."
                )

        exact_reg_fields = (
            self.prospective_regret_exact,
            self.naive_cell_only_regret_exact,
            self.regret_diff_exact,
        )
        if any(x is not None for x in exact_reg_fields):
            if any(x is None for x in exact_reg_fields):
                raise ValueError("HypothesisHResult exact regret fields must all be present or all None.")
            assert self.prospective_regret_exact is not None
            assert self.naive_cell_only_regret_exact is not None
            assert self.regret_diff_exact is not None
            pr_ex = self.prospective_regret_exact
            nr_ex = self.naive_cell_only_regret_exact
            rd_ex = self.regret_diff_exact
            if (
                not _is_intact_fr(pr_ex)
                or not _is_intact_fr(nr_ex)
                or not _is_intact_fr(rd_ex)
                or pr_ex < 0
                or nr_ex < 0
                or rd_ex != (pr_ex - nr_ex)
                or not _signed_float_matches_exact_clamped(p_f, pr_ex)
                or not _signed_float_matches_exact_clamped(n_f, nr_ex)
                or not _signed_float_matches_exact_clamped(d_f, rd_ex)
            ):
                raise ValueError("Contradictory HypothesisHResult exact vs float regret fields.")
            exp_rel_ex = ((nr_ex - pr_ex) / nr_ex) if nr_ex > 0 else None
            if self.relative_regret_reduction_exact != exp_rel_ex:
                raise ValueError(
                    f"Contradictory HypothesisHResult exact relative_regret_reduction "
                    f"({self.relative_regret_reduction_exact} != {exp_rel_ex})."
                )
            if rd_ex > self.regret_diff_ci_high_exact or (
                self.regret_diff_ci_low_exact is not None and self.regret_diff_ci_low_exact > rd_ex
            ):
                raise ValueError(
                    f"Contradictory HypothesisHResult: regret_diff_exact={rd_ex} outside CI "
                    f"[{self.regret_diff_ci_low_exact}, {self.regret_diff_ci_high_exact}]."
                )

        exp_holds = (
            self.relative_regret_reduction_exact is not None
            and self.relative_regret_reduction_exact >= self.min_relative_reduction_exact
            and self.regret_diff_ci_high_exact < 0
        )
        if type(self.holds) is not bool or self.holds != exp_holds:
            raise ValueError(
                f"Contradictory HypothesisHResult: holds={self.holds} disagrees with exact test statistics "
                f"(rel_red={self.relative_regret_reduction_exact}, min={self.min_relative_reduction_exact}, "
                f"ci_high={self.regret_diff_ci_high_exact})."
            )


def _evaluate_hypothesis_H_impl(
    cohort_ids: Sequence[str],
    prospective_costs: Mapping[str, NumericInput],
    naive_cell_only_costs: Mapping[str, NumericInput],
    oracle_menu_best_costs: Mapping[str, NumericInput],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    timing_provenance: str = "simulated_model",
    min_relative_reduction: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202703,
    oracle_derived_from_menu: bool = False,
    locked_menu_sha256: Optional[str] = None,
) -> HypothesisHResult:
    if timing_provenance not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Unknown timing_provenance {timing_provenance!r}.")
    cids, w_frs, fam_ok, strata_spec, w_sha, s_sha, fam_sha = _validate_cohorts_weights_and_strata(
        cohort_ids, weights, cohort_family_ids, cohort_strata, min_cohorts=2
    )
    min_rel_fr = _validate_unit_fr(min_relative_reduction, "min_relative_reduction")
    alpha_fr = _validate_alpha_fr(alpha)
    alpha_f = float(alpha_fr)
    if not _is_strict_int(n_bootstrap) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be strict int >= 100, got {n_bootstrap!r}.")
    if not _is_strict_int(seed):
        raise ValueError("seed must be strict int.")
    for name, mp in (
        ("prospective_costs", prospective_costs),
        ("naive_cell_only_costs", naive_cell_only_costs),
        ("oracle_menu_best_costs", oracle_menu_best_costs),
    ):
        if not isinstance(mp, Mapping) or set(mp.keys()) != set(cids):
            raise ValueError(f"{name} keys must match cohort_ids exactly.")

    G = len(cids)
    prosp_frs: List[Fr] = []
    oracle_frs: List[Fr] = []
    p_reg_frs: List[Fr] = []
    n_reg_frs: List[Fr] = []
    diff_frs: List[Fr] = []
    for c in cids:
        pc = _validate_positive_fr(prospective_costs[c], f"prospective_costs[{c!r}]", binary64_exact=True)
        nc = _validate_positive_fr(naive_cell_only_costs[c], f"naive_cell_only_costs[{c!r}]", binary64_exact=True)
        oc = _validate_positive_fr(oracle_menu_best_costs[c], f"oracle_menu_best_costs[{c!r}]", binary64_exact=True)
        if pc < oc:
            raise ValueError(f"Cohort {c!r}: prospective cost {_fr_str(pc)} < oracle_menu_best {_fr_str(oc)}.")
        if nc < oc:
            raise ValueError(f"Cohort {c!r}: naive_cell_only cost {_fr_str(nc)} < oracle_menu_best {_fr_str(oc)}.")
        prosp_frs.append(pc)
        oracle_frs.append(oc)
        rp = pc - oc
        rn = nc - oc
        p_reg_frs.append(rp)
        n_reg_frs.append(rn)
        diff_frs.append(rp - rn)

    prosp_sha = _sha256_json(sorted((c, _fr_str(p)) for c, p in zip(cids, prosp_frs)))
    oracle_sha = _sha256_json(sorted((c, _fr_str(oc)) for c, oc in zip(cids, oracle_frs)))
    w_tot_fr = sum(w_frs, Fr(0))
    prosp_mix_reg_fr = sum((w_frs[i] * p_reg_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    naive_mix_reg_fr = sum((w_frs[i] * n_reg_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    point_diff_fr = prosp_mix_reg_fr - naive_mix_reg_fr
    rel_red_fr: Optional[Fr] = (
        (naive_mix_reg_fr - prosp_mix_reg_fr) / naive_mix_reg_fr if naive_mix_reg_fr > 0 else None
    )

    if strata_spec is None:
        is_const = all(diff_frs[i] == diff_frs[0] for i in range(1, G))
    else:
        is_const = all(
            all(diff_frs[i] == diff_frs[s_idxs[0]] for i in s_idxs[1:])
            for _, s_idxs, _, _ in strata_spec
        )

    if is_const:
        ci_lo_fr = point_diff_fr
        ci_hi_fr = point_diff_fr
    else:
        rng = random.Random(seed)
        ci_lo_fr, ci_hi_fr = _exact_bootstrap_weighted_mean_ci(
            diff_frs, w_frs, strata_spec, alpha_fr, n_bootstrap, rng
        )
        ci_lo_fr = min(ci_lo_fr, point_diff_fr)
        ci_hi_fr = max(ci_hi_fr, point_diff_fr)

    holds = (rel_red_fr is not None and rel_red_fr >= min_rel_fr and ci_hi_fr < 0)

    return HypothesisHResult(
        cohort_ids=cids,
        n_cohorts=G,
        timing_provenance=timing_provenance,
        resampling_design="stratified_fixed_mixture" if strata_spec is not None else "random_cohort_pairs",
        family_disjointness_verified=fam_ok,
        weights_sha256=w_sha,
        strata_sha256=s_sha,
        family_partition_sha256=fam_sha,
        prospective_costs_sha256=prosp_sha,
        locked_menu_sha256=locked_menu_sha256,
        oracle_derived_from_menu=bool(oracle_derived_from_menu),
        prospective_regret_ms=_fr_to_signed_display_float(prosp_mix_reg_fr),
        naive_cell_only_regret_ms=_fr_to_signed_display_float(naive_mix_reg_fr),
        regret_diff_ms=_fr_to_signed_display_float(point_diff_fr),
        regret_diff_ci_low_ms=_fr_to_signed_display_float(ci_lo_fr),
        regret_diff_ci_high_ms=_fr_to_signed_display_float(ci_hi_fr),
        regret_diff_ci_high_exact=ci_hi_fr,
        relative_regret_reduction=(
            (
                (-sys.float_info.max if rel_red_fr < 0 else sys.float_info.max)
                if abs(rel_red_fr) > Fr(sys.float_info.max)
                else float(rel_red_fr)
            )
            if rel_red_fr is not None
            else None
        ),
        relative_regret_reduction_exact=rel_red_fr,
        min_relative_reduction=float(min_rel_fr),
        min_relative_reduction_exact=min_rel_fr,
        holds=holds,
        alpha=alpha_f,
        alpha_exact=alpha_fr,
        n_bootstrap=n_bootstrap,
        seed=seed,
        regret_diff_ci_low_exact=ci_lo_fr,
        prospective_regret_exact=prosp_mix_reg_fr,
        naive_cell_only_regret_exact=naive_mix_reg_fr,
        regret_diff_exact=point_diff_fr,
        oracle_costs_sha256=oracle_sha,
    )


def evaluate_hypothesis_H(
    cohort_ids: Sequence[str],
    prospective_costs: Mapping[str, NumericInput],
    naive_cell_only_costs: Mapping[str, NumericInput],
    oracle_menu_best_costs: Mapping[str, NumericInput],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    timing_provenance: str = "simulated_model",
    min_relative_reduction: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202703,
) -> HypothesisHResult:
    """Exploratory H evaluator with externally supplied oracle costs (always oracle_derived_from_menu=False)."""
    return _evaluate_hypothesis_H_impl(
        cohort_ids=cohort_ids,
        prospective_costs=prospective_costs,
        naive_cell_only_costs=naive_cell_only_costs,
        oracle_menu_best_costs=oracle_menu_best_costs,
        weights=weights,
        cohort_family_ids=cohort_family_ids,
        cohort_strata=cohort_strata,
        timing_provenance=timing_provenance,
        min_relative_reduction=min_relative_reduction,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        oracle_derived_from_menu=False,
        locked_menu_sha256=None,
    )


def evaluate_hypothesis_H_from_menu(
    cohort_ids: Sequence[str],
    prospective_costs: Mapping[str, NumericInput],
    naive_cell_only_costs: Mapping[str, NumericInput],
    locked_menu_arm_costs: Mapping[str, Mapping[str, NumericInput]],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    cohort_strata: Optional[Mapping[str, str]] = None,
    timing_provenance: str = "simulated_model",
    min_relative_reduction: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202703,
) -> HypothesisHResult:
    """Confirmatory H evaluator deriving oracle_menu_best & locked_menu_sha256 strictly from locked menu arms."""
    if not isinstance(locked_menu_arm_costs, Mapping) or len(locked_menu_arm_costs) < 2:
        raise ValueError("locked_menu_arm_costs must contain >= 2 locked menu arms.")
    if isinstance(cohort_ids, (str, bytes)):
        raise ValueError("cohort_ids must be a sequence of non-empty strings.")
    cids = tuple(cohort_ids)
    arm_names = tuple(sorted(locked_menu_arm_costs.keys()))
    arm_frs: Dict[str, Tuple[Fr, ...]] = {}
    for arm in arm_names:
        amap = locked_menu_arm_costs[arm]
        if not isinstance(amap, Mapping) or set(amap.keys()) != set(cids):
            raise ValueError(f"locked_menu_arm_costs[{arm!r}] keys must match cohort_ids exactly.")
        arm_frs[arm] = tuple(
            _validate_positive_fr(amap[c], f"locked_menu_arm_costs[{arm!r}][{c!r}]", binary64_exact=True) for c in cids
        )
    menu_sha = _sha256_json(
        [(arm, sorted((c, _fr_str(v)) for c, v in zip(cids, arm_frs[arm]))) for arm in arm_names]
    )
    oracle_best = {c: min(arm_frs[arm][i] for arm in arm_names) for i, c in enumerate(cids)}
    return _evaluate_hypothesis_H_impl(
        cohort_ids=cids,
        prospective_costs=prospective_costs,
        naive_cell_only_costs=naive_cell_only_costs,
        oracle_menu_best_costs=oracle_best,
        weights=weights,
        cohort_family_ids=cohort_family_ids,
        cohort_strata=cohort_strata,
        timing_provenance=timing_provenance,
        min_relative_reduction=min_relative_reduction,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        oracle_derived_from_menu=True,
        locked_menu_sha256=menu_sha,
    )


@dataclass(frozen=True)
class HypothesisXResult:
    """Preregistered Regime-A sign-reversal evaluation (X) between Lazy-Row and Atomic-Cell."""
    evidence_kind: str
    timing_provenance: str
    is_constructed_only: bool
    prespecified_signs_committed: bool
    prespecified_manifest_sha256: Optional[str]
    intervention_receipts_verified: bool
    family_disjointness_verified: bool
    row_wins_cohort_ids: Tuple[str, ...]
    atom_wins_cohort_ids: Tuple[str, ...]
    cohort_family_digests: Mapping[str, str]
    n_row_wins_cohorts: int
    n_atom_wins_cohorts: int
    row_side_rel_saving: float
    row_side_rel_saving_exact: Fr
    row_side_ci_low: float
    row_side_ci_high: float
    atom_side_rel_saving: float
    atom_side_rel_saving_exact: Fr
    atom_side_ci_low: float
    atom_side_ci_high: float
    min_relative_effect: float
    min_relative_effect_exact: Fr
    crossover_verified: bool
    native_X_holds: bool
    same_oracle_X_holds: bool
    alpha: float
    alpha_exact: Fr
    n_bootstrap: int
    seed: int
    row_side_ci_low_exact: Optional[Fr] = None
    row_side_ci_high_exact: Optional[Fr] = None
    atom_side_ci_low_exact: Optional[Fr] = None
    atom_side_ci_high_exact: Optional[Fr] = None
    row_side_lazy_row_cost_exact: Optional[Fr] = None
    row_side_atomic_cell_cost_exact: Optional[Fr] = None
    atom_side_lazy_row_cost_exact: Optional[Fr] = None
    atom_side_atomic_cell_cost_exact: Optional[Fr] = None
    intervention_receipts_digest_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self) is not HypothesisXResult:
            raise TypeError("HypothesisXResult subclasses are not permitted.")
        if not _is_strict_int(self.n_bootstrap) or self.n_bootstrap < 100 or self.n_bootstrap > 10_000_000:
            raise ValueError("HypothesisXResult.n_bootstrap must be strict int in [100, 10_000_000].")
        if not _is_strict_int(self.seed) or self.seed.bit_length() > 64:
            raise ValueError("HypothesisXResult.seed must be strict int within 64 bits.")
        if self.evidence_kind not in VALID_X_EVIDENCE_KINDS:
            raise ValueError(f"Unknown evidence_kind {self.evidence_kind!r}.")
        if self.timing_provenance not in VALID_TIMING_PROVENANCE:
            raise ValueError(
                f"HypothesisXResult.timing_provenance must be in {sorted(VALID_TIMING_PROVENANCE)}, "
                f"got {self.timing_provenance!r}."
            )
        if type(self.is_constructed_only) is not bool or self.is_constructed_only != (self.evidence_kind == "constructed_stress"):
            raise ValueError("Contradictory HypothesisXResult.is_constructed_only.")
        if type(self.prespecified_signs_committed) is not bool or self.prespecified_signs_committed != (self.prespecified_manifest_sha256 is not None):
            raise ValueError("Contradictory HypothesisXResult.prespecified_signs_committed.")
        if type(self.family_disjointness_verified) is not bool:
            raise ValueError(
                f"HypothesisXResult.family_disjointness_verified must be strict bool, "
                f"got {self.family_disjointness_verified!r}."
            )
        if type(self.intervention_receipts_verified) is not bool:
            raise ValueError("HypothesisXResult.intervention_receipts_verified must be strict bool.")
        if self.intervention_receipts_verified:
            if (
                self.evidence_kind != "same_matrix_intervention"
                or type(self.intervention_receipts_digest_sha256) is not str
                or not _SHA256_RE.match(self.intervention_receipts_digest_sha256)
            ):
                raise ValueError(
                    "Contradictory HypothesisXResult: intervention_receipts_verified=True requires "
                    "evidence_kind='same_matrix_intervention' and a valid 64-hex intervention_receipts_digest_sha256."
                )
        elif self.intervention_receipts_digest_sha256 is not None:
            raise ValueError(
                "Contradictory HypothesisXResult: intervention_receipts_digest_sha256 set when intervention_receipts_verified=False."
            )
        if (
            type(self.row_wins_cohort_ids) is not tuple
            or type(self.atom_wins_cohort_ids) is not tuple
            or not _is_strict_int(self.n_row_wins_cohorts)
            or not _is_strict_int(self.n_atom_wins_cohorts)
            or self.n_row_wins_cohorts != len(self.row_wins_cohort_ids)
            or self.n_atom_wins_cohorts != len(self.atom_wins_cohort_ids)
            or self.n_row_wins_cohorts < 2
            or self.n_atom_wins_cohorts < 2
            or any(type(c) is not str or not c for c in self.row_wins_cohort_ids)
            or any(type(c) is not str or not c for c in self.atom_wins_cohort_ids)
            or len(set(self.row_wins_cohort_ids)) != len(self.row_wins_cohort_ids)
            or len(set(self.atom_wins_cohort_ids)) != len(self.atom_wins_cohort_ids)
        ):
            raise ValueError("Contradictory HypothesisXResult cohort_ids (must be unique non-empty strings matching counts >= 2).")
        if self.prespecified_manifest_sha256 is not None:
            if type(self.prespecified_manifest_sha256) is not str or not _SHA256_RE.match(self.prespecified_manifest_sha256):
                raise ValueError(
                    f"HypothesisXResult.prespecified_manifest_sha256 must be None or a valid 64-hex SHA-256 string, "
                    f"got {self.prespecified_manifest_sha256!r}."
                )
            exp_plan = compute_x_sign_plan_sha256(
                self.evidence_kind, self.row_wins_cohort_ids, self.atom_wins_cohort_ids
            )
            if self.prespecified_manifest_sha256 != exp_plan:
                raise ValueError(
                    f"Contradictory HypothesisXResult.prespecified_manifest_sha256: "
                    f"{self.prespecified_manifest_sha256} != expected sign-plan digest {exp_plan}."
                )
        if self.evidence_kind == "native_regime_a":
            if set(self.row_wins_cohort_ids).intersection(set(self.atom_wins_cohort_ids)):
                raise ValueError("Contradictory native_regime_a HypothesisXResult: overlapping cohort IDs.")
        x_all_cids = set(self.row_wins_cohort_ids) | set(self.atom_wins_cohort_ids)
        if (
            not isinstance(self.cohort_family_digests, Mapping)
            or any(k not in x_all_cids for k in self.cohort_family_digests.keys())
            or any(type(v) is not str or not _SHA256_RE.match(v) for v in self.cohort_family_digests.values())
        ):
            raise ValueError("HypothesisXResult.cohort_family_digests must map cohort_ids to strict 64-hex SHA-256 digests.")
        if self.family_disjointness_verified:
            if (
                set(self.cohort_family_digests.keys()) != x_all_cids
                or len(set(self.cohort_family_digests.values())) != len(x_all_cids)
            ):
                raise ValueError("Contradictory HypothesisXResult family_disjointness_verified vs cohort_family_digests.")
        else:
            if (
                set(self.cohort_family_digests.keys())
                not in (
                    set(),
                    set(self.row_wins_cohort_ids),
                    set(self.atom_wins_cohort_ids),
                )
                or len(set(self.cohort_family_digests.values())) != len(self.cohort_family_digests)
            ):
                raise ValueError(
                    "Contradictory HypothesisXResult: unverified cohort_family_digests must be empty or match one verified disjoint side only."
                )
        if not (
            _is_intact_fr(self.row_side_rel_saving_exact)
            and _is_intact_fr(self.atom_side_rel_saving_exact)
            and _is_intact_fr(self.min_relative_effect_exact)
            and _is_intact_fr(self.alpha_exact)
        ):
            raise ValueError("HypothesisXResult exact fields must be Fraction.")
        # Relative cost saving `1 - cost_b / cost_a` for strictly positive costs is STRICTLY < 1 (< 100%)!
        if (
            self.row_side_rel_saving_exact >= Fr(1)
            or self.atom_side_rel_saving_exact >= Fr(1)
            or not (Fr(0) <= self.min_relative_effect_exact < Fr(1))
            or not (Fr(0) < self.alpha_exact < Fr(1, 2))
        ):
            raise ValueError(
                "Contradictory HypothesisXResult: relative cost savings must be strictly < 1 (100%) "
                "and alpha in (0, 0.5)."
            )
        def _x_float_matches_exact(disp_v: Any, exact_v: Fr) -> bool:
            if abs(exact_v) > Fr(sys.float_info.max):
                exp_clamped = -sys.float_info.max if exact_v < 0 else sys.float_info.max
                return (
                    type(disp_v) is not bool
                    and isinstance(disp_v, (int, float))
                    and float(disp_v) == exp_clamped
                )
            return _float_matches_exact(disp_v, exact_v)

        if not (
            _x_float_matches_exact(self.row_side_rel_saving, self.row_side_rel_saving_exact)
            and _x_float_matches_exact(self.atom_side_rel_saving, self.atom_side_rel_saving_exact)
            and _float_matches_exact(self.min_relative_effect, self.min_relative_effect_exact)
            and _float_matches_exact(self.alpha, self.alpha_exact)
        ):
            raise ValueError("Contradictory HypothesisXResult float vs exact summary fields.")
        if (
            type(self.row_side_ci_low) is bool
            or type(self.row_side_ci_high) is bool
            or type(self.atom_side_ci_low) is bool
            or type(self.atom_side_ci_high) is bool
            or not all(
                isinstance(x, (int, float)) and math.isfinite(float(x))
                for x in (self.row_side_ci_low, self.row_side_ci_high, self.atom_side_ci_low, self.atom_side_ci_high)
            )
            or float(self.row_side_ci_low) > float(self.row_side_ci_high)
            or float(self.atom_side_ci_low) > float(self.atom_side_ci_high)
            or float(self.row_side_ci_high) > 1.0
            or float(self.atom_side_ci_high) > 1.0
        ):
            raise ValueError("Contradictory HypothesisXResult float CI ordering or domain (> 1.0).")
        if (
            not (float(self.row_side_ci_low) <= float(self.row_side_rel_saving) <= float(self.row_side_ci_high))
            or not (float(self.atom_side_ci_low) <= float(self.atom_side_rel_saving) <= float(self.atom_side_ci_high))
        ):
            raise ValueError("Contradictory HypothesisXResult: displayed point saving outside displayed float CI bounds.")
        if type(self.crossover_verified) is not bool:
            raise ValueError(f"HypothesisXResult.crossover_verified must be strict bool, got {self.crossover_verified!r}.")
        exact_ci_fields = (
            self.row_side_ci_low_exact,
            self.row_side_ci_high_exact,
            self.atom_side_ci_low_exact,
            self.atom_side_ci_high_exact,
        )
        if any(x is not None for x in exact_ci_fields):
            if any(not _is_intact_fr(x) for x in exact_ci_fields):
                raise ValueError("HypothesisXResult exact CI fields must all be Fraction or all None.")
            assert self.row_side_ci_low_exact is not None
            assert self.row_side_ci_high_exact is not None
            assert self.atom_side_ci_low_exact is not None
            assert self.atom_side_ci_high_exact is not None
            if (
                self.row_side_ci_low_exact > self.row_side_ci_high_exact
                or self.atom_side_ci_low_exact > self.atom_side_ci_high_exact
                or self.row_side_ci_high_exact >= Fr(1)
                or self.atom_side_ci_high_exact >= Fr(1)
                or not _x_float_matches_exact(self.row_side_ci_low, self.row_side_ci_low_exact)
                or not _x_float_matches_exact(self.row_side_ci_high, self.row_side_ci_high_exact)
                or not _x_float_matches_exact(self.atom_side_ci_low, self.atom_side_ci_low_exact)
                or not _x_float_matches_exact(self.atom_side_ci_high, self.atom_side_ci_high_exact)
            ):
                raise ValueError("Contradictory HypothesisXResult exact vs float CI bounds.")
            if (
                not (self.row_side_ci_low_exact <= self.row_side_rel_saving_exact <= self.row_side_ci_high_exact)
                or not (self.atom_side_ci_low_exact <= self.atom_side_rel_saving_exact <= self.atom_side_ci_high_exact)
            ):
                raise ValueError("Contradictory HypothesisXResult: point saving outside CI bounds.")
            exp_cross = (
                self.row_side_rel_saving_exact >= self.min_relative_effect_exact
                and self.row_side_ci_low_exact > 0
                and self.atom_side_rel_saving_exact >= self.min_relative_effect_exact
                and self.atom_side_ci_low_exact > 0
            )
            if self.crossover_verified != exp_cross:
                raise ValueError("Contradictory HypothesisXResult.crossover_verified vs exact statistics.")
        else:
            r_pt_f = float(self.row_side_rel_saving)
            a_pt_f = float(self.atom_side_rel_saving)
            r_lo_f = float(self.row_side_ci_low)
            r_hi_f = float(self.row_side_ci_high)
            a_lo_f = float(self.atom_side_ci_low)
            a_hi_f = float(self.atom_side_ci_high)
            if self.alpha_exact <= Fr(1, 5):
                r_tol = max(1e-9 * max(abs(r_pt_f), abs(r_lo_f), abs(r_hi_f)), 4.0 * math.ulp(max(abs(r_pt_f), 1e-300)))
                a_tol = max(1e-9 * max(abs(a_pt_f), abs(a_lo_f), abs(a_hi_f)), 4.0 * math.ulp(max(abs(a_pt_f), 1e-300)))
                if r_pt_f < r_lo_f - r_tol or r_pt_f > r_hi_f + r_tol or a_pt_f < a_lo_f - a_tol or a_pt_f > a_hi_f + a_tol:
                    raise ValueError("Contradictory HypothesisXResult: point saving outside float CI bounds.")
            if (
                self.row_side_rel_saving_exact < self.min_relative_effect_exact
                or self.atom_side_rel_saving_exact < self.min_relative_effect_exact
                or r_lo_f <= 0.0
                or a_lo_f <= 0.0
            ) and self.crossover_verified:
                raise ValueError("Contradictory HypothesisXResult.crossover_verified=True despite failing point saving or non-positive CI.")
            if (
                self.row_side_rel_saving_exact >= self.min_relative_effect_exact
                and self.atom_side_rel_saving_exact >= self.min_relative_effect_exact
                and r_lo_f > 0.0
                and a_lo_f > 0.0
            ) and not self.crossover_verified:
                raise ValueError("Contradictory HypothesisXResult.crossover_verified=False despite positive float CIs and savings >= min_effect.")
        side_cost_fields = (
            self.row_side_lazy_row_cost_exact,
            self.row_side_atomic_cell_cost_exact,
            self.atom_side_lazy_row_cost_exact,
            self.atom_side_atomic_cell_cost_exact,
        )
        if any(x is not None for x in side_cost_fields):
            if any(not _is_intact_fr(x) or x <= 0 for x in side_cost_fields):
                raise ValueError("HypothesisXResult exact side mixture costs must all be positive Fraction or all None.")
            assert self.row_side_lazy_row_cost_exact is not None
            assert self.row_side_atomic_cell_cost_exact is not None
            assert self.atom_side_lazy_row_cost_exact is not None
            assert self.atom_side_atomic_cell_cost_exact is not None
            exp_r_sav = (self.row_side_atomic_cell_cost_exact - self.row_side_lazy_row_cost_exact) / self.row_side_atomic_cell_cost_exact
            exp_a_sav = (self.atom_side_lazy_row_cost_exact - self.atom_side_atomic_cell_cost_exact) / self.atom_side_lazy_row_cost_exact
            if self.row_side_rel_saving_exact != exp_r_sav or self.atom_side_rel_saving_exact != exp_a_sav:
                raise ValueError("Contradictory HypothesisXResult: side relative savings disagree with exact mixture costs.")
        if type(self.same_oracle_X_holds) is not bool or self.same_oracle_X_holds != self.crossover_verified:
            raise ValueError("Contradictory HypothesisXResult.same_oracle_X_holds.")
        exp_native = self.crossover_verified and (self.evidence_kind == "native_regime_a")
        if type(self.native_X_holds) is not bool or self.native_X_holds != exp_native:
            raise ValueError("Contradictory HypothesisXResult.native_X_holds.")


def _eval_one_crossover_side(
    cohort_ids: Sequence[str],
    better_costs: Mapping[str, NumericInput],
    worse_costs: Mapping[str, NumericInput],
    weights: Mapping[str, NumericInput],
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]],
    alpha_fr: Fr,
    n_bootstrap: int,
    rng: random.Random,
) -> Tuple[int, bool, Fr, Fr, Fr, Fr, Fr]:
    cids, w_frs, fam_ok, _, _, _, _ = _validate_cohorts_weights_and_strata(
        cohort_ids, weights, cohort_family_ids, None, min_cohorts=2
    )
    if not isinstance(better_costs, Mapping) or set(better_costs.keys()) != set(cids):
        raise ValueError("better_costs keys must match cohort_ids exactly.")
    if not isinstance(worse_costs, Mapping) or set(worse_costs.keys()) != set(cids):
        raise ValueError("worse_costs keys must match cohort_ids exactly.")
    G = len(cids)
    b_frs = tuple(_validate_positive_fr(better_costs[c], f"better[{c!r}]", binary64_exact=True) for c in cids)
    w_frs_cost = tuple(_validate_positive_fr(worse_costs[c], f"worse[{c!r}]", binary64_exact=True) for c in cids)

    w_tot_fr = sum(w_frs, Fr(0))
    b_mix_fr = sum((w_frs[i] * b_frs[i] for i in range(G)), Fr(0)) / w_tot_fr
    w_mix_fr = sum((w_frs[i] * w_frs_cost[i] for i in range(G)), Fr(0)) / w_tot_fr
    point_rel_fr = (w_mix_fr - b_mix_fr) / w_mix_fr

    r0 = b_frs[0] / w_frs_cost[0]
    if all((b_frs[i] / w_frs_cost[i]) == r0 for i in range(1, G)):
        return G, fam_ok, point_rel_fr, point_rel_fr, point_rel_fr, b_mix_fr, w_mix_fr

    # Exact integer-LCM rational bootstrap (100% scale-invariant, zero binary64 boundary drift!)
    w_lcm = math.lcm(*(w.denominator for w in w_frs))
    c_lcm = math.lcm(*(x.denominator for x in b_frs), *(x.denominator for x in w_frs_cost))
    wb = [int(w_frs[i] * w_lcm) * int(b_frs[i] * c_lcm) for i in range(G)]
    ww = [int(w_frs[i] * w_lcm) * int(w_frs_cost[i] * c_lcm) for i in range(G)]

    boot_rels: List[Fr] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(G) for _ in range(G)]
        bm = sum(wb[j] for j in idxs)
        wm = sum(ww[j] for j in idxs)
        boot_rels.append(Fr(wm - bm, wm))
    boot_rels.sort()
    ci_lo_fr = min(_quantile_sorted_exact(boot_rels, alpha_fr / 2), point_rel_fr)
    ci_hi_fr = max(_quantile_sorted_exact(boot_rels, Fr(1) - alpha_fr / 2), point_rel_fr)
    return G, fam_ok, point_rel_fr, ci_lo_fr, ci_hi_fr, b_mix_fr, w_mix_fr


def compute_x_sign_plan_sha256(
    evidence_kind: str,
    row_wins_cohort_ids: Sequence[str],
    atom_wins_cohort_ids: Sequence[str],
) -> str:
    """
    Canonical cryptographic commitment to the prespecified Hypothesis X directional sign plan.
    Binds exact `evidence_kind` and the ordered cohort ID sets assigned to `row_wins` vs. `atom_wins`
    so swapping or post-hoc re-assigning cohort signs can NEVER reuse the same digest!
    """
    if evidence_kind not in VALID_X_EVIDENCE_KINDS:
        raise ValueError(f"Unknown evidence_kind {evidence_kind!r}; expected one of {sorted(VALID_X_EVIDENCE_KINDS)}.")
    if isinstance(row_wins_cohort_ids, (str, bytes)) or isinstance(atom_wins_cohort_ids, (str, bytes)):
        raise ValueError("row_wins_cohort_ids and atom_wins_cohort_ids must be sequences of strings.")
    r_cids = tuple(row_wins_cohort_ids)
    a_cids = tuple(atom_wins_cohort_ids)
    if not r_cids or not a_cids:
        raise ValueError("Both row_wins_cohort_ids and atom_wins_cohort_ids must be non-empty.")
    if any(type(c) is not str or not c for c in r_cids) or any(type(c) is not str or not c for c in a_cids):
        raise ValueError("All cohort IDs in X sign plan must be non-empty strict strings.")
    if len(set(r_cids)) != len(r_cids) or len(set(a_cids)) != len(a_cids):
        raise ValueError("Duplicate cohort IDs are not permitted in X sign plan.")
    payload = {
        "plan_version": "gateaudit_x_sign_plan_v1",
        "evidence_kind": evidence_kind,
        "row_wins_cohort_ids": sorted(r_cids),
        "atom_wins_cohort_ids": sorted(a_cids),
    }
    return _sha256_json(payload)


def _evaluate_hypothesis_X_impl(
    *,
    evidence_kind: str,
    row_wins_cohort_ids: Sequence[str],
    row_wins_lazy_row_costs: Mapping[str, NumericInput],
    row_wins_atomic_cell_costs: Mapping[str, NumericInput],
    row_wins_weights: Mapping[str, NumericInput],
    atom_wins_cohort_ids: Sequence[str],
    atom_wins_lazy_row_costs: Mapping[str, NumericInput],
    atom_wins_atomic_cell_costs: Mapping[str, NumericInput],
    atom_wins_weights: Mapping[str, NumericInput],
    row_wins_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    atom_wins_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    timing_provenance: str = "simulated_model",
    prespecified_manifest_sha256: Optional[str] = None,
    min_relative_effect: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202704,
    intervention_receipts_verified: bool = False,
    intervention_receipts_digest_sha256: Optional[str] = None,
) -> HypothesisXResult:
    if evidence_kind not in VALID_X_EVIDENCE_KINDS:
        raise ValueError(f"Unknown evidence_kind {evidence_kind!r}; expected one of {sorted(VALID_X_EVIDENCE_KINDS)}.")
    if timing_provenance not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Unknown timing_provenance {timing_provenance!r}.")
    if isinstance(row_wins_cohort_ids, (str, bytes)) or isinstance(atom_wins_cohort_ids, (str, bytes)):
        raise ValueError("row_wins_cohort_ids and atom_wins_cohort_ids must be sequences of non-empty strings.")
    r_cids_snap = tuple(row_wins_cohort_ids)
    a_cids_snap = tuple(atom_wins_cohort_ids)
    if prespecified_manifest_sha256 is not None:
        if type(prespecified_manifest_sha256) is not str or not _SHA256_RE.match(prespecified_manifest_sha256):
            raise ValueError("prespecified_manifest_sha256 must be None or a 64-hex SHA-256 digest.")
        expected_plan_sha = compute_x_sign_plan_sha256(evidence_kind, r_cids_snap, a_cids_snap)
        if prespecified_manifest_sha256 != expected_plan_sha:
            raise ValueError(
                f"prespecified_manifest_sha256 ({prespecified_manifest_sha256}) does not match the supplied "
                f"({evidence_kind!r}, row_wins_cohort_ids, atom_wins_cohort_ids) sign plan "
                f"(expected {expected_plan_sha}); compute it with compute_x_sign_plan_sha256(...)."
            )
    min_eff_fr = _validate_unit_fr(min_relative_effect, "min_relative_effect")
    alpha_fr = _validate_alpha_fr(alpha)
    alpha_f = float(alpha_fr)
    if not _is_strict_int(n_bootstrap) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be strict int >= 100, got {n_bootstrap!r}.")
    if not _is_strict_int(seed):
        raise ValueError("seed must be strict int.")

    r_fam_snap: Optional[Dict[str, Tuple[str, ...]]] = None
    if row_wins_family_ids is not None:
        if not isinstance(row_wins_family_ids, Mapping) or set(row_wins_family_ids.keys()) != set(r_cids_snap):
            raise ValueError("row_wins_family_ids keys must match row_wins_cohort_ids exactly.")
        r_fam_snap = {}
        for c in r_cids_snap:
            raw_f = row_wins_family_ids[c]
            if isinstance(raw_f, (str, bytes)):
                raise ValueError(f"row_wins_family_ids[{c!r}] must be a sequence of family IDs.")
            r_fam_snap[c] = tuple(raw_f)
    a_fam_snap: Optional[Dict[str, Tuple[str, ...]]] = None
    if atom_wins_family_ids is not None:
        if not isinstance(atom_wins_family_ids, Mapping) or set(atom_wins_family_ids.keys()) != set(a_cids_snap):
            raise ValueError("atom_wins_family_ids keys must match atom_wins_cohort_ids exactly.")
        a_fam_snap = {}
        for c in a_cids_snap:
            raw_f = atom_wins_family_ids[c]
            if isinstance(raw_f, (str, bytes)):
                raise ValueError(f"atom_wins_family_ids[{c!r}] must be a sequence of family IDs.")
            a_fam_snap[c] = tuple(raw_f)

    if evidence_kind == "native_regime_a":
        overlap_c = set(r_cids_snap).intersection(set(a_cids_snap))
        if overlap_c:
            raise ValueError(
                f"evidence_kind='native_regime_a' requires disjoint cohorts between row-wins and atom-wins sides "
                f"(overlapping={sorted(overlap_c)[:3]}); use 'same_matrix_intervention' for paired same-cohort runs."
            )
        if r_fam_snap is not None and a_fam_snap is not None:
            r_fams = {f for fams in r_fam_snap.values() for f in fams}
            a_fams = {f for fams in a_fam_snap.values() for f in fams}
            overlap_f = r_fams.intersection(a_fams)
            if overlap_f:
                raise ValueError(
                    f"evidence_kind='native_regime_a' requires family-disjoint cohorts across sides "
                    f"(overlapping families={sorted(overlap_f)[:3]})."
                )

    rng = random.Random(seed)
    n_r, fam_r, r_rel_fr, r_lo_fr, r_hi_fr, r_lazy_mix_fr, r_atom_mix_fr = _eval_one_crossover_side(
        r_cids_snap, row_wins_lazy_row_costs, row_wins_atomic_cell_costs,
        row_wins_weights, r_fam_snap, alpha_fr, n_bootstrap, rng,
    )
    n_a, fam_a, a_rel_fr, a_lo_fr, a_hi_fr, a_atom_mix_fr, a_lazy_mix_fr = _eval_one_crossover_side(
        a_cids_snap, atom_wins_atomic_cell_costs, atom_wins_lazy_row_costs,
        atom_wins_weights, a_fam_snap, alpha_fr, n_bootstrap, rng,
    )

    row_ok = (r_rel_fr >= min_eff_fr) and (r_lo_fr > 0)
    atom_ok = (a_rel_fr >= min_eff_fr) and (a_lo_fr > 0)
    crossover_ok = row_ok and atom_ok

    x_fam_digests: Dict[str, str] = {}
    if r_fam_snap is not None:
        for c in r_cids_snap:
            x_fam_digests[c] = _sha256_json(sorted(set(r_fam_snap[c])))
    if a_fam_snap is not None:
        for c in a_cids_snap:
            d_c = _sha256_json(sorted(set(a_fam_snap[c])))
            if c in x_fam_digests and x_fam_digests[c] != d_c:
                raise ValueError(f"Conflicting family_ids for cohort {c!r} across row-wins and atom-wins sides.")
            x_fam_digests[c] = d_c

    def _x_disp_float(q: Fr) -> float:
        if abs(q) > Fr(sys.float_info.max):
            return -sys.float_info.max if q < 0 else sys.float_info.max
        return float(q)

    return HypothesisXResult(
        evidence_kind=evidence_kind,
        timing_provenance=timing_provenance,
        is_constructed_only=(evidence_kind == "constructed_stress"),
        prespecified_signs_committed=(prespecified_manifest_sha256 is not None),
        prespecified_manifest_sha256=prespecified_manifest_sha256,
        intervention_receipts_verified=bool(intervention_receipts_verified),
        family_disjointness_verified=(fam_r and fam_a),
        row_wins_cohort_ids=r_cids_snap,
        atom_wins_cohort_ids=a_cids_snap,
        cohort_family_digests=MappingProxyType(x_fam_digests),
        n_row_wins_cohorts=n_r,
        n_atom_wins_cohorts=n_a,
        row_side_rel_saving=_x_disp_float(r_rel_fr),
        row_side_rel_saving_exact=r_rel_fr,
        row_side_ci_low=_x_disp_float(r_lo_fr),
        row_side_ci_high=_x_disp_float(r_hi_fr),
        atom_side_rel_saving=_x_disp_float(a_rel_fr),
        atom_side_rel_saving_exact=a_rel_fr,
        atom_side_ci_low=_x_disp_float(a_lo_fr),
        atom_side_ci_high=_x_disp_float(a_hi_fr),
        min_relative_effect=float(min_eff_fr),
        min_relative_effect_exact=min_eff_fr,
        crossover_verified=crossover_ok,
        native_X_holds=(crossover_ok and evidence_kind == "native_regime_a"),
        same_oracle_X_holds=crossover_ok,
        alpha=alpha_f,
        alpha_exact=alpha_fr,
        n_bootstrap=n_bootstrap,
        seed=seed,
        row_side_ci_low_exact=r_lo_fr,
        row_side_ci_high_exact=r_hi_fr,
        atom_side_ci_low_exact=a_lo_fr,
        atom_side_ci_high_exact=a_hi_fr,
        row_side_lazy_row_cost_exact=r_lazy_mix_fr,
        row_side_atomic_cell_cost_exact=r_atom_mix_fr,
        atom_side_lazy_row_cost_exact=a_lazy_mix_fr,
        atom_side_atomic_cell_cost_exact=a_atom_mix_fr,
        intervention_receipts_digest_sha256=intervention_receipts_digest_sha256,
    )


def evaluate_hypothesis_X(
    *,
    evidence_kind: str,
    row_wins_cohort_ids: Sequence[str],
    row_wins_lazy_row_costs: Mapping[str, NumericInput],
    row_wins_atomic_cell_costs: Mapping[str, NumericInput],
    row_wins_weights: Mapping[str, NumericInput],
    atom_wins_cohort_ids: Sequence[str],
    atom_wins_lazy_row_costs: Mapping[str, NumericInput],
    atom_wins_atomic_cell_costs: Mapping[str, NumericInput],
    atom_wins_weights: Mapping[str, NumericInput],
    row_wins_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    atom_wins_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    timing_provenance: str = "simulated_model",
    prespecified_manifest_sha256: Optional[str] = None,
    min_relative_effect: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202704,
) -> HypothesisXResult:
    """
    Evaluate Hypothesis X (Regime-A sign reversal). Always sets `intervention_receipts_verified=False`;
    use `evaluate_hypothesis_X_from_interventions(...)` for receipt-verified same-matrix interventions.
    """
    return _evaluate_hypothesis_X_impl(
        evidence_kind=evidence_kind,
        row_wins_cohort_ids=row_wins_cohort_ids,
        row_wins_lazy_row_costs=row_wins_lazy_row_costs,
        row_wins_atomic_cell_costs=row_wins_atomic_cell_costs,
        row_wins_weights=row_wins_weights,
        atom_wins_cohort_ids=atom_wins_cohort_ids,
        atom_wins_lazy_row_costs=atom_wins_lazy_row_costs,
        atom_wins_atomic_cell_costs=atom_wins_atomic_cell_costs,
        atom_wins_weights=atom_wins_weights,
        row_wins_family_ids=row_wins_family_ids,
        atom_wins_family_ids=atom_wins_family_ids,
        timing_provenance=timing_provenance,
        prespecified_manifest_sha256=prespecified_manifest_sha256,
        min_relative_effect=min_relative_effect,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        intervention_receipts_verified=False,
        intervention_receipts_digest_sha256=None,
    )


def evaluate_hypothesis_X_from_interventions(
    row_interventions: Sequence[Any],
    atom_interventions: Sequence[Any],
    weights: Mapping[str, NumericInput],
    *,
    cohort_family_ids: Optional[Mapping[str, Sequence[str]]] = None,
    prespecified_manifest_sha256: str,
    min_relative_effect: NumericInput = Fr(1, 20),
    alpha: NumericInput = Fr(1, 20),
    n_bootstrap: int = 5000,
    seed: int = 202704,
) -> HypothesisXResult:
    """
    Receipt-bound `same_matrix_intervention` X evaluator enforcing FULL cross-arm identity
    between `fixed_lazy_row` and `fixed_atomic_cell` on every cohort:
      - Verified full-matrix invariance & common `oracle_matrix_commitment_sha256` across BOTH arms!
      - Exact matching `ordered_task_manifest_sha256`, `harness_roster_sha256`, `p1_matrix_sha256`,
        `tie_ranks`, `delta_rational`, `eta_rational`, `b_cells`, achieved warm/cold residencies,
        single timing_provenance across BOTH warm & cold records, and valid route commitments!
    """
    from gateaudit.runner import (
        ResidencyInterventionResult,
        _hash_revealed_outcomes,
        compute_intervention_trace_envelope_sha256,
        verify_record_route_commit,
    )

    r_list = tuple(row_interventions)
    a_list = tuple(atom_interventions)
    if len(r_list) < 2 or len(r_list) != len(a_list):
        raise ValueError("Need >= 2 paired row and atomic ResidencyInterventionResult entries.")
    def _verify_one_intervention(iv: Any, expected_arm: str) -> Dict[Tuple[int, int], int]:
        if type(iv) is not ResidencyInterventionResult:
            raise ValueError(f"Expected {expected_arm} ResidencyInterventionResult instance.")
        iv_d = object.__getattribute__(iv, "__dict__")
        iv_fnames = tuple(f.name for f in fields(ResidencyInterventionResult))
        if (
            type(iv_d) is not dict
            or not all(type(k) is str for k in dict.keys(iv_d))
            or len(iv_d) != len(iv_fnames)
            or any(not dict.__contains__(iv_d, fn) for fn in iv_fnames)
        ):
            raise ValueError(f"Damaged or shadowed ResidencyInterventionResult field store for {expected_arm}.")
        ResidencyInterventionResult.__post_init__(iv)
        if iv.policy_arm != expected_arm:
            raise ValueError(f"Expected {expected_arm} ResidencyInterventionResult instance.")
        if (
            not iv.observed_path_invariance_verified
            or not iv.full_matrix_invariance_verified
            or not iv.invariance_verified
            or iv.invariance_scope != "full_oracle_matrix"
            or len(iv.invariance_failures) > 0
            or iv.oracle_matrix_commitment_sha256 is None
            or iv.warm_to_cold_delta_ms is None
        ):
            raise ValueError(
                f"{expected_arm} intervention on {iv.cohort_id!r} failed invariance, reported failures "
                f"({iv.invariance_failures!r}), or lacks oracle commitment."
            )
        if (
            iv.execution_trace_digest_sha256 is None
            or iv.backend_trace_digest_sha256 is None
            or not isinstance(iv.cell_trace_digests_sha256, Mapping)
            or not iv.cell_trace_digests_sha256
        ):
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} lacks verified trace envelope / per-cell trace digests.")
        w_r, c_r = iv.warm_record, iv.cold_record
        if not verify_record_route_commit(w_r) or not verify_record_route_commit(c_r):
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} failed route-commit verification.")
        if not math.isclose(
            float(iv.warm_to_cold_delta_ms),
            float(c_r.total_critical_path_ms) - float(w_r.total_critical_path_ms),
            rel_tol=1e-7,
            abs_tol=1e-6,
        ):
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} warm_to_cold_delta_ms disagrees with warm/cold records.")
        # Validate every per-cell trace key/digest and verify cryptographic Merkle-envelope binding!
        for ck, cv in iv.cell_trace_digests_sha256.items():
            if not (
                isinstance(ck, tuple)
                and len(ck) == 2
                and _is_strict_int(ck[0])
                and _is_strict_int(ck[1])
                and 0 <= ck[0] < w_r.n_tasks
                and 0 <= ck[1] < w_r.n_candidates
            ):
                raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has invalid cell trace key {ck!r}.")
            if type(cv) is not str or not _SHA256_RE.match(cv):
                raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has invalid 64-hex trace digest for {ck!r}.")
        expected_env = compute_intervention_trace_envelope_sha256(
            backend_trace_digest_sha256=iv.backend_trace_digest_sha256,
            cell_trace_digests_sha256=iv.cell_trace_digests_sha256,
            outcome_digest_sha256=w_r.outcome_digest_sha256,
            ordered_batch_coords=getattr(iv, "ordered_batch_coords", ()),
            oracle_matrix_commitment_sha256=iv.oracle_matrix_commitment_sha256,
        )
        if iv.execution_trace_digest_sha256 != expected_env:
            raise ValueError(
                f"{expected_arm} intervention on {iv.cohort_id!r}: execution_trace_digest_sha256 does not match "
                f"cell_trace_digests_sha256/ordered_batch_coords envelope (trace or wave order tampered!)."
            )
        # Cryptographically bind purchased_cells to outcome_digest_sha256 via ordered_batch_outcomes
        # (or verify blinded protected-split coordinate structure when outcomes_blinded=True)!
        auth_scores: Dict[Tuple[int, int], int] = {}
        is_blinded = bool(getattr(iv, "outcomes_blinded", False))
        if is_blinded:
            if not (w_r.is_protected_test and c_r.is_protected_test):
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r} sets outcomes_blinded=True on non-protected split."
                )
            if getattr(iv, "ordered_batch_outcomes", ()) != ():
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r} sets outcomes_blinded=True yet carries unblinded outcomes."
                )
            obs_coords = getattr(iv, "ordered_batch_coords", ())
            if not isinstance(obs_coords, tuple) or not obs_coords:
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r} is missing ordered_batch_coords for blinded verification."
                )
            auth_cells_b: set[Tuple[int, int]] = set()
            auth_tasks_b: set[int] = set()
            max_b_obs_b = 0
            for batch_c in obs_coords:
                if not isinstance(batch_c, tuple) or not batch_c:
                    raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has malformed ordered_batch_coords.")
                max_b_obs_b = max(max_b_obs_b, len(batch_c))
                for ck in batch_c:
                    if not (
                        isinstance(ck, tuple)
                        and len(ck) == 2
                        and _is_strict_int(ck[0])
                        and _is_strict_int(ck[1])
                        and 0 <= ck[0] < w_r.n_tasks
                        and 0 <= ck[1] < w_r.n_candidates
                    ):
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has invalid cell {ck!r} in ordered_batch_coords.")
                    if ck in auth_cells_b:
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has duplicate cell {ck!r} in ordered_batch_coords.")
                    auth_cells_b.add(ck)
                    auth_tasks_b.add(ck[0])
            if (
                len(auth_cells_b) != w_r.paid_cells
                or len(auth_tasks_b) != w_r.paid_tasks
                or len(obs_coords) != w_r.paid_waves
                or max_b_obs_b != w_r.max_executed_batch
            ):
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r}: ordered_batch_coords counters do not match sealed record."
                )
            auth_cell_set = auth_cells_b
        else:
            obs_batches = getattr(iv, "ordered_batch_outcomes", ())
            if not isinstance(obs_batches, tuple) or not obs_batches:
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r} is missing ordered_batch_outcomes "
                    f"required to verify purchased-cell membership against outcome_digest_sha256."
                )
            auth_tasks: set[int] = set()
            max_b_obs = 0
            for batch in obs_batches:
                if not isinstance(batch, tuple) or not batch:
                    raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has malformed ordered_batch_outcomes.")
                max_b_obs = max(max_b_obs, len(batch))
                for item in batch:
                    if not (isinstance(item, tuple) and len(item) == 2):
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has malformed batch outcome entry.")
                    ck, val = item
                    if not (
                        isinstance(ck, tuple)
                        and len(ck) == 2
                        and _is_strict_int(ck[0])
                        and _is_strict_int(ck[1])
                        and 0 <= ck[0] < w_r.n_tasks
                        and 0 <= ck[1] < w_r.n_candidates
                    ):
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has out-of-bounds cell {ck!r} in ordered_batch_outcomes.")
                    if type(val) is not int or val not in (0, 1):
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has non-binary score {val!r} in ordered_batch_outcomes.")
                    if ck in auth_scores:
                        raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} has duplicate cell {ck!r} in ordered_batch_outcomes.")
                    auth_scores[ck] = val
                    auth_tasks.add(ck[0])
            if _hash_revealed_outcomes(obs_batches) != w_r.outcome_digest_sha256:
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r}: ordered_batch_outcomes hash does not match "
                    f"warm_record.outcome_digest_sha256 (purchased-cell provenance tampered!)."
                )
            if (
                len(auth_scores) != w_r.paid_cells
                or len(auth_tasks) != w_r.paid_tasks
                or len(obs_batches) != w_r.paid_waves
                or max_b_obs != w_r.max_executed_batch
            ):
                raise ValueError(
                    f"{expected_arm} intervention on {iv.cohort_id!r}: ordered_batch_outcomes counters do not match "
                    f"sealed record (cells/tasks/waves/max_batch)."
                )
            auth_cell_set = set(auth_scores.keys())

        p_cells = tuple(getattr(iv, "purchased_cells", ()))
        if (
            len(p_cells) != w_r.paid_cells
            or set(p_cells) != auth_cell_set
            or not auth_cell_set.issubset(iv.cell_trace_digests_sha256.keys())
            or len(iv.cell_trace_digests_sha256) < w_r.paid_cells
        ):
            raise ValueError(
                f"{expected_arm} intervention on {iv.cohort_id!r} has tampered or incomplete per-cell trace coverage "
                f"(reported={len(iv.cell_trace_digests_sha256)}, purchased_cells={len(set(p_cells))}, "
                f"authentic_cells={len(auth_cell_set)}, paid_cells={w_r.paid_cells})."
            )
        # Prevent swapped warm/cold records from another cohort, arm, or audit seed!
        if w_r.cohort_id != f"{iv.cohort_id}_warm" or c_r.cohort_id != f"{iv.cohort_id}_cold":
            raise ValueError(
                f"{expected_arm} intervention on {iv.cohort_id!r} contains mismatched record cohort_id(s): "
                f"warm={w_r.cohort_id!r}, cold={c_r.cohort_id!r}."
            )
        if w_r.policy_arm != expected_arm or c_r.policy_arm != expected_arm:
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} contains wrong-arm record(s).")
        if w_r.audit_seed != iv.audit_seed or c_r.audit_seed != iv.audit_seed:
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} contains mismatched audit_seed record(s).")
        if (
            w_r.split != c_r.split
            or w_r.regime != c_r.regime
            or w_r.timing_provenance != c_r.timing_provenance
            or w_r.backend_revision != c_r.backend_revision
            or w_r.stage0_action != c_r.stage0_action
            or w_r.final_action != c_r.final_action
            or (w_r.n_tasks, w_r.n_families, w_r.n_candidates, w_r.tie_ranks)
            != (c_r.n_tasks, c_r.n_families, c_r.n_candidates, c_r.tie_ranks)
            or (w_r.delta_rational, w_r.eta_rational, w_r.b_cells, w_r.use_family_blocks)
            != (c_r.delta_rational, c_r.eta_rational, c_r.b_cells, c_r.use_family_blocks)
            or w_r.ordered_task_manifest_sha256 != c_r.ordered_task_manifest_sha256
            or w_r.harness_roster_sha256 != c_r.harness_roster_sha256
            or w_r.p1_matrix_sha256 != c_r.p1_matrix_sha256
            or w_r.p1_wave1_positive_units != c_r.p1_wave1_positive_units
            or w_r.outcome_digest_sha256 != c_r.outcome_digest_sha256
            or w_r.winner != c_r.winner
            or w_r.winner_cohort_tgc != c_r.winner_cohort_tgc
            or w_r.oracle_correct_vs_cohort_winner != c_r.oracle_correct_vs_cohort_winner
            or (w_r.paid_cells, w_r.paid_tasks, w_r.paid_waves, w_r.max_executed_batch)
            != (c_r.paid_cells, c_r.paid_tasks, c_r.paid_waves, c_r.max_executed_batch)
            or (
                w_r.early_certificate,
                w_r.used_completion,
                w_r.globally_determined,
                w_r.determined_among_survivors,
                w_r.used_statistical_elimination,
            )
            != (
                c_r.early_certificate,
                c_r.used_completion,
                c_r.globally_determined,
                c_r.determined_among_survivors,
                c_r.used_statistical_elimination,
            )
        ):
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} warm/cold records do not match.")
        rec_w_res = (w_r.post_p1_cache if w_r.post_p1_cache is not None else w_r.pre_p1_cache).estimated_task_residency
        rec_c_res = (c_r.post_p1_cache if c_r.post_p1_cache is not None else c_r.pre_p1_cache).estimated_task_residency
        if (
            not math.isclose(float(iv.achieved_warm_residency), float(rec_w_res), rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(float(iv.achieved_cold_residency), float(rec_c_res), rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise ValueError(
                f"{expected_arm} intervention on {iv.cohort_id!r}: claimed achieved residency disagrees with sealed cache snapshots."
            )
        if iv.achieved_warm_residency <= iv.achieved_cold_residency:
            raise ValueError(f"{expected_arm} intervention on {iv.cohort_id!r} lacks positive warm > cold residency contrast.")
        return auth_scores

    row_scores_by_cid: Dict[str, Dict[Tuple[int, int], int]] = {}
    atom_scores_by_cid: Dict[str, Dict[Tuple[int, int], int]] = {}
    for r in r_list:
        row_scores_by_cid[r.cohort_id] = _verify_one_intervention(r, "fixed_lazy_row")
    for a in a_list:
        atom_scores_by_cid[a.cohort_id] = _verify_one_intervention(a, "fixed_atomic_cell")

    by_cid_r = {r.cohort_id: r for r in r_list}
    by_cid_a = {a.cohort_id: a for a in a_list}
    if len(by_cid_r) != len(r_list) or set(by_cid_r.keys()) != set(by_cid_a.keys()):
        raise ValueError("Row and atomic interventions must match 1-to-1 on unique cohort_ids.")

    cids = tuple(sorted(by_cid_r.keys()))
    all_provs = set()
    all_revs = set()
    for c in cids:
        rr = by_cid_r[c]
        aa = by_cid_a[c]
        all_provs.update({
            rr.warm_record.timing_provenance,
            rr.cold_record.timing_provenance,
            aa.warm_record.timing_provenance,
            aa.cold_record.timing_provenance,
        })
        all_revs.update({
            rr.warm_record.backend_revision,
            rr.cold_record.backend_revision,
            aa.warm_record.backend_revision,
            aa.cold_record.backend_revision,
        })
        if (
            rr.warm_record.regime != "A_same_oracle_deterministic"
            or rr.cold_record.regime != "A_same_oracle_deterministic"
            or aa.warm_record.regime != "A_same_oracle_deterministic"
            or aa.cold_record.regime != "A_same_oracle_deterministic"
        ):
            raise ValueError(f"Cohort {c!r}: same-matrix intervention records must all use Regime A.")
        if len({rr.warm_record.split, rr.cold_record.split, aa.warm_record.split, aa.cold_record.split}) != 1:
            raise ValueError(f"Cohort {c!r}: row vs. atomic intervention splits differ.")
        if rr.oracle_matrix_commitment_sha256 != aa.oracle_matrix_commitment_sha256:
            raise ValueError(f"Cohort {c!r}: row vs. atomic full-oracle matrix commitments differ (not same matrix!).")
        if rr.warm_record.ordered_task_manifest_sha256 != aa.warm_record.ordered_task_manifest_sha256:
            raise ValueError(f"Cohort {c!r}: row vs. atomic ordered_task_manifest_sha256 differ.")
        if rr.warm_record.harness_roster_sha256 != aa.warm_record.harness_roster_sha256:
            raise ValueError(f"Cohort {c!r}: row vs. atomic harness_roster_sha256 differ.")
        if rr.warm_record.p1_matrix_sha256 != aa.warm_record.p1_matrix_sha256:
            raise ValueError(f"Cohort {c!r}: row vs. atomic p1_matrix_sha256 differ.")
        # Verify shared purchased cells executed identically (both scores AND trace digests!) across Row & Atomic!
        shared_auth = set(row_scores_by_cid[c].keys()).intersection(atom_scores_by_cid[c].keys())
        for cell_key in sorted(shared_auth):
            if row_scores_by_cid[c][cell_key] != atom_scores_by_cid[c][cell_key]:
                raise ValueError(
                    f"Cohort {c!r}: shared cell {cell_key} binary score differs between Row and Atomic arms!"
                )
        shared_cells = set(rr.cell_trace_digests_sha256.keys()).intersection(aa.cell_trace_digests_sha256.keys())
        for cell_key in sorted(shared_cells):
            if rr.cell_trace_digests_sha256[cell_key] != aa.cell_trace_digests_sha256[cell_key]:
                raise ValueError(
                    f"Cohort {c!r}: shared cell {cell_key} execution trace differs between Row and Atomic arms!"
                )
        if (
            rr.warm_record.delta_rational, rr.warm_record.eta_rational, rr.warm_record.b_cells, rr.warm_record.tie_ranks
        ) != (
            aa.warm_record.delta_rational, aa.warm_record.eta_rational, aa.warm_record.b_cells, aa.warm_record.tie_ranks
        ):
            raise ValueError(f"Cohort {c!r}: row vs. atomic audit settings (delta/eta/b_cells/tie_ranks) differ.")
        if (rr.achieved_warm_residency, rr.achieved_cold_residency) != (aa.achieved_warm_residency, aa.achieved_cold_residency):
            raise ValueError(f"Cohort {c!r}: row vs. atomic achieved residency treatments differ.")

    if len(all_provs) != 1:
        raise ValueError(f"Mixed timing_provenance across intervention receipts: {sorted(all_provs)}.")
    if len(all_revs) != 1:
        raise ValueError(f"Mixed backend_revision across row vs. atomic intervention receipts: {sorted(all_revs)}.")
    prov = next(iter(all_provs))
    rev = next(iter(all_revs))
    if not isinstance(weights, Mapping) or set(weights.keys()) != set(cids):
        raise ValueError("weights keys must match intervention cohort_ids exactly.")
    w_exact_map = {c: _validate_positive_fr(weights[c], f"weights[{c!r}]", binary64_exact=True) for c in cids}
    receipts_digest = _sha256_json({
        "digest_version": "gateaudit_x_intervention_receipts_v2",
        "timing_provenance": prov,
        "backend_revision": rev,
        "cohorts": [
            {
                "cohort_id": c,
                "weight": _fr_str(w_exact_map[c]),
                "oracle_sha": by_cid_r[c].oracle_matrix_commitment_sha256,
                "row_trace_env": by_cid_r[c].execution_trace_digest_sha256,
                "atom_trace_env": by_cid_a[c].execution_trace_digest_sha256,
                "row_warm_commit": by_cid_r[c].warm_record.route_commit_sha256,
                "row_cold_commit": by_cid_r[c].cold_record.route_commit_sha256,
                "atom_warm_commit": by_cid_a[c].warm_record.route_commit_sha256,
                "atom_cold_commit": by_cid_a[c].cold_record.route_commit_sha256,
                "row_warm_ms": _fr_str(_validate_positive_fr(by_cid_r[c].warm_record.total_critical_path_ms, "row_warm_ms", binary64_exact=True)),
                "row_cold_ms": _fr_str(_validate_positive_fr(by_cid_r[c].cold_record.total_critical_path_ms, "row_cold_ms", binary64_exact=True)),
                "atom_warm_ms": _fr_str(_validate_positive_fr(by_cid_a[c].warm_record.total_critical_path_ms, "atom_warm_ms", binary64_exact=True)),
                "atom_cold_ms": _fr_str(_validate_positive_fr(by_cid_a[c].cold_record.total_critical_path_ms, "atom_cold_ms", binary64_exact=True)),
            }
            for c in cids
        ],
    })

    w_exact_proxy = MappingProxyType(w_exact_map)
    fam_snap_iv: Optional[Mapping[str, Tuple[str, ...]]] = None
    if cohort_family_ids is not None:
        if not isinstance(cohort_family_ids, Mapping) or set(cohort_family_ids.keys()) != set(cids):
            raise ValueError("cohort_family_ids keys must match intervention cohort_ids exactly.")
        tmp_f: Dict[str, Tuple[str, ...]] = {}
        for c in cids:
            raw_f = cohort_family_ids[c]
            if isinstance(raw_f, (str, bytes)):
                raise ValueError(f"cohort_family_ids[{c!r}] must be a sequence of family IDs.")
            tmp_f[c] = tuple(raw_f)
        fam_snap_iv = MappingProxyType(tmp_f)

    return _evaluate_hypothesis_X_impl(
        evidence_kind="same_matrix_intervention",
        row_wins_cohort_ids=cids,
        row_wins_lazy_row_costs={c: by_cid_r[c].cold_record.total_critical_path_ms for c in cids},
        row_wins_atomic_cell_costs={c: by_cid_a[c].cold_record.total_critical_path_ms for c in cids},
        row_wins_weights=w_exact_proxy,
        row_wins_family_ids=fam_snap_iv,
        atom_wins_cohort_ids=cids,
        atom_wins_lazy_row_costs={c: by_cid_r[c].warm_record.total_critical_path_ms for c in cids},
        atom_wins_atomic_cell_costs={c: by_cid_a[c].warm_record.total_critical_path_ms for c in cids},
        atom_wins_weights=w_exact_proxy,
        atom_wins_family_ids=fam_snap_iv,
        timing_provenance=prov,
        prespecified_manifest_sha256=prespecified_manifest_sha256,
        min_relative_effect=min_relative_effect,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        intervention_receipts_verified=True,
        intervention_receipts_digest_sha256=receipts_digest,
    )


@dataclass(frozen=True)
class PreregisteredDecisionOutcome:
    """Result of evaluating the exact 5-row disjoint & exhaustive decision precedence (§4.5)."""
    precedence_row: int  # 1..5
    outcome: str
    authorize_gpu_expansion: bool
    retain_regime_a_characterization: bool
    constructed_crossover_explicitly_labeled: bool
    is_confirmatory_eligible: bool
    hold_reasons: Tuple[str, ...]
    summary: str


def _evaluate_decision_precedence_internal(
    *,
    L_B: Optional[NumericInput] = None,
    U_B: Optional[NumericInput] = None,
    H_holds: Optional[bool] = None,
    native_X_holds: Optional[bool] = None,
    same_oracle_X_holds: Optional[bool] = None,
    integrity_invariance_passed: Optional[bool] = None,
    regime_b_utility_matched: Optional[bool] = None,
    dev_separation_and_proxy_passed: Optional[bool] = None,
    n_independent_cohorts: Optional[int] = None,
    constructed_only_X: bool = False,
    confirmatory_eligible: bool = False,
    extra_hold_reasons: Sequence[str] = (),
) -> PreregisteredDecisionOutcome:
    hold_reasons: List[str] = list(extra_hold_reasons)

    if integrity_invariance_passed is not True:
        hold_reasons.append("integrity_invariance_failed_or_missing")
    if regime_b_utility_matched is not True:
        hold_reasons.append("regime_b_utility_noninferiority_failed_or_missing")
    if dev_separation_and_proxy_passed is not True:
        hold_reasons.append("dev_separation_or_proxy_screen_failed_or_missing")
    if not _is_strict_int(n_independent_cohorts) or n_independent_cohorts < MIN_INDEPENDENT_COHORTS:
        hold_reasons.append(f"insufficient_independent_cohorts(<{MIN_INDEPENDENT_COHORTS})")

    lb_fr = _try_exact_pos_fr(L_B)
    ub_fr = _try_exact_pos_fr(U_B)
    if lb_fr is None or ub_fr is None:
        hold_reasons.append("missing_or_invalid_ci_bounds")
    elif lb_fr > ub_fr:
        hold_reasons.append("inverted_ci_bounds(L_B>U_B)")

    if type(H_holds) is not bool:
        hold_reasons.append("missing_or_nonbool_H")
    if type(native_X_holds) is not bool:
        hold_reasons.append("missing_or_nonbool_native_X")
    if type(same_oracle_X_holds) is not bool:
        hold_reasons.append("missing_or_nonbool_same_oracle_X")
    if type(constructed_only_X) is not bool:
        hold_reasons.append("nonbool_constructed_only_X")
    if native_X_holds is True and same_oracle_X_holds is False:
        hold_reasons.append("inconsistent_X_flags(native_X_without_same_oracle_X)")
    if native_X_holds is True and constructed_only_X is True:
        hold_reasons.append("inconsistent_X_flags(constructed_cannot_satisfy_native_X)")

    # --- ROW 1 ---
    if hold_reasons:
        return PreregisteredDecisionOutcome(
            precedence_row=1,
            outcome="engineering_hold",
            authorize_gpu_expansion=False,
            retain_regime_a_characterization=False,
            constructed_crossover_explicitly_labeled=(constructed_only_X is True),
            is_confirmatory_eligible=(confirmatory_eligible is True),
            hold_reasons=tuple(hold_reasons),
            summary="Engineering hold / stop before expansion: " + "; ".join(hold_reasons),
        )

    assert lb_fr is not None and ub_fr is not None
    assert H_holds is not None and native_X_holds is not None and same_oracle_X_holds is not None
    is_constr = bool(constructed_only_X and same_oracle_X_holds)

    CUT_80 = Fr(4, 5)
    CUT_90 = Fr(9, 10)
    CUT_95 = Fr(19, 20)

    def _fmt(f: Fr) -> str:
        try:
            return f"{float(f):.4f}"
        except OverflowError:
            return f"Fraction(bits={f.numerator.bit_length()}/{f.denominator.bit_length()})"

    # --- ROW 2 ---
    if ub_fr <= CUT_80 and H_holds and native_X_holds:
        return PreregisteredDecisionOutcome(
            precedence_row=2,
            outcome="proceed_deployment_win",
            # NEVER authorize GPU expansion without full confirmatory provenance verification!
            authorize_gpu_expansion=bool(confirmatory_eligible),
            retain_regime_a_characterization=True,
            constructed_crossover_explicitly_labeled=False,
            is_confirmatory_eligible=bool(confirmatory_eligible),
            hold_reasons=(),
            summary=f"Proceed with full deployment-win claim (U_B={_fmt(ub_fr)} <= 0.80, H=True, native_X=True).",
        )

    # --- ROW 3 ---
    if lb_fr > CUT_90:
        if H_holds and same_oracle_X_holds:
            return PreregisteredDecisionOutcome(
                precedence_row=3,
                outcome="stop_deployment_expansion_retain_regime_a",
                authorize_gpu_expansion=False,
                retain_regime_a_characterization=True,
                constructed_crossover_explicitly_labeled=is_constr,
                is_confirmatory_eligible=bool(confirmatory_eligible),
                hold_reasons=(),
                summary=(
                    f"Stop deployment expansion (L_B={_fmt(lb_fr)} > 0.90); retain Regime-A characterization "
                    f"(H=True, same_oracle_X=True, constructed_only={is_constr})."
                ),
            )
        return PreregisteredDecisionOutcome(
            precedence_row=3,
            outcome="stop_deployment_expansion_honest_boundary",
            authorize_gpu_expansion=False,
            retain_regime_a_characterization=False,
            constructed_crossover_explicitly_labeled=is_constr,
            is_confirmatory_eligible=bool(confirmatory_eligible),
            hold_reasons=(),
            summary=(
                f"Stop deployment expansion (L_B={_fmt(lb_fr)} > 0.90); publish honest rollout-dominated / "
                f"realization-boundary result."
            ),
        )

    # --- ROW 4 ---
    if H_holds and (ub_fr <= CUT_95 or same_oracle_X_holds):
        return PreregisteredDecisionOutcome(
            precedence_row=4,
            outcome="scoped_systems_characterization",
            authorize_gpu_expansion=False,
            retain_regime_a_characterization=same_oracle_X_holds,
            constructed_crossover_explicitly_labeled=is_constr,
            is_confirmatory_eligible=bool(confirmatory_eligible),
            hold_reasons=(),
            summary=(
                f"Scoped systems characterization paper (U_B={_fmt(ub_fr)}, H=True, "
                f"same_oracle_X={same_oracle_X_holds}, constructed_only={is_constr})."
            ),
        )

    # --- ROW 5 ---
    return PreregisteredDecisionOutcome(
        precedence_row=5,
        outcome="inconclusive_no_expansion",
        authorize_gpu_expansion=False,
        retain_regime_a_characterization=False,
        constructed_crossover_explicitly_labeled=is_constr,
        is_confirmatory_eligible=bool(confirmatory_eligible),
        hold_reasons=(),
        summary=(
            f"Inconclusive; no GPU expansion ([L_B={_fmt(lb_fr)}, U_B={_fmt(ub_fr)}], "
            f"H={H_holds}, same_oracle_X={same_oracle_X_holds})."
        ),
    )


def evaluate_decision_precedence(
    *,
    L_B: Optional[NumericInput] = None,
    U_B: Optional[NumericInput] = None,
    H_holds: Optional[bool] = None,
    native_X_holds: Optional[bool] = None,
    same_oracle_X_holds: Optional[bool] = None,
    integrity_invariance_passed: Optional[bool] = None,
    regime_b_utility_matched: Optional[bool] = None,
    dev_separation_and_proxy_passed: Optional[bool] = None,
    n_independent_cohorts: Optional[int] = None,
    constructed_only_X: bool = False,
) -> PreregisteredDecisionOutcome:
    """
    Public descriptive evaluator for the 5-row disjoint & exhaustive decision precedence (§4.5).
    ALWAYS returns `is_confirmatory_eligible=False` and `authorize_gpu_expansion=False` (accepts NO
    internal override parameter!). Only `evaluate_confirmatory_preregistered_decision` can authorize
    GPU expansion after verifying full provenance, canonical menu completeness, and cross-consistency.
    """
    return _evaluate_decision_precedence_internal(
        L_B=L_B,
        U_B=U_B,
        H_holds=H_holds,
        native_X_holds=native_X_holds,
        same_oracle_X_holds=same_oracle_X_holds,
        integrity_invariance_passed=integrity_invariance_passed,
        regime_b_utility_matched=regime_b_utility_matched,
        dev_separation_and_proxy_passed=dev_separation_and_proxy_passed,
        n_independent_cohorts=n_independent_cohorts,
        constructed_only_X=constructed_only_X,
        confirmatory_eligible=False,
        extra_hold_reasons=(),
    )


@dataclass(frozen=True)
class ConfirmatoryStudyBundle:
    """Complete provenance- & cross-consistency-bound evidence package required for Row-2 authorization."""
    regime_b_best_fixed: BestFixedComparisonResult
    regime_b_utility: UtilityNoninferiorityResult
    hypothesis_H: HypothesisHResult
    hypothesis_X: HypothesisXResult
    required_fixed_menu: FrozenSet[str]
    dev_screen_manifest_sha256: str
    integrity_invariance_passed: bool
    dev_separation_and_proxy_passed: bool
    committed_regime_b_margin: Optional[NumericInput] = None


def evaluate_confirmatory_preregistered_decision(bundle: ConfirmatoryStudyBundle) -> PreregisteredDecisionOutcome:
    """
    Confirmatory decision gate verifying FULL cross-component consistency across the locked study:
      - `timing_provenance == "measured_wall"` on ALL components (simulated data -> Row 1 hold!)
      - Exact matching `cohort_ids`, `weights_sha256`, `strata_sha256`, `family_partition_sha256`,
        `prospective_costs_sha256`, AND `locked_menu_sha256` across best-fixed, utility, and H!
      - Exact matching `committed_regime_b_margin` (when committed) & margin <= 0.01!
      - Exact 95% alpha, >= 5% H/X thresholds, menu-derived H, precommitted X, complete menu!
    """
    if type(bundle) is not ConfirmatoryStudyBundle:
        return _evaluate_decision_precedence_internal(
            extra_hold_reasons=["invalid_bundle_type"],
            confirmatory_eligible=False,
        )

    _MISSING = object()

    def _has_exact_str_dict(obj: Any) -> bool:
        try:
            d = object.__getattribute__(obj, "__dict__")
        except Exception:
            return False
        return type(d) is dict and all(type(k) is str for k in dict.keys(d))

    def _ga(obj: Any, attr: str) -> Any:
        if not _has_exact_str_dict(obj):
            return _MISSING
        d = object.__getattribute__(obj, "__dict__")
        return dict.__getitem__(d, attr) if dict.__contains__(d, attr) else _MISSING

    _bundle_fnames = tuple(f.name for f in fields(ConfirmatoryStudyBundle))
    if not _has_exact_str_dict(bundle):
        return _evaluate_decision_precedence_internal(
            extra_hold_reasons=["corrupt_bundle_field_store"],
            confirmatory_eligible=False,
        )
    _bundle_d = object.__getattribute__(bundle, "__dict__")
    if len(_bundle_d) != len(_bundle_fnames) or any(not dict.__contains__(_bundle_d, fn) for fn in _bundle_fnames):
        return _evaluate_decision_precedence_internal(
            extra_hold_reasons=["corrupt_bundle_field_store"],
            confirmatory_eligible=False,
        )

    bf = _ga(bundle, "regime_b_best_fixed")
    ut = _ga(bundle, "regime_b_utility")
    hh = _ga(bundle, "hypothesis_H")
    xx = _ga(bundle, "hypothesis_X")

    reasons: List[str] = []
    if type(bf) is not BestFixedComparisonResult:
        reasons.append("invalid_best_fixed_result")
    if type(ut) is not UtilityNoninferiorityResult:
        reasons.append("invalid_utility_result")
    if type(hh) is not HypothesisHResult:
        reasons.append("invalid_hypothesis_H_result")
    if type(xx) is not HypothesisXResult:
        reasons.append("invalid_hypothesis_X_result")
    if reasons:
        return _evaluate_decision_precedence_internal(extra_hold_reasons=reasons, confirmatory_eligible=False)

    # 0. Re-verify internal self-consistency of ALL FOUR receipts upfront (never throwing on post-init
    #    corrupted, deleted, non-plain-str-keyed, or instance-shadowed attributes), invoking exact-class
    #    `__post_init__` directly so an injected `obj.__dict__["__post_init__"]` can NEVER bypass revalidation!
    for lbl, obj in (("best_fixed", bf), ("utility", ut), ("H", hh), ("X", xx)):
        try:
            cls_obj = type(obj)
            obj_d = object.__getattribute__(obj, "__dict__")
            cls_fnames = tuple(f.name for f in fields(cls_obj))
            if (
                type(obj_d) is not dict
                or not all(type(k) is str for k in dict.keys(obj_d))
                or len(obj_d) != len(cls_fnames)
                or any(not dict.__contains__(obj_d, fn) for fn in cls_fnames)
            ):
                raise ValueError("missing, extra, or corrupt dataclass field store")
            cls_obj.__post_init__(obj)
        except Exception:
            reasons.append(f"internally_contradictory_{lbl}_result")

    def _fmt_exact_safe(val: Any) -> str:
        if val is _MISSING:
            return "<missing>"
        if type(val) is Fr:
            if not _is_intact_fr(val):
                return "<damaged_Fraction>"
            try:
                return repr(float(val))
            except OverflowError:
                return f"Fraction(bits={val.numerator.bit_length()}/{val.denominator.bit_length()})"
        if type(val) is int and val.bit_length() > 256:
            return f"int(bits={val.bit_length()})"
        try:
            return repr(val)
        except Exception:
            try:
                tname = type.__getattribute__(type(val), "__name__")
            except Exception:
                tname = "unreadable"
            return f"<{tname}>"

    def _is_str_tuple(val: Any) -> bool:
        return type(val) is tuple and all(type(x) is str for x in val)

    # 1. Measured wall-clock provenance mandatory across ALL confirmatory evidence
    for lbl, prov in (
        ("best_fixed", _ga(bf, "timing_provenance")),
        ("utility", _ga(ut, "timing_provenance")),
        ("H", _ga(hh, "timing_provenance")),
        ("X", _ga(xx, "timing_provenance")),
    ):
        if type(prov) is not str or prov != "measured_wall":
            reasons.append(f"non_measured_timing_provenance({lbl}={_fmt_exact_safe(prov)})")

    # 2. Regime B mandatory for deployment ratio & utility noninferiority
    bf_regime = _ga(bf, "regime")
    ut_regime = _ga(ut, "regime")
    if type(bf_regime) is not str or bf_regime != "B_deployment_normal":
        reasons.append(f"best_fixed_wrong_regime({_fmt_exact_safe(bf_regime)})")
    if type(ut_regime) is not str or ut_regime != "B_deployment_normal":
        reasons.append(f"utility_wrong_regime({_fmt_exact_safe(ut_regime)})")

    # 3. Exact cross-component identity AND valid 64-hex SHA-256 format for ALL commitments!
    def _is_sha256(val: Any) -> bool:
        return type(val) is str and bool(_SHA256_RE.match(val))

    bf_cids = _ga(bf, "cohort_ids")
    ut_cids = _ga(ut, "cohort_ids")
    hh_cids = _ga(hh, "cohort_ids")
    if (
        not _is_str_tuple(bf_cids)
        or not _is_str_tuple(ut_cids)
        or not _is_str_tuple(hh_cids)
        or bf_cids != ut_cids
        or bf_cids != hh_cids
    ):
        reasons.append("mismatched_cohort_sets_across_best_fixed_utility_H")
    bf_rd = _ga(bf, "resampling_design")
    ut_rd = _ga(ut, "resampling_design")
    hh_rd = _ga(hh, "resampling_design")
    if (
        type(bf_rd) is not str
        or type(ut_rd) is not str
        or type(hh_rd) is not str
        or bf_rd not in VALID_RESAMPLING_DESIGNS
        or ut_rd not in VALID_RESAMPLING_DESIGNS
        or hh_rd not in VALID_RESAMPLING_DESIGNS
        or bf_rd != ut_rd
        or bf_rd != hh_rd
    ):
        reasons.append("mismatched_or_invalid_resampling_design_across_best_fixed_utility_H")
    bf_wsha, ut_wsha, hh_wsha = _ga(bf, "weights_sha256"), _ga(ut, "weights_sha256"), _ga(hh, "weights_sha256")
    if not (_is_sha256(bf_wsha) and _is_sha256(ut_wsha) and _is_sha256(hh_wsha)):
        reasons.append("invalid_locked_weights_digest_across_best_fixed_utility_H")
    elif bf_wsha != ut_wsha or bf_wsha != hh_wsha:
        reasons.append("mismatched_locked_weights_across_best_fixed_utility_H")
    bf_ssha, ut_ssha, hh_ssha = _ga(bf, "strata_sha256"), _ga(ut, "strata_sha256"), _ga(hh, "strata_sha256")
    if not (_is_sha256(bf_ssha) and _is_sha256(ut_ssha) and _is_sha256(hh_ssha)):
        reasons.append("invalid_strata_digest_across_best_fixed_utility_H")
    elif bf_ssha != ut_ssha or bf_ssha != hh_ssha:
        reasons.append("mismatched_strata_across_best_fixed_utility_H")
    bf_fsha, ut_fsha, hh_fsha = (
        _ga(bf, "family_partition_sha256"),
        _ga(ut, "family_partition_sha256"),
        _ga(hh, "family_partition_sha256"),
    )
    if (
        _ga(bf, "family_disjointness_verified") is not True
        or _ga(ut, "family_disjointness_verified") is not True
        or _ga(hh, "family_disjointness_verified") is not True
    ):
        reasons.append("unverified_family_disjointness")
    elif not (_is_sha256(bf_fsha) and _is_sha256(ut_fsha) and _is_sha256(hh_fsha)):
        reasons.append("invalid_family_partition_digest_across_best_fixed_utility_H")
    elif bf_fsha != ut_fsha or bf_fsha != hh_fsha:
        reasons.append("mismatched_family_partition_across_best_fixed_utility_H")
    bf_pcsha, hh_pcsha = _ga(bf, "prospective_costs_sha256"), _ga(hh, "prospective_costs_sha256")
    if not (_is_sha256(bf_pcsha) and _is_sha256(hh_pcsha)):
        reasons.append("invalid_prospective_costs_digest_between_best_fixed_and_H")
    elif bf_pcsha != hh_pcsha:
        reasons.append("mismatched_prospective_costs_between_best_fixed_and_H")
    bf_lmsha, hh_lmsha = _ga(bf, "locked_menu_sha256"), _ga(hh, "locked_menu_sha256")
    if not (_is_sha256(bf_lmsha) and _is_sha256(hh_lmsha)):
        if hh_lmsha is None:
            reasons.append("mismatched_locked_menu_between_best_fixed_and_H")
        else:
            reasons.append("invalid_locked_menu_digest_between_best_fixed_and_H")
    elif bf_lmsha != hh_lmsha:
        reasons.append("mismatched_locked_menu_between_best_fixed_and_H")
    def _safe_snapshot_plain_mapping(m: Any) -> Optional[Dict[str, Any]]:
        tm = type(m)
        if tm is dict:
            snap_m = dict.copy(m)
        elif tm is MappingProxyType:
            refs_m = gc.get_referents(m)
            if len(refs_m) != 1 or type(refs_m[0]) is not dict:
                return None
            snap_m = dict.copy(refs_m[0])
        else:
            return None
        if not all(type(k) is str for k in dict.keys(snap_m)):
            return None
        return snap_m

    xx_ev = _ga(xx, "evidence_kind")
    xx_row_cids = _ga(xx, "row_wins_cohort_ids")
    xx_atom_cids = _ga(xx, "atom_wins_cohort_ids")
    bf_fdigs_snap = _safe_snapshot_plain_mapping(_ga(bf, "cohort_family_digests"))
    xx_fdigs_snap = _safe_snapshot_plain_mapping(_ga(xx, "cohort_family_digests"))
    if type(xx_ev) is str and xx_ev == "native_regime_a":
        if _ga(xx, "family_disjointness_verified") is not True:
            reasons.append("unverified_family_disjointness_on_native_X")
        if (
            not _is_str_tuple(xx_row_cids)
            or not _is_str_tuple(xx_atom_cids)
            or not _is_str_tuple(bf_cids)
            or bf_fdigs_snap is None
            or xx_fdigs_snap is None
        ):
            reasons.append("invalid_native_X_cohort_or_family_metadata")
        else:
            x_cids = set(xx_row_cids) | set(xx_atom_cids)
            study_cids = set(bf_cids)
            if not x_cids.issubset(study_cids):
                reasons.append(f"native_X_cohorts_outside_locked_study(extra={sorted(x_cids - study_cids)})")
            else:
                for xc in sorted(x_cids):
                    bf_fd_v = bf_fdigs_snap.get(xc, _MISSING)
                    xx_fd_v = xx_fdigs_snap.get(xc, _MISSING)
                    if type(bf_fd_v) is not str or type(xx_fd_v) is not str or xx_fd_v != bf_fd_v:
                        reasons.append(f"native_X_family_partition_mismatch_on_cohort({xc})")
                        break

    # 4. Complete CANONICAL locked fixed comparator menu (MUST include fixed_full_no_proxy + row + atomic!)
    req_menu = _ga(bundle, "required_fixed_menu")
    bf_fmc_snap = _safe_snapshot_plain_mapping(_ga(bf, "fixed_arm_mixture_costs"))
    if (
        type(req_menu) is not frozenset
        or any(type(arm_name) is not str or not arm_name for arm_name in req_menu)
        or len(req_menu) < len(CANONICAL_REQUIRED_FIXED_ARMS)
    ):
        reasons.append(f"invalid_required_fixed_menu(must_include={sorted(CANONICAL_REQUIRED_FIXED_ARMS)})")
    elif bf_fmc_snap is None:
        reasons.append("invalid_fixed_arm_mixture_costs_mapping")
    else:
        missing_canonical_req = CANONICAL_REQUIRED_FIXED_ARMS - req_menu
        if missing_canonical_req:
            reasons.append(f"required_menu_omits_canonical_arms(missing={sorted(missing_canonical_req)})")
        bf_fmc_keys = {k for k in bf_fmc_snap.keys() if type(k) is str}
        if len(bf_fmc_keys) != len(bf_fmc_snap):
            reasons.append("invalid_fixed_arm_mixture_costs_mapping")
        else:
            missing_arms = (req_menu | CANONICAL_REQUIRED_FIXED_ARMS) - bf_fmc_keys
            if missing_arms:
                reasons.append(f"incomplete_fixed_comparator_menu(missing={sorted(missing_arms)})")

    # 5. Locked preregistered thresholds & mandatory committed Regime-B margin match
    for lbl, a_ex in (
        ("best_fixed", _ga(bf, "alpha_exact")),
        ("utility", _ga(ut, "alpha_exact")),
        ("H", _ga(hh, "alpha_exact")),
        ("X", _ga(xx, "alpha_exact")),
    ):
        if not _is_intact_fr(a_ex) or a_ex != PREREGISTERED_ALPHA:
            reasons.append(f"non_preregistered_alpha({lbl}={_fmt_exact_safe(a_ex)})")
    ut_margin_ex = _ga(ut, "noninferiority_margin_exact")
    if not _is_intact_fr(ut_margin_ex) or ut_margin_ex > MAX_PREREGISTERED_UTILITY_MARGIN:
        reasons.append(f"relaxed_utility_margin({_fmt_exact_safe(ut_margin_ex)}>0.01)")
    comm_margin_raw = _ga(bundle, "committed_regime_b_margin")
    if comm_margin_raw is None or comm_margin_raw is _MISSING:
        reasons.append("missing_committed_regime_b_margin")
    else:
        comm_m = _try_exact_pos_fr(comm_margin_raw)
        if comm_m is None or comm_m > MAX_PREREGISTERED_UTILITY_MARGIN:
            reasons.append("invalid_committed_regime_b_margin")
        elif not _is_intact_fr(ut_margin_ex) or ut_margin_ex != comm_m:
            reasons.append(
                f"utility_margin_mismatch_vs_committed_regime_b({_fmt_exact_safe(ut_margin_ex)}!={_fmt_exact_safe(comm_m)})"
            )
    hh_min_red = _ga(hh, "min_relative_reduction_exact")
    if not _is_intact_fr(hh_min_red) or hh_min_red < PREREGISTERED_MIN_EFFECT:
        reasons.append(f"relaxed_H_threshold({_fmt_exact_safe(hh_min_red)}<0.05)")
    xx_min_eff = _ga(xx, "min_relative_effect_exact")
    if not _is_intact_fr(xx_min_eff) or xx_min_eff < PREREGISTERED_MIN_EFFECT:
        reasons.append(f"relaxed_X_threshold({_fmt_exact_safe(xx_min_eff)}<0.05)")

    # 6. Provenance of H, X, dev screen manifest, and exact receipt attachment!
    if any(
        _ga(bf, f) is None or _ga(bf, f) is _MISSING
        for f in (
            "prospective_mixture_cost_exact",
            "best_fixed_mixture_cost_exact",
            "fixed_arm_mixture_costs_exact",
            "per_arm_point_ratio_exact",
            "per_arm_simultaneous_ci_exact",
        )
    ):
        reasons.append("best_fixed_missing_exact_mixture_receipts")
    if any(
        _ga(ut, f) is None or _ga(ut, f) is _MISSING
        for f in ("prospective_mean_utility_exact", "reference_mean_utility_exact")
    ):
        reasons.append("utility_missing_exact_mean_receipts")
    if any(
        _ga(hh, f) is None or _ga(hh, f) is _MISSING
        for f in (
            "regret_diff_ci_low_exact",
            "prospective_regret_exact",
            "naive_cell_only_regret_exact",
            "regret_diff_exact",
        )
    ):
        reasons.append("H_missing_exact_regret_or_ci_receipts")
    if any(
        _ga(xx, f) is None or _ga(xx, f) is _MISSING
        for f in (
            "row_side_ci_low_exact",
            "row_side_ci_high_exact",
            "atom_side_ci_low_exact",
            "atom_side_ci_high_exact",
            "row_side_lazy_row_cost_exact",
            "row_side_atomic_cell_cost_exact",
            "atom_side_lazy_row_cost_exact",
            "atom_side_atomic_cell_cost_exact",
        )
    ):
        reasons.append("X_missing_exact_side_cost_or_ci_receipts")
    if _ga(hh, "oracle_derived_from_menu") is not True:
        reasons.append("H_oracle_not_derived_from_locked_menu")
    bf_lmo = _ga(bf, "locked_menu_oracle_min_sha256")
    hh_ocs = _ga(hh, "oracle_costs_sha256")
    if (
        type(bf_lmo) is not str
        or not _SHA256_RE.match(bf_lmo)
        or type(hh_ocs) is not str
        or not _SHA256_RE.match(hh_ocs)
        or bf_lmo != hh_ocs
    ):
        reasons.append("H_oracle_costs_mismatch_locked_menu_minima")
    # Exact cross-component numerical reconciliation between BestFixed (prospective & locked-menu oracle
    # mixture costs) and Hypothesis H (prospective regret = E_w[P_c - O_c]):
    #   - Implied oracle mixture cost E_w[O_c] = E_w[P_c] - E_w[P_c - O_c] MUST be strictly positive;
    #   - By Jensen / min-of-mean vs mean-of-min, E_w[O_c] <= min_a E_w[F_{c,a}] = best_fixed_mixture_cost;
    #   - And E_w[O_c] MUST equal `bf.locked_menu_oracle_mixture_cost_exact` identically!
    bf_p_ex = _ga(bf, "prospective_mixture_cost_exact")
    bf_b_ex = _ga(bf, "best_fixed_mixture_cost_exact")
    bf_om_ex = _ga(bf, "locked_menu_oracle_mixture_cost_exact")
    hh_pr_ex = _ga(hh, "prospective_regret_exact")
    if not _is_intact_fr(bf_om_ex) or bf_om_ex <= Fr(0):
        reasons.append("best_fixed_missing_locked_menu_oracle_mixture_cost_exact")
    if _is_intact_fr(bf_p_ex) and _is_intact_fr(bf_b_ex) and _is_intact_fr(hh_pr_ex):
        implied_oracle_ex = bf_p_ex - hh_pr_ex
        if implied_oracle_ex <= Fr(0):
            reasons.append("H_implied_oracle_mixture_cost_nonpositive")
        elif implied_oracle_ex > bf_b_ex:
            reasons.append("H_implied_oracle_mixture_cost_exceeds_best_fixed")
        elif _is_intact_fr(bf_om_ex) and implied_oracle_ex != bf_om_ex:
            reasons.append("H_implied_oracle_mixture_cost_mismatch_vs_locked_menu")
    xx_pmsha = _ga(xx, "prespecified_manifest_sha256")
    if _ga(xx, "prespecified_signs_committed") is not True or type(xx_pmsha) is not str:
        reasons.append("X_signs_not_precommitted")
    else:
        try:
            exp_x_plan = compute_x_sign_plan_sha256(xx_ev, xx_row_cids, xx_atom_cids)
            if xx_pmsha != exp_x_plan:
                reasons.append("X_sign_plan_hash_mismatch")
        except Exception:
            reasons.append("X_sign_plan_invalid")
    xx_ird = _ga(xx, "intervention_receipts_digest_sha256")
    if type(xx_ev) is str and xx_ev == "same_matrix_intervention" and (
        _ga(xx, "intervention_receipts_verified") is not True
        or type(xx_ird) is not str
        or not _SHA256_RE.match(xx_ird)
    ):
        reasons.append("same_matrix_X_missing_verified_intervention_receipts")
    dev_msha = _ga(bundle, "dev_screen_manifest_sha256")
    if type(dev_msha) is not str or not _SHA256_RE.match(dev_msha):
        reasons.append("missing_or_invalid_dev_screen_manifest_sha256")
    distinct_bf_cids: Optional[set[str]] = set(bf_cids) if _is_str_tuple(bf_cids) else None
    if (
        distinct_bf_cids is None
        or not _is_str_tuple(ut_cids)
        or not _is_str_tuple(hh_cids)
        or not _is_str_tuple(xx_row_cids)
        or not _is_str_tuple(xx_atom_cids)
    ):
        reasons.append("invalid_cohort_ids_in_study_receipts")
    elif (
        len(distinct_bf_cids) != len(bf_cids)
        or len(set(ut_cids)) != len(ut_cids)
        or len(set(hh_cids)) != len(hh_cids)
        or len(set(xx_row_cids)) != len(xx_row_cids)
        or len(set(xx_atom_cids)) != len(xx_atom_cids)
    ):
        reasons.append("duplicate_cohort_ids_in_study_receipts")

    b_integ = _ga(bundle, "integrity_invariance_passed")
    if type(b_integ) is not bool:
        reasons.append("invalid_integrity_invariance_flag")
    b_devsep = _ga(bundle, "dev_separation_and_proxy_passed")
    if type(b_devsep) is not bool:
        reasons.append("invalid_dev_separation_and_proxy_flag")

    conf_eligible = len(reasons) == 0

    def _safe_bool_or_none(val: Any) -> Optional[bool]:
        return val if type(val) is bool else None

    bf_ci_lo_in = _ga(bf, "ci_low_exact")
    bf_ci_hi_in = _ga(bf, "ci_high_exact")
    return _evaluate_decision_precedence_internal(
        L_B=bf_ci_lo_in if _is_intact_fr(bf_ci_lo_in) else None,
        U_B=bf_ci_hi_in if _is_intact_fr(bf_ci_hi_in) else None,
        H_holds=_safe_bool_or_none(_ga(hh, "holds")),
        native_X_holds=_safe_bool_or_none(_ga(xx, "native_X_holds")),
        same_oracle_X_holds=_safe_bool_or_none(_ga(xx, "same_oracle_X_holds")),
        integrity_invariance_passed=_safe_bool_or_none(b_integ),
        regime_b_utility_matched=_safe_bool_or_none(_ga(ut, "passed")),
        dev_separation_and_proxy_passed=_safe_bool_or_none(b_devsep),
        n_independent_cohorts=len(distinct_bf_cids) if distinct_bf_cids is not None else None,
        constructed_only_X=_safe_bool_or_none(_ga(xx, "is_constructed_only")),
        confirmatory_eligible=conf_eligible,
        extra_hold_reasons=reasons,
    )
