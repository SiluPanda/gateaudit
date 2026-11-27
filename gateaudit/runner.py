"""
Critical-path timing instrumentation, post-P1 cache-state tracking, commit-before-audit seed
provenance, same-matrix residency intervention, and AppWorld-compliant sealed blinded runner.

Compliance & scientific guarantees:
  1. True sealed export boundary: validates opaque `cohort_id` aliases (rejecting task/family IDs),
     refuses `export_trajectories=True` on protected splits BEFORE spending compute, enforces
     `blind_release_mode` withholding per-cohort reference diagnostics on protected splits until
     frozen aggregation, rejects record subclasses, and serializes strictly through a hardcoded
     field allowlist (never `dataclasses.asdict()`).
  2. Strict preflight & immediate P1 validation: validates ALL parameters, backend regime
     capabilities, and seed providers BEFORE spending compute; validates every P1 proxy matrix
     immediately against exact `(N, M)` and reuses that immutable matrix across Stage 1 and audit.
  3. Authentic wave accounting & single-domain timing provenance: passes `b_cells` to full-cohort
     execution and validates returned `FullExecutionReceipt` wave sizes; brackets the entire policy
     run in an outer monotonic wall clock (`controller_wall_ms`), keeps simulated vs. measured
     clocks strictly separated (`timing_provenance`), and isolates optional reference evaluation.
  4. Complete pre-audit route commitment & strict seed provenance: binds the complete versioned
     execution manifest (task-manifest hash, parameters, model fingerprint, P1 hash, actions, seeds)
     into `route_commit_sha256` BEFORE drawing fresh OS entropy or calling a strict-`int` provider.
  5. Full-verdict same-matrix causal residency control: applies treatments via public backend
     capabilities (zero private mutation), verifies meaningful warm>cold residency contrast, exact
     P1/outcome digests, ordered batch coordinates AND returned values, and full logical verdicts!
"""
from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
import decimal
from decimal import Decimal
from fractions import Fraction as Fr
import hashlib
import json
import math
import os
import pathlib
import random
import re
import tempfile
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from gateaudit.appworld_pool import PROTECTED_SPLITS, TaskDescriptor, _validate_task_descriptors
from gateaudit.certifier import (
    AuditResult,
    _is_strict_binary,
    _is_strict_int,
    _materialize_binary_matrix,
    _to_strict_unit_fraction,
    exact_winner,
    run_atomic_cell_cpps,
    run_full_cell_polling,
    run_full_row_polling,
    run_row_cpps,
)
from gateaudit.selector import (
    ProspectiveSelectorModel,
    Stage0Decision,
    Stage1Decision,
    full_cohort_wave_sizes,
    select_stage0_pre_proxy,
    select_stage1_post_proxy,
)


VALID_REGIMES: FrozenSet[str] = frozenset({"A_same_oracle_deterministic", "B_deployment_normal"})
VALID_POLICY_ARMS: FrozenSet[str] = frozenset({
    "prospective",
    "fixed_full_no_proxy",
    "fixed_lazy_row",
    "fixed_atomic_cell",
    "fixed_row_poll",
    "fixed_cell_poll",
})
VALID_TIMING_PROVENANCE: FrozenSet[str] = frozenset({"simulated_model", "measured_wall"})
VALID_CACHE_COUNTER_SCOPES: FrozenSet[str] = frozenset({"per_cohort", "per_request", "cumulative"})
VALID_AUDIT_SEED_SOURCES: FrozenSet[str] = frozenset({
    "os_system_random_per_draw",
    "paired_provider",
    "not_applicable",
})

_OPAQUE_COHORT_RE = re.compile(r"\A[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_CANONICAL_RATIONAL_RE = re.compile(r"\A[1-9][0-9]*/[1-9][0-9]*\Z")
MAX_PREREGISTERED_REGIME_B_MARGIN = 0.01


class ProtectedSplitComplianceError(PermissionError):
    """Raised if an operation violates AppWorld protected-split blinding or export restrictions."""


class BackendCapabilityError(RuntimeError):
    """Raised when a backend cannot satisfy the requested regime or intervention contract."""


def _validate_finite_nonneg(val: Any, name: str, *, allow_fraction: bool = True) -> float:
    if allow_fraction:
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
            return f
    else:
        t_val = type(val)
        if t_val is not int and t_val is not float:
            raise ValueError(f"{name} must be strict finite nonnegative int/float, got {val!r}.")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range, got {val!r}.") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite nonnegative number, got {val!r}.")
    return f


def _validate_unit_float(val: Any, name: str, *, allow_fraction: bool = True) -> float:
    if allow_fraction and isinstance(val, Fr):
        if val < 0 or val > Fr(1):
            raise ValueError(f"{name} must lie in [0, 1], got {val!r}.")
        return float(val)
    f = _validate_finite_nonneg(val, name, allow_fraction=allow_fraction)
    if f > 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {val!r}.")
    return f


def _validate_cohort_alias(cohort_id: Any, tasks: Tuple[TaskDescriptor, ...]) -> str:
    if type(cohort_id) is not str or not _OPAQUE_COHORT_RE.match(cohort_id):
        raise ValueError(
            "cohort_id must be an opaque alias matching ^[A-Za-z][A-Za-z0-9_-]{0,63}$ (invalid value redacted)."
        )
    for t in tasks:
        if t.task_id in cohort_id or t.family_id in cohort_id:
            raise ProtectedSplitComplianceError(
                "cohort_id must be an opaque alias and MUST NOT contain task_id or family_id (value redacted)."
            )
    return cohort_id


def _hash_task_manifest(tasks: Tuple[TaskDescriptor, ...]) -> str:
    payload = [[t.split, t.task_id, t.family_id, t.variant_index] for t in tasks]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _hash_binary_matrix(mat: Tuple[Tuple[int, ...], ...]) -> str:
    return hashlib.sha256(json.dumps(mat, separators=(",", ":")).encode("utf-8")).hexdigest()


def _hash_revealed_outcomes(ordered_batches: Sequence[Tuple[Tuple[Tuple[int, int], int], ...]]) -> str:
    payload = [[[i, c, v] for ((i, c), v) in batch] for batch in ordered_batches]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _reconstruct_full_grid_matrix(
    ordered_batches: Sequence[Tuple[Tuple[Tuple[int, int], int], ...]], N: int, M: int
) -> Optional[Tuple[Tuple[int, ...], ...]]:
    """If revealed batches cover ALL N*M cells, return exact (N, M) binary matrix; else None."""
    cell_vals: Dict[Tuple[int, int], int] = {}
    for batch in ordered_batches:
        for (coord, val) in batch:
            cell_vals[coord] = val
    if len(cell_vals) != N * M:
        return None
    return tuple(tuple(cell_vals[(i, c)] for c in range(M)) for i in range(N))


def _reconstruct_full_grid_digest(
    ordered_batches: Sequence[Tuple[Tuple[Tuple[int, int], int], ...]], N: int, M: int
) -> Optional[str]:
    """If revealed batches cover ALL N*M cells, return exact full-matrix SHA-256; else None."""
    full_mat = _reconstruct_full_grid_matrix(ordered_batches, N, M)
    return _hash_binary_matrix(full_mat) if full_mat is not None else None


def compute_intervention_trace_envelope_sha256(
    *,
    backend_trace_digest_sha256: str,
    cell_trace_digests_sha256: Mapping[Tuple[int, int], str],
    outcome_digest_sha256: str,
    ordered_batch_coords: Tuple[Tuple[Tuple[int, int], ...], ...] = (),
    oracle_matrix_commitment_sha256: Optional[str] = None,
) -> str:
    """
    Cryptographic Merkle-envelope binding the backend run-level trace digest, the complete sorted
    per-cell trace digest map, the sealed outcome digest, the exact ordered wave coordinate
    sequence, AND the oracle_matrix_commitment_sha256 into `execution_trace_digest_sha256` so
    editing ANY cell trace digest, wave order, or blinded oracle commitment without recomputing
    the envelope is cryptographically detected!
    """
    cell_rows = [[i, c, cell_trace_digests_sha256[(i, c)]] for (i, c) in sorted(cell_trace_digests_sha256.keys())]
    cell_root = hashlib.sha256(json.dumps(cell_rows, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    coord_rows = [[[i, c] for (i, c) in batch] for batch in ordered_batch_coords]
    coords_root = hashlib.sha256(json.dumps(coord_rows, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    payload = {
        "envelope_version": "gateaudit_intervention_trace_v3",
        "backend_trace_digest_sha256": backend_trace_digest_sha256,
        "cell_traces_root_sha256": cell_root,
        "ordered_batch_coords_root_sha256": coords_root,
        "outcome_digest_sha256": outcome_digest_sha256,
        "oracle_matrix_commitment_sha256": oracle_matrix_commitment_sha256,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


PHASE2_MANIFEST_ALLOWED_KEYS: FrozenSet[str] = frozenset({
    "split",
    "phase1_dev_gate_passed",
    "export_trajectories",
    "dev_screen_manifest_sha256",
    "harness_roster_sha256",
    "selector_model_sha256",
    "manifest_sha256",
})


def _to_exact_fr_strict(val: Any, name: str) -> Fr:
    """Convert strict numeric input (exact int | float | Fraction | Decimal; never bool/subclasses) to exact Fraction."""
    if type(val) is Fr:
        try:
            num = object.__getattribute__(val, "_numerator")
            den = object.__getattribute__(val, "_denominator")
        except AttributeError as exc:
            raise ValueError(f"{name} must be an intact Fraction, got {val!r}.") from exc
        if type(num) is not int or type(den) is not int or den <= 0 or math.gcd(num, den) != 1:
            raise ValueError(f"{name} must be an intact Fraction, got {val!r}.")
        return val
    if type(val) is int:
        return Fr(val)
    if type(val) is Decimal:
        if not val.is_finite():
            raise ValueError(f"{name} must be finite Decimal, got {val!r}.")
        return Fr(val)
    if type(val) is float:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite float, got {val!r}.")
        return Fr(str(val))
    raise ValueError(f"{name} must be finite numeric (int/float/Fraction/Decimal), got {val!r}.")


@dataclass(frozen=True)
class Phase2ReleaseAuthorization:
    """
    Cryptographically self-verifying Phase-2 release authorization required before executing on
    protected `test_normal`. Enforces the exact same closed 7-key schema as `scripts/launch_h100_pilot.sh`,
    binding `manifest_sha256` directly to `dev_screen_manifest_sha256`, `harness_roster_sha256`, and
    mandatory `selector_model_sha256` (exact match verified at preflight!).
    """
    approved_split: str
    phase1_dev_gate_passed: bool
    export_trajectories: bool
    dev_screen_manifest_sha256: str
    harness_roster_sha256: str
    manifest_sha256: str
    selector_model_sha256: str

    @staticmethod
    def compute_manifest_sha256(
        *,
        approved_split: str,
        phase1_dev_gate_passed: bool,
        export_trajectories: bool,
        dev_screen_manifest_sha256: str,
        harness_roster_sha256: str,
        selector_model_sha256: str,
    ) -> str:
        body: Dict[str, Any] = {
            "split": approved_split,
            "phase1_dev_gate_passed": phase1_dev_gate_passed,
            "export_trajectories": export_trajectories,
            "dev_screen_manifest_sha256": dev_screen_manifest_sha256,
            "harness_roster_sha256": harness_roster_sha256,
            "selector_model_sha256": selector_model_sha256,
        }
        return hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "split": self.approved_split,
            "phase1_dev_gate_passed": self.phase1_dev_gate_passed,
            "export_trajectories": self.export_trajectories,
            "dev_screen_manifest_sha256": self.dev_screen_manifest_sha256,
            "harness_roster_sha256": self.harness_roster_sha256,
            "selector_model_sha256": self.selector_model_sha256,
            "manifest_sha256": self.manifest_sha256,
        }

    @classmethod
    def create_verified(
        cls,
        *,
        dev_screen_manifest_sha256: str,
        harness_roster_sha256: str,
        selector_model_sha256: str,
        approved_split: str = "test_normal",
        phase1_dev_gate_passed: bool = True,
        export_trajectories: bool = False,
    ) -> "Phase2ReleaseAuthorization":
        digest = cls.compute_manifest_sha256(
            approved_split=approved_split,
            phase1_dev_gate_passed=phase1_dev_gate_passed,
            export_trajectories=export_trajectories,
            dev_screen_manifest_sha256=dev_screen_manifest_sha256,
            harness_roster_sha256=harness_roster_sha256,
            selector_model_sha256=selector_model_sha256,
        )
        return cls(
            approved_split=approved_split,
            phase1_dev_gate_passed=phase1_dev_gate_passed,
            export_trajectories=export_trajectories,
            dev_screen_manifest_sha256=dev_screen_manifest_sha256,
            harness_roster_sha256=harness_roster_sha256,
            selector_model_sha256=selector_model_sha256,
            manifest_sha256=digest,
        )

    @classmethod
    def from_manifest_json(cls, path: pathlib.Path | str) -> "Phase2ReleaseAuthorization":
        def _reject_const(c: str) -> None:
            raise ProtectedSplitComplianceError(f"Non-standard JSON constant {c!r} forbidden in Phase-2 manifest.")

        def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise ProtectedSplitComplianceError(f"Duplicate key {k!r} in Phase-2 manifest.")
                out[k] = v
            return out

        raw = json.loads(
            pathlib.Path(path).read_text(encoding="utf-8"),
            parse_constant=_reject_const,
            object_pairs_hook=_reject_dups,
        )
        if not isinstance(raw, dict):
            raise ProtectedSplitComplianceError("Phase-2 manifest must be a JSON object.")
        extra_keys = set(raw.keys()) - PHASE2_MANIFEST_ALLOWED_KEYS
        missing_keys = PHASE2_MANIFEST_ALLOWED_KEYS - set(raw.keys())
        if extra_keys or missing_keys:
            raise ProtectedSplitComplianceError(
                f"Phase-2 manifest schema mismatch (extra={sorted(extra_keys)}, missing={sorted(missing_keys)})."
            )
        return cls(
            approved_split=raw["split"],
            phase1_dev_gate_passed=raw["phase1_dev_gate_passed"],
            export_trajectories=raw["export_trajectories"],
            dev_screen_manifest_sha256=raw["dev_screen_manifest_sha256"],
            harness_roster_sha256=raw["harness_roster_sha256"],
            selector_model_sha256=raw["selector_model_sha256"],
            manifest_sha256=raw["manifest_sha256"],
        )

    def __post_init__(self) -> None:
        if type(self) is not Phase2ReleaseAuthorization:
            raise TypeError("Phase2ReleaseAuthorization subclasses are not permitted.")
        if self.approved_split != "test_normal":
            raise ProtectedSplitComplianceError(
                "Phase2ReleaseAuthorization only permits 'test_normal' (invalid split redacted)."
            )
        if self.phase1_dev_gate_passed is not True:
            raise ProtectedSplitComplianceError("Phase2ReleaseAuthorization requires phase1_dev_gate_passed=True.")
        if self.export_trajectories is not False:
            raise ProtectedSplitComplianceError("Phase2ReleaseAuthorization requires export_trajectories=False.")
        for fname in (
            "dev_screen_manifest_sha256",
            "harness_roster_sha256",
            "selector_model_sha256",
            "manifest_sha256",
        ):
            val = getattr(self, fname)
            if type(val) is not str or not _SHA256_RE.match(val):
                raise ProtectedSplitComplianceError(f"Phase2ReleaseAuthorization requires a valid 64-hex {fname}.")
        expected = Phase2ReleaseAuthorization.compute_manifest_sha256(
            approved_split=self.approved_split,
            phase1_dev_gate_passed=self.phase1_dev_gate_passed,
            export_trajectories=self.export_trajectories,
            dev_screen_manifest_sha256=self.dev_screen_manifest_sha256,
            harness_roster_sha256=self.harness_roster_sha256,
            selector_model_sha256=self.selector_model_sha256,
        )
        if self.manifest_sha256 != expected:
            raise ProtectedSplitComplianceError(
                f"Phase2ReleaseAuthorization manifest_sha256 mismatch: got {self.manifest_sha256}, expected {expected}."
            )


@dataclass(frozen=True)
class RegimeBConfig:
    """Explicit preregistered deployment contract required for Regime B (`B_deployment_normal`)."""
    utility_noninferiority_margin: Any = Fr(1, 100)
    min_repetitions_per_cohort: int = 1
    serving_engine_manifest_sha256: str = ""

    def __post_init__(self) -> None:
        m_fr = _to_exact_fr_strict(self.utility_noninferiority_margin, "utility_noninferiority_margin")
        max_m_fr = Fr(1, 100)
        if m_fr <= 0 or m_fr > max_m_fr:
            raise ValueError(
                f"utility_noninferiority_margin must lie in (0, {MAX_PREREGISTERED_REGIME_B_MARGIN}] "
                f"per preregistered §4.5, got {self.utility_noninferiority_margin!r}."
            )
        # Preserve EXACT rational margin (zero float64 rounding of 0.01 - 1e-40 -> 0.01 or 1e-400 -> 0.0!)
        object.__setattr__(self, "utility_noninferiority_margin", m_fr)
        if not _is_strict_int(self.min_repetitions_per_cohort) or self.min_repetitions_per_cohort < 1:
            raise ValueError("min_repetitions_per_cohort must be positive strict int.")
        if type(self.serving_engine_manifest_sha256) is not str or not _SHA256_RE.match(self.serving_engine_manifest_sha256):
            raise ValueError("RegimeBConfig requires a valid 64-hex SHA-256 serving_engine_manifest_sha256.")


def _revalidate_exact_dataclass(obj: Any, expected_cls: type) -> None:
    """
    Safely re-validate an exact dataclass instance at consumer boundaries without allowing
    post-construction missing fields, non-exact `__dict__`, or instance-dict `__post_init__` shadowing!
    """
    if type(obj) is not expected_cls:
        raise TypeError(f"Expected exact {expected_cls.__name__}, got {type(obj).__name__}.")
    obj_d = object.__getattribute__(obj, "__dict__")
    exp_fnames = tuple(f.name for f in dataclass_fields(expected_cls))
    if (
        type(obj_d) is not dict
        or not all(type(k) is str for k in dict.keys(obj_d))
        or (expected_cls is not SealedCohortRecord and len(obj_d) != len(exp_fnames))
        or dict.__contains__(obj_d, "__post_init__")
        or any(not dict.__contains__(obj_d, fn) for fn in exp_fnames)
    ):
        raise ValueError(
            f"Damaged or shadowed {expected_cls.__name__} field store (missing attributes, __post_init__ shadow, or non-exact __dict__)."
        )
    expected_cls.__post_init__(obj)


@dataclass(frozen=True)
class CacheResidencySnapshot:
    phase: str  # "pre_p1" | "post_p1" | "post_exec"
    estimated_task_residency: float  # [0, 1] (canonicalized to float for lossless JSON round-trip!)
    global_prefix_hit_tokens: int
    task_specific_hit_tokens: int
    task_specific_miss_tokens: int
    cache_counter_scope: str = "per_cohort"  # "per_cohort" | "per_request" | "cumulative"

    def __post_init__(self) -> None:
        if type(self) is not CacheResidencySnapshot:
            raise TypeError("CacheResidencySnapshot subclasses are not permitted.")
        if self.phase not in ("pre_p1", "post_p1", "post_exec"):
            raise ValueError(f"Unknown cache snapshot phase {self.phase!r}.")
        f_res = _validate_unit_float(self.estimated_task_residency, "estimated_task_residency", allow_fraction=False)
        object.__setattr__(self, "estimated_task_residency", float(f_res))
        for fn in ("global_prefix_hit_tokens", "task_specific_hit_tokens", "task_specific_miss_tokens"):
            v = getattr(self, fn)
            if not _is_strict_int(v) or v < 0:
                raise ValueError(f"{fn} must be nonnegative strict int, got {v!r}.")
        if self.cache_counter_scope not in VALID_CACHE_COUNTER_SCOPES:
            raise ValueError(f"Invalid cache_counter_scope {self.cache_counter_scope!r}.")


@dataclass(frozen=True)
class FullExecutionReceipt:
    """Authenticated receipt returned by a backend's full-cohort execution."""
    winner: int
    wave_sizes: Tuple[int, ...]
    paid_tasks: int
    reported_elapsed_ms: float
    post_exec_cache: CacheResidencySnapshot
    outcome_digest_sha256: str
    full_census_verified: bool
    outcome_matrix: Optional[Tuple[Tuple[int, ...], ...]] = None

    def __post_init__(self) -> None:
        if not _is_strict_int(self.winner) or self.winner < 0:
            raise ValueError(f"winner must be nonnegative strict int, got {self.winner!r}.")
        if isinstance(self.wave_sizes, (str, bytes)) or not isinstance(self.wave_sizes, tuple) or not self.wave_sizes:
            raise ValueError("wave_sizes must be a non-empty tuple of positive strict ints.")
        if any(not _is_strict_int(sz) or sz < 1 for sz in self.wave_sizes):
            raise ValueError(f"wave_sizes must contain positive strict ints, got {self.wave_sizes!r}.")
        if not _is_strict_int(self.paid_tasks) or self.paid_tasks < 1:
            raise ValueError(f"paid_tasks must be positive strict int, got {self.paid_tasks!r}.")
        _validate_finite_nonneg(self.reported_elapsed_ms, "reported_elapsed_ms", allow_fraction=False)
        if type(self.post_exec_cache) is not CacheResidencySnapshot or self.post_exec_cache.phase != "post_exec":
            raise ValueError("post_exec_cache must be CacheResidencySnapshot with phase='post_exec'.")
        _revalidate_exact_dataclass(self.post_exec_cache, CacheResidencySnapshot)
        if type(self.outcome_digest_sha256) is not str or not _SHA256_RE.match(self.outcome_digest_sha256):
            raise ValueError("outcome_digest_sha256 must be a strict 64-hex SHA-256 digest.")
        if type(self.full_census_verified) is not bool:
            raise ValueError("full_census_verified must be strict bool.")
        if self.outcome_matrix is not None:
            mat = _materialize_binary_matrix(self.outcome_matrix, "FullExecutionReceipt.outcome_matrix")
            if len(mat) != self.paid_tasks:
                raise ValueError(
                    f"FullExecutionReceipt.outcome_matrix row count ({len(mat)}) != paid_tasks ({self.paid_tasks})."
                )
            if _hash_binary_matrix(mat) != self.outcome_digest_sha256:
                raise ValueError(
                    "FullExecutionReceipt.outcome_matrix digest disagrees with outcome_digest_sha256."
                )
            object.__setattr__(self, "outcome_matrix", mat)


@dataclass(frozen=True)
class CommittedRouteRecord:
    """Complete immutable execution manifest committed & hashed strictly BEFORE audit seed generation."""
    manifest_version: str
    cohort_id: str
    split: str
    ordered_task_manifest_sha256: str
    harness_roster_sha256: str
    n_tasks: int
    n_candidates: int
    tie_ranks: Tuple[int, ...]
    regime: str
    regime_b_manifest_sha256: Optional[str]
    policy_arm: str
    delta_rational: str
    eta_rational: str
    b_cells: int
    use_family_blocks: bool
    n_stage0_outer: int
    n_stage0_inner_select: int
    n_stage0_inner_eval: int
    n_stage1_mc: int
    predicted_post_p1_residency: Optional[float]
    pre_p1_residency: float
    post_p1_residency: Optional[float]
    p1_matrix_sha256: Optional[str]
    p1_wave1_positive_units: Optional[int]
    p1_cheap_winner: Optional[int]
    p1_cpps_max_rival_pos_units: Optional[int]
    p1_lazy_row_w2_excess: Optional[int]
    stage0_action: str
    final_action: str
    selector_seed_stage0: int
    selector_seed_stage1: Optional[int]
    model_fingerprint_sha256: str
    backend_revision: str
    timing_provenance: str
    route_commit_sha256: str


@dataclass(frozen=True)
class SealedCohortRecord:
    """
    AppWorld-compliant aggregate cohort record: contains ZERO plaintext task trajectories,
    ZERO task-level pass/fail rows, and ZERO raw prompts — ONLY validated aggregate counts,
    hashes, self-verifiable route-manifest commitments, seed manifests, single-domain timing
    provenance, and (when permitted) cohort utility.
    """
    cohort_id: str
    split: str
    is_protected_test: bool
    regime: str
    regime_b_manifest_sha256: Optional[str]
    policy_arm: str
    stage0_action: str
    final_action: str
    n_tasks: int
    n_families: int
    n_candidates: int
    tie_ranks: Tuple[int, ...]
    delta_rational: str
    eta_rational: str
    b_cells: int
    use_family_blocks: bool
    n_stage0_outer: int
    n_stage0_inner_select: int
    n_stage0_inner_eval: int
    n_stage1_mc: int
    ordered_task_manifest_sha256: str
    harness_roster_sha256: str
    model_fingerprint_sha256: str
    p1_matrix_sha256: Optional[str]
    outcome_digest_sha256: str
    route_commit_sha256: str
    selector_seed_stage0: int
    selector_seed_stage1: Optional[int]
    audit_seed: Optional[int]
    audit_seed_source: str  # "os_urandom" | "paired_provider" | "not_applicable"
    winner: int
    winner_cohort_tgc: Optional[float]  # Withheld (None) on blinded protected runs
    oracle_correct_vs_cohort_winner: Optional[bool]  # Withheld (None) on blinded protected runs
    paid_cells: int
    paid_tasks: int
    paid_waves: int
    max_executed_batch: int
    early_certificate: bool
    used_completion: bool
    globally_determined: bool
    determined_among_survivors: bool
    used_statistical_elimination: bool
    predicted_post_p1_residency: Optional[float]
    # Strictly separated timing provenance (NEVER mixing simulated ms with host CPU ms!)
    timing_provenance: str  # "simulated_model" | "measured_wall"
    backend_revision: str
    stage0_wall_ms: float
    stage1_wall_ms: float
    p1_reported_ms: float
    execution_reported_ms: float
    controller_wall_ms: float  # True outer monotonic bracket covering full policy execution
    reference_eval_wall_ms: Optional[float]  # Measured separately AFTER policy completion if evaluated
    total_critical_path_ms: float  # Single-domain primary endpoint: controller_wall_ms (measured) or p1+exec (simulated)
    pre_p1_cache: CacheResidencySnapshot
    post_p1_cache: Optional[CacheResidencySnapshot]
    post_exec_cache: CacheResidencySnapshot
    p1_wave1_positive_units: Optional[int] = None
    p1_cheap_winner: Optional[int] = None
    p1_cpps_max_rival_pos_units: Optional[int] = None
    p1_lazy_row_w2_excess: Optional[int] = None

    def __post_init__(self) -> None:
        if type(self) is not SealedCohortRecord:
            raise TypeError("SealedCohortRecord subclasses are not permitted.")
        if type(self.cohort_id) is not str or not _OPAQUE_COHORT_RE.match(self.cohort_id):
            raise ValueError(f"Invalid opaque cohort_id {self.cohort_id!r}.")
        if type(self.split) is not str or self.split not in ("train", "dev", "test_normal"):
            raise ValueError(
                f"Invalid or deferred split {self.split!r}; executable splits are 'train', 'dev', 'test_normal'."
            )
        if type(self.is_protected_test) is not bool:
            raise ValueError("is_protected_test must be strict bool.")
        expected_prot = self.split in PROTECTED_SPLITS
        if self.is_protected_test != expected_prot:
            raise ValueError(
                f"is_protected_test={self.is_protected_test} conflicts with split={self.split!r} "
                f"(expected {expected_prot})."
            )
        if self.regime not in VALID_REGIMES:
            raise ValueError(f"Invalid regime {self.regime!r}.")
        if self.regime_b_manifest_sha256 is not None and (
            type(self.regime_b_manifest_sha256) is not str or not _SHA256_RE.match(self.regime_b_manifest_sha256)
        ):
            raise ValueError("regime_b_manifest_sha256 must be None or 64-hex sha256 str.")
        if self.regime == "B_deployment_normal" and self.regime_b_manifest_sha256 is None:
            raise ValueError("Regime B SealedCohortRecord requires non-None 64-hex regime_b_manifest_sha256.")
        if self.regime == "A_same_oracle_deterministic" and self.regime_b_manifest_sha256 is not None:
            raise ValueError("Regime A SealedCohortRecord cannot carry a regime_b_manifest_sha256.")
        if self.policy_arm not in VALID_POLICY_ARMS:
            raise ValueError(f"Invalid policy_arm {self.policy_arm!r}.")
        for sname in (
            "stage0_action", "final_action", "delta_rational", "eta_rational",
            "model_fingerprint_sha256", "backend_revision",
        ):
            v = getattr(self, sname)
            if type(v) is not str or not v:
                raise ValueError(f"{sname} must be non-empty strict str.")
        for rname in ("delta_rational", "eta_rational"):
            rv = getattr(self, rname)
            if not _CANONICAL_RATIONAL_RE.match(rv):
                raise ValueError(f"{rname} must be canonical reduced positive rational 'p/q' in (0, 1), got {rv!r}.")
            r_num_s, r_den_s = rv.split("/")
            r_num, r_den = int(r_num_s), int(r_den_s)
            if not (0 < r_num < r_den) or math.gcd(r_num, r_den) != 1:
                raise ValueError(f"{rname} must be canonical reduced rational strictly in (0, 1), got {rv!r}.")
        if self.policy_arm == "prospective":
            if not _SHA256_RE.match(self.model_fingerprint_sha256):
                raise ValueError(
                    f"Prospective SealedCohortRecord requires 64-hex model_fingerprint_sha256, "
                    f"got {self.model_fingerprint_sha256!r}."
                )
            if self.predicted_post_p1_residency is None:
                raise ValueError("Prospective SealedCohortRecord requires non-None predicted_post_p1_residency.")
            if self.stage0_action == "full_forked_no_proxy":
                if (
                    self.final_action != "full_forked_no_proxy"
                    or self.post_p1_cache is not None
                    or self.p1_matrix_sha256 is not None
                    or self.selector_seed_stage1 is not None
                ):
                    raise ValueError(
                        "Contradictory prospective Stage-0 full_forked_no_proxy SealedCohortRecord route/cache metadata."
                    )
            elif self.stage0_action == "acquire_p1_proxy":
                if (
                    self.final_action not in ("lazy_row", "atomic_cell", "complete_full")
                    or self.post_p1_cache is None
                    or self.p1_matrix_sha256 is None
                    or self.selector_seed_stage1 is None
                ):
                    raise ValueError(
                        "Contradictory prospective Stage-0 acquire_p1_proxy SealedCohortRecord route/cache metadata."
                    )
            else:
                raise ValueError(
                    f"Invalid stage0_action={self.stage0_action!r} for policy_arm='prospective'."
                )
        else:
            if (
                self.model_fingerprint_sha256 != "fixed_arm_no_model"
                and not _SHA256_RE.match(self.model_fingerprint_sha256)
            ):
                raise ValueError(
                    f"Fixed-arm model_fingerprint_sha256 must be 'fixed_arm_no_model' or 64-hex SHA-256, "
                    f"got {self.model_fingerprint_sha256!r}."
                )
            if self.stage0_action != "bypassed" or self.selector_seed_stage1 is not None or self.predicted_post_p1_residency is not None:
                raise ValueError(
                    f"Fixed-arm SealedCohortRecord ({self.policy_arm!r}) must have stage0_action='bypassed', "
                    f"selector_seed_stage1=None, predicted_post_p1_residency=None."
                )
            expected_fixed_route = {
                "fixed_lazy_row": ("lazy_row", True),
                "fixed_atomic_cell": ("atomic_cell", True),
                "fixed_full_no_proxy": ("full_forked_no_proxy", False),
                "fixed_row_poll": ("row_poll", False),
                "fixed_cell_poll": ("cell_poll", False),
            }
            exp_action, exp_has_p1 = expected_fixed_route[self.policy_arm]
            if (
                self.final_action != exp_action
                or (self.post_p1_cache is not None) != exp_has_p1
                or (self.p1_matrix_sha256 is not None) != exp_has_p1
            ):
                raise ValueError(
                    f"Contradictory fixed-arm SealedCohortRecord route/P1 state for policy_arm={self.policy_arm!r}: "
                    f"final_action={self.final_action!r} (expected {exp_action!r}), "
                    f"has_post_p1={self.post_p1_cache is not None}, has_p1_hash={self.p1_matrix_sha256 is not None}."
                )
        for hname in (
            "ordered_task_manifest_sha256",
            "harness_roster_sha256",
            "outcome_digest_sha256",
            "route_commit_sha256",
        ):
            hv = getattr(self, hname)
            if type(hv) is not str or not _SHA256_RE.match(hv):
                raise ValueError(f"{hname} must be a strict 64-hex SHA-256 digest.")
        if self.p1_matrix_sha256 is not None and (
            type(self.p1_matrix_sha256) is not str or not _SHA256_RE.match(self.p1_matrix_sha256)
        ):
            raise ValueError("p1_matrix_sha256 must be None or a strict 64-hex SHA-256 digest.")
        if self.audit_seed_source not in VALID_AUDIT_SEED_SOURCES:
            raise ValueError(f"Invalid audit_seed_source {self.audit_seed_source!r}.")
        if self.timing_provenance not in VALID_TIMING_PROVENANCE:
            raise ValueError(f"Invalid timing_provenance {self.timing_provenance!r}.")
        for iname in (
            "n_tasks", "n_families", "n_candidates", "b_cells",
            "n_stage0_outer", "n_stage0_inner_select", "n_stage0_inner_eval", "n_stage1_mc",
            "paid_cells", "paid_tasks", "paid_waves", "max_executed_batch",
        ):
            v = getattr(self, iname)
            if not _is_strict_int(v) or v < 0:
                raise ValueError(f"{iname} must be nonnegative strict int, got {v!r}.")
        if self.n_candidates < 2:
            raise ValueError(f"n_candidates must be >= 2, got {self.n_candidates!r}.")
        for pos_name in ("n_stage0_outer", "n_stage0_inner_select", "n_stage0_inner_eval", "n_stage1_mc"):
            if getattr(self, pos_name) < 1:
                raise ValueError(f"{pos_name} must be >= 1, got {getattr(self, pos_name)!r}.")
        min_b_rec = self.n_candidates if self.policy_arm in ("prospective", "fixed_lazy_row", "fixed_row_poll") else 1
        if self.b_cells < min_b_rec:
            raise ValueError(
                f"b_cells={self.b_cells} < minimum {min_b_rec} required for policy_arm={self.policy_arm!r}."
            )
        if self.n_tasks < 3 or self.n_families < 1 or self.n_tasks != 3 * self.n_families:
            raise ValueError(
                f"Contradictory SealedCohortRecord cohort dimensions: n_tasks={self.n_tasks} must equal "
                f"3 * n_families (got n_families={self.n_families}; cohorts consist of intact 3-variant AppWorld families)."
            )
        if type(self.tie_ranks) is not tuple or len(self.tie_ranks) != self.n_candidates or set(self.tie_ranks) != set(range(self.n_candidates)) or any(not _is_strict_int(x) for x in self.tie_ranks):
            raise ValueError("tie_ranks must be a tuple permutation of 0..n_candidates-1.")
        if not _is_strict_int(self.winner) or not (0 <= self.winner < self.n_candidates):
            raise ValueError(f"winner {self.winner!r} out of range 0..{self.n_candidates - 1}.")
        if not _is_strict_int(self.selector_seed_stage0):
            raise ValueError("selector_seed_stage0 must be strict int.")
        if self.selector_seed_stage1 is not None and not _is_strict_int(self.selector_seed_stage1):
            raise ValueError("selector_seed_stage1 must be None or strict int.")
        if self.audit_seed is not None and (not _is_strict_int(self.audit_seed) or self.audit_seed < 0):
            raise ValueError("audit_seed must be None or nonnegative strict int.")
        ref_present = (
            self.winner_cohort_tgc is not None,
            self.oracle_correct_vs_cohort_winner is not None,
            self.reference_eval_wall_ms is not None,
        )
        if any(ref_present) and not all(ref_present):
            raise ValueError(
                "Contradictory SealedCohortRecord reference fields: winner_cohort_tgc, "
                "oracle_correct_vs_cohort_winner, and reference_eval_wall_ms must be all-present or all-None."
            )
        tgc_f: Optional[float] = None
        k_tgc_ref: Optional[int] = None
        if self.winner_cohort_tgc is not None:
            tgc_f = _validate_unit_float(self.winner_cohort_tgc, "winner_cohort_tgc", allow_fraction=False)
            if self.regime == "A_same_oracle_deterministic":
                k_est = round(Fr(tgc_f) * self.n_tasks)
                matched_k: Optional[int] = None
                for kc in (k_est - 1, k_est, k_est + 1):
                    if 0 <= kc <= self.n_tasks:
                        try:
                            if (kc / self.n_tasks) == tgc_f:
                                matched_k = kc
                                break
                        except OverflowError as exc:
                            raise ValueError(
                                f"Overflow verifying Regime-A TGC grid for n_tasks={self.n_tasks!r}."
                            ) from exc
                if matched_k is None:
                    raise ValueError(
                        f"Impossible Regime-A winner_cohort_tgc={tgc_f!r} for n_tasks={self.n_tasks}: "
                        f"mean of {self.n_tasks} binary task outcomes must equal exact k/{self.n_tasks}."
                    )
                k_tgc_ref = matched_k
        if self.oracle_correct_vs_cohort_winner is not None and type(self.oracle_correct_vs_cohort_winner) is not bool:
            raise ValueError("oracle_correct_vs_cohort_winner must be None or strict bool.")
        if tgc_f is not None:
            # Universal [0, 1] TGC + tie-rank consistency:
            # - A candidate achieving perfect TGC=1.0 with best tie priority (tie_rank==0) CANNOT lose.
            # - A candidate achieving zero TGC=0.0 without best tie priority (tie_rank>0) CANNOT win.
            if tgc_f == 1.0 and self.tie_ranks[self.winner] == 0 and self.oracle_correct_vs_cohort_winner is False:
                raise ValueError(
                    f"Contradictory SealedCohortRecord reference evaluation: winner={self.winner} holds best tie priority "
                    f"(tie_rank=0) with perfect winner_cohort_tgc=1.0, yet oracle_correct_vs_cohort_winner=False."
                )
            if tgc_f == 0.0 and self.tie_ranks[self.winner] > 0 and self.oracle_correct_vs_cohort_winner is True:
                raise ValueError(
                    f"Contradictory SealedCohortRecord reference evaluation: winner={self.winner} has winner_cohort_tgc=0.0 "
                    f"with inferior tie priority (tie_rank={self.tie_ranks[self.winner]} > 0), yet "
                    f"oracle_correct_vs_cohort_winner=True."
                )
        if self.reference_eval_wall_ms is not None:
            _validate_finite_nonneg(self.reference_eval_wall_ms, "reference_eval_wall_ms", allow_fraction=False)
        for bname in (
            "use_family_blocks",
            "early_certificate",
            "used_completion",
            "globally_determined",
            "determined_among_survivors",
            "used_statistical_elimination",
        ):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be strict bool.")
        if self.paid_cells == 0:
            raise ValueError(
                f"Impossible zero-cell SealedCohortRecord: a completed cohort audit (n_tasks={self.n_tasks}, "
                f"n_candidates={self.n_candidates}) cannot terminate with paid_cells=0."
            )
        if self.early_certificate and self.used_completion:
            raise ValueError(
                "Contradictory SealedCohortRecord: early_certificate=True and used_completion=True are mutually exclusive."
            )
        if self.globally_determined:
            if (
                not self.determined_among_survivors
                or self.early_certificate
                or self.used_statistical_elimination
                or self.oracle_correct_vs_cohort_winner is False
            ):
                raise ValueError(
                    "Contradictory SealedCohortRecord: globally_determined=True requires "
                    "determined_among_survivors=True, early_certificate=False, "
                    "used_statistical_elimination=False, and oracle_correct_vs_cohort_winner != False."
                )
            # Exact deterministic global winner certificate feasibility bounds over M >= 2 arms:
            # For every rival c != winner, w_win + l_c >= N + I(tie_ranks[c] < tie_ranks[winner]),
            # with w_win <= w_cap (<= paid_tasks, and <= k_tgc_ref under Regime A), l_c <= paid_tasks,
            # and w_win + sum_{c!=winner} l_c <= paid_cells.
            # 1) Pairwise task floor: w_cap + paid_tasks >= N + I(r_win > 0) (hence 2*paid_tasks >= N + I(r_win > 0)).
            # 2) Summed cell floor:   paid_cells >= (M - 1)*N + r_win - (M - 2)*w_cap.
            r_win = self.tie_ranks[self.winner]
            w_cap = self.paid_tasks if k_tgc_ref is None else min(self.paid_tasks, k_tgc_ref)
            min_pair_sum = self.n_tasks + (1 if r_win > 0 else 0)
            if w_cap + self.paid_tasks < min_pair_sum:
                raise ValueError(
                    f"Impossible deterministic global certificate: globally_determined=True on "
                    f"n_tasks={self.n_tasks}, M={self.n_candidates}, winner_tie_rank={r_win}, "
                    f"paid_tasks={self.paid_tasks}, w_cap={w_cap} cannot satisfy w_win + l_c >= {min_pair_sum}."
                )
            min_det_cells = (self.n_candidates - 1) * self.n_tasks + r_win - (self.n_candidates - 2) * w_cap
            if self.paid_cells < min_det_cells:
                raise ValueError(
                    f"Impossible deterministic global certificate: globally_determined=True on "
                    f"n_tasks={self.n_tasks}, M={self.n_candidates}, winner_tie_rank={r_win}, "
                    f"paid_tasks={self.paid_tasks} requires paid_cells >= {min_det_cells}, got {self.paid_cells}."
                )
        elif self.determined_among_survivors:
            # For M == 2, `_ScoreBounds.exact_winner_among` requires >= 2 survivors = ALL candidates,
            # so any deterministic survivor winner IS globally determined!
            if self.n_candidates == 2:
                raise ValueError(
                    "Contradictory SealedCohortRecord: with M=2 candidates, determined_among_survivors=True "
                    "implies globally_determined=True (got globally_determined=False)."
                )
            # `_ScoreBounds.exact_winner_among` requires >= 2 survivors, so winner deterministically
            # dominates at least one distinct rival `a != winner`: w_win + l_a >= N + I(tie_ranks[a] < r_win).
            # Across all rivals, the tightest minimum threshold is N (if r_win < M - 1) or N + 1 (if r_win == M - 1).
            r_win_s = self.tie_ranks[self.winner]
            w_cap_s = self.paid_tasks if k_tgc_ref is None else min(self.paid_tasks, k_tgc_ref)
            min_surv_pair = self.n_tasks + (1 if r_win_s == self.n_candidates - 1 else 0)
            if w_cap_s + self.paid_tasks < min_surv_pair or self.paid_cells < min_surv_pair:
                raise ValueError(
                    f"Impossible survivor deterministic certificate: determined_among_survivors=True on "
                    f"n_tasks={self.n_tasks}, M={self.n_candidates}, winner_tie_rank={r_win_s}, "
                    f"paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, w_cap={w_cap_s} "
                    f"cannot satisfy w_win + l_a >= {min_surv_pair}."
                )
        if self.used_completion:
            # Every exit of `_chunked_survivor_completion` with `did_complete=True` makes ZERO fresh
            # statistical latches; it terminates ONLY after at least one deterministic pairwise dominance
            # `c > a` (`w_c + l_a >= N`, hence `2 * paid_tasks >= N` and `paid_cells >= N`)!
            # Moreover, for M == 2 any pairwise dominance immediately establishes `globally_determined=True`.
            if self.n_candidates == 2 and not self.globally_determined:
                raise ValueError(
                    "Contradictory SealedCohortRecord: with M=2 candidates, used_completion=True "
                    "requires globally_determined=True and determined_among_survivors=True."
                )
            if 2 * self.paid_tasks < self.n_tasks or self.paid_cells < self.n_tasks:
                raise ValueError(
                    f"Impossible completion certificate: used_completion=True on n_tasks={self.n_tasks}, "
                    f"M={self.n_candidates} requires at least one deterministic pairwise dominance "
                    f"(paid_cells >= {self.n_tasks} and 2*paid_tasks >= {self.n_tasks}), "
                    f"got paid_cells={self.paid_cells}, paid_tasks={self.paid_tasks}."
                )
        is_full_action = self.final_action in ("full_forked_no_proxy", "complete_full")
        is_full_grid = self.paid_cells == self.n_tasks * self.n_candidates
        if is_full_action:
            if (
                not is_full_grid
                or self.paid_tasks != self.n_tasks
                or not self.globally_determined
                or not self.determined_among_survivors
                or self.early_certificate
                or self.used_completion
                or self.used_statistical_elimination
                or self.oracle_correct_vs_cohort_winner is False
            ):
                raise ValueError(
                    f"Contradictory full-census SealedCohortRecord for final_action={self.final_action!r}: "
                    f"paid_cells={self.paid_cells}/{self.n_tasks * self.n_candidates}, "
                    f"globally_determined={self.globally_determined}, "
                    f"oracle_correct={self.oracle_correct_vs_cohort_winner}."
                )
        elif is_full_grid:
            if (
                self.paid_tasks != self.n_tasks
                or not self.globally_determined
                or self.oracle_correct_vs_cohort_winner is False
            ):
                raise ValueError(
                    "Contradictory full-grid SealedCohortRecord: all N*M cells purchased requires "
                    "paid_tasks==n_tasks, globally_determined=True, and oracle_correct_vs_cohort_winner != False."
                )
        if self.early_certificate:
            if self.determined_among_survivors or not self.used_statistical_elimination:
                raise ValueError(
                    "Contradictory SealedCohortRecord: early_certificate=True requires "
                    "determined_among_survivors=False and used_statistical_elimination=True."
                )
        if (
            self.regime == "A_same_oracle_deterministic"
            and not self.used_statistical_elimination
            and self.oracle_correct_vs_cohort_winner is False
        ):
            raise ValueError(
                "Contradictory SealedCohortRecord: deterministic stopping under Regime A "
                "(used_statistical_elimination=False) cannot coexist with oracle_correct_vs_cohort_winner=False."
            )
        if is_full_action:
            if self.audit_seed_source != "not_applicable" or self.audit_seed is not None:
                raise ValueError(
                    f"Contradictory SealedCohortRecord seed provenance for full-census action {self.final_action!r}: "
                    f"expected audit_seed_source='not_applicable' and audit_seed=None, "
                    f"got ({self.audit_seed_source!r}, {self.audit_seed!r})."
                )
        else:
            if self.audit_seed_source == "not_applicable":
                raise ValueError(
                    f"Contradictory SealedCohortRecord seed provenance: sampled audit action {self.final_action!r} "
                    f"cannot use audit_seed_source='not_applicable'."
                )
            if self.audit_seed_source == "paired_provider" and self.audit_seed is None:
                raise ValueError(
                    "Contradictory SealedCohortRecord seed provenance: audit_seed_source='paired_provider' requires non-None audit_seed."
                )
            if self.audit_seed_source == "os_system_random_per_draw" and self.audit_seed is not None:
                raise ValueError(
                    "Contradictory SealedCohortRecord seed provenance: audit_seed_source='os_system_random_per_draw' requires audit_seed=None."
                )
        if (
            not self.globally_determined
            and not self.determined_among_survivors
            and not self.early_certificate
            and not self.used_completion
        ):
            raise ValueError(
                "Contradictory positive-purchase SealedCohortRecord: no valid stopping reason flag set."
            )
        if not self.used_statistical_elimination and (
            not self.globally_determined or not self.determined_among_survivors
        ):
            raise ValueError(
                "Contradictory SealedCohortRecord: pure deterministic stopping (used_statistical_elimination=False) "
                "requires globally_determined=True and determined_among_survivors=True."
            )
        if (
            self.paid_tasks < 1
            or self.paid_tasks > self.n_tasks
            or self.paid_tasks > self.paid_cells
            or self.paid_tasks * self.n_candidates < self.paid_cells
            or self.paid_cells > self.n_tasks * self.n_candidates
            or self.paid_waves < 1
            or self.paid_waves > self.paid_cells
            or self.max_executed_batch < 1
            or self.max_executed_batch > self.paid_cells
            or self.max_executed_batch > self.b_cells
            or self.paid_cells < self.max_executed_batch + (self.paid_waves - 1)
            or self.paid_waves * self.max_executed_batch < self.paid_cells
        ):
            raise ValueError(
                f"Impossible SealedCohortRecord physical counters: cells={self.paid_cells}, "
                f"tasks={self.paid_tasks}, waves={self.paid_waves}, max_batch={self.max_executed_batch}, "
                f"b_cells={self.b_cells}."
            )
        # Wave-1 physical floors:
        # - Polling (`row_poll`, `cell_poll`) samples uniformly over ALL N rows / N*M cells (no P1 weights).
        # - Proxy-weighted CPPS (`lazy_row`, `atomic_cell`) strictly excludes zero-weight units from PPS, so
        #   Wave 1 buys min(positive_support, wave_capacity) units derived from the pre-Wave-1 committed
        #   `p1_wave1_positive_units` (bounded below universally by ceil(N/2) rows for lazy_row and N cells
        #   for atomic_cell under uniform row weights)!
        if self.final_action in ("row_poll", "cell_poll", "full_forked_no_proxy", "complete_full"):
            if (
                self.p1_wave1_positive_units is not None
                or self.p1_cheap_winner is not None
                or self.p1_cpps_max_rival_pos_units is not None
                or self.p1_lazy_row_w2_excess is not None
            ):
                raise ValueError(
                    f"Contradictory SealedCohortRecord: final_action={self.final_action!r} does not run "
                    f"CPPS positive-support draws, yet CPPS P1 fields are set "
                    f"(p1_wave1_positive_units={self.p1_wave1_positive_units!r}, p1_cheap_winner={self.p1_cheap_winner!r}, "
                    f"p1_cpps_max_rival_pos_units={self.p1_cpps_max_rival_pos_units!r}, p1_lazy_row_w2_excess={self.p1_lazy_row_w2_excess!r})."
                )
        elif self.final_action == "lazy_row":
            if not _is_strict_int(self.p1_cheap_winner) or not (0 <= self.p1_cheap_winner < self.n_candidates):
                raise ValueError(
                    f"Contradictory SealedCohortRecord: final_action='lazy_row' requires committed "
                    f"p1_cheap_winner in [0, {self.n_candidates - 1}], got {self.p1_cheap_winner!r}."
                )
            h_p1_rivals = sum(
                1 for rv in range(self.n_candidates)
                if rv != self.p1_cheap_winner and self.tie_ranks[rv] < self.tie_ranks[self.p1_cheap_winner]
            )
            min_pos_rows = (self.n_tasks // 2) + 1 if h_p1_rivals > 0 else (self.n_tasks + 1) // 2
            if self.p1_wave1_positive_units is None:
                raise ValueError(
                    "Contradictory SealedCohortRecord: final_action='lazy_row' requires committed "
                    "p1_wave1_positive_units."
                )
            if (
                not _is_strict_int(self.p1_wave1_positive_units)
                or not (min_pos_rows <= self.p1_wave1_positive_units <= self.n_tasks)
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_wave1_positive_units={self.p1_wave1_positive_units!r} "
                    f"for final_action='lazy_row' (N={self.n_tasks}): must be strict int in [{min_pos_rows}, {self.n_tasks}]."
                )
            if (
                not _is_strict_int(self.p1_cpps_max_rival_pos_units)
                or not (min_pos_rows <= self.p1_cpps_max_rival_pos_units <= self.p1_wave1_positive_units)
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_cpps_max_rival_pos_units={self.p1_cpps_max_rival_pos_units!r} "
                    f"for final_action='lazy_row': must be strict int in [{min_pos_rows}, {self.p1_wave1_positive_units}]."
                )
            if self.n_candidates == 2 and self.p1_cpps_max_rival_pos_units != self.p1_wave1_positive_units:
                raise ValueError(
                    f"Contradictory SealedCohortRecord for M=2 final_action='lazy_row': sole-rival support "
                    f"p1_cpps_max_rival_pos_units={self.p1_cpps_max_rival_pos_units} must equal union support "
                    f"p1_wave1_positive_units={self.p1_wave1_positive_units}."
                )
            max_w2_exc = max(0, self.p1_cpps_max_rival_pos_units - 1)
            if not _is_strict_int(self.p1_lazy_row_w2_excess) or not (0 <= self.p1_lazy_row_w2_excess <= max_w2_exc):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_lazy_row_w2_excess={self.p1_lazy_row_w2_excess!r} "
                    f"for final_action='lazy_row': must be strict int in [0, {max_w2_exc}]."
                )
            # Exact O(1) IFF P1 lazy-row `(P_1, K_max, w2_excess)` geometry for ALL N >= 1, M >= 2:
            # Let `r = M - 1` rivals (`h = h_p1_rivals` outranking `w_hat`) and `S` be the count of
            # cheap-winner 1-rows (`W_1`). Every rival's positive support includes all `S` rows of `W_1`
            # plus `b_rv = K_rv - S <= K_max - S` rows of `W_0`. Cheap dominance `a_rv + b_rv >= N - S + h_rv`
            # with `a_rv <= S` forces `S >= S_lo = max(0, N - K_max + (1 if h > 0 else 0))`, while the union
            # `P_1 - S <= r * (K_max - S)` forces `S <= S_hi = K_max if r == 1 else min(K_max, (r * K_max - P_1) // (r - 1))`.
            # Moreover, every `design == 2` row lies in `W_1` (where every rival has `u_rv > 0`), so:
            #   - `E == 0` with `K_max >= 2` is realizable IFF `P_1 == K_max`;
            #   - `E >= 1` is realizable IFF either `S < K_max` (`S_lo <= S_lt`, `E <= S_lt`, and `E == K_max - 1 or E >= S_lo`
            #     with `S_lt = min(S_hi, K_max - 1)`) or `S == K_max` (`S_hi == K_max`, `2 * K_max - N - h_min >= 1`,
            #     and `E == K_max - 1 or E >= S_lo`).
            r_rivals_lr = self.n_candidates - 1
            p_lr = self.p1_wave1_positive_units
            k_lr = self.p1_cpps_max_rival_pos_units
            e_lr = self.p1_lazy_row_w2_excess
            s_lo_lr = max(0, self.n_tasks - k_lr + (1 if h_p1_rivals > 0 else 0))
            s_hi_lr = k_lr if r_rivals_lr == 1 else min(k_lr, (r_rivals_lr * k_lr - p_lr) // (r_rivals_lr - 1))
            if s_lo_lr > s_hi_lr:
                max_p1_allowed = min(self.n_tasks, r_rivals_lr * k_lr - (r_rivals_lr - 1) * s_lo_lr)
                raise ValueError(
                    f"Impossible SealedCohortRecord lazy_row support geometry "
                    f"(N={self.n_tasks}, M={self.n_candidates}, h={h_p1_rivals}, P_1={p_lr}, K_max={k_lr}): "
                    f"winner-1 rows S >= {s_lo_lr} are shared by all {r_rivals_lr} rivals, bounding union P_1 <= {max_p1_allowed}."
                )
            h_min_lr = 1 if h_p1_rivals == r_rivals_lr else 0
            if e_lr == 0:
                if k_lr >= 2 and p_lr != k_lr:
                    raise ValueError(
                        f"Impossible SealedCohortRecord p1_lazy_row_w2_excess=0 for final_action='lazy_row' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, P_1={p_lr}, K_max={k_lr}): "
                        f"P_1 > K_max with K_max >= 2 forces a weight-1 row on a K_max rival and at least one weight-2 row (w2_excess >= 1)."
                    )
            else:
                s_lt_lr = min(s_hi_lr, k_lr - 1)
                can_lt_lr = (s_lo_lr <= s_lt_lr) and (e_lr <= s_lt_lr) and (e_lr == k_lr - 1 or e_lr >= s_lo_lr)
                can_eq_lr = (
                    (s_hi_lr == k_lr)
                    and (2 * k_lr - self.n_tasks - h_min_lr >= 1)
                    and (e_lr == k_lr - 1 or e_lr >= s_lo_lr)
                )
                if not (can_lt_lr or can_eq_lr):
                    raise ValueError(
                        f"Impossible SealedCohortRecord p1_lazy_row_w2_excess={e_lr} "
                        f"for final_action='lazy_row' (N={self.n_tasks}, M={self.n_candidates}, h={h_p1_rivals}, "
                        f"P_1={p_lr}, K_max={k_lr}): no binary cheap matrix realizes (P_1, K_max, w2_excess)."
                    )
            if self.early_certificate and self.winner != self.p1_cheap_winner:
                # For M=2, eliminating w_hat deterministically makes the sole rival globally_determined=True
                # (never early_certificate=True). For M>=3, a non-P1 singleton can survive with
                # early_certificate=True ONLY after w_hat becomes globally impossible (>= ceil(N/2) rows,
                # or floor(N/2)+1 when w_hat holds the best tie rank)!
                if self.n_candidates == 2:
                    raise ValueError(
                        f"Contradictory SealedCohortRecord: early_certificate=True on M=2 final_action='lazy_row' "
                        f"must certify p1_cheap_winner={self.p1_cheap_winner}, got winner={self.winner}."
                    )
                min_rows_beat_what = (
                    (self.n_tasks // 2) + 1
                    if self.tie_ranks[self.p1_cheap_winner] == min(self.tie_ranks)
                    else (self.n_tasks + 1) // 2
                )
                if self.paid_tasks < min_rows_beat_what:
                    raise ValueError(
                        f"Contradictory SealedCohortRecord: early_certificate=True certifying non-P1 winner={self.winner} "
                        f"(p1_cheap_winner={self.p1_cheap_winner}) on final_action='lazy_row' requires ruling out "
                        f"p1_cheap_winner deterministically (paid_tasks >= {min_rows_beat_what}), got paid_tasks={self.paid_tasks}."
                    )
        elif self.final_action == "atomic_cell":
            if self.p1_wave1_positive_units is None:
                raise ValueError(
                    "Contradictory SealedCohortRecord: final_action='atomic_cell' requires committed "
                    "p1_wave1_positive_units."
                )
            if (
                not _is_strict_int(self.p1_wave1_positive_units)
                or not (self.n_tasks <= self.p1_wave1_positive_units <= self.n_tasks * self.n_candidates)
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_wave1_positive_units={self.p1_wave1_positive_units!r} "
                    f"for final_action='atomic_cell' (N={self.n_tasks}, M={self.n_candidates}): "
                    f"must be strict int in [{self.n_tasks}, {self.n_tasks * self.n_candidates}]."
                )
            if not _is_strict_int(self.p1_cheap_winner) or not (0 <= self.p1_cheap_winner < self.n_candidates):
                raise ValueError(
                    f"Contradictory SealedCohortRecord: final_action='atomic_cell' requires committed "
                    f"p1_cheap_winner in [0, {self.n_candidates - 1}], got {self.p1_cheap_winner!r}."
                )
            max_ac_rival_pos = min(2 * self.n_tasks, self.p1_wave1_positive_units)
            if (
                not _is_strict_int(self.p1_cpps_max_rival_pos_units)
                or not (self.n_tasks <= self.p1_cpps_max_rival_pos_units <= max_ac_rival_pos)
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_cpps_max_rival_pos_units={self.p1_cpps_max_rival_pos_units!r} "
                    f"for final_action='atomic_cell': must be strict int in [{self.n_tasks}, {max_ac_rival_pos}]."
                )
            # Exact O(1) necessary-and-sufficient integer characterization of `(P_1, K_max)` for atomic_cell:
            # With `S_w = tots_p1[w_hat] in [0, N]` and `d_rv = N - tots_p1[rv] in [N - S_w + I[rv higher], N]`,
            # `P_1 = S_w + sum d_rv` and `K_max = S_w + max d_rv` are jointly realizable by a binary cheap
            # matrix IFF the exact linear integer interval `[sw_lo, sw_hi]` for `S_w` is non-empty!
            h_ac_rivals = sum(
                1 for rv in range(self.n_candidates)
                if rv != self.p1_cheap_winner and self.tie_ranks[rv] < self.tie_ranks[self.p1_cheap_winner]
            )
            p1_ac = self.p1_wave1_positive_units
            k_ac = self.p1_cpps_max_rival_pos_units
            if k_ac < self.n_tasks + (1 if h_ac_rivals > 0 else 0):
                raise ValueError(
                    f"Impossible SealedCohortRecord p1_cpps_max_rival_pos_units={k_ac} for final_action='atomic_cell' "
                    f"(N={self.n_tasks}, higher_priority_rivals={h_ac_rivals}): requires K_max >= {self.n_tasks + (1 if h_ac_rivals > 0 else 0)}."
                )
            if self.n_candidates == 2:
                if k_ac != p1_ac:
                    raise ValueError(
                        f"Contradictory SealedCohortRecord for M=2 final_action='atomic_cell': sole-rival support "
                        f"p1_cpps_max_rival_pos_units={k_ac} must equal union support p1_wave1_positive_units={p1_ac}."
                    )
            else:
                m2_ac = self.n_candidates - 2
                def _cdiv_ac(a_v: int, b_v: int) -> int:
                    return -((-a_v) // b_v)
                sw_lo = max(
                    1 if h_ac_rivals > 0 else 0,
                    k_ac - self.n_tasks,
                    p1_ac - (self.n_candidates - 1) * self.n_tasks,
                    _cdiv_ac((self.n_candidates - 1) * self.n_tasks + h_ac_rivals - p1_ac, m2_ac),
                    _cdiv_ac(k_ac + m2_ac * self.n_tasks + max(0, h_ac_rivals - 1) - p1_ac, m2_ac),
                )
                sw_hi = min(self.n_tasks, ((self.n_candidates - 1) * k_ac - p1_ac) // m2_ac)
                if sw_lo > sw_hi:
                    raise ValueError(
                        f"Impossible SealedCohortRecord atomic_cell P1 geometry: union support "
                        f"p1_wave1_positive_units={p1_ac} and max rival support p1_cpps_max_rival_pos_units={k_ac} "
                        f"are not jointly realizable by any binary cheap matrix for N={self.n_tasks}, "
                        f"M={self.n_candidates}, higher_priority_rivals={h_ac_rivals}."
                    )
            if self.p1_lazy_row_w2_excess is not None:
                raise ValueError(
                    f"Contradictory SealedCohortRecord: final_action='atomic_cell' must have "
                    f"p1_lazy_row_w2_excess=None, got {self.p1_lazy_row_w2_excess!r}."
                )
            if self.early_certificate and self.winner != self.p1_cheap_winner:
                if self.n_candidates == 2:
                    raise ValueError(
                        f"Contradictory SealedCohortRecord: early_certificate=True on M=2 final_action='atomic_cell' "
                        f"must certify p1_cheap_winner={self.p1_cheap_winner}, got winner={self.winner}."
                    )
                min_cells_beat_what = (
                    self.n_tasks + 1
                    if self.tie_ranks[self.p1_cheap_winner] == min(self.tie_ranks)
                    else self.n_tasks
                )
                if self.paid_cells < min_cells_beat_what:
                    raise ValueError(
                        f"Contradictory SealedCohortRecord: early_certificate=True certifying non-P1 winner={self.winner} "
                        f"(p1_cheap_winner={self.p1_cheap_winner}) on final_action='atomic_cell' requires ruling out "
                        f"p1_cheap_winner deterministically (paid_cells >= {min_cells_beat_what}), got paid_cells={self.paid_cells}."
                    )

        def _min_stat_elim_steps(max_steps: int, force_d0: Optional[int] = None) -> Tuple[Optional[int], Fr]:
            """
            Exact universal statistical-elimination minimum-step floor under unit row weights (Theorem 1 / certifier.py):
            Returns `(min_step, stat_thresh)` where `min_step` is the smallest draw count `1 <= t <= max_steps`
            at which the committed P1-geometry upper bound on supermartingale wealth reaches `stat_thresh`
            (`(M-1)/delta` for polling, `1/delta` for CPPS) without deterministic supersession (`D_next < 0`),
            or `None` if unattainable in `<= max_steps` draws.
            Uses exact rational DP over `D` when `2*max_steps > d0` and `N <= 128`, exact rational product
            up to 4,096 steps when `2*max_steps <= d0` (where max-b is term-by-term dominant), and
            conservative ROUND_UP Decimal beyond (never underestimating attainable wealth).
            """
            d_rec = Fr(self.delta_rational)
            e_rec = Fr(self.eta_rational)
            e_num = e_rec.numerator
            e_den = e_rec.denominator
            e_comp = e_den - e_num
            if self.final_action in ("row_poll", "cell_poll"):
                stat_thresh = Fr(self.n_candidates - 1, 1) / d_rec
            else:
                stat_thresh = Fr(1, 1) / d_rec
            if max_steps < 1:
                return None, stat_thresh
            th_num = stat_thresh.numerator
            th_den = stat_thresh.denominator

            # Exact attainable initial D_0 values across active pairs / rivals:
            # For CPPS (`lazy_row` / `atomic_cell`), D_0(rv) = N if tie_better(rv, w_hat) else N - 1.
            # For polling (`row_poll` / `cell_poll`), both orientations exist across pairs, so {N - 1, N}.
            if force_d0 is not None:
                d0_vals = (force_d0,)
                d0_min = force_d0
            elif self.final_action in ("lazy_row", "atomic_cell"):
                assert self.p1_cheap_winner is not None
                w_rank = self.tie_ranks[self.p1_cheap_winner]
                has_better_rv = any(
                    self.tie_ranks[rv] < w_rank for rv in range(self.n_candidates) if rv != self.p1_cheap_winner
                )
                has_worse_rv = any(
                    self.tie_ranks[rv] > w_rank for rv in range(self.n_candidates) if rv != self.p1_cheap_winner
                )
                d0_vals = tuple(
                    d_v for d_v, cond in ((self.n_tasks - 1, has_worse_rv), (self.n_tasks, has_better_rv)) if cond
                )
                d0_min = d0_vals[0]
            else:
                d0_vals = (self.n_tasks - 1, self.n_tasks)
                d0_min = self.n_tasks - 1

            # Exact small-N rational DP over D when max_steps can exhaust D_0 (so b=2 on every step would
            # trigger deterministic elimination D_next < 0, which supersedes statistical latches!).
            if self.final_action in ("row_poll", "lazy_row") and self.n_tasks <= 128 and 2 * max_steps > d0_min:
                if self.final_action == "row_poll":
                    def _ratio_dp(st_i: int) -> int:
                        return self.n_tasks - st_i + 1
                else:
                    assert self.p1_cpps_max_rival_pos_units is not None and self.p1_lazy_row_w2_excess is not None
                    _p_pos = self.p1_cpps_max_rival_pos_units
                    _w2_ex = self.p1_lazy_row_w2_excess
                    def _ratio_dp(st_i: int) -> int:
                        r_t = _p_pos - st_i + 1
                        return r_t + min(_w2_ex, max(0, r_t - 1))
                best_step: Optional[int] = None
                for d0_init in d0_vals:
                    dp_map: Dict[int, Fr] = {d0_init: Fr(1, 1)}
                    for st_i in range(1, max_steps + 1):
                        if best_step is not None and st_i >= best_step:
                            break
                        rat_i = _ratio_dp(st_i)
                        if rat_i <= 0:
                            break
                        nxt_dp: Dict[int, Fr] = {}
                        hit_now = False
                        for d_cur, w_cur in dp_map.items():
                            if d_cur <= 0:
                                continue
                            for b_try in (0, 1, 2):
                                d_nxt = d_cur - b_try
                                if d_nxt < 0:
                                    continue
                                fac_num = e_comp * d_cur + e_num * (rat_i * b_try)
                                fac_den = e_den * d_cur
                                w_nxt = w_cur * Fr(fac_num, fac_den)
                                if w_nxt >= stat_thresh:
                                    best_step = st_i
                                    hit_now = True
                                    break
                                prev_best = nxt_dp.get(d_nxt)
                                if prev_best is None or w_nxt > prev_best:
                                    nxt_dp[d_nxt] = w_nxt
                            if hit_now:
                                break
                        if hit_now:
                            break
                        dp_map = nxt_dp
                        if not dp_map:
                            break
                return best_step, stat_thresh

            if self.final_action == "row_poll":
                def _stat_step_pq(step_idx: int) -> Tuple[int, int]:
                    num_s = 2 * (self.n_tasks - step_idx + 1)
                    den_s = max(1, d0_min + 2 - 2 * step_idx)
                    return e_comp * den_s + e_num * num_s, e_den * den_s
                peak_candidates = (
                    (self.n_tasks + 1) // 2,
                    self.n_tasks // 2,
                    (self.n_tasks + 3) // 2,
                )
            elif self.final_action == "cell_poll":
                def _stat_step_pq(step_idx: int) -> Tuple[int, int]:
                    num_s = 2 * self.n_tasks - step_idx + 1
                    den_s = max(1, d0_min + 1 - step_idx)
                    return e_comp * den_s + e_num * num_s, e_den * den_s
                peak_candidates = (self.n_tasks - 1, self.n_tasks, self.n_tasks + 1)
            elif self.final_action == "lazy_row":
                assert self.p1_cpps_max_rival_pos_units is not None and self.p1_lazy_row_w2_excess is not None
                p1_pos_rows = self.p1_cpps_max_rival_pos_units
                w2_exc = self.p1_lazy_row_w2_excess
                def _stat_step_pq(step_idx: int) -> Tuple[int, int]:
                    r_t = p1_pos_rows - step_idx + 1
                    num_s = 2 * (r_t + min(w2_exc, max(0, r_t - 1)))
                    den_s = max(1, d0_min + 2 - 2 * step_idx)
                    return e_comp * den_s + e_num * num_s, e_den * den_s
                peak_candidates = (
                    (self.n_tasks + 1) // 2,
                    self.n_tasks // 2,
                    (self.n_tasks + 3) // 2,
                )
            else:  # atomic_cell
                assert self.p1_cpps_max_rival_pos_units is not None
                p1_pos_pair = self.p1_cpps_max_rival_pos_units
                max_steps = min(max_steps, max(d0_vals))
                def _stat_step_pq(step_idx: int) -> Tuple[int, int]:
                    r_k = p1_pos_pair - step_idx + 1
                    den_s = max(1, d0_min + 1 - step_idx)
                    return e_comp * den_s + e_num * r_k, e_den * den_s
                peak_candidates = (self.n_tasks - 1, self.n_tasks, self.n_tasks + 1)

            exact_cap = min(max_steps, 128 if self.n_tasks > 10_000 else 4096)
            w_num = 1
            w_den = 1
            for step_idx in range(1, exact_cap + 1):
                p_st, q_st = _stat_step_pq(step_idx)
                w_num *= p_st
                w_den *= q_st
                if w_num * th_den >= th_num * w_den:
                    return step_idx, stat_thresh
                if (step_idx & 63) == 0:
                    g_w = math.gcd(w_num, w_den)
                    if g_w > 1:
                        w_num //= g_w
                        w_den //= g_w
            if max_steps <= exact_cap:
                return None, stat_thresh

            g_w = math.gcd(w_num, w_den)
            if g_w > 1:
                w_num //= g_w
                w_den //= g_w
            dec_step_cap = min(max_steps, 2048)
            rem_after_dec = max_steps - dec_step_cap
            f_peak_pq: Optional[Tuple[int, int]] = None
            if rem_after_dec > 0:
                cand_idxs = [dec_step_cap + 1, max_steps]
                for pk in peak_candidates:
                    if dec_step_cap + 1 <= pk <= max_steps:
                        cand_idxs.append(pk)
                best_f: Optional[Fr] = None
                for idx_c in cand_idxs:
                    p_c, q_c = _stat_step_pq(idx_c)
                    fr_c = Fr(p_c, q_c)
                    if best_f is None or fr_c > best_f:
                        best_f = fr_c
                        f_peak_pq = (fr_c.numerator, fr_c.denominator)
            max_bits = max(
                th_num.bit_length(),
                th_den.bit_length(),
                (f_peak_pq[0].bit_length() if f_peak_pq else 0),
                (f_peak_pq[1].bit_length() if f_peak_pq else 0),
                e_den.bit_length() + self.n_tasks.bit_length() + 4,
            )
            prec_need = max(80, int(max_bits * 0.30103) + 24)
            with decimal.localcontext() as ctx_dn:
                ctx_dn.prec = prec_need
                ctx_dn.rounding = decimal.ROUND_DOWN
                th_lower_dec = decimal.Decimal(th_num) / decimal.Decimal(th_den)
            with decimal.localcontext() as ctx_up:
                ctx_up.prec = prec_need
                ctx_up.rounding = decimal.ROUND_UP
                ctx_up.traps[decimal.Overflow] = False
                w_dec = decimal.Decimal(w_num) / decimal.Decimal(w_den)
                for step_idx in range(exact_cap + 1, dec_step_cap + 1):
                    p_st, q_st = _stat_step_pq(step_idx)
                    w_dec *= decimal.Decimal(p_st) / decimal.Decimal(q_st)
                    if w_dec >= th_lower_dec:
                        return step_idx, stat_thresh
                if rem_after_dec > 0 and f_peak_pq is not None:
                    f_dec = decimal.Decimal(f_peak_pq[0]) / decimal.Decimal(f_peak_pq[1])

                    def _dec_pow_up(base_d: decimal.Decimal, exp_n: int) -> decimal.Decimal:
                        res_d = decimal.Decimal(1)
                        b_cur = base_d
                        e_cur = exp_n
                        while e_cur > 0:
                            if e_cur & 1:
                                res_d *= b_cur
                            e_cur >>= 1
                            if e_cur > 0:
                                b_cur *= b_cur
                        return res_d

                    if w_dec * _dec_pow_up(f_dec, rem_after_dec) >= th_lower_dec:
                        lo_e, hi_e = 1, rem_after_dec
                        while lo_e < hi_e:
                            mid_e = (lo_e + hi_e) // 2
                            if w_dec * _dec_pow_up(f_dec, mid_e) >= th_lower_dec:
                                hi_e = mid_e
                            else:
                                lo_e = mid_e + 1
                        return dec_step_cap + lo_e, stat_thresh
            return None, stat_thresh

        def _row_noncompletion_waves_feasible(
            w_cnt: int, t_cnt: int, c_cnt: int, max_b: int, fw_r: int, fw_c: int, locked_m_waves: int = 1
        ) -> bool:
            is_row_poll = self.final_action == "row_poll"
            is_lazy_row = self.final_action == "lazy_row"
            # Exact final-wave rule (certifier.py:523-526, 878-882):
            # - row_poll draws batch = order[pos : pos + b_cells//k] from all N rows, so a short
            #   final wave (< b_cells//k) is ONLY possible when all N tasks are exhausted (t_cnt == N)!
            # - lazy_row draws from positive-weight rows for live rivals; when k_last == M (all M-1
            #   rivals still live), the positive support still has size p1_wave1_positive_units, so
            #   a short final wave at k_last == M is ONLY possible when t_cnt == p1_wave1_positive_units!
            def _valid_last_rows(k_last: int, r_last: int) -> bool:
                r_full = self.b_cells // k_last
                if r_full < 1 or not (1 <= r_last <= r_full):
                    return False
                if is_row_poll and t_cnt < self.n_tasks:
                    return r_last == r_full
                if (
                    is_lazy_row
                    and k_last == self.n_candidates
                    and self.p1_wave1_positive_units is not None
                    and t_cnt < self.p1_wave1_positive_units
                ):
                    return r_last == r_full
                return True

            if w_cnt < locked_m_waves:
                return False
            prefix_cap = (
                self.p1_wave1_positive_units
                if (is_lazy_row and self.p1_wave1_positive_units is not None)
                else self.n_tasks
            )
            prefix_r = min(prefix_cap, locked_m_waves * fw_r)
            prefix_c = prefix_r * self.n_candidates
            if w_cnt == locked_m_waves:
                return t_cnt == prefix_r and c_cnt == prefix_c and max_b == fw_c
            if prefix_r >= prefix_cap:
                return False

            if w_cnt == locked_m_waves + 1:
                r2 = t_cnt - prefix_r
                w2 = c_cnt - prefix_c
                if r2 < 1 or w2 % r2 != 0:
                    return False
                k2 = w2 // r2
                if not (2 <= k2 <= self.n_candidates) or not _valid_last_rows(k2, r2):
                    return False
                return max_b == max(fw_c, w2)

            w_mid = w_cnt - locked_m_waves - 1
            rem_waves_after_lock = w_mid + 1
            t_rem = t_cnt - prefix_r
            c_rem = c_cnt - prefix_c
            valid_levels: List[Tuple[int, int, int]] = []
            for k in range(self.n_candidates, 1, -1):
                r_fk = self.b_cells // k
                w_fk = r_fk * k
                if r_fk >= 1 and w_fk <= max_b:
                    valid_levels.append((k, r_fk, w_fk))
            if not valid_levels:
                return False

            max_r_non_fw = max(self.b_cells // k for k in range(2, self.n_candidates + 1))
            max_c_non_fw = min(max_b, max((self.b_cells // s) * s for s in range(2, self.n_candidates + 1)))
            if (
                t_rem < rem_waves_after_lock
                or c_rem < 2 * rem_waves_after_lock
                or t_rem > rem_waves_after_lock * max_r_non_fw
                or c_rem > rem_waves_after_lock * max_c_non_fw
            ):
                return False

            # Exact O(M) 2D integer convex-hull necessary condition for middle-wave combinations:
            # For every candidate final wave (k_last, r_last), (t_mid, c_mid) = (t_rem - r_last,
            # c_rem - k_last * r_last) must lie inside w_mid * conv({(r_j, w_j) : j >= k_last}).
            def _point_in_scaled_hull(pts: List[Tuple[int, int]], scale: int, tx: int, ty: int) -> bool:
                uniq = sorted(set(pts))
                if not uniq:
                    return False
                if len(uniq) == 1:
                    return tx == scale * uniq[0][0] and ty == scale * uniq[0][1]
                # Cross product (b - a) x (c - a)
                def _cross(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> int:
                    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                lower: List[Tuple[int, int]] = []
                for p in uniq:
                    while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
                        lower.pop()
                    lower.append(p)
                upper: List[Tuple[int, int]] = []
                for p in reversed(uniq):
                    while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
                        upper.pop()
                    upper.append(p)
                hull = lower[:-1] + upper[:-1]
                if len(hull) == 2:
                    a, b = hull[0], hull[1]
                    if (b[0] - a[0]) * (ty - scale * a[1]) != (b[1] - a[1]) * (tx - scale * a[0]):
                        return False
                    return (
                        min(scale * a[0], scale * b[0]) <= tx <= max(scale * a[0], scale * b[0])
                        and min(scale * a[1], scale * b[1]) <= ty <= max(scale * a[1], scale * b[1])
                    )
                nh = len(hull)
                for idx_h in range(nh):
                    a = hull[idx_h]
                    b = hull[(idx_h + 1) % nh]
                    # For CCW hull, point (tx, ty) lies inside/on edge iff (b - a) x ((tx, ty) - scale*a) >= 0
                    if (b[0] - a[0]) * (ty - scale * a[1]) - (b[1] - a[1]) * (tx - scale * a[0]) < 0:
                        return False
                return True

            def _egcd(p: int, q: int) -> Tuple[int, int, int]:
                old_r, r = p, q
                old_s, s = 1, 0
                old_t, t = 0, 1
                while r != 0:
                    quo = old_r // r
                    old_r, r = r, old_r - quo * r
                    old_s, s = s, old_s - quo * s
                    old_t, t = t, old_t - quo * t
                if old_r < 0:
                    return -old_r, -old_s, -old_t
                return old_r, old_s, old_t

            # Exact O(M log b_cells) 2D Hermite Normal Form lattice membership check for middle waves:
            # Every combination of `scale` points from `pts` satisfies `(tx, ty) - scale*p0 ∈ Z{p_j - p0}`.
            def _point_in_scaled_lattice(pts: List[Tuple[int, int]], scale: int, tx: int, ty: int) -> bool:
                uniq = sorted(set(pts))
                if not uniq:
                    return False
                x0, y0 = uniq[0]
                dx_t = tx - scale * x0
                dy_t = ty - scale * y0
                # Maintain 2D HNF basis ((a, b), (0, d)) with a >= 0, d >= 0:
                a_h, b_h, d_h = 0, 0, 0

                for px, py in uniq[1:]:
                    u = px - x0
                    v = py - y0
                    if u == 0:
                        d_h = math.gcd(d_h, abs(v))
                    elif a_h == 0:
                        if u < 0:
                            u, v = -u, -v
                        a_h, b_h = u, v
                    else:
                        g_e, s_e, t_e = _egcd(a_h, u)
                        new_b = s_e * b_h + t_e * v
                        elim_y = (a_h // g_e) * v - (u // g_e) * b_h
                        a_h, b_h = g_e, new_b
                        d_h = math.gcd(d_h, abs(elim_y))
                    if d_h > 0:
                        b_h %= d_h

                if a_h == 0:
                    if dx_t != 0:
                        return False
                    return (dy_t == 0) if d_h == 0 else (dy_t % d_h == 0)
                if dx_t % a_h != 0:
                    return False
                rem_y = dy_t - (dx_t // a_h) * b_h
                return (rem_y == 0) if d_h == 0 else (rem_y % d_h == 0)

            def _exact_upto3_realizable(uniq: Sequence[Tuple[int, int]], scale: int, tx: int, ty: int) -> bool:
                """Exact O(1) / O(log b_cells) integer feasibility for <= 3 distinct wave points (all M <= 4!)."""
                if scale < 0 or tx < 0 or ty < 0:
                    return False
                if scale == 0:
                    return tx == 0 and ty == 0
                nu = len(uniq)
                if nu == 0:
                    return False
                if nu == 1:
                    r0, w0 = uniq[0]
                    return scale * r0 == tx and scale * w0 == ty
                if nu == 2:
                    (r0, w0), (r1, w1) = uniq[0], uniq[1]
                    dr, dw = r1 - r0, w1 - w0
                    dt, dc = tx - scale * r0, ty - scale * w0
                    if dr != 0:
                        if dt % dr != 0:
                            return False
                        a1 = dt // dr
                        return 0 <= a1 <= scale and a1 * dw == dc
                    if dw == 0 or dc % dw != 0:
                        return False
                    a1 = dc // dw
                    return 0 <= a1 <= scale and a1 * dr == dt
                (r0, w0), (r1, w1), (r2, w2) = uniq[0], uniq[1], uniq[2]
                dr1, dw1 = r1 - r0, w1 - w0
                dr2, dw2 = r2 - r0, w2 - w0
                dt, dc = tx - scale * r0, ty - scale * w0
                det = dr1 * dw2 - dr2 * dw1
                if det != 0:
                    n1 = dt * dw2 - dc * dr2
                    n2 = dr1 * dc - dw1 * dt
                    if n1 % det != 0 or n2 % det != 0:
                        return False
                    a1 = n1 // det
                    a2 = n2 // det
                    return a1 >= 0 and a2 >= 0 and a1 + a2 <= scale
                # 3 distinct collinear points (sorted lexicographically -> 0 < u1 < u2):
                if dr1 != 0 or dr2 != 0:
                    if dr1 * dc != dw1 * dt or dr2 * dc != dw2 * dt:
                        return False
                    u1, u2, rhs = dr1, dr2, dt
                else:
                    if dt != 0:
                        return False
                    u1, u2, rhs = dw1, dw2, dc
                if u1 <= 0 or u2 <= u1 or rhs < 0:
                    return False
                g_c, s_x, t_x = _egcd(u1, u2)
                if rhs % g_c != 0:
                    return False
                m_g = rhs // g_c
                a1_0 = s_x * m_g
                a2_0 = t_x * m_g
                du1 = u1 // g_c
                du2 = u2 // g_c
                t_lo = (-a1_0 + du2 - 1) // du2
                t_hi = min(a2_0 // du1, (scale - a1_0 - a2_0) // (du2 - du1))
                return t_lo <= t_hi

            def _small_residual_feasible(uniq: Sequence[Tuple[int, int]], rem_w: int, rem_t: int, rem_c: int) -> bool:
                if rem_w < 0 or rem_t < 0 or rem_c < 0:
                    return False
                if rem_w == 0:
                    return rem_t == 0 and rem_c == 0
                cur_s: Set[Tuple[int, int]] = {(0, 0)}
                for _ in range(rem_w):
                    nxt_s: Set[Tuple[int, int]] = set()
                    for sr, sc in cur_s:
                        for pr, pc in uniq:
                            nr, nc = sr + pr, sc + pc
                            if nr <= rem_t and nc <= rem_c:
                                nxt_s.add((nr, nc))
                    cur_s = nxt_s
                    if not cur_s or len(cur_s) > 4096:
                        return False
                return (rem_t, rem_c) in cur_s

            def _can_realize_mid_fast(uniq: List[Tuple[int, int]], scale: int, tx: int, ty: int) -> Optional[bool]:
                if len(uniq) <= 3:
                    return _exact_upto3_realizable(uniq, scale, tx, ty)
                nu = len(uniq)
                if nu <= 20:
                    for i0 in range(nu - 2):
                        p0 = uniq[i0]
                        for i1 in range(i0 + 1, nu - 1):
                            p1 = uniq[i1]
                            dr1, dw1 = p1[0] - p0[0], p1[1] - p0[1]
                            for i2 in range(i1 + 1, nu):
                                p2 = uniq[i2]
                                if _exact_upto3_realizable((p0, p1, p2), scale, tx, ty):
                                    return True
                                dr2, dw2 = p2[0] - p0[0], p2[1] - p0[1]
                                det = dr1 * dw2 - dr2 * dw1
                                if det == 0:
                                    continue
                                dt, dc = tx - scale * p0[0], ty - scale * p0[1]
                                n1 = dt * dw2 - dc * dr2
                                n2 = dr1 * dc - dw1 * dt
                                if det < 0:
                                    det, n1, n2 = -det, -n1, -n2
                                n0 = scale * det - n1 - n2
                                if n0 >= 0 and n1 >= 0 and n2 >= 0:
                                    b0 = max(0, (n0 // det) - 4)
                                    b1 = max(0, (n1 // det) - 4)
                                    b2 = max(0, (n2 // det) - 4)
                                    rw_peel = scale - b0 - b1 - b2
                                    rt_peel = tx - b0 * p0[0] - b1 * p1[0] - b2 * p2[0]
                                    rc_peel = ty - b0 * p0[1] - b1 * p1[1] - b2 * p2[1]
                                    if rw_peel <= 14 and _small_residual_feasible(uniq, rw_peel, rt_peel, rc_peel):
                                        return True
                return None

            def _check_mid_with_hitmax(
                uniq: List[Tuple[int, int]], scale: int, tx: int, ty: int, need_hm: bool
            ) -> Optional[bool]:
                if not need_hm:
                    if not (_point_in_scaled_hull(uniq, scale, tx, ty) and _point_in_scaled_lattice(uniq, scale, tx, ty)):
                        return False
                    return _can_realize_mid_fast(uniq, scale, tx, ty)
                hit_pts = [(r, w) for r, w in uniq if w == max_b]
                if not hit_pts or scale < 1:
                    return False
                any_unknown = False
                for rh, wh in hit_pts:
                    t2, c2 = tx - rh, ty - wh
                    if t2 < 0 or c2 < 0:
                        continue
                    if not (
                        _point_in_scaled_hull(uniq, scale - 1, t2, c2)
                        and _point_in_scaled_lattice(uniq, scale - 1, t2, c2)
                    ):
                        continue
                    res_f = _can_realize_mid_fast(uniq, scale - 1, t2, c2)
                    if res_f is True:
                        return True
                    if res_f is None:
                        any_unknown = True
                return None if any_unknown else False

            hull_feasible_k: Set[int] = set()
            for k_last in range(2, self.n_candidates + 1):
                r_fl = self.b_cells // k_last
                if r_fl < 1:
                    continue
                mid_pts = sorted(set((r_j, w_j) for j, r_j, w_j in valid_levels if j >= k_last))
                if not mid_pts:
                    continue
                min_rm = min(r for r, _ in mid_pts)
                max_rm = max(r for r, _ in mid_pts)
                min_cm = min(w for _, w in mid_pts)
                max_cm = max(w for _, w in mid_pts)
                r_lo_b = max(1, t_rem - w_mid * max_rm, (c_rem - w_mid * max_cm + k_last - 1) // k_last)
                r_hi_b = min(r_fl, max_b // k_last, t_rem - w_mid * min_rm, (c_rem - w_mid * min_cm) // k_last)
                if r_lo_b > r_hi_b:
                    continue
                must_full_last = (is_row_poll and t_cnt < self.n_tasks) or (
                    is_lazy_row
                    and k_last == self.n_candidates
                    and self.p1_wave1_positive_units is not None
                    and t_cnt < self.p1_wave1_positive_units
                )
                if must_full_last:
                    if not (r_lo_b <= r_fl <= r_hi_b):
                        continue
                    r_candidates: Sequence[int] = (r_fl,)
                else:
                    # Clamp [r_lo_b, r_hi_b] against exact 2D convex hull edges before iterating
                    if len(mid_pts) >= 2:
                        def _cross_c(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> int:
                            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                        lo_h: List[Tuple[int, int]] = []
                        for p in mid_pts:
                            while len(lo_h) >= 2 and _cross_c(lo_h[-2], lo_h[-1], p) <= 0:
                                lo_h.pop()
                            lo_h.append(p)
                        up_h: List[Tuple[int, int]] = []
                        for p in reversed(mid_pts):
                            while len(up_h) >= 2 and _cross_c(up_h[-2], up_h[-1], p) <= 0:
                                up_h.pop()
                            up_h.append(p)
                        hull_e = lo_h[:-1] + up_h[:-1]
                        if len(hull_e) >= 3:
                            nh_e = len(hull_e)
                            for idx_e in range(nh_e):
                                a_e = hull_e[idx_e]
                                b_e = hull_e[(idx_e + 1) % nh_e]
                                c0_e = (b_e[0] - a_e[0]) * (c_rem - w_mid * a_e[1]) - (b_e[1] - a_e[1]) * (
                                    t_rem - w_mid * a_e[0]
                                )
                                k1_e = -(b_e[0] - a_e[0]) * k_last + (b_e[1] - a_e[1])
                                if k1_e == 0:
                                    if c0_e < 0:
                                        r_hi_b = r_lo_b - 1
                                        break
                                elif k1_e > 0:
                                    r_lo_b = max(r_lo_b, (-c0_e + k1_e - 1) // k1_e)
                                else:
                                    r_hi_b = min(r_hi_b, c0_e // (-k1_e))
                                if r_lo_b > r_hi_b:
                                    break
                        elif len(hull_e) == 2:
                            a_e, b_e = hull_e[0], hull_e[1]
                            # Collinear hull segment: (b_e - a_e) x ((t_rem - r, c_rem - k_last*r) - w_mid*a_e) == 0
                            c0_e = (b_e[0] - a_e[0]) * (c_rem - w_mid * a_e[1]) - (b_e[1] - a_e[1]) * (
                                t_rem - w_mid * a_e[0]
                            )
                            k1_e = -(b_e[0] - a_e[0]) * k_last + (b_e[1] - a_e[1])
                            if k1_e == 0:
                                if c0_e != 0:
                                    r_hi_b = r_lo_b - 1
                            else:
                                if (-c0_e) % k1_e != 0:
                                    r_hi_b = r_lo_b - 1
                                else:
                                    r_exact = (-c0_e) // k1_e
                                    r_lo_b = max(r_lo_b, r_exact)
                                    r_hi_b = min(r_hi_b, r_exact)
                    if r_lo_b > r_hi_b:
                        continue
                    r_candidates = range(r_lo_b, r_hi_b + 1)
                if len(r_candidates) > 100_000:
                    # Extremely wide non-degenerate band (M >= 5, huge b_cells): probe boundary & pass to exact DP
                    hull_feasible_k.add(k_last)
                    continue
                for r_last in r_candidates:
                    w_last = r_last * k_last
                    if w_last > max_b:
                        continue
                    t_mid = t_rem - r_last
                    c_mid = c_rem - w_last
                    if t_mid < 0 or c_mid < 0:
                        continue
                    need_hm = not (fw_c == max_b or w_last == max_b)
                    res_k = _check_mid_with_hitmax(mid_pts, w_mid, t_mid, c_mid, need_hm)
                    if res_k is True:
                        return True
                    if res_k is None:
                        hull_feasible_k.add(k_last)
                        break
            if not hull_feasible_k:
                return False

            # Exact non-increasing survivor bitset DP over k = M .. 2:
            # Map (used_mid, used_rows, hit_max) -> Python int bitmask of reachable used_cells.
            # Every transition is a single C-speed integer bitshift with exact suffix bounds!
            c_clip_mask = (1 << (c_rem + 1)) - 1
            # Precompute exact suffix bounds for levels <= k (including remaining middle waves + final wave):
            suffix_r_min: Dict[int, int] = {}
            suffix_r_max: Dict[int, int] = {}
            suffix_g_min: Dict[int, int] = {}
            suffix_g_max: Dict[int, int] = {}
            for k in range(2, self.n_candidates + 1):
                lv = [(r_j, w_j) for j, r_j, w_j in valid_levels if j <= k]
                if lv:
                    suffix_r_min[k] = min(r_j for r_j, _ in lv)
                    suffix_r_max[k] = max(r_j for r_j, _ in lv)
                    suffix_g_min[k] = min(w_j - r_j for r_j, w_j in lv)
                    suffix_g_max[k] = max(w_j - r_j for r_j, w_j in lv)
                else:
                    suffix_r_min[k] = 1
                    suffix_r_max[k] = self.b_cells // 2
                    suffix_g_min[k] = 1
                    suffix_g_max[k] = max_b

            min_k_target = min(hull_feasible_k)
            states: Dict[Tuple[int, int, bool], int] = {(0, 0, fw_c == max_b): 1}
            for k in range(self.n_candidates, min_k_target - 1, -1):
                r_full_k = self.b_cells // k
                w_full_k = r_full_k * k
                if k == 2:
                    hit_2 = w_full_k == max_b
                    for (um, ur, hm), mask in states.items():
                        need = w_mid - um
                        if need > 0:
                            if r_full_k < 1 or w_full_k > max_b:
                                continue
                            ur_fin = ur + need * r_full_k
                            uc_shift = need * w_full_k
                            hm_fin = hm or hit_2
                        else:
                            ur_fin = ur
                            uc_shift = 0
                            hm_fin = hm
                        r_last = t_rem - ur_fin
                        if not _valid_last_rows(2, r_last):
                            continue
                        w_last = r_last * 2
                        if w_last > max_b or not (hm_fin or w_last == max_b):
                            continue
                        need_uc = c_rem - w_last - uc_shift
                        if need_uc >= 0 and ((mask >> need_uc) & 1):
                            return True
                    return False

                if r_full_k >= 1 and w_full_k <= max_b:
                    hit_k = w_full_k == max_b
                    r_lo_s = suffix_r_min[k]
                    r_hi_s = suffix_r_max[k]
                    # Ascending-nm unbounded transition: each (um, ur, hm) is expanded once!
                    by_um: Dict[int, List[Tuple[int, bool]]] = {}
                    for um, ur, hm in states:
                        by_um.setdefault(um, []).append((ur, hm))
                    for um in range(w_mid):
                        layer = by_um.get(um)
                        if not layer:
                            continue
                        rem_mid_after = w_mid - (um + 1)
                        # Remaining tasks must fit rem_mid_after middle waves from <=k plus 1 final wave in [1, b//2]
                        nr_min_allowed = t_rem - rem_mid_after * r_hi_s - max_r_non_fw
                        nr_max_allowed = t_rem - rem_mid_after * r_lo_s - 1
                        nm = um + 1
                        idx_l = 0
                        while idx_l < len(layer):
                            ur, hm = layer[idx_l]
                            idx_l += 1
                            mask = states.get((um, ur, hm), 0)
                            if not mask:
                                continue
                            nr = ur + r_full_k
                            if nr < nr_min_allowed or nr > nr_max_allowed:
                                continue
                            shifted = (mask << w_full_k) & c_clip_mask
                            if not shifted:
                                continue
                            nhm = hm or hit_k
                            nkey = (nm, nr, nhm)
                            prev_m = states.get(nkey, 0)
                            merged = prev_m | shifted
                            if merged != prev_m:
                                states[nkey] = merged
                                if prev_m == 0:
                                    by_um.setdefault(nm, []).append((nr, nhm))
                                    if len(states) > 250_000:
                                        return False

                if k in hull_feasible_k:
                    for (um, ur, hm), mask in states.items():
                        if um != w_mid:
                            continue
                        r_last = t_rem - ur
                        if not _valid_last_rows(k, r_last):
                            continue
                        w_last = r_last * k
                        if w_last > max_b or not (hm or w_last == max_b):
                            continue
                        need_uc = c_rem - w_last
                        if need_uc >= 0 and ((mask >> need_uc) & 1):
                            return True
            return False

        def _validate_completion_wave_capacity(
            fw_c: int, full_wave_min: int, wave1_is_full: bool
        ) -> None:
            # Wave 1 is always a main-loop wave (fw_c >= 1) and chunked survivor completion buys >= 1 wave:
            if self.paid_waves < 2 or self.paid_cells < fw_c + 1:
                raise ValueError(
                    f"Impossible SealedCohortRecord completion wave floor for final_action={self.final_action!r} "
                    f"(fw_cells={fw_c}, used_completion=True): requires paid_waves >= 2 and paid_cells >= {fw_c + 1}, "
                    f"got paid_waves={self.paid_waves}, paid_cells={self.paid_cells}."
                )
            # A completion wave inside `_chunked_survivor_completion` can only be short (< b_cells)
            # when `len(missing) < b_cells`, which reveals ALL remaining cells for >= 2 survivors,
            # forcing `paid_tasks == N` and `paid_cells >= 2 * N`. Thus if `paid_tasks < N` or
            # `paid_cells < 2 * N`, ZERO completion waves can be short (`max_comp_short = 0`)!
            if self.paid_tasks < self.n_tasks or self.paid_cells < 2 * self.n_tasks:
                max_comp_short = 0
            else:
                max_comp_short = (
                    1
                    if (
                        self.n_candidates == 2
                        or self.final_action in ("row_poll", "cell_poll")
                        or self.used_statistical_elimination
                    )
                    else 2
                )
            rem_waves = self.paid_waves - 1
            if wave1_is_full:
                # For unproxied `row_poll` / `cell_poll`, the main loop iterates over ALL N tasks,
                # so a short final main wave is ONLY possible when all N tasks are opened (`paid_tasks == N`).
                # When `paid_tasks < N`, BOTH `max_main_short == 0` AND `max_comp_short == 0`!
                max_main_short = (
                    0
                    if (self.final_action in ("row_poll", "cell_poll") and self.paid_tasks < self.n_tasks)
                    else 1
                )
                max_rem_short = max_main_short + max_comp_short
                n_rem_full = max(0, rem_waves - max_rem_short)
                if max_comp_short == 0 and n_rem_full >= 1:
                    # At least one full wave among `rem_waves` is a full completion wave buying `self.b_cells` cells:
                    min_comp_cells = fw_c + self.b_cells + (n_rem_full - 1) * full_wave_min + (rem_waves - n_rem_full)
                else:
                    min_comp_cells = fw_c + n_rem_full * full_wave_min + (rem_waves - n_rem_full)
                if self.paid_cells < min_comp_cells or (max_comp_short == 0 and self.max_executed_batch != self.b_cells):
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion wave capacity for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=True): "
                        f"paid_waves={self.paid_waves} requires paid_cells >= {min_comp_cells}"
                        f"{' and max_executed_batch == b_cells' if max_comp_short == 0 else ''}, "
                        f"got paid_cells={self.paid_cells}, max_executed_batch={self.max_executed_batch}."
                    )
            else:
                # Wave 1 already exhausted positive main-loop units (used the 1 allowed short main wave);
                # every remaining wave is a chunked completion wave (`missing[:b_cells]`), so at most
                # `max_comp_short` can be < b_cells and any full completion wave forces max_executed_batch == b_cells!
                n_rem_full = max(0, rem_waves - max_comp_short)
                min_comp_cells = fw_c + n_rem_full * self.b_cells + (rem_waves - n_rem_full)
                if self.paid_cells < min_comp_cells or (n_rem_full >= 1 and self.max_executed_batch != self.b_cells):
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion wave capacity for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=True, "
                        f"short_wave1={fw_c}): paid_waves={self.paid_waves} requires paid_cells >= {min_comp_cells}"
                        f"{' and max_executed_batch == b_cells' if n_rem_full >= 1 else ''}, "
                        f"got paid_cells={self.paid_cells}, max_executed_batch={self.max_executed_batch}."
                    )

        if self.final_action == "row_poll":
            fw_rows_full = self.b_cells // self.n_candidates
            fw_rows = min(self.n_tasks, fw_rows_full)
            fw_cells = fw_rows * self.n_candidates
            # Exact first-elimination locked prefix theorem (certifier.py:504-624):
            # Under unit weights, NO candidate can be eliminated deterministically before ceil(N/2) rows,
            # and NO candidate can be eliminated statistically before `t_stat_before_det` rows where the
            # universal max supermartingale wealth reaches (M-1)/delta. Hence the first `w_lock` waves
            # MUST ALL run at full k = M survivors (buying `locked_rows` rows and `locked_cells` cells)!
            t_det_min_rp = (self.n_tasks + 1) // 2
            t_stat_before_det_rp, _ = _min_stat_elim_steps(t_det_min_rp)
            t_first_elim_rp = t_stat_before_det_rp if t_stat_before_det_rp is not None else t_det_min_rp
            w_lock_rp = (t_first_elim_rp + fw_rows_full - 1) // fw_rows_full if fw_rows_full >= 1 else 1
            locked_rows_rp = min(self.n_tasks, w_lock_rp * fw_rows_full)
            locked_cells_rp = locked_rows_rp * self.n_candidates
            # Wave 1 opens fw_rows full rows of M cells; every additional main-loop row opens >= 2
            # surviving candidates, and row-major chunked survivor completion (`missing[:b_cells]`
            # over >= 2 survivors) leaves at most 1 partially-opened 1-cell row across the entire run
            # (and 0 partial rows when M == 2 and b_cells is even)!
            extra_rows = max(0, self.paid_tasks - fw_rows)
            partial_row_slack_rp = (
                1
                if (
                    self.used_completion
                    and extra_rows >= 1
                    and not (self.n_candidates == 2 and self.b_cells % 2 == 0)
                )
                else 0
            )
            min_total_row_cells = fw_cells + 2 * extra_rows - partial_row_slack_rp
            if (
                self.paid_tasks < fw_rows
                or self.paid_cells < min_total_row_cells
                or self.max_executed_batch < fw_cells
                or (self.paid_waves == 1 and (self.paid_tasks != fw_rows or self.paid_cells != fw_cells or self.max_executed_batch != fw_cells))
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord wave-1 floor / row floor for final_action='row_poll' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion={self.used_completion}): "
                    f"Wave 1 buys {fw_rows} rows ({fw_cells} cells) and {extra_rows} additional row(s) require "
                    f"paid_cells >= {min_total_row_cells}, got paid_tasks={self.paid_tasks}, "
                    f"paid_cells={self.paid_cells}, paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                )
            if not self.used_completion and self.paid_cells > 0:
                if not any(self.max_executed_batch % k == 0 for k in range(2, self.n_candidates + 1)):
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave batch size for final_action={self.final_action!r} "
                        f"(M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"max_executed_batch={self.max_executed_batch} is not divisible by any valid survivor count k in 2..{self.n_candidates}."
                    )
            if (
                self.paid_waves < w_lock_rp
                or self.paid_tasks < locked_rows_rp
                or self.paid_cells < locked_cells_rp
                or (
                    self.paid_waves == w_lock_rp
                    and (
                        self.paid_tasks != locked_rows_rp
                        or self.paid_cells != locked_cells_rp
                        or self.max_executed_batch != fw_cells
                    )
                )
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord locked-prefix wave floor for final_action='row_poll' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, delta={self.delta_rational}, "
                    f"eta={self.eta_rational}): no elimination is possible before {t_first_elim_rp} row(s), so the "
                    f"first {w_lock_rp} wave(s) MUST run at k={self.n_candidates} (requires paid_waves >= {w_lock_rp}, "
                    f"paid_tasks >= {locked_rows_rp}, paid_cells >= {locked_cells_rp}), got paid_waves={self.paid_waves}, "
                    f"paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, max_executed_batch={self.max_executed_batch}."
                )
            if self.used_completion:
                # Exact M=2 single-row-wave impossibility theorem (certifier.py:551-628):
                # On any single row of `row_poll`, at most one of `w_q[0][1]` and `w_q[1][0]` can gain
                # wealth (on a win, the opposite direction multiplies by `1 - eta < 1`; on a tie `y_0 == y_1`,
                # `s[0][1]+kap[0][1] + s[1][0]+kap[1][0] == 1` forces at least one denominator >= rem_rows).
                # Since M=2 returns immediately on the first wave where either direction latches, both
                # cannot latch simultaneously in a 1-row wave (`fw_rows_full == 1`), so `live_after`
                # never empties and `used_completion=True` is unconditionally unreachable!
                if self.n_candidates == 2 and fw_rows_full == 1:
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion for final_action='row_poll' "
                        f"(N={self.n_tasks}, M=2, b_cells={self.b_cells}, fw_rows_full=1): "
                        f"with 1 row per wave on M=2, both candidates cannot latch statistically in the same wave, "
                        f"so used_completion=True is unreachable."
                    )
                # Without a main-loop statistical elimination, the true full-matrix winner never leaves `live`,
                # so `live` never empties and at `pos == N` every survivor already has all N rows revealed
                # (`missing == []`, `did_complete=False`). Thus `used_completion=True` requires an attainable
                # main-loop statistical elimination plus at least one post-lock completion wave/cell!
                t_stat_comp_rp, stat_thresh_comp_rp = _min_stat_elim_steps(min(self.n_tasks, self.paid_tasks))
                if (
                    t_stat_comp_rp is None
                    or locked_rows_rp >= self.n_tasks
                    or self.paid_waves < w_lock_rp + 1
                    or self.paid_cells < locked_cells_rp + 1
                ):
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion for final_action='row_poll' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, delta={self.delta_rational}, "
                        f"eta={self.eta_rational}, paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, "
                        f"paid_waves={self.paid_waves}): used_completion=True requires an attainable main-loop "
                        f"statistical elimination (threshold {stat_thresh_comp_rp}) and >= {w_lock_rp + 1} waves / "
                        f">= {locked_cells_rp + 1} cells."
                    )
            if self.used_completion and fw_rows_full >= 1:
                min_mid_cells = min((self.b_cells // s) * s for s in range(2, self.n_candidates + 1))
                _validate_completion_wave_capacity(fw_cells, min_mid_cells, fw_rows == fw_rows_full)
                if self.n_candidates == 2 and (self.used_statistical_elimination or not self.globally_determined):
                    raise ValueError(
                        f"Impossible SealedCohortRecord M=2 completion for final_action='row_poll': "
                        f"with M=2, used_completion=True requires globally_determined=True and "
                        f"used_statistical_elimination=False, got globally_determined={self.globally_determined}, "
                        f"used_statistical_elimination={self.used_statistical_elimination}."
                    )
            if not self.used_completion and self.paid_waves >= 2 and fw_rows_full >= 1:
                min_mid_cells = min((self.b_cells // s) * s for s in range(2, self.n_candidates + 1))
                min_w_cells = fw_rows_full * self.n_candidates + (self.paid_waves - 2) * min_mid_cells + 2
                min_w_rows = (self.paid_waves - 1) * fw_rows_full + 1
                if fw_rows < fw_rows_full or self.paid_cells < min_w_cells or self.paid_tasks < min_w_rows:
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave capacity for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"paid_waves={self.paid_waves} requires paid_cells >= {min_w_cells} and paid_tasks >= {min_w_rows}, "
                        f"got paid_cells={self.paid_cells}, paid_tasks={self.paid_tasks}."
                    )
                if not _row_noncompletion_waves_feasible(
                    self.paid_waves,
                    self.paid_tasks,
                    self.paid_cells,
                    self.max_executed_batch,
                    fw_rows,
                    fw_cells,
                    locked_m_waves=w_lock_rp,
                ):
                    part_lbl = "2-wave partition" if self.paid_waves == 2 else "wave/task/survivor partition"
                    raise ValueError(
                        f"Impossible SealedCohortRecord {part_lbl} for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, fw_rows={fw_rows}, "
                        f"fw_cells={fw_cells}, locked_m_waves={w_lock_rp}): no non-increasing survivor wave sequence "
                        f"realizes paid_waves={self.paid_waves}, paid_tasks={self.paid_tasks}, "
                        f"paid_cells={self.paid_cells}, max_executed_batch={self.max_executed_batch}."
                    )
                if self.paid_waves >= 3:
                    if fw_cells + (self.paid_waves - 1) * self.max_executed_batch < self.paid_cells:
                        raise ValueError(
                            f"Impossible SealedCohortRecord wave upper bound for final_action={self.final_action!r}: "
                            f"fw_cells={fw_cells} + {self.paid_waves - 1}*{self.max_executed_batch} < paid_cells={self.paid_cells}."
                        )
                    if self.max_executed_batch > fw_cells:
                        min_other_cells = (self.paid_waves - 3) * min_mid_cells + 2
                        min_max_rows = (self.max_executed_batch + self.n_candidates - 1) // self.n_candidates
                        if (
                            fw_cells + self.max_executed_batch + min_other_cells > self.paid_cells
                            or fw_rows + min_max_rows + (self.paid_waves - 2) > self.paid_tasks
                        ):
                            raise ValueError(
                                f"Impossible SealedCohortRecord max_executed_batch={self.max_executed_batch} for "
                                f"final_action={self.final_action!r} (fw_cells={fw_cells}, paid_cells={self.paid_cells}, "
                                f"paid_tasks={self.paid_tasks}, paid_waves={self.paid_waves})."
                            )
            if self.n_tasks <= 64 and fw_rows_full >= 1:
                _e_rp = Fr(self.eta_rational)
                _ec_rp = Fr(1, 1) - _e_rp
                _th_rp = Fr(self.n_candidates - 1, 1) / Fr(self.delta_rational)

                def _rp_nondet_first_hit(max_t_in: int, kap_v: int) -> Optional[int]:
                    t_cap_in = min(self.n_tasks - 1, max_t_in)
                    if t_cap_in < 1:
                        return None
                    dp_w: Dict[int, Fr] = {0: Fr(1, 1)}
                    for j_st in range(1, t_cap_in + 1):
                        rem_r = self.n_tasks - j_st + 1
                        s_hi_j = (self.n_tasks - j_st) - kap_v
                        nxt_w: Dict[int, Fr] = {}
                        for sp, wp in dp_w.items():
                            num_j = rem_r - sp - kap_v
                            for ds_j in (-1, 0, 1):
                                sn = sp + ds_j
                                if sn > s_hi_j:
                                    continue
                                if 0 < num_j < 2 * rem_r:
                                    wn = wp * (_ec_rp + _e_rp * Fr(rem_r * (1 + ds_j), num_j))
                                    if wn >= _th_rp:
                                        return j_st
                                else:
                                    wn = wp
                                prev_wn = nxt_w.get(sn)
                                if prev_wn is None or wn > prev_wn:
                                    nxt_w[sn] = wn
                        dp_w = nxt_w
                        if not dp_w:
                            break
                    return None

                if self.used_statistical_elimination or self.used_completion:
                    if (
                        _rp_nondet_first_hit(self.paid_tasks, 1) is None
                        and _rp_nondet_first_hit(self.paid_tasks, 0) is None
                    ):
                        raise ValueError(
                            f"Impossible SealedCohortRecord statistical elimination/completion for final_action='row_poll' "
                            f"(N={self.n_tasks}, M={self.n_candidates}, paid_tasks={self.paid_tasks}, "
                            f"delta={self.delta_rational}, eta={self.eta_rational}): exact non-deterministic pairwise "
                            f"supermartingale wealth cannot reach threshold {_th_rp} without prior deterministic elimination."
                        )
                if self.early_certificate:
                    _rp_has_higher_rv = any(
                        self.tie_ranks[c] < self.tie_ranks[self.winner]
                        for c in range(self.n_candidates)
                        if c != self.winner
                    )
                    if _rp_has_higher_rv and self.paid_tasks < (self.n_tasks // 2) + 1:
                        # Winner cannot deterministically eliminate a higher-priority rival in < floor(N/2)+1 rows,
                        # so that rival MUST be eliminated statistically under kappa=0!
                        if _rp_nondet_first_hit(self.paid_tasks, 0) is None:
                            raise ValueError(
                                f"Impossible SealedCohortRecord early_certificate=True for final_action='row_poll' "
                                f"(N={self.n_tasks}, M={self.n_candidates}, winner={self.winner}, paid_tasks={self.paid_tasks}, "
                                f"delta={self.delta_rational}, eta={self.eta_rational}): cannot eliminate higher-priority rival "
                                f"deterministically (< {(self.n_tasks // 2) + 1} rows) or statistically (kappa=0 wealth < {_th_rp})."
                            )
                    elif (not _rp_has_higher_rv) and self.paid_tasks < (self.n_tasks + 1) // 2:
                        if _rp_nondet_first_hit(self.paid_tasks, 1) is None:
                            raise ValueError(
                                f"Impossible SealedCohortRecord early_certificate=True for final_action='row_poll' "
                                f"(N={self.n_tasks}, M={self.n_candidates}, winner={self.winner}, paid_tasks={self.paid_tasks}, "
                                f"delta={self.delta_rational}, eta={self.eta_rational}): cannot eliminate lower-priority rivals "
                                f"deterministically (< {(self.n_tasks + 1) // 2} rows) or statistically (kappa=1 wealth < {_th_rp})."
                            )

                if self.n_candidates == 2 and not self.used_completion and (self.early_certificate or self.globally_determined):
                    _other_2 = 1 - self.winner
                    _kap_w = 1 if self.tie_ranks[self.winner] < self.tie_ranks[_other_2] else 0
                    _kap_o = 1 - _kap_w
                    # Fast exact-state path verifier (capped at 2048 exact (s, W_w, W_o) states,
                    # falling back seamlessly to the sound conservative interval DP below if exceeded):
                    _ex_states: Optional[Set[Tuple[int, Fr, Fr]]] = {(0, Fr(1, 1), Fr(1, 1))}
                    _t_ex = 0
                    _ex_done = False
                    _ex_ok = False
                    for _w_i in range(1, self.paid_waves + 1):
                        if _ex_states is None:
                            break
                        _steps_w = min(fw_rows_full, self.paid_tasks - _t_ex)
                        if _steps_w <= 0:
                            _ex_done = True
                            _ex_ok = False
                            break
                        _is_last_w = _w_i == self.paid_waves
                        if _is_last_w and self.globally_determined:
                            _t_end_g = _t_ex + _steps_w
                            _s_hi_g = (self.n_tasks - _t_end_g) - _kap_w
                            _ex_done = True
                            _ex_ok = bool(_ex_states) and (max(st[0] for st in _ex_states) + _steps_w > _s_hi_g)
                            break
                        _cur_ex: Set[Tuple[int, Fr, Fr, bool, bool]] = {
                            (sp, ww, wo, False, False) for sp, ww, wo in _ex_states
                        }
                        for _ in range(_steps_w):
                            _t_ex += 1
                            _rem_r = self.n_tasks - _t_ex + 1
                            _nxt_ex: Set[Tuple[int, Fr, Fr, bool, bool]] = set()
                            for sp, ww, wo, crw, cro in _cur_ex:
                                num_w = _rem_r - sp - _kap_w
                                num_o = _rem_r + sp - _kap_o
                                for ds_w in (-1, 0, 1):
                                    sn = sp + ds_w
                                    hit_ex_w = sn > (self.n_tasks - _t_ex) - _kap_w
                                    hit_ex_o = (-sn) > (self.n_tasks - _t_ex) - _kap_o
                                    if 0 < num_w < 2 * _rem_r and not crw:
                                        nww = ww * (_ec_rp + _e_rp * Fr(_rem_r * (1 + ds_w), num_w))
                                        ncrw = (nww >= _th_rp) and (not hit_ex_w)
                                    else:
                                        nww = ww
                                        ncrw = crw and (not hit_ex_w)
                                    if 0 < num_o < 2 * _rem_r and not cro:
                                        nwo = wo * (_ec_rp + _e_rp * Fr(_rem_r * (1 - ds_w), num_o))
                                        ncro = (nwo >= _th_rp) and (not hit_ex_o)
                                    else:
                                        nwo = wo
                                        ncro = cro and (not hit_ex_o)
                                    _nxt_ex.add((sn, nww, nwo, ncrw, ncro))
                                    if len(_nxt_ex) > 2048:
                                        _ex_states = None
                                        break
                                if _ex_states is None:
                                    break
                            if _ex_states is None:
                                break
                            _cur_ex = _nxt_ex
                        if _ex_states is None:
                            break
                        _s_lo_nd = -((self.n_tasks - _t_ex) - _kap_o)
                        _s_hi_nd = (self.n_tasks - _t_ex) - _kap_w
                        if not _is_last_w:
                            _ex_states = {
                                (se, ww, wo)
                                for se, ww, wo, crw, cro in _cur_ex
                                if (not crw) and (not cro) and (_s_lo_nd <= se <= _s_hi_nd)
                            }
                            if not _ex_states:
                                _ex_done = True
                                _ex_ok = False
                                break
                        else:
                            _ex_done = True
                            _ex_ok = any(
                                crw and (not cro) and (_s_lo_nd <= se <= _s_hi_nd)
                                for se, _ww, _wo, crw, cro in _cur_ex
                            )
                    if _ex_done:
                        _stop_ok = _ex_ok
                    else:
                        _ws: Dict[int, Tuple[Fr, Fr, bool, Fr]] = {0: (Fr(1, 1), Fr(1, 1), False, Fr(1, 1))}
                        _t_done = 0
                        _stop_ok = False
                        for _w_i in range(1, self.paid_waves + 1):
                            _steps_w = min(fw_rows_full, self.paid_tasks - _t_done)
                            if _steps_w <= 0:
                                _stop_ok = False
                                break
                            _is_last_w = _w_i == self.paid_waves
                            if _is_last_w and self.globally_determined:
                                # `bounds.global_exact_winner()` runs BEFORE statistical updates on wave W (certifier.py:538)!
                                _t_end_g = _t_done + _steps_w
                                _s_hi_g = (self.n_tasks - _t_end_g) - _kap_w
                                _stop_ok = bool(_ws) and (max(_ws.keys()) + _steps_w > _s_hi_g)
                                break
                            _cur_w: Dict[Tuple[int, bool], Tuple[Fr, Fr, bool, Fr]] = {
                                (s_k, False): v_k for s_k, v_k in _ws.items()
                            }
                            for _ in range(_steps_w):
                                _t_done += 1
                                _rem_r = self.n_tasks - _t_done + 1
                                _nxt_w: Dict[Tuple[int, bool], Tuple[Fr, Fr, bool, Fr]] = {}
                                for (sp, cr_p), (mn_w, mx_w, st_lt, mn_o) in _cur_w.items():
                                    num_w = _rem_r - sp - _kap_w
                                    num_o = _rem_r + sp - _kap_o
                                    for ds_w in (-1, 0, 1):
                                        sn = sp + ds_w
                                        if 0 < num_w < 2 * _rem_r:
                                            fac_w = _ec_rp + _e_rp * Fr(_rem_r * (1 + ds_w), num_w)
                                            n_mn_w = mn_w * fac_w
                                            n_mx_w = mx_w * fac_w
                                            n_st_lt = st_lt
                                            can_cr = (n_mx_w > _th_rp) if n_st_lt else (n_mx_w >= _th_rp)
                                            must_cr = n_mn_w >= _th_rp
                                        else:
                                            n_mn_w, n_mx_w, n_st_lt = mn_w, mx_w, st_lt
                                            can_cr, must_cr = False, False
                                        if 0 < num_o < 2 * _rem_r:
                                            fac_o = _ec_rp + _e_rp * Fr(_rem_r * (1 - ds_w), num_o)
                                            n_mn_o = mn_o * fac_o
                                        else:
                                            n_mn_o = mn_o
                                        hit_ex_w = sn > (self.n_tasks - _t_done) - _kap_w
                                        opts_n: List[Tuple[bool, Fr, Fr, bool]] = []
                                        if cr_p:
                                            opts_n.append((True, n_mn_w, n_mx_w, n_st_lt))
                                        else:
                                            if not must_cr:
                                                if (n_mx_w > _th_rp) or (n_mx_w == _th_rp and not n_st_lt):
                                                    opts_n.append((False, n_mn_w, _th_rp, True))
                                                else:
                                                    opts_n.append((False, n_mn_w, n_mx_w, n_st_lt))
                                            if can_cr and not hit_ex_w:
                                                opts_n.append((True, max(n_mn_w, _th_rp), n_mx_w, n_st_lt))
                                        for cr_n, c_mn, c_mx, c_st in opts_n:
                                            key_n = (sn, cr_n)
                                            old_n = _nxt_w.get(key_n)
                                            if old_n is None:
                                                _nxt_w[key_n] = (c_mn, c_mx, c_st, n_mn_o)
                                            else:
                                                o_mn, o_mx, o_st, o_mno = old_n
                                                b_mn = c_mn if c_mn < o_mn else o_mn
                                                b_mno = n_mn_o if n_mn_o < o_mno else o_mno
                                                if c_mx > o_mx:
                                                    b_mx, b_st = c_mx, c_st
                                                elif o_mx > c_mx:
                                                    b_mx, b_st = o_mx, o_st
                                                else:
                                                    b_mx, b_st = c_mx, (c_st and o_st)
                                                _nxt_w[key_n] = (b_mn, b_mx, b_st, b_mno)
                                _cur_w = _nxt_w
                            _s_lo_nd = -((self.n_tasks - _t_done) - _kap_o)
                            _s_hi_nd = (self.n_tasks - _t_done) - _kap_w
                            if not _is_last_w:
                                _ws = {
                                    s_e: val_e
                                    for (s_e, cr_e), val_e in _cur_w.items()
                                    if (not cr_e) and (_s_lo_nd <= s_e <= _s_hi_nd) and (val_e[3] < _th_rp)
                                }
                                if not _ws:
                                    _stop_ok = False
                                    break
                            else:
                                _stop_ok = any(
                                    cr_e and (_s_lo_nd <= s_e <= _s_hi_nd)
                                    for (s_e, cr_e) in _cur_w.keys()
                                )
                    if not _stop_ok:
                        raise ValueError(
                            f"Impossible SealedCohortRecord stopping provenance for final_action='row_poll' "
                            f"(N={self.n_tasks}, M=2, winner={self.winner}, paid_waves={self.paid_waves}, "
                            f"paid_tasks={self.paid_tasks}, delta={self.delta_rational}, eta={self.eta_rational}, "
                            f"early_certificate={self.early_certificate}, globally_determined={self.globally_determined}): "
                            f"no unstopped binary path realizes this stopping event at wave {self.paid_waves}."
                        )
        elif self.final_action == "cell_poll":
            fw_cells = min(self.b_cells, self.n_tasks * self.n_candidates)
            fw_min_tasks = (fw_cells + self.n_candidates - 1) // self.n_candidates
            if (
                self.paid_cells < fw_cells
                or self.max_executed_batch < fw_cells
                or self.paid_tasks < fw_min_tasks
                or (self.paid_waves == 1 and (self.paid_cells != fw_cells or self.max_executed_batch != fw_cells))
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord wave-1 floor for final_action='cell_poll' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}): Wave 1 buys "
                    f"{fw_cells} cells (>= {fw_min_tasks} tasks), got paid_tasks={self.paid_tasks}, "
                    f"paid_cells={self.paid_cells}, paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                )
            if self.used_completion:
                # Without a main-loop statistical elimination, the true full-matrix winner never leaves `live`,
                # so `live` never empties and when `pool == []` every survivor already has all N rows revealed
                # (`missing == []`, `did_complete=False`). Since completion buys >= 1 additional cell & wave,
                # a statistical elimination MUST be attainable in <= min(2*N, paid_cells - 1) main-loop cells!
                t_stat_comp_cp, stat_thresh_comp_cp = _min_stat_elim_steps(min(2 * self.n_tasks, self.paid_cells - 1))
                if t_stat_comp_cp is None:
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion for final_action='cell_poll' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, delta={self.delta_rational}, "
                        f"eta={self.eta_rational}, paid_cells={self.paid_cells}): used_completion=True requires an "
                        f"attainable main-loop statistical elimination (threshold {stat_thresh_comp_cp}) within <= {self.paid_cells - 1} cells."
                    )
                min_comp_waves_cp = ((t_stat_comp_cp + self.b_cells - 1) // self.b_cells) + 1
                if self.paid_waves < min_comp_waves_cp or self.paid_cells < t_stat_comp_cp + 1:
                    raise ValueError(
                        f"Impossible SealedCohortRecord completion wave/cell floor for final_action='cell_poll' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, t_stat_min={t_stat_comp_cp}): "
                        f"used_completion=True requires paid_waves >= {min_comp_waves_cp} and paid_cells >= {t_stat_comp_cp + 1}, "
                        f"got paid_waves={self.paid_waves}, paid_cells={self.paid_cells}."
                    )
                _validate_completion_wave_capacity(fw_cells, self.b_cells, fw_cells == self.b_cells)
                if self.n_candidates == 2:
                    exp_w_cp2 = (self.paid_cells + self.b_cells - 1) // self.b_cells
                    if (
                        self.used_statistical_elimination
                        or not self.globally_determined
                        or self.paid_waves != exp_w_cp2
                        or self.max_executed_batch != self.b_cells
                        or (self.paid_cells < 2 * self.n_tasks and self.paid_cells % self.b_cells != 0)
                    ):
                        raise ValueError(
                            f"Impossible SealedCohortRecord M=2 completion for final_action='cell_poll' "
                            f"(N={self.n_tasks}, b_cells={self.b_cells}): requires globally_determined=True, "
                            f"used_statistical_elimination=False, paid_waves={exp_w_cp2}, max_executed_batch={self.b_cells}"
                            f"{' and paid_cells % b_cells == 0' if self.paid_cells < 2 * self.n_tasks else ''}, "
                            f"got paid_waves={self.paid_waves}, paid_cells={self.paid_cells}, "
                            f"max_executed_batch={self.max_executed_batch}."
                        )
            else:
                exp_waves_nc = (self.paid_cells + self.b_cells - 1) // self.b_cells
                if self.paid_waves != exp_waves_nc or (self.paid_waves >= 2 and self.max_executed_batch != self.b_cells):
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave capacity for final_action='cell_poll' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"non-completion cell_poll requires paid_waves == ceil(paid_cells/b_cells)={exp_waves_nc}, "
                        f"got paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                    )
                # Exact short-final-wave exhaustion rule (certifier.py:692-709):
                # Every non-completion cell_poll wave buys min(b_cells, len(pool)) over >= 2 live candidates,
                # so a short final wave (< b_cells) can only occur when ALL remaining cells across >= 2 live
                # columns are exhausted -> paid_tasks == N and paid_cells >= 2 * N!
                if (self.paid_cells % self.b_cells != 0) and (
                    self.paid_tasks != self.n_tasks or self.paid_cells < 2 * self.n_tasks
                ):
                    raise ValueError(
                        f"Impossible SealedCohortRecord short final wave for final_action='cell_poll' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"a partial final wave ({self.paid_cells % self.b_cells} < {self.b_cells} cells) can only occur "
                        f"when all remaining cells across >= 2 live candidates are exhausted (requires paid_tasks == "
                        f"{self.n_tasks} and paid_cells >= {2 * self.n_tasks}, got paid_tasks={self.paid_tasks}, "
                        f"paid_cells={self.paid_cells})."
                    )
        elif self.final_action == "lazy_row":
            assert self.p1_wave1_positive_units is not None
            fw_rows_full = self.b_cells // self.n_candidates
            fw_rows = min(self.p1_wave1_positive_units, fw_rows_full)
            fw_cells = fw_rows * self.n_candidates
            extra_rows = max(0, self.paid_tasks - fw_rows)
            partial_row_slack_lr = (
                1
                if (
                    self.used_completion
                    and extra_rows >= 1
                    and not (self.n_candidates == 2 and self.b_cells % 2 == 0)
                )
                else 0
            )
            min_total_row_cells = fw_cells + 2 * extra_rows - partial_row_slack_lr
            if (
                self.paid_tasks < fw_rows
                or self.paid_cells < min_total_row_cells
                or self.max_executed_batch < fw_cells
                or (self.paid_waves == 1 and (self.paid_tasks != fw_rows or self.paid_cells != fw_cells or self.max_executed_batch != fw_cells))
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord wave-1 floor / row floor for final_action='lazy_row' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, "
                    f"p1_pos_rows={self.p1_wave1_positive_units}, used_completion={self.used_completion}): "
                    f"Wave 1 buys {fw_rows} rows ({fw_cells} cells) and {extra_rows} additional row(s) require "
                    f"paid_cells >= {min_total_row_cells}, got paid_tasks={self.paid_tasks}, "
                    f"paid_cells={self.paid_cells}, paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                )
            if self.used_completion and fw_rows_full >= 1:
                min_mid_cells = min((self.b_cells // s) * s for s in range(2, self.n_candidates + 1))
                _validate_completion_wave_capacity(fw_cells, min_mid_cells, fw_rows == fw_rows_full)
            if not self.used_completion and (
                self.paid_tasks > self.p1_wave1_positive_units
                or self.paid_cells > self.p1_wave1_positive_units * self.n_candidates
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord positive-support ceiling for final_action='lazy_row' "
                    f"(used_completion=False, p1_pos_rows={self.p1_wave1_positive_units}, M={self.n_candidates}): "
                    f"CPPS excludes zero-weight rows, so paid_tasks={self.paid_tasks} must be <= {self.p1_wave1_positive_units} "
                    f"and paid_cells={self.paid_cells} <= {self.p1_wave1_positive_units * self.n_candidates}."
                )
            if not self.used_completion and self.paid_cells > 0:
                if not any(self.max_executed_batch % k == 0 for k in range(2, self.n_candidates + 1)):
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave batch size for final_action={self.final_action!r} "
                        f"(M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"max_executed_batch={self.max_executed_batch} is not divisible by any valid survivor count k in 2..{self.n_candidates}."
                    )
            # Exact first-elimination locked prefix theorem for lazy_row CPPS (certifier.py:859-960):
            # Regardless of cheap matrix `ch`, `U_rem_0[rv] - h_map[rv] = N - kappa >= N - 1`, and each
            # revealed row decreases that margin by at most 2, so NO deterministic elimination can occur
            # before `t_det_min = ceil(N/2)` rows; and NO statistical elimination can occur before
            # `t_stat_before_det` rows where the universal CPPS wealth upper bound reaches 1/delta.
            # Hence the first `w_lock_lr` waves MUST ALL run at full k = M survivors!
            t_det_min_lr = (self.n_tasks + 1) // 2
            t_cap_lr = min(self.p1_wave1_positive_units, t_det_min_lr)
            t_stat_before_det_lr, _ = _min_stat_elim_steps(t_cap_lr)
            t_first_elim_lr = t_stat_before_det_lr if t_stat_before_det_lr is not None else t_cap_lr
            w_lock_lr = (t_first_elim_lr + fw_rows_full - 1) // fw_rows_full if fw_rows_full >= 1 else 1
            locked_rows_lr = min(self.p1_wave1_positive_units, w_lock_lr * fw_rows_full)
            locked_cells_lr = locked_rows_lr * self.n_candidates
            if (
                self.paid_waves < w_lock_lr
                or self.paid_tasks < locked_rows_lr
                or self.paid_cells < locked_cells_lr
                or (
                    self.paid_waves == w_lock_lr
                    and (
                        self.used_completion
                        or self.paid_tasks != locked_rows_lr
                        or self.paid_cells != locked_cells_lr
                        or self.max_executed_batch != fw_cells
                    )
                )
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord locked-prefix wave floor for final_action='lazy_row' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, P_1={self.p1_wave1_positive_units}, "
                    f"b_cells={self.b_cells}, delta={self.delta_rational}, eta={self.eta_rational}): "
                    f"no rival elimination is possible before {t_first_elim_lr} positive row(s), so the first "
                    f"{w_lock_lr} wave(s) MUST run at k={self.n_candidates} (requires paid_waves >= {w_lock_lr}, "
                    f"paid_tasks >= {locked_rows_lr}, paid_cells >= {locked_cells_lr}), got "
                    f"paid_waves={self.paid_waves}, paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, "
                    f"max_executed_batch={self.max_executed_batch}."
                )
            if (
                self.used_completion
                and self.n_candidates == 2
                and self.p1_wave1_positive_units == self.n_tasks
            ):
                # Exact full-support M=2 theorem (certifier.py:859-990): with 1 rival and every row in
                # positive support, either the sole rival latches (immediate early_certificate or
                # global_exact_winner -> used_completion=False), or the main loop runs until all N rows
                # are revealed (`missing == []` -> used_completion=False)!
                raise ValueError(
                    f"Impossible SealedCohortRecord completion for final_action='lazy_row' "
                    f"(N={self.n_tasks}, M=2, p1_pos_rows={self.p1_wave1_positive_units} == N): "
                    f"with a single rival and full positive row support, used_completion=True is unreachable."
                )
            elif (
                self.used_completion
                and self.n_candidates == 2
                and self.p1_wave1_positive_units < self.n_tasks
                and fw_rows_full >= 1
            ):
                # Exact M=2 lazy_row completion theorem (certifier.py:410-468, 859-990):
                # With a single rival, completion runs iff the sole rival never latches and the
                # main loop exhausts all P_1 positive rows in W_main = ceil(P_1 / r_full) waves
                # (2 * P_1 cells), then `_chunked_survivor_completion` reveals missing rows in
                # chunks of b_cells (touching exact `(C_comp + 1) // 2` new rows).
                w_main_lr = (self.p1_wave1_positive_units + fw_rows_full - 1) // fw_rows_full
                c_main_lr = 2 * self.p1_wave1_positive_units
                w_comp_lr = self.paid_waves - w_main_lr
                c_comp_lr = self.paid_cells - c_main_lr
                rem_missing_lr = 2 * (self.n_tasks - self.p1_wave1_positive_units)
                exp_tasks_lr = self.p1_wave1_positive_units + (c_comp_lr + 1) // 2
                if (
                    self.used_statistical_elimination
                    or not self.globally_determined
                    or w_comp_lr < 1
                    or c_comp_lr < 1
                    or c_comp_lr > rem_missing_lr
                    or self.paid_tasks != exp_tasks_lr
                ):
                    raise ValueError(
                        f"Impossible SealedCohortRecord M=2 completion for final_action='lazy_row' "
                        f"(N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, b_cells={self.b_cells}): "
                        f"requires globally_determined=True, used_statistical_elimination=False, "
                        f"W_comp >= 1, 1 <= C_comp <= {rem_missing_lr}, paid_tasks={exp_tasks_lr}, "
                        f"got paid_waves={self.paid_waves} (W_main={w_main_lr}), paid_cells={self.paid_cells} "
                        f"(C_main={c_main_lr}), paid_tasks={self.paid_tasks}."
                    )
                if self.paid_cells < 2 * self.n_tasks:
                    if c_comp_lr != w_comp_lr * self.b_cells or self.max_executed_batch != self.b_cells:
                        raise ValueError(
                            f"Impossible SealedCohortRecord M=2 non-exhausting completion wave size for "
                            f"final_action='lazy_row' (N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, "
                            f"b_cells={self.b_cells}): every completion wave before full 2*N exhaustion MUST "
                            f"buy exactly b_cells={self.b_cells} cells (requires C_comp={w_comp_lr * self.b_cells} "
                            f"and max_executed_batch={self.b_cells}), got C_comp={c_comp_lr}, "
                            f"max_executed_batch={self.max_executed_batch}."
                        )
                else:
                    exp_w_comp_lr = (rem_missing_lr + self.b_cells - 1) // self.b_cells
                    exp_mx_lr = max(
                        min(fw_rows_full, self.p1_wave1_positive_units) * 2,
                        min(self.b_cells, rem_missing_lr),
                    )
                    if w_comp_lr != exp_w_comp_lr or self.max_executed_batch != exp_mx_lr:
                        raise ValueError(
                            f"Impossible SealedCohortRecord M=2 full-exhaustion completion for "
                            f"final_action='lazy_row' (N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, "
                            f"b_cells={self.b_cells}): requires paid_waves={w_main_lr + exp_w_comp_lr} and "
                            f"max_executed_batch={exp_mx_lr}, got paid_waves={self.paid_waves}, "
                            f"max_executed_batch={self.max_executed_batch}."
                        )
            if not self.used_completion and self.paid_waves >= 2 and fw_rows_full >= 1:
                min_mid_cells = min((self.b_cells // s) * s for s in range(2, self.n_candidates + 1))
                min_w_cells = fw_rows_full * self.n_candidates + (self.paid_waves - 2) * min_mid_cells + 2
                min_w_rows = (self.paid_waves - 1) * fw_rows_full + 1
                if fw_rows < fw_rows_full or self.paid_cells < min_w_cells or self.paid_tasks < min_w_rows:
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave capacity for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"paid_waves={self.paid_waves} requires paid_cells >= {min_w_cells} and paid_tasks >= {min_w_rows}, "
                        f"got paid_cells={self.paid_cells}, paid_tasks={self.paid_tasks}."
                    )
                if not _row_noncompletion_waves_feasible(
                    self.paid_waves,
                    self.paid_tasks,
                    self.paid_cells,
                    self.max_executed_batch,
                    fw_rows,
                    fw_cells,
                    locked_m_waves=w_lock_lr,
                ):
                    part_lbl = "2-wave partition" if self.paid_waves == 2 else "wave/task/survivor partition"
                    raise ValueError(
                        f"Impossible SealedCohortRecord {part_lbl} for final_action={self.final_action!r} "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, fw_rows={fw_rows}, fw_cells={fw_cells}): "
                        f"no non-increasing survivor wave sequence realizes paid_waves={self.paid_waves}, "
                        f"paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, max_executed_batch={self.max_executed_batch}."
                    )
                if self.paid_waves >= 3:
                    if fw_cells + (self.paid_waves - 1) * self.max_executed_batch < self.paid_cells:
                        raise ValueError(
                            f"Impossible SealedCohortRecord wave upper bound for final_action={self.final_action!r}: "
                            f"fw_cells={fw_cells} + {self.paid_waves - 1}*{self.max_executed_batch} < paid_cells={self.paid_cells}."
                        )
                    if self.max_executed_batch > fw_cells:
                        min_other_cells = (self.paid_waves - 3) * min_mid_cells + 2
                        min_max_rows = (self.max_executed_batch + self.n_candidates - 1) // self.n_candidates
                        if (
                            fw_cells + self.max_executed_batch + min_other_cells > self.paid_cells
                            or fw_rows + min_max_rows + (self.paid_waves - 2) > self.paid_tasks
                        ):
                            raise ValueError(
                                f"Impossible SealedCohortRecord max_executed_batch={self.max_executed_batch} for "
                                f"final_action={self.final_action!r} (fw_cells={fw_cells}, paid_cells={self.paid_cells}, "
                                f"paid_tasks={self.paid_tasks}, paid_waves={self.paid_waves})."
                            )
        elif self.final_action == "atomic_cell":
            assert self.p1_wave1_positive_units is not None
            fw_cells = min(self.b_cells, self.p1_wave1_positive_units)
            fw_min_tasks = (fw_cells + self.n_candidates - 1) // self.n_candidates
            if (
                self.paid_cells < fw_cells
                or self.max_executed_batch < fw_cells
                or self.paid_tasks < fw_min_tasks
                or (self.paid_waves == 1 and (self.paid_cells != fw_cells or self.max_executed_batch != fw_cells))
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord wave-1 floor for final_action='atomic_cell' "
                    f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, "
                    f"p1_pos_cells={self.p1_wave1_positive_units}): Wave 1 buys {fw_cells} cells (>= {fw_min_tasks} tasks), "
                    f"got paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells}, "
                    f"paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                )
            if not self.used_completion and self.paid_cells > self.p1_wave1_positive_units:
                raise ValueError(
                    f"Impossible SealedCohortRecord positive-support ceiling for final_action='atomic_cell' "
                    f"(used_completion=False, p1_pos_cells={self.p1_wave1_positive_units}): "
                    f"CPPS excludes zero-weight cells, so paid_cells={self.paid_cells} must be <= {self.p1_wave1_positive_units}."
                )
            if self.used_completion:
                _validate_completion_wave_capacity(fw_cells, self.b_cells, fw_cells == self.b_cells)
                if self.p1_wave1_positive_units == self.n_tasks * self.n_candidates:
                    # Exact full-support theorem for atomic_cell (certifier.py:1015-1152):
                    # P_1 == N*M iff ch[i][w_hat]==1 and ch[i][rv]==0 for EVERY row i and rival rv,
                    # so EVERY cell of w_hat and EVERY live rival has positive weight!
                    # - For M == 2: the sole rival either latches (immediate early/global return,
                    #   used_completion=False) or the main loop reveals all 2*N cells (`missing == []`).
                    # - For M >= 3: without a main-loop statistical elimination, the true winner c*
                    #   never leaves [w_hat]+live and all cells of every survivor are revealed before
                    #   loop exit (`missing == []`, `did_complete=False`).
                    if self.n_candidates == 2:
                        raise ValueError(
                            f"Impossible SealedCohortRecord completion for final_action='atomic_cell' "
                            f"(N={self.n_tasks}, M=2, p1_pos_cells={self.p1_wave1_positive_units} == N*M): "
                            f"with a single rival and full positive cell support, used_completion=True is unreachable."
                        )
                    t_stat_ac_comp, stat_thresh_ac_comp = _min_stat_elim_steps(
                        min(2 * self.n_tasks, self.paid_cells - 1)
                    )
                    if t_stat_ac_comp is None:
                        raise ValueError(
                            f"Impossible SealedCohortRecord completion for final_action='atomic_cell' "
                            f"(N={self.n_tasks}, M={self.n_candidates}, p1_pos_cells={self.p1_wave1_positive_units} == N*M, "
                            f"delta={self.delta_rational}, eta={self.eta_rational}, paid_cells={self.paid_cells}): "
                            f"full-support used_completion=True requires an attainable main-loop statistical elimination "
                            f"(threshold {stat_thresh_ac_comp}) within <= {self.paid_cells - 1} cells."
                        )
                    min_comp_waves_ac = ((t_stat_ac_comp + self.b_cells - 1) // self.b_cells) + 1
                    if self.paid_waves < min_comp_waves_ac or self.paid_cells < t_stat_ac_comp + 1:
                        raise ValueError(
                            f"Impossible SealedCohortRecord completion wave/cell floor for final_action='atomic_cell' "
                            f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, t_stat_min={t_stat_ac_comp}): "
                            f"full-support used_completion=True requires paid_waves >= {min_comp_waves_ac} and "
                            f"paid_cells >= {t_stat_ac_comp + 1}, got paid_waves={self.paid_waves}, paid_cells={self.paid_cells}."
                        )
                elif self.n_candidates == 2:
                    # Exact M=2 atomic_cell completion theorem (certifier.py:410-468, 1036-1152):
                    # With a single rival and P_1 < 2*N, completion runs iff the sole rival never latches
                    # and the main loop exhausts all P_1 positive cells in W_main = ceil(P_1 / b_cells)
                    # waves, then `_chunked_survivor_completion` reveals missing cells in chunks of b_cells.
                    w_main_ac = (self.p1_wave1_positive_units + self.b_cells - 1) // self.b_cells
                    w_comp_ac = self.paid_waves - w_main_ac
                    c_comp_ac = self.paid_cells - self.p1_wave1_positive_units
                    rem_missing_ac = 2 * self.n_tasks - self.p1_wave1_positive_units
                    if (
                        self.used_statistical_elimination
                        or not self.globally_determined
                        or w_comp_ac < 1
                        or c_comp_ac < 1
                        or c_comp_ac > rem_missing_ac
                    ):
                        raise ValueError(
                            f"Impossible SealedCohortRecord M=2 completion for final_action='atomic_cell' "
                            f"(N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, b_cells={self.b_cells}): "
                            f"requires globally_determined=True, used_statistical_elimination=False, "
                            f"W_comp >= 1, 1 <= C_comp <= {rem_missing_ac}, got paid_waves={self.paid_waves} "
                            f"(W_main={w_main_ac}), paid_cells={self.paid_cells} (C_main={self.p1_wave1_positive_units})."
                        )
                    if self.paid_cells < 2 * self.n_tasks:
                        if c_comp_ac != w_comp_ac * self.b_cells or self.max_executed_batch != self.b_cells:
                            raise ValueError(
                                f"Impossible SealedCohortRecord M=2 non-exhausting completion wave size for "
                                f"final_action='atomic_cell' (N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, "
                                f"b_cells={self.b_cells}): every completion wave before full 2*N exhaustion MUST "
                                f"buy exactly b_cells={self.b_cells} cells (requires C_comp={w_comp_ac * self.b_cells} "
                                f"and max_executed_batch={self.b_cells}), got C_comp={c_comp_ac}, "
                                f"max_executed_batch={self.max_executed_batch}."
                            )
                    else:
                        exp_w_comp_ac = (rem_missing_ac + self.b_cells - 1) // self.b_cells
                        exp_mx_ac = max(
                            min(self.b_cells, self.p1_wave1_positive_units),
                            min(self.b_cells, rem_missing_ac),
                        )
                        if w_comp_ac != exp_w_comp_ac or self.max_executed_batch != exp_mx_ac:
                            raise ValueError(
                                f"Impossible SealedCohortRecord M=2 full-exhaustion completion for "
                                f"final_action='atomic_cell' (N={self.n_tasks}, P_1={self.p1_wave1_positive_units}, "
                                f"b_cells={self.b_cells}): requires paid_waves={w_main_ac + exp_w_comp_ac} and "
                                f"max_executed_batch={exp_mx_ac}, got paid_waves={self.paid_waves}, "
                                f"max_executed_batch={self.max_executed_batch}."
                            )
            else:
                exp_waves_nc = (self.paid_cells + self.b_cells - 1) // self.b_cells
                if self.paid_waves != exp_waves_nc or (self.paid_waves >= 2 and self.max_executed_batch != self.b_cells):
                    raise ValueError(
                        f"Impossible SealedCohortRecord wave capacity for final_action='atomic_cell' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, used_completion=False): "
                        f"non-completion atomic_cell requires paid_waves == ceil(paid_cells/b_cells)={exp_waves_nc}, "
                        f"got paid_waves={self.paid_waves}, max_executed_batch={self.max_executed_batch}."
                    )
                # Exact short-final-wave exhaustion theorem (certifier.py:1014-1021, 1055-1064):
                # P_1 = S_w + sum_{rv != w_hat} Z_rv with Z_rv <= N, S_w <= N, and S_w + Z_rv >= N.
                # Therefore EVERY live rival rv_0 has initial positive support
                # |U_init(rv_0)| = S_w + Z_{rv_0} >= max(N, P_1 - (M - 2) * N) spanning at least
                # max(ceil(|U_init(rv_0)| / 2), P_1 - (M - 1) * N) distinct tasks.
                # A short final wave (< b_cells) exhausts all remaining positive cells of every live rival!
                min_short_cells = max(
                    self.n_tasks,
                    self.p1_wave1_positive_units - (self.n_candidates - 2) * self.n_tasks,
                )
                min_short_tasks = max(
                    1,
                    (min_short_cells + 1) // 2,
                    self.p1_wave1_positive_units - (self.n_candidates - 1) * self.n_tasks,
                )
                if (self.paid_cells % self.b_cells != 0) and (
                    self.paid_cells < min_short_cells or self.paid_tasks < min_short_tasks
                ):
                    raise ValueError(
                        f"Impossible SealedCohortRecord short final wave for final_action='atomic_cell' "
                        f"(N={self.n_tasks}, M={self.n_candidates}, b_cells={self.b_cells}, "
                        f"p1_pos_cells={self.p1_wave1_positive_units}, used_completion=False): "
                        f"a partial final wave must exhaust >= {min_short_cells} positive cells across "
                        f">= {min_short_tasks} tasks, got paid_cells={self.paid_cells}, paid_tasks={self.paid_tasks}."
                    )
        # Exact universal statistical-elimination maximum-wealth floor (Theorem 1 / certifier.py):
        # Under unit row weights (rw[i] == 1), every statistical elimination requires some active
        # supermartingale wealth W to reach `thresh` (`(M-1)/delta` for polling, `1/delta` for CPPS)
        # across the executed draws. Using the exact per-step upper bounds on (w_act / w_i, b_val, D_val)
        # (with D_0 = N - kappa >= N - 1 identically across all cheap matrices and tie ranks), reject
        # any receipt claiming `used_statistical_elimination=True` whose universal max attainable wealth
        # is strictly below `thresh`.
        if self.final_action == "row_poll":
            if self.paid_tasks == self.n_tasks and self.early_certificate:
                raise ValueError(
                    f"Contradictory SealedCohortRecord for final_action='row_poll': when paid_tasks == n_tasks "
                    f"({self.n_tasks}), every survivor has all rows evaluated so early_certificate must be False."
                )
            if (
                not self.used_completion
                and self.determined_among_survivors
                and not self.globally_determined
                and self.paid_cells == self.n_candidates * self.paid_tasks
            ):
                raise ValueError(
                    f"Impossible SealedCohortRecord for final_action='row_poll': paid_cells={self.paid_cells} "
                    f"equals M*paid_tasks ({self.n_candidates}*{self.paid_tasks}), so no arm was dropped on any "
                    f"prior wave and determined_among_survivors=True implies globally_determined=True."
                )
        if self.used_statistical_elimination and self.final_action in (
            "row_poll", "cell_poll", "lazy_row", "atomic_cell"
        ):
            if self.final_action == "row_poll":
                n_stat_steps = self.paid_tasks
            elif self.final_action == "cell_poll":
                n_stat_steps = min(self.paid_cells, 2 * self.n_tasks)
            elif self.final_action == "lazy_row":
                assert self.p1_cpps_max_rival_pos_units is not None
                n_stat_steps = min(self.paid_tasks, self.p1_cpps_max_rival_pos_units)
            else:  # atomic_cell
                assert self.p1_cpps_max_rival_pos_units is not None
                n_stat_steps = min(self.paid_cells, self.p1_cpps_max_rival_pos_units)
            stat_min_step, stat_thresh = _min_stat_elim_steps(n_stat_steps)
            if stat_min_step is None:
                raise ValueError(
                    f"Impossible SealedCohortRecord statistical elimination for final_action={self.final_action!r}: "
                    f"N={self.n_tasks}, M={self.n_candidates}, delta={self.delta_rational}, eta={self.eta_rational}, "
                    f"paid_tasks={self.paid_tasks}, paid_cells={self.paid_cells} cannot attain threshold {stat_thresh}."
                )
            if self.final_action == "row_poll" and self.early_certificate:
                _rp_has_hi_u = any(
                    self.tie_ranks[c] < self.tie_ranks[self.winner]
                    for c in range(self.n_candidates)
                    if c != self.winner
                )
                if _rp_has_hi_u and self.paid_tasks < (self.n_tasks // 2) + 1:
                    _hi_min_st, _hi_th = _min_stat_elim_steps(self.paid_tasks, force_d0=self.n_tasks)
                    if _hi_min_st is None:
                        raise ValueError(
                            f"Impossible SealedCohortRecord early_certificate=True for final_action='row_poll' "
                            f"(N={self.n_tasks}, M={self.n_candidates}, winner={self.winner}, paid_tasks={self.paid_tasks}): "
                            f"cannot statistically eliminate higher-priority rival (d0=N wealth < {_hi_th})."
                        )
        if self.predicted_post_p1_residency is not None:
            f_pred = _validate_unit_float(
                self.predicted_post_p1_residency, "predicted_post_p1_residency", allow_fraction=False
            )
            object.__setattr__(self, "predicted_post_p1_residency", float(f_pred))
        for fname in (
            "stage0_wall_ms", "stage1_wall_ms", "p1_reported_ms",
            "execution_reported_ms", "controller_wall_ms", "total_critical_path_ms",
        ):
            _validate_finite_nonneg(getattr(self, fname), fname, allow_fraction=False)
        # Reconcile total_critical_path_ms against single-domain provenance components!
        if self.post_p1_cache is None and float(self.p1_reported_ms) != 0.0:
            raise ValueError(
                f"Contradictory SealedCohortRecord timing: post_p1_cache is None yet p1_reported_ms={self.p1_reported_ms}."
            )
        if self.stage0_action == "bypassed" and float(self.stage0_wall_ms) != 0.0:
            raise ValueError(
                f"Contradictory SealedCohortRecord timing: stage0_action='bypassed' yet stage0_wall_ms={self.stage0_wall_ms}."
            )
        if self.selector_seed_stage1 is None and float(self.stage1_wall_ms) != 0.0:
            raise ValueError(
                f"Contradictory SealedCohortRecord timing: selector_seed_stage1 is None yet stage1_wall_ms={self.stage1_wall_ms}."
            )
        if self.timing_provenance == "measured_wall":
            if not math.isclose(
                float(self.total_critical_path_ms), float(self.controller_wall_ms), rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Contradictory SealedCohortRecord measured_wall timing: total_critical_path_ms="
                    f"{self.total_critical_path_ms} != controller_wall_ms={self.controller_wall_ms}."
                )
            measured_parts_ms = (
                float(self.stage0_wall_ms)
                + float(self.stage1_wall_ms)
                + float(self.p1_reported_ms)
                + float(self.execution_reported_ms)
            )
            if float(self.controller_wall_ms) + 1e-6 < measured_parts_ms:
                raise ValueError(
                    f"Contradictory SealedCohortRecord measured_wall timing: controller_wall_ms="
                    f"{self.controller_wall_ms} < stage0+stage1+p1+execution reported ms ({measured_parts_ms})."
                )
        else:
            exp_sim_total = float(self.p1_reported_ms) + float(self.execution_reported_ms)
            if not math.isclose(
                float(self.total_critical_path_ms), exp_sim_total, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Contradictory SealedCohortRecord simulated_model timing: total_critical_path_ms="
                    f"{self.total_critical_path_ms} != p1_reported_ms + execution_reported_ms ({exp_sim_total})."
                )
        if self.reference_eval_wall_ms is not None:
            _validate_finite_nonneg(self.reference_eval_wall_ms, "reference_eval_wall_ms", allow_fraction=False)
        if type(self.pre_p1_cache) is not CacheResidencySnapshot or self.pre_p1_cache.phase != "pre_p1":
            raise ValueError("pre_p1_cache must be exact CacheResidencySnapshot(phase='pre_p1').")
        _revalidate_exact_dataclass(self.pre_p1_cache, CacheResidencySnapshot)
        if self.post_p1_cache is not None:
            if type(self.post_p1_cache) is not CacheResidencySnapshot or self.post_p1_cache.phase != "post_p1":
                raise ValueError("post_p1_cache must be None or exact CacheResidencySnapshot(phase='post_p1').")
            _revalidate_exact_dataclass(self.post_p1_cache, CacheResidencySnapshot)
        if type(self.post_exec_cache) is not CacheResidencySnapshot or self.post_exec_cache.phase != "post_exec":
            raise ValueError("post_exec_cache must be exact CacheResidencySnapshot(phase='post_exec').")
        _revalidate_exact_dataclass(self.post_exec_cache, CacheResidencySnapshot)


class CohortExecutionBackend:
    """
    Abstract cohort execution backend with explicit regime capability, timing provenance,
    per-run reset hook, authenticated full-cohort receipt, and public residency treatment interface.
    """
    supported_regimes: FrozenSet[str] = frozenset()
    timing_provenance: str = "measured_wall"
    backend_revision: str = "unspecified"
    cache_counter_scope: str = "per_cohort"

    def begin_cohort_run(self, cohort_id: str, tasks: Tuple[TaskDescriptor, ...]) -> None:
        """Reset per-run private DB / batch telemetry while preserving persistent KV cache state."""
        return None

    def observe_cache(self, phase: str) -> CacheResidencySnapshot:
        raise NotImplementedError

    def run_p1_proxy(
        self, tasks: Tuple[TaskDescriptor, ...]
    ) -> Tuple[Tuple[Tuple[int, ...], ...], float, CacheResidencySnapshot]:
        raise NotImplementedError

    def execute_cell_batch(
        self, tasks: Tuple[TaskDescriptor, ...], batch: List[Tuple[int, int]]
    ) -> Tuple[Dict[Tuple[int, int], int], float]:
        raise NotImplementedError

    def run_full_forked_cohort(
        self,
        tasks: Tuple[TaskDescriptor, ...],
        tie_ranks: Tuple[int, ...],
        b_cells: int,
    ) -> FullExecutionReceipt:
        raise NotImplementedError

    def aggregate_winner_tgc_and_exact_match(
        self, tasks: Tuple[TaskDescriptor, ...], tie_ranks: Tuple[int, ...], winner: int
    ) -> Tuple[float, bool]:
        raise NotImplementedError

    def apply_residency_treatment(
        self, target_residency: float, lock_post_p1_residency: bool = True
    ) -> Tuple[CacheResidencySnapshot, Any]:
        """Public interface to configure controlled KV residency; returns `(snapshot, restore_token)`."""
        raise BackendCapabilityError(
            f"{type(self).__name__} does not support controlled same-matrix residency interventions."
        )

    def restore_residency_state(self, restore_token: Any) -> None:
        """Restore backend residency settings from the token returned by `apply_residency_treatment`."""
        raise BackendCapabilityError(
            f"{type(self).__name__} does not support controlled same-matrix residency interventions."
        )

    def oracle_matrix_commitment_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[str]:
        """
        Optional independent cryptographic digest of the full underlying N x M oracle matrix.
        When provided by a Regime-A backend, allows `run_same_matrix_residency_intervention` to verify
        full-matrix invariance even on unqueried lazy-audit cells; if None, lazy interventions are
        explicitly scoped as `observed_path_only`.
        """
        return None

    def execution_trace_digest_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[str]:
        """
        Optional cryptographic digest committing executed token/action/tool/state trace identity for
        the most recent cohort run on this backend. Required by `run_same_matrix_residency_intervention`
        to verify token/action/state invariance beyond binary TGC scores (if None, intervention is
        explicitly marked `score_only_unverified_trace` and `invariance_verified=False`).
        """
        return None

    def cell_trace_digests_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[Mapping[Tuple[int, int], str]]:
        """
        Optional per-cell cryptographic trace digests `(i, c) -> 64-hex SHA-256` committing the
        token/action/tool/state execution trace for each executed `(task_idx, candidate_idx)` cell.
        Enables cross-arm verification (e.g., Lazy-Row vs. Atomic-Cell) on all shared purchased cells!
        """
        return None


class SimulatedServingBackend(CohortExecutionBackend):
    """
    Deterministic zero-GPU cohort backend for end-to-end sealed-runner & residency-control testing.
    - Declares `timing_provenance = "simulated_model"` and `supported_regimes = {"A_same_oracle_deterministic"}`
      by default (refusing Regime B unless explicitly opted into simulated Regime-B testing).
    - Separates persistent KV cache residency from per-run private DB open tracking (`begin_cohort_run`).
    - Implements public `apply_residency_treatment` / `restore_residency_state` (zero private mutation!).
    """

    def __init__(
        self,
        cheap_matrix: Sequence[Sequence[int]],
        full_matrix: Sequence[Sequence[int]],
        cost_model: Any,
        initial_residency: float = 0.0,
        post_p1_residency: float = 0.0,
        allow_simulated_regime_b: bool = False,
        backend_revision: str = "sim_serving_v2",
        harness_roster_sha256: Optional[str] = None,
    ) -> None:
        self._cheap = _materialize_binary_matrix(cheap_matrix, "cheap_matrix")
        self._N = len(self._cheap)
        self._M = len(self._cheap[0])
        self.harness_roster_size: int = self._M
        self._full = _materialize_binary_matrix(full_matrix, "full_matrix", expected_N=self._N, expected_M=self._M)
        self._cost = cost_model
        self._residency = _validate_unit_float(initial_residency, "initial_residency")
        self._post_p1_res = _validate_unit_float(post_p1_residency, "post_p1_residency")
        self._opened_tasks: set[int] = set()
        self.logged_batches: List[Tuple[Tuple[int, int], ...]] = []
        self._trace_events: List[Any] = []
        self._cell_traces: Dict[Tuple[int, int], List[Any]] = {}
        self._global_hits = 0
        self._task_hits = 0
        self._task_misses = 0
        self.timing_provenance = "simulated_model"
        self.backend_revision = str(backend_revision)
        self.cache_counter_scope = "per_cohort"
        if harness_roster_sha256 is not None and (
            type(harness_roster_sha256) is not str or not _SHA256_RE.match(harness_roster_sha256)
        ):
            raise ValueError("SimulatedServingBackend harness_roster_sha256 must be a valid 64-hex SHA-256 or None.")
        self.harness_roster_sha256: Optional[str] = harness_roster_sha256
        if allow_simulated_regime_b:
            self.supported_regimes = frozenset({"A_same_oracle_deterministic", "B_deployment_normal"})
        else:
            self.supported_regimes = frozenset({"A_same_oracle_deterministic"})

    def begin_cohort_run(self, cohort_id: str, tasks: Tuple[TaskDescriptor, ...]) -> None:
        """Reset per-run private DB open tracking & per-cohort counters while preserving KV residency."""
        self._opened_tasks.clear()
        self.logged_batches.clear()
        self._trace_events.clear()
        self._cell_traces.clear()
        self._global_hits = 0
        self._task_hits = 0
        self._task_misses = 0

    def record_trace_event(self, event: Any, cell: Optional[Tuple[int, int]] = None) -> None:
        """Record an observable token/action/tool/retry trace event into the current run's trace commitment."""
        self._trace_events.append(event)
        if cell is not None:
            self._cell_traces.setdefault(cell, []).append(event)

    def apply_residency_treatment(
        self, target_residency: float, lock_post_p1_residency: bool = True
    ) -> Tuple[CacheResidencySnapshot, Any]:
        target = _validate_unit_float(target_residency, "target_residency")
        token = (self._residency, self._post_p1_res)
        self._residency = target
        if lock_post_p1_residency:
            self._post_p1_res = target
        self._opened_tasks.clear()
        self.logged_batches.clear()
        self._trace_events.clear()
        self._cell_traces.clear()
        self._global_hits = 0
        self._task_hits = 0
        self._task_misses = 0
        return self.observe_cache("pre_p1"), token

    def restore_residency_state(self, restore_token: Any) -> None:
        if not isinstance(restore_token, tuple) or len(restore_token) != 2:
            raise ValueError("Invalid restore_token.")
        self._residency, self._post_p1_res = restore_token
        self._opened_tasks.clear()
        self.logged_batches.clear()

    def observe_cache(self, phase: str) -> CacheResidencySnapshot:
        return CacheResidencySnapshot(
            phase=phase,
            estimated_task_residency=self._residency,
            global_prefix_hit_tokens=self._global_hits,
            task_specific_hit_tokens=self._task_hits,
            task_specific_miss_tokens=self._task_misses,
            cache_counter_scope=self.cache_counter_scope,
        )

    def run_p1_proxy(
        self, tasks: Tuple[TaskDescriptor, ...]
    ) -> Tuple[Tuple[Tuple[int, ...], ...], float, CacheResidencySnapshot]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        p1_ms = float(self._N * self._cost.p1_proxy_ms_per_task)
        self._global_hits += self._N * 2800
        self._task_misses += self._N * 500
        self._residency = self._post_p1_res
        self._trace_events.append(["p1", self._cheap])
        return self._cheap, p1_ms, self.observe_cache("post_p1")

    def execute_cell_batch(
        self, tasks: Tuple[TaskDescriptor, ...], batch: List[Tuple[int, int]]
    ) -> Tuple[Dict[Tuple[int, int], int], float]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        snap_b = tuple(batch)
        self.logged_batches.append(snap_b)
        out: Dict[Tuple[int, int], int] = {}
        new_tasks = 0
        for (i, c) in snap_b:
            out[(i, c)] = self._full[i][c]
            self._cell_traces.setdefault((i, c), []).append(["eval", self._full[i][c]])
            self._global_hits += 2800
            if i not in self._opened_tasks:
                self._opened_tasks.add(i)
                new_tasks += 1
                self._task_hits += int(round(500 * self._residency))
                self._task_misses += int(round(500 * (1.0 - self._residency)))
            else:
                self._task_hits += 500
        self._trace_events.append(["batch", [[i, c, out[(i, c)]] for (i, c) in snap_b]])
        wave_ms = self._cost.predict_wave_sequence_wall_ms([len(snap_b)], paid_tasks=new_tasks, cache_residency=self._residency)
        return out, wave_ms

    def run_full_forked_cohort(
        self,
        tasks: Tuple[TaskDescriptor, ...],
        tie_ranks: Tuple[int, ...],
        b_cells: int,
    ) -> FullExecutionReceipt:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        wave_sizes = full_cohort_wave_sizes(self._N, self._M, b_cells)
        tots = [sum(self._full[i][c] for i in range(self._N)) for c in range(self._M)]
        w = exact_winner(tots, tie_ranks)
        wall_ms = self._cost.predict_full_forked_wall_ms(self._N, self._M, b_cells, self._residency)
        self._global_hits += self._N * self._M * 2800
        self._task_hits += int(round(self._N * 500 * self._residency))
        self._task_misses += int(round(self._N * 500 * (1.0 - self._residency)))
        self._trace_events.append(["full", list(wave_sizes), self._full])
        for i in range(self._N):
            for c in range(self._M):
                self._cell_traces.setdefault((i, c), []).append(["eval", self._full[i][c]])
        return FullExecutionReceipt(
            winner=w,
            wave_sizes=wave_sizes,
            paid_tasks=self._N,
            reported_elapsed_ms=wall_ms,
            post_exec_cache=self.observe_cache("post_exec"),
            outcome_digest_sha256=_hash_binary_matrix(self._full),
            full_census_verified=True,
            outcome_matrix=self._full,
        )

    def aggregate_winner_tgc_and_exact_match(
        self, tasks: Tuple[TaskDescriptor, ...], tie_ranks: Tuple[int, ...], winner: int
    ) -> Tuple[float, bool]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        tots = [sum(self._full[i][c] for i in range(self._N)) for c in range(self._M)]
        true_w = exact_winner(tots, tie_ranks)
        return tots[winner] / self._N, (winner == true_w)

    def oracle_matrix_commitment_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[str]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        return _hash_binary_matrix(self._full)

    def execution_trace_digest_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[str]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        payload = {
            "version": "sim_trace_v1",
            "task_ids": [t.task_id for t in tasks],
            "events": self._trace_events,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def cell_trace_digests_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[Mapping[Tuple[int, int], str]]:
        if len(tasks) != self._N:
            raise ValueError(f"Task count {len(tasks)} != backend N={self._N}.")
        out: Dict[Tuple[int, int], str] = {}
        for (i, c), evs in sorted(self._cell_traces.items()):
            payload = {"version": "sim_cell_trace_v1", "task_id": tasks[i].task_id, "candidate": c, "events": evs}
            out[(i, c)] = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        return MappingProxyType(out)


def _compute_route_commit_hash(manifest_dict: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(manifest_dict), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_committed_route(
    *,
    cohort_id: str,
    split: str,
    ordered_task_manifest_sha256: str,
    harness_roster_sha256: str,
    n_tasks: int,
    n_candidates: int,
    tie_ranks: Tuple[int, ...],
    regime: str,
    regime_b_manifest_sha256: Optional[str],
    policy_arm: str,
    delta_fr: Fr,
    eta_fr: Fr,
    b_cells: int,
    use_family_blocks: bool,
    n_stage0_outer: int,
    n_stage0_inner_select: int,
    n_stage0_inner_eval: int,
    n_stage1_mc: int,
    predicted_post_p1_residency: Optional[float],
    pre_p1_residency: float,
    post_p1_residency: Optional[float],
    p1_matrix_sha256: Optional[str],
    p1_wave1_positive_units: Optional[int],
    p1_cheap_winner: Optional[int],
    p1_cpps_max_rival_pos_units: Optional[int],
    p1_lazy_row_w2_excess: Optional[int],
    stage0_action: str,
    final_action: str,
    selector_seed_stage0: int,
    selector_seed_stage1: Optional[int],
    model_fingerprint_sha256: str,
    backend_revision: str,
    timing_provenance: str,
) -> CommittedRouteRecord:
    manifest_version = "gateaudit_route_manifest_v3"
    delta_str = f"{delta_fr.numerator}/{delta_fr.denominator}"
    eta_str = f"{eta_fr.numerator}/{eta_fr.denominator}"
    pred_f = float(predicted_post_p1_residency) if predicted_post_p1_residency is not None else None
    pre_f = float(pre_p1_residency)
    post_f = float(post_p1_residency) if post_p1_residency is not None else None
    manifest = {
        "manifest_version": manifest_version,
        "cohort_id": cohort_id,
        "split": split,
        "ordered_task_manifest_sha256": ordered_task_manifest_sha256,
        "harness_roster_sha256": harness_roster_sha256,
        "n_tasks": n_tasks,
        "n_candidates": n_candidates,
        "tie_ranks": list(tie_ranks),
        "regime": regime,
        "regime_b_manifest_sha256": regime_b_manifest_sha256,
        "policy_arm": policy_arm,
        "delta_rational": delta_str,
        "eta_rational": eta_str,
        "b_cells": b_cells,
        "use_family_blocks": use_family_blocks,
        "n_stage0_outer": n_stage0_outer,
        "n_stage0_inner_select": n_stage0_inner_select,
        "n_stage0_inner_eval": n_stage0_inner_eval,
        "n_stage1_mc": n_stage1_mc,
        "predicted_post_p1_residency": pred_f,
        "pre_p1_residency": pre_f,
        "post_p1_residency": post_f,
        "p1_matrix_sha256": p1_matrix_sha256,
        "p1_wave1_positive_units": p1_wave1_positive_units,
        "p1_cheap_winner": p1_cheap_winner,
        "p1_cpps_max_rival_pos_units": p1_cpps_max_rival_pos_units,
        "p1_lazy_row_w2_excess": p1_lazy_row_w2_excess,
        "stage0_action": stage0_action,
        "final_action": final_action,
        "selector_seed_stage0": selector_seed_stage0,
        "selector_seed_stage1": selector_seed_stage1,
        "model_fingerprint_sha256": model_fingerprint_sha256,
        "backend_revision": backend_revision,
        "timing_provenance": timing_provenance,
    }
    commit_hash = _compute_route_commit_hash(manifest)
    return CommittedRouteRecord(
        manifest_version=manifest_version,
        cohort_id=cohort_id,
        split=split,
        ordered_task_manifest_sha256=ordered_task_manifest_sha256,
        harness_roster_sha256=harness_roster_sha256,
        n_tasks=n_tasks,
        n_candidates=n_candidates,
        tie_ranks=tie_ranks,
        regime=regime,
        regime_b_manifest_sha256=regime_b_manifest_sha256,
        policy_arm=policy_arm,
        delta_rational=delta_str,
        eta_rational=eta_str,
        b_cells=b_cells,
        use_family_blocks=use_family_blocks,
        n_stage0_outer=n_stage0_outer,
        n_stage0_inner_select=n_stage0_inner_select,
        n_stage0_inner_eval=n_stage0_inner_eval,
        n_stage1_mc=n_stage1_mc,
        predicted_post_p1_residency=pred_f,
        pre_p1_residency=pre_f,
        post_p1_residency=post_f,
        p1_matrix_sha256=p1_matrix_sha256,
        p1_wave1_positive_units=p1_wave1_positive_units,
        p1_cheap_winner=p1_cheap_winner,
        p1_cpps_max_rival_pos_units=p1_cpps_max_rival_pos_units,
        p1_lazy_row_w2_excess=p1_lazy_row_w2_excess,
        stage0_action=stage0_action,
        final_action=final_action,
        selector_seed_stage0=selector_seed_stage0,
        selector_seed_stage1=selector_seed_stage1,
        model_fingerprint_sha256=model_fingerprint_sha256,
        backend_revision=backend_revision,
        timing_provenance=timing_provenance,
        route_commit_sha256=commit_hash,
    )


def _strict_json_unit_float(val: Any) -> Optional[float]:
    t_val = type(val)
    if t_val is not int and t_val is not float:
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    if not math.isfinite(f) or f < 0.0 or f > 1.0:
        return None
    return f


_CACHE_SNAPSHOT_ALLOWLIST_KEYS: FrozenSet[str] = frozenset({
    "phase",
    "estimated_task_residency",
    "global_prefix_hit_tokens",
    "task_specific_hit_tokens",
    "task_specific_miss_tokens",
    "cache_counter_scope",
})

_SEALED_RECORD_ALLOWLIST_KEYS: FrozenSet[str] = frozenset({
    "cohort_id", "split", "is_protected_test", "regime", "regime_b_manifest_sha256",
    "policy_arm", "stage0_action", "final_action", "n_tasks", "n_families",
    "n_candidates", "tie_ranks", "delta_rational", "eta_rational", "b_cells",
    "use_family_blocks", "n_stage0_outer", "n_stage0_inner_select",
    "n_stage0_inner_eval", "n_stage1_mc", "ordered_task_manifest_sha256",
    "harness_roster_sha256", "model_fingerprint_sha256", "p1_matrix_sha256",
    "p1_wave1_positive_units", "p1_cheap_winner", "p1_cpps_max_rival_pos_units", "p1_lazy_row_w2_excess",
    "outcome_digest_sha256", "route_commit_sha256", "selector_seed_stage0",
    "selector_seed_stage1", "audit_seed", "audit_seed_source", "winner",
    "winner_cohort_tgc", "oracle_correct_vs_cohort_winner", "paid_cells",
    "paid_tasks", "paid_waves", "max_executed_batch", "early_certificate",
    "used_completion", "globally_determined", "determined_among_survivors",
    "used_statistical_elimination", "predicted_post_p1_residency",
    "timing_provenance", "backend_revision", "stage0_wall_ms", "stage1_wall_ms",
    "p1_reported_ms", "execution_reported_ms", "controller_wall_ms",
    "reference_eval_wall_ms", "total_critical_path_ms", "pre_p1_cache",
    "post_p1_cache", "post_exec_cache",
})


def _deserialize_cache_snapshot_strict(raw_snap: Any) -> CacheResidencySnapshot:
    if not isinstance(raw_snap, Mapping) or set(raw_snap.keys()) != _CACHE_SNAPSHOT_ALLOWLIST_KEYS:
        raise ValueError("Serialized cache snapshot does not match closed 6-key allowlist schema.")
    return CacheResidencySnapshot(
        phase=raw_snap["phase"],
        estimated_task_residency=raw_snap["estimated_task_residency"],
        global_prefix_hit_tokens=raw_snap["global_prefix_hit_tokens"],
        task_specific_hit_tokens=raw_snap["task_specific_hit_tokens"],
        task_specific_miss_tokens=raw_snap["task_specific_miss_tokens"],
        cache_counter_scope=raw_snap["cache_counter_scope"],
    )


def verify_serialized_record_route_commit(raw: Mapping[str, Any]) -> bool:
    """
    Validate a complete JSON-deserialized sealed ledger record AND verify its `route_commit_sha256`.
    Enforces the exact closed 56-key allowlist schema (rejecting omitted `n_families`, omitted timing
    blocks, impossible physical counters/flags, JSON bools as numbers, invalid cache snapshots, or
    extra smuggled keys) by strictly reconstructing `SealedCohortRecord` before checking the route hash.
    """
    if not isinstance(raw, Mapping) or set(raw.keys()) != _SEALED_RECORD_ALLOWLIST_KEYS:
        return False
    raw_tr = raw["tie_ranks"]
    if not isinstance(raw_tr, (list, tuple)):
        return False
    try:
        pre_cache = _deserialize_cache_snapshot_strict(raw["pre_p1_cache"])
        post_p1_cache = (
            _deserialize_cache_snapshot_strict(raw["post_p1_cache"])
            if raw["post_p1_cache"] is not None
            else None
        )
        post_exec_cache = _deserialize_cache_snapshot_strict(raw["post_exec_cache"])
        rec = SealedCohortRecord(
            cohort_id=raw["cohort_id"],
            split=raw["split"],
            is_protected_test=raw["is_protected_test"],
            regime=raw["regime"],
            regime_b_manifest_sha256=raw["regime_b_manifest_sha256"],
            policy_arm=raw["policy_arm"],
            stage0_action=raw["stage0_action"],
            final_action=raw["final_action"],
            n_tasks=raw["n_tasks"],
            n_families=raw["n_families"],
            n_candidates=raw["n_candidates"],
            tie_ranks=tuple(raw_tr),
            delta_rational=raw["delta_rational"],
            eta_rational=raw["eta_rational"],
            b_cells=raw["b_cells"],
            use_family_blocks=raw["use_family_blocks"],
            n_stage0_outer=raw["n_stage0_outer"],
            n_stage0_inner_select=raw["n_stage0_inner_select"],
            n_stage0_inner_eval=raw["n_stage0_inner_eval"],
            n_stage1_mc=raw["n_stage1_mc"],
            ordered_task_manifest_sha256=raw["ordered_task_manifest_sha256"],
            harness_roster_sha256=raw["harness_roster_sha256"],
            model_fingerprint_sha256=raw["model_fingerprint_sha256"],
            p1_matrix_sha256=raw["p1_matrix_sha256"],
            outcome_digest_sha256=raw["outcome_digest_sha256"],
            route_commit_sha256=raw["route_commit_sha256"],
            selector_seed_stage0=raw["selector_seed_stage0"],
            selector_seed_stage1=raw["selector_seed_stage1"],
            audit_seed=raw["audit_seed"],
            audit_seed_source=raw["audit_seed_source"],
            winner=raw["winner"],
            winner_cohort_tgc=raw["winner_cohort_tgc"],
            oracle_correct_vs_cohort_winner=raw["oracle_correct_vs_cohort_winner"],
            paid_cells=raw["paid_cells"],
            paid_tasks=raw["paid_tasks"],
            paid_waves=raw["paid_waves"],
            max_executed_batch=raw["max_executed_batch"],
            early_certificate=raw["early_certificate"],
            used_completion=raw["used_completion"],
            globally_determined=raw["globally_determined"],
            determined_among_survivors=raw["determined_among_survivors"],
            used_statistical_elimination=raw["used_statistical_elimination"],
            predicted_post_p1_residency=raw["predicted_post_p1_residency"],
            timing_provenance=raw["timing_provenance"],
            backend_revision=raw["backend_revision"],
            stage0_wall_ms=raw["stage0_wall_ms"],
            stage1_wall_ms=raw["stage1_wall_ms"],
            p1_reported_ms=raw["p1_reported_ms"],
            execution_reported_ms=raw["execution_reported_ms"],
            controller_wall_ms=raw["controller_wall_ms"],
            reference_eval_wall_ms=raw["reference_eval_wall_ms"],
            total_critical_path_ms=raw["total_critical_path_ms"],
            pre_p1_cache=pre_cache,
            post_p1_cache=post_p1_cache,
            post_exec_cache=post_exec_cache,
            p1_wave1_positive_units=raw["p1_wave1_positive_units"],
            p1_cheap_winner=raw["p1_cheap_winner"],
            p1_cpps_max_rival_pos_units=raw["p1_cpps_max_rival_pos_units"],
            p1_lazy_row_w2_excess=raw["p1_lazy_row_w2_excess"],
        )
        manifest = {
            "manifest_version": "gateaudit_route_manifest_v3",
            "cohort_id": rec.cohort_id,
            "split": rec.split,
            "ordered_task_manifest_sha256": rec.ordered_task_manifest_sha256,
            "harness_roster_sha256": rec.harness_roster_sha256,
            "n_tasks": rec.n_tasks,
            "n_candidates": rec.n_candidates,
            "tie_ranks": list(rec.tie_ranks),
            "regime": rec.regime,
            "regime_b_manifest_sha256": rec.regime_b_manifest_sha256,
            "policy_arm": rec.policy_arm,
            "delta_rational": rec.delta_rational,
            "eta_rational": rec.eta_rational,
            "b_cells": rec.b_cells,
            "use_family_blocks": rec.use_family_blocks,
            "n_stage0_outer": rec.n_stage0_outer,
            "n_stage0_inner_select": rec.n_stage0_inner_select,
            "n_stage0_inner_eval": rec.n_stage0_inner_eval,
            "n_stage1_mc": rec.n_stage1_mc,
            "predicted_post_p1_residency": rec.predicted_post_p1_residency,
            "pre_p1_residency": rec.pre_p1_cache.estimated_task_residency,
            "post_p1_residency": rec.post_p1_cache.estimated_task_residency if rec.post_p1_cache is not None else None,
            "p1_matrix_sha256": rec.p1_matrix_sha256,
            "p1_wave1_positive_units": rec.p1_wave1_positive_units,
            "p1_cheap_winner": rec.p1_cheap_winner,
            "p1_cpps_max_rival_pos_units": rec.p1_cpps_max_rival_pos_units,
            "p1_lazy_row_w2_excess": rec.p1_lazy_row_w2_excess,
            "stage0_action": rec.stage0_action,
            "final_action": rec.final_action,
            "selector_seed_stage0": rec.selector_seed_stage0,
            "selector_seed_stage1": rec.selector_seed_stage1,
            "model_fingerprint_sha256": rec.model_fingerprint_sha256,
            "backend_revision": rec.backend_revision,
            "timing_provenance": rec.timing_provenance,
        }
        return _compute_route_commit_hash(manifest) == rec.route_commit_sha256
    except (TypeError, ValueError, KeyError, OverflowError):
        return False


verify_serialized_sealed_record = verify_serialized_record_route_commit


def verify_record_route_commit(rec: SealedCohortRecord) -> bool:
    """Independently recompute and verify `rec.route_commit_sha256` solely from exported record fields."""
    if type(rec) is not SealedCohortRecord:
        raise TypeError(f"Expected exact SealedCohortRecord, got {type(rec).__name__}.")
    try:
        raw = _serialize_sealed_record_allowlist(rec)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_serialized_record_route_commit(raw)


def _run_sealed_cohort_policy_internal(
    *,
    cohort_id: str,
    tasks: Sequence[TaskDescriptor],
    M: int,
    tie_ranks: Sequence[int],
    regime: str,
    policy_arm: str,
    backend: CohortExecutionBackend,
    model: Optional[ProspectiveSelectorModel] = None,
    regime_b_config: Optional[RegimeBConfig] = None,
    harness_roster_sha256: str = "",
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    selector_seed_stage0: int = 9001,
    selector_seed_stage1: int = 9002,
    audit_seed_provider: Optional[Callable[[CommittedRouteRecord], int]] = None,
    pre_audit_journal_callback: Optional[Callable[[CommittedRouteRecord], None]] = None,
    export_trajectories: bool = False,
    blind_release_mode: bool = True,
    evaluate_reference: bool = False,
    release_authorization: Optional[Phase2ReleaseAuthorization] = None,
    n_stage0_outer: int = 12,
    n_stage0_inner_select: Optional[int] = None,
    n_stage0_inner_eval: int = 4,
    n_stage1_mc: int = 16,
    use_family_blocks: bool = True,
    _check_oracle_commitment: bool = True,
) -> Tuple[SealedCohortRecord, Tuple[Tuple[Tuple[Tuple[int, int], int], ...], ...]]:
    # --- 0. STRICT PREFLIGHT VALIDATION BEFORE SPENDING ANY COMPUTE! ---
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {sorted(VALID_REGIMES)}.")
    if policy_arm not in VALID_POLICY_ARMS:
        raise ValueError(f"Unknown policy_arm {policy_arm!r}.")
    if not isinstance(backend, CohortExecutionBackend):
        raise ValueError(f"backend must be a CohortExecutionBackend, got {type(backend).__name__}.")
    if regime not in backend.supported_regimes:
        raise BackendCapabilityError(
            f"Backend {type(backend).__name__} does not support regime {regime!r} "
            f"(supported={sorted(backend.supported_regimes)})."
        )
    # Freeze backend metadata ONCE in preflight so mid-run mutations cannot corrupt route verification!
    snap_timing_prov = backend.timing_provenance
    snap_backend_rev = backend.backend_revision
    if snap_timing_prov not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Invalid backend.timing_provenance {snap_timing_prov!r}.")
    if type(snap_backend_rev) is not str or not snap_backend_rev:
        raise ValueError("backend.backend_revision must be non-empty strict str.")
    if type(harness_roster_sha256) is not str or not _SHA256_RE.match(harness_roster_sha256):
        raise ValueError(
            "harness_roster_sha256 must be a real 64-hex SHA-256 commitment "
            "(compute via compute_harness_roster_sha256); placeholder strings are rejected."
        )
    regime_b_manifest_hash: Optional[str] = None
    if regime == "B_deployment_normal":
        if type(regime_b_config) is not RegimeBConfig:
            raise ValueError("Regime 'B_deployment_normal' requires an explicit exact RegimeBConfig.")
        # Re-validate at consumer boundary so post-construction field edits cannot bypass RegimeBConfig invariants!
        _revalidate_exact_dataclass(regime_b_config, RegimeBConfig)
        m_rb = regime_b_config.utility_noninferiority_margin
        regime_b_manifest_hash = hashlib.sha256(
            json.dumps(
                {
                    "utility_noninferiority_margin_rational": f"{m_rb.numerator}/{m_rb.denominator}",
                    "min_repetitions_per_cohort": regime_b_config.min_repetitions_per_cohort,
                    "serving_engine_manifest_sha256": regime_b_config.serving_engine_manifest_sha256,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    for bname, bval in (
        ("export_trajectories", export_trajectories),
        ("blind_release_mode", blind_release_mode),
        ("evaluate_reference", evaluate_reference),
        ("use_family_blocks", use_family_blocks),
    ):
        if type(bval) is not bool:
            raise ValueError(f"{bname} must be strict bool.")

    task_snap = _validate_task_descriptors(tasks, require_complete_families=True)
    clean_cohort_id = _validate_cohort_alias(cohort_id, task_snap)
    split_name = task_snap[0].split
    if split_name == "test_challenge":
        raise ProtectedSplitComplianceError(
            "Split 'test_challenge' (417 tasks) is explicitly DEFERRED in docs/paper_spec_decaudit.md."
        )
    is_protected = split_name in PROTECTED_SPLITS

    if is_protected and export_trajectories:
        raise ProtectedSplitComplianceError(
            f"Refusing export_trajectories=True on protected AppWorld split {split_name!r} "
            f"(AppWorld maintainer rules prohibit releasing/inspecting plaintext test trajectories)."
        )
    if is_protected:
        # Protected split execution ITSELF (not just reference grading!) is held until Phase-1 dev passes
        # and a cryptographically verified Phase2ReleaseAuthorization bound to THIS roster & selector model
        # is supplied BEFORE spending any backend compute!
        if type(release_authorization) is not Phase2ReleaseAuthorization:
            raise ProtectedSplitComplianceError(
                f"HOLD on protected AppWorld split {split_name!r}: refusing backend execution without a verified "
                f"Phase2ReleaseAuthorization (approved_split={split_name!r}, phase1_dev_gate_passed=True)."
            )
        # Re-validate authorization invariants & cryptographic manifest_sha256 at the consumer boundary!
        _revalidate_exact_dataclass(release_authorization, Phase2ReleaseAuthorization)
        if release_authorization.approved_split != split_name:
            raise ProtectedSplitComplianceError(
                f"HOLD on protected AppWorld split {split_name!r}: refusing backend execution without a verified "
                f"Phase2ReleaseAuthorization (approved_split={split_name!r}, phase1_dev_gate_passed=True)."
            )
        if release_authorization.harness_roster_sha256 != harness_roster_sha256:
            raise ProtectedSplitComplianceError(
                "Phase2ReleaseAuthorization harness_roster_sha256 does not match the harness roster being run."
            )
        backend_roster_sha = getattr(backend, "harness_roster_sha256", None)
        require_backend_roster = (not isinstance(backend, SimulatedServingBackend)) or (snap_timing_prov == "measured_wall")
        if require_backend_roster and (
            type(backend_roster_sha) is not str or not _SHA256_RE.match(backend_roster_sha)
        ):
            raise ProtectedSplitComplianceError(
                "Scored/measured backend must expose a valid 64-hex harness_roster_sha256 commitment."
            )
        if backend_roster_sha is not None and (
            type(backend_roster_sha) is not str
            or not _SHA256_RE.match(backend_roster_sha)
            or backend_roster_sha != harness_roster_sha256
            or release_authorization.harness_roster_sha256 != backend_roster_sha
        ):
            raise ProtectedSplitComplianceError(
                "Phase2ReleaseAuthorization harness_roster_sha256 does not match the backend's actual harness roster."
            )
        if model is not None:
            if not isinstance(model, ProspectiveSelectorModel):
                raise ValueError("model must be ProspectiveSelectorModel.")
            if release_authorization.selector_model_sha256 != model.model_fingerprint_sha256:
                raise ProtectedSplitComplianceError(
                    "Phase2ReleaseAuthorization selector_model_sha256 does not match the selector model being run."
                )
        if evaluate_reference and blind_release_mode:
            raise ProtectedSplitComplianceError(
                f"Refusing immediate per-cohort reference evaluation on protected split {split_name!r} "
                f"while blind_release_mode=True (withhold test feedback until final frozen aggregation)."
            )
    else:
        backend_roster_sha_dev = getattr(backend, "harness_roster_sha256", None)
        require_backend_roster_dev = (not isinstance(backend, SimulatedServingBackend)) or (snap_timing_prov == "measured_wall")
        if require_backend_roster_dev and (
            type(backend_roster_sha_dev) is not str or not _SHA256_RE.match(backend_roster_sha_dev)
        ):
            raise ValueError(
                "Scored/measured backend must expose a valid 64-hex harness_roster_sha256 commitment."
            )
        if backend_roster_sha_dev is not None and (
            type(backend_roster_sha_dev) is not str
            or not _SHA256_RE.match(backend_roster_sha_dev)
            or backend_roster_sha_dev != harness_roster_sha256
        ):
            raise ValueError(
                "Caller harness_roster_sha256 does not match the backend's actual harness roster."
            )

    if not _is_strict_int(M) or M < 2:
        raise ValueError(f"M must be strict int >= 2, got {M!r}.")
    # Verify M against backend roster cardinality whenever exposed (and mandatorily on scored/measured backends,
    # fixes S2-R18 P1: prevents a 4-candidate roster commitment from running a 2-column no-proxy poll!).
    backend_roster_size = getattr(backend, "harness_roster_size", None)
    require_backend_size = (not isinstance(backend, SimulatedServingBackend)) or (snap_timing_prov == "measured_wall")
    if require_backend_size and (not _is_strict_int(backend_roster_size) or backend_roster_size != M):
        if is_protected:
            raise ProtectedSplitComplianceError(
                "Caller candidate count M does not match the backend's actual harness roster cardinality."
            )
        raise ValueError(
            f"Caller candidate count M={M} does not match backend harness_roster_size={backend_roster_size!r}."
        )
    if backend_roster_size is not None and (not _is_strict_int(backend_roster_size) or backend_roster_size != M):
        if is_protected:
            raise ProtectedSplitComplianceError(
                "Caller candidate count M does not match the backend's actual harness roster cardinality."
            )
        raise ValueError(
            f"Caller candidate count M={M} does not match backend harness_roster_size={backend_roster_size!r}."
        )
    if isinstance(tie_ranks, (str, bytes)):
        raise ValueError("tie_ranks must be a sequence of strict ints.")
    tr_snap = tuple(tie_ranks)
    if len(tr_snap) != M or any(not _is_strict_int(x) for x in tr_snap) or set(tr_snap) != set(range(M)):
        raise ValueError(f"tie_ranks must be strict permutation of 0..{M-1}.")

    d_fr = _to_strict_unit_fraction(delta, "delta")
    e_fr = _to_strict_unit_fraction(eta, "eta")
    row_needs_M = policy_arm in ("prospective", "fixed_lazy_row", "fixed_row_poll")
    min_b = M if row_needs_M else 1
    if not _is_strict_int(b_cells) or b_cells < min_b:
        raise ValueError(f"b_cells must be strict int >= {min_b} for policy_arm={policy_arm!r}, got {b_cells!r}.")
    if not _is_strict_int(selector_seed_stage0) or not _is_strict_int(selector_seed_stage1):
        raise ValueError("selector_seed_stage0 and selector_seed_stage1 must be strict ints.")
    if not _is_strict_int(n_stage1_mc) or n_stage1_mc < 1:
        raise ValueError(f"n_stage1_mc must be positive strict int, got {n_stage1_mc!r}.")
    eff_inner_select = n_stage1_mc if n_stage0_inner_select is None else n_stage0_inner_select
    for nm, val in (
        ("n_stage0_outer", n_stage0_outer),
        ("n_stage0_inner_select", eff_inner_select),
        ("n_stage0_inner_eval", n_stage0_inner_eval),
    ):
        if not _is_strict_int(val) or val < 1:
            raise ValueError(f"{nm} must be positive strict int, got {val!r}.")
    if audit_seed_provider is not None and not callable(audit_seed_provider):
        raise ValueError("audit_seed_provider must be callable or None.")
    if pre_audit_journal_callback is not None and not callable(pre_audit_journal_callback):
        raise ValueError("pre_audit_journal_callback must be callable or None.")

    if model is not None:
        if not isinstance(model, ProspectiveSelectorModel):
            raise ValueError(f"model must be ProspectiveSelectorModel or None, got {type(model).__name__}.")
        if model.transition_model.M != M:
            raise ValueError(f"Model M={model.transition_model.M} != requested M={M}.")
    elif policy_arm == "prospective":
        raise ValueError("policy_arm='prospective' requires a frozen ProspectiveSelectorModel.")

    N = len(task_snap)
    fids = tuple(t.family_id for t in task_snap)
    n_fams = len(set(fids))
    task_manifest_hash = _hash_task_manifest(task_snap)

    # --- 1. OUTER MONOTONIC WALL-CLOCK BRACKET STARTS HERE ---
    t_policy_start = time.perf_counter()
    backend.begin_cohort_run(clean_cohort_id, task_snap)

    pre_cache = backend.observe_cache("pre_p1")
    if type(pre_cache) is not CacheResidencySnapshot or pre_cache.phase != "pre_p1":
        raise ValueError("backend.observe_cache('pre_p1') must return CacheResidencySnapshot(phase='pre_p1').")
    _revalidate_exact_dataclass(pre_cache, CacheResidencySnapshot)

    post_p1_cache: Optional[CacheResidencySnapshot] = None
    stage0_wall_ms = 0.0
    stage1_wall_ms = 0.0
    p1_reported_ms = 0.0
    exec_reported_ms = 0.0
    cheap_mat: Optional[Tuple[Tuple[int, ...], ...]] = None
    p1_matrix_hash: Optional[str] = None
    predicted_post_p1_res: Optional[float] = None

    stage0_action = "bypassed"
    final_action = policy_arm
    s0_seed = selector_seed_stage0
    s1_seed: Optional[int] = None
    model_fp = model.model_fingerprint_sha256 if model is not None else "fixed_arm_no_model"

    def _acquire_and_validate_p1() -> Tuple[Tuple[Tuple[int, ...], ...], float, CacheResidencySnapshot, str]:
        raw_cheap, rep_ms, p1_cache = backend.run_p1_proxy(task_snap)
        # Immediately validate & materialize exact (N, M) binary matrix BEFORE Stage 1 or audit!
        ch_mat = _materialize_binary_matrix(raw_cheap, "p1_cheap", expected_N=N, expected_M=M)
        rep_ms_f = _validate_finite_nonneg(rep_ms, "p1_reported_ms")
        if type(p1_cache) is not CacheResidencySnapshot or p1_cache.phase != "post_p1":
            raise ValueError("backend.run_p1_proxy must return CacheResidencySnapshot(phase='post_p1').")
        _revalidate_exact_dataclass(p1_cache, CacheResidencySnapshot)
        return ch_mat, rep_ms_f, p1_cache, _hash_binary_matrix(ch_mat)

    if policy_arm == "prospective":
        assert model is not None
        raw_pred_post_p1_res = model.cost_model.expected_post_p1_residency
        predicted_post_p1_res = _validate_unit_float(raw_pred_post_p1_res, "expected_post_p1_residency")
        d0: Stage0Decision = select_stage0_pre_proxy(
            N=N,
            M=M,
            tie_ranks=tr_snap,
            model=model,
            initial_residency=pre_cache.estimated_task_residency,
            expected_post_p1_residency=raw_pred_post_p1_res,
            delta=d_fr,
            b_cells=b_cells,
            eta=e_fr,
            n_outer_mc=n_stage0_outer,
            n_inner_select=eff_inner_select,
            n_inner_eval=n_stage0_inner_eval,
            selector_seed=selector_seed_stage0,
            use_family_blocks=use_family_blocks,
        )
        stage0_wall_ms = d0.selector_elapsed_ms
        stage0_action = d0.action
        if d0.action == "full_forked_no_proxy":
            final_action = "full_forked_no_proxy"
        else:
            cheap_mat, p1_reported_ms, post_p1_cache, p1_matrix_hash = _acquire_and_validate_p1()
            s1_seed = selector_seed_stage1
            d1: Stage1Decision = select_stage1_post_proxy(
                cheap=cheap_mat,
                tie_ranks=tr_snap,
                model=model,
                post_p1_residency=post_p1_cache.estimated_task_residency,
                sunk_p1_ms=p1_reported_ms,
                delta=d_fr,
                b_cells=b_cells,
                eta=e_fr,
                n_mc=n_stage1_mc,
                selector_seed=selector_seed_stage1,
                family_ids=fids if use_family_blocks else None,
            )
            stage1_wall_ms = d1.selector_elapsed_ms
            final_action = d1.action
    elif policy_arm in ("fixed_lazy_row", "fixed_atomic_cell"):
        cheap_mat, p1_reported_ms, post_p1_cache, p1_matrix_hash = _acquire_and_validate_p1()
        final_action = "lazy_row" if policy_arm == "fixed_lazy_row" else "atomic_cell"
    elif policy_arm == "fixed_full_no_proxy":
        final_action = "full_forked_no_proxy"
    elif policy_arm == "fixed_row_poll":
        final_action = "row_poll"
    elif policy_arm == "fixed_cell_poll":
        final_action = "cell_poll"

    # Compute pre-Wave-1 CPPS positive-weight support geometry (union support, cheap winner,
    # max per-rival support, and lazy-row weight-2 excess) directly from the committed P1 matrix
    # BEFORE drawing any audit seed or executing any oracle cell (zero oracle/test labels!).
    p1_wave1_positive_units: Optional[int] = None
    p1_cheap_winner: Optional[int] = None
    p1_cpps_max_rival_pos_units: Optional[int] = None
    p1_lazy_row_w2_excess: Optional[int] = None
    if final_action in ("lazy_row", "atomic_cell"):
        assert cheap_mat is not None
        tots_p1 = [sum(cheap_mat[i][c] for i in range(N)) for c in range(M)]
        w_p1 = exact_winner(tots_p1, tr_snap)
        p1_cheap_winner = w_p1
        rivals_p1 = [c for c in range(M) if c != w_p1]
        if final_action == "lazy_row":
            u_p1 = {
                rv: [1 + cheap_mat[i][w_p1] - cheap_mat[i][rv] for i in range(N)]
                for rv in rivals_p1
            }
            w1_p1 = [max(u_p1[rv][i] for rv in rivals_p1) for i in range(N)]
            p1_wave1_positive_units = sum(1 for wv in w1_p1 if wv > 0)
            n_pos_by_rv = {rv: sum(1 for v in u_p1[rv] if v > 0) for rv in rivals_p1}
            p1_cpps_max_rival_pos_units = max(n_pos_by_rv.values())
            w2_exc_by_rv = []
            for rv in rivals_p1:
                n_w2 = sum(1 for i in range(N) if u_p1[rv][i] > 0 and w1_p1[i] == 2)
                n_w1_cap = sum(1 for i in range(N) if u_p1[rv][i] == 1)
                w2_exc_by_rv.append(min(n_w2, n_pos_by_rv[rv] - 1) if (n_w2 > 0 and n_w1_cap > 0) else 0)
            p1_lazy_row_w2_excess = max(w2_exc_by_rv)
        else:
            p1_wave1_positive_units = (
                sum(cheap_mat[i][w_p1] for i in range(N))
                + sum(1 - cheap_mat[i][rv] for i in range(N) for rv in rivals_p1)
            )
            p1_cpps_max_rival_pos_units = max(tots_p1[w_p1] + (N - tots_p1[rv]) for rv in rivals_p1)
            p1_lazy_row_w2_excess = None

    # --- 2. COMMIT FULL EXECUTION MANIFEST BEFORE DRAWING AUDIT SEED ---
    committed = _build_committed_route(
        cohort_id=clean_cohort_id,
        split=split_name,
        ordered_task_manifest_sha256=task_manifest_hash,
        harness_roster_sha256=harness_roster_sha256,
        n_tasks=N,
        n_candidates=M,
        tie_ranks=tr_snap,
        regime=regime,
        regime_b_manifest_sha256=regime_b_manifest_hash,
        policy_arm=policy_arm,
        delta_fr=d_fr,
        eta_fr=e_fr,
        b_cells=b_cells,
        use_family_blocks=use_family_blocks,
        n_stage0_outer=n_stage0_outer,
        n_stage0_inner_select=eff_inner_select,
        n_stage0_inner_eval=n_stage0_inner_eval,
        n_stage1_mc=n_stage1_mc,
        predicted_post_p1_residency=predicted_post_p1_res,
        pre_p1_residency=pre_cache.estimated_task_residency,
        post_p1_residency=post_p1_cache.estimated_task_residency if post_p1_cache is not None else None,
        p1_matrix_sha256=p1_matrix_hash,
        p1_wave1_positive_units=p1_wave1_positive_units,
        p1_cheap_winner=p1_cheap_winner,
        p1_cpps_max_rival_pos_units=p1_cpps_max_rival_pos_units,
        p1_lazy_row_w2_excess=p1_lazy_row_w2_excess,
        stage0_action=stage0_action,
        final_action=final_action,
        selector_seed_stage0=s0_seed,
        selector_seed_stage1=s1_seed,
        model_fingerprint_sha256=model_fp,
        backend_revision=snap_backend_rev,
        timing_provenance=snap_timing_prov,
    )
    if pre_audit_journal_callback is not None:
        pre_audit_journal_callback(committed)

    audit_seed: Optional[int] = None
    audit_seed_source = "not_applicable"
    if final_action not in ("full_forked_no_proxy", "complete_full"):
        if audit_seed_provider is not None:
            raw_seed = audit_seed_provider(committed)
            if not _is_strict_int(raw_seed) or raw_seed < 0:
                raise ValueError(
                    f"audit_seed_provider must return a nonnegative strict int (no bool/float/str coercion), got {raw_seed!r}."
                )
            audit_seed = raw_seed
            audit_seed_source = "paired_provider"
        else:
            # Certified production mode: fresh unbiased OS entropy per PPS draw via secrets.SystemRandom()!
            # Avoids any 32-bit PRNG seed bottleneck for arbitrarily small delta in (0, 1).
            audit_seed = None
            audit_seed_source = "os_system_random_per_draw"

    # --- 3. EXECUTE COMMITTED POLICY ARM ---
    ordered_batch_outcomes: List[Tuple[Tuple[Tuple[int, int], int], ...]] = []
    obs_full_mat: Optional[Tuple[Tuple[int, ...], ...]] = None

    if final_action in ("full_forked_no_proxy", "complete_full"):
        receipt = backend.run_full_forked_cohort(task_snap, tr_snap, b_cells=b_cells)
        if type(receipt) is not FullExecutionReceipt:
            raise ValueError(f"run_full_forked_cohort must return FullExecutionReceipt, got {type(receipt).__name__}.")
        _revalidate_exact_dataclass(receipt, FullExecutionReceipt)
        if not (0 <= receipt.winner < M):
            raise ValueError(f"FullExecutionReceipt.winner={receipt.winner} out of range 0..{M-1}.")
        tot_cells = sum(receipt.wave_sizes)
        max_b = max(receipt.wave_sizes)
        if tot_cells != N * M:
            raise ValueError(f"FullExecutionReceipt wave_sizes sum to {tot_cells} != N*M={N * M}.")
        if max_b > b_cells:
            raise ValueError(f"FullExecutionReceipt max wave size {max_b} exceeds committed b_cells={b_cells}.")
        if receipt.paid_tasks != N:
            raise ValueError(f"FullExecutionReceipt paid_tasks={receipt.paid_tasks} != N={N}.")
        if not receipt.full_census_verified:
            raise ValueError(
                "FullExecutionReceipt reported full_census_verified=False; refusing to emit a scored full-census record."
            )
        if receipt.outcome_matrix is None:
            raise ValueError(
                "FullExecutionReceipt missing outcome_matrix required to verify census winner inside the sealed boundary."
            )
        mat_obs = _materialize_binary_matrix(
            receipt.outcome_matrix, "FullExecutionReceipt.outcome_matrix", expected_N=N, expected_M=M
        )
        if _hash_binary_matrix(mat_obs) != receipt.outcome_digest_sha256:
            raise ValueError(
                "FullExecutionReceipt.outcome_matrix digest disagrees with receipt.outcome_digest_sha256."
            )
        derived_winner = exact_winner([sum(mat_obs[i][c] for i in range(N)) for c in range(M)], tr_snap)
        if receipt.winner != derived_winner:
            raise ValueError(
                f"FullExecutionReceipt.winner={receipt.winner} contradicts exact census winner={derived_winner} "
                f"derived from committed full matrix (contradicts the reference oracle)."
            )
        obs_full_mat = mat_obs
        winner = derived_winner
        p_cells = tot_cells
        p_tasks = receipt.paid_tasks
        p_waves = len(receipt.wave_sizes)
        exec_reported_ms = receipt.reported_elapsed_ms
        post_exec_cache = receipt.post_exec_cache
        outcome_digest = receipt.outcome_digest_sha256
        early_cert = False
        used_comp = False
        glob_det = True
        det_among_surv = True
        used_stat_elim = False
    else:
        exec_ms_acc = [0.0]

        def lazy_oracle(batch: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
            # Snapshot requested coordinates BEFORE dispatch so a mutating backend cannot erase wave logs!
            req_snap = tuple(batch)
            res_map, w_ms = backend.execute_cell_batch(task_snap, list(req_snap))
            w_ms_f = _validate_finite_nonneg(w_ms, "batch_reported_ms")
            exec_ms_acc[0] += w_ms_f
            if not isinstance(res_map, Mapping):
                raise ValueError("execute_cell_batch must return a Mapping of {(i, c): 0|1}.")
            # Strictly reject surplus, missing, duplicate, or type-aliased keys (bool/float subclasses)
            # using key iteration ONLY (zero __getitem__ calls), then read each value EXACTLY ONCE!
            if len(res_map) != len(req_snap):
                raise ValueError(
                    f"Backend returned {len(res_map)} cells for a {len(req_snap)}-cell request; "
                    f"surplus or missing backend executions are prohibited."
                )
            req_set = set(req_snap)
            raw_keys = list(res_map)
            if len(raw_keys) != len(req_snap):
                raise ValueError(
                    f"Backend mapping yielded {len(raw_keys)} keys for a {len(req_snap)}-cell request."
                )
            seen_plain: set[Tuple[int, int]] = set()
            for rk in raw_keys:
                if (
                    type(rk) is not tuple
                    or len(rk) != 2
                    or not _is_strict_int(rk[0])
                    or not _is_strict_int(rk[1])
                ):
                    raise ValueError(
                        f"Backend returned non-plain-int-tuple key {rk!r} ({type(rk).__name__})."
                    )
                if rk in seen_plain:
                    raise ValueError(f"Backend returned duplicate cell key {rk!r}.")
                if rk not in req_set:
                    raise ValueError(f"Backend returned unexpected surplus cell key {rk!r}.")
                seen_plain.add(rk)
            if seen_plain != req_set:
                raise ValueError("Backend response key set does not match requested batch exactly.")
            # Snapshot exact returned (cell, value) pairs via ONE single res_map[coord] read
            # (never calling `coord in res_map`, because collections.abc.Mapping.__contains__ reads twice!)
            snap_pairs: List[Tuple[Tuple[int, int], int]] = []
            for coord in req_snap:
                try:
                    val = res_map[coord]
                except KeyError as exc:
                    raise ValueError(f"Backend omitted requested cell {coord!r}.") from exc
                if not _is_strict_binary(val):
                    raise ValueError(f"Backend returned non-binary outcome {val!r} for cell {coord!r}.")
                snap_pairs.append((coord, val))
            ordered_batch_outcomes.append(tuple(snap_pairs))
            # Return the EXACT single-read immutable snapshot (NEVER re-read res_map a second time!)
            return dict(snap_pairs)

        if final_action == "lazy_row":
            assert cheap_mat is not None
            ares: AuditResult = run_row_cpps(
                cheap_mat, lazy_oracle, tr_snap, delta=d_fr, b_cells=b_cells, eta=e_fr, seed=audit_seed
            )
        elif final_action == "atomic_cell":
            assert cheap_mat is not None
            ares = run_atomic_cell_cpps(
                cheap_mat, lazy_oracle, tr_snap, delta=d_fr, b_cells=b_cells, eta=e_fr, seed=audit_seed
            )
        elif final_action == "row_poll":
            ares = run_full_row_polling(
                N, M, lazy_oracle, tr_snap, delta=d_fr, b_cells=b_cells, eta=e_fr, seed=audit_seed
            )
        elif final_action == "cell_poll":
            ares = run_full_cell_polling(
                N, M, lazy_oracle, tr_snap, delta=d_fr, b_cells=b_cells, eta=e_fr, seed=audit_seed
            )
        else:  # pragma: no cover
            raise ValueError(f"Unexpected final_action {final_action!r}.")

        exec_reported_ms = exec_ms_acc[0]
        post_exec_cache = backend.observe_cache("post_exec")
        if type(post_exec_cache) is not CacheResidencySnapshot or post_exec_cache.phase != "post_exec":
            raise ValueError("backend.observe_cache('post_exec') must return CacheResidencySnapshot(phase='post_exec').")
        _revalidate_exact_dataclass(post_exec_cache, CacheResidencySnapshot)
        winner = ares.winner
        p_cells = ares.paid_cells
        p_tasks = ares.paid_tasks
        p_waves = ares.paid_waves
        max_b = ares.max_executed_batch
        early_cert = ares.early_certificate
        used_comp = ares.used_completion
        glob_det = ares.globally_determined
        det_among_surv = ares.determined_among_survivors
        used_stat_elim = ares.relies_on_statistical_elimination
        outcome_digest = _hash_revealed_outcomes(ordered_batch_outcomes)

    # Outer monotonic policy wall clock ends STRICTLY BEFORE any optional reference evaluation!
    controller_wall_ms = (time.perf_counter() - t_policy_start) * 1000.0

    # Reconcile ANY observed full grid (explicit full census OR lazy run buying all N*M cells)
    # against an available independent oracle commitment!
    if obs_full_mat is None and p_cells == N * M:
        obs_full_mat = _reconstruct_full_grid_matrix(ordered_batch_outcomes, N, M)
    if _check_oracle_commitment:
        obs_full_sha: Optional[str] = None
        if final_action in ("full_forked_no_proxy", "complete_full"):
            obs_full_sha = outcome_digest
        elif obs_full_mat is not None:
            obs_full_sha = _hash_binary_matrix(obs_full_mat)
        if obs_full_sha is not None:
            indep_ora = backend.oracle_matrix_commitment_sha256(task_snap)
            if indep_ora is not None:
                if type(indep_ora) is not str or not _SHA256_RE.match(indep_ora):
                    raise ValueError("oracle_matrix_commitment_sha256 must return None or a 64-hex SHA-256 digest.")
                if indep_ora != obs_full_sha:
                    raise ValueError(
                        "Observed full-grid matrix contradicts backend.oracle_matrix_commitment_sha256; "
                        "refusing to emit a contradictory full-census SealedCohortRecord."
                    )

    # --- 4. OPTIONAL SEPARATE REFERENCE EVALUATION (SEPARATELY TIMED & VALIDATED) ---
    agg_tgc: Optional[float] = None
    exact_match: Optional[bool] = None
    ref_eval_wall_ms: Optional[float] = None
    if evaluate_reference:
        t_ref = time.perf_counter()
        raw_tgc, raw_exact = backend.aggregate_winner_tgc_and_exact_match(task_snap, tr_snap, winner)
        ref_eval_wall_ms = (time.perf_counter() - t_ref) * 1000.0
        agg_tgc = _validate_unit_float(raw_tgc, "winner_cohort_tgc")
        if type(raw_exact) is not bool:
            raise ValueError(f"oracle_correct_vs_cohort_winner must be strict bool, got {raw_exact!r}.")
        exact_match = raw_exact
        if agg_tgc == 1.0 and tr_snap[winner] == 0 and exact_match is False:
            raise ValueError(
                f"Contradictory reference evaluation: winner={winner} holds best tie priority "
                f"(tie_rank=0) with perfect winner_cohort_tgc=1.0, yet oracle_correct_vs_cohort_winner=False."
            )
        if agg_tgc == 0.0 and tr_snap[winner] > 0 and exact_match is True:
            raise ValueError(
                f"Contradictory reference evaluation: winner={winner} has winner_cohort_tgc=0.0 "
                f"with inferior tie priority (tie_rank={tr_snap[winner]} > 0), yet "
                f"oracle_correct_vs_cohort_winner=True."
            )
        if regime == "A_same_oracle_deterministic":
            try:
                k_near_ref = round(agg_tgc * N)
                grid_ref = k_near_ref / N
            except OverflowError as exc:
                raise ValueError(f"Overflow verifying Regime-A reference TGC grid for N={N}.") from exc
            if not (0 <= k_near_ref <= N) or agg_tgc != grid_ref:
                raise ValueError(
                    f"Impossible Regime-A reference winner_cohort_tgc={agg_tgc!r} for N={N}: "
                    f"mean of {N} binary task outcomes must equal exact k/{N} ({grid_ref!r})."
                )
            if obs_full_mat is None and ordered_batch_outcomes:
                obs_by_cand: List[Dict[int, int]] = [{} for _ in range(M)]
                for batch_ev in ordered_batch_outcomes:
                    for (t_i, c_i), y_i in batch_ev:
                        obs_by_cand[c_i][t_i] = y_i
                obs_ones = [sum(d.values()) for d in obs_by_cand]
                obs_zeros = [len(d) - obs_ones[c] for c, d in enumerate(obs_by_cand)]
                if not (obs_ones[winner] <= k_near_ref <= N - obs_zeros[winner]):
                    raise ValueError(
                        f"Contradictory Regime-A reference winner_cohort_tgc={agg_tgc!r} ({k_near_ref}/{N}): "
                        f"observed {obs_ones[winner]} wins and {obs_zeros[winner]} losses on winner={winner} "
                        f"bound true successes to [{obs_ones[winner]}, {N - obs_zeros[winner]}]."
                    )
                # Also cross-check exact_match against partial observed rival win/loss bounds!
                forced_loss = any(
                    (obs_ones[c] > k_near_ref) or (obs_ones[c] == k_near_ref and tr_snap[c] < tr_snap[winner])
                    for c in range(M)
                    if c != winner
                )
                if forced_loss and exact_match is True:
                    raise ValueError(
                        f"Contradictory Regime-A reference evaluation: observed rival wins prove winner={winner} "
                        f"with {k_near_ref}/{N} wins cannot be the cohort winner, yet oracle_correct_vs_cohort_winner=True."
                    )
                forced_win = all(
                    ((N - obs_zeros[c]) < k_near_ref)
                    or ((N - obs_zeros[c]) == k_near_ref and tr_snap[winner] < tr_snap[c])
                    for c in range(M)
                    if c != winner
                )
                if forced_win and exact_match is False:
                    raise ValueError(
                        f"Contradictory Regime-A reference evaluation: observed rival losses prove no rival can beat "
                        f"winner={winner} ({k_near_ref}/{N}, tie_rank={tr_snap[winner]}), yet oracle_correct_vs_cohort_winner=False."
                    )
        if glob_det and exact_match is False:
            raise ValueError(
                "Globally determined winner (exact deterministic census) contradicts the reference oracle; "
                "refusing to emit globally_determined=True alongside oracle_correct_vs_cohort_winner=False."
            )
        if obs_full_mat is not None and regime == "A_same_oracle_deterministic":
            obs_winner_tgc = sum(obs_full_mat[i][winner] for i in range(N)) / N
            if not math.isclose(agg_tgc, obs_winner_tgc, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Reference winner_cohort_tgc={agg_tgc} contradicts exact full-census matrix TGC="
                    f"{obs_winner_tgc} under Regime A; refusing to emit a contradictory SealedCohortRecord."
                )
            derived_w = exact_winner([sum(obs_full_mat[i][c] for i in range(N)) for c in range(M)], tr_snap)
            if exact_match != (winner == derived_w):
                raise ValueError(
                    f"Reference oracle_correct_vs_cohort_winner={exact_match} contradicts exact full-census "
                    f"matrix winner={derived_w} (returned winner={winner}) under Regime A."
                )

    # Single-domain primary endpoint: never mix host CPU ms into simulated model ms!
    if snap_timing_prov == "measured_wall":
        total_cp_ms = controller_wall_ms
    else:
        total_cp_ms = p1_reported_ms + exec_reported_ms

    rec = SealedCohortRecord(
        cohort_id=clean_cohort_id,
        split=split_name,
        is_protected_test=is_protected,
        regime=regime,
        regime_b_manifest_sha256=regime_b_manifest_hash,
        policy_arm=policy_arm,
        stage0_action=stage0_action,
        final_action=final_action,
        n_tasks=N,
        n_families=n_fams,
        n_candidates=M,
        tie_ranks=tr_snap,
        delta_rational=committed.delta_rational,
        eta_rational=committed.eta_rational,
        b_cells=b_cells,
        use_family_blocks=use_family_blocks,
        n_stage0_outer=n_stage0_outer,
        n_stage0_inner_select=eff_inner_select,
        n_stage0_inner_eval=n_stage0_inner_eval,
        n_stage1_mc=n_stage1_mc,
        ordered_task_manifest_sha256=task_manifest_hash,
        harness_roster_sha256=harness_roster_sha256,
        model_fingerprint_sha256=model_fp,
        p1_matrix_sha256=p1_matrix_hash,
        outcome_digest_sha256=outcome_digest,
        route_commit_sha256=committed.route_commit_sha256,
        selector_seed_stage0=s0_seed,
        selector_seed_stage1=s1_seed,
        audit_seed=audit_seed,
        audit_seed_source=audit_seed_source,
        winner=winner,
        winner_cohort_tgc=agg_tgc,
        oracle_correct_vs_cohort_winner=exact_match,
        paid_cells=p_cells,
        paid_tasks=p_tasks,
        paid_waves=p_waves,
        max_executed_batch=max_b,
        early_certificate=early_cert,
        used_completion=used_comp,
        globally_determined=glob_det,
        determined_among_survivors=det_among_surv,
        used_statistical_elimination=used_stat_elim,
        predicted_post_p1_residency=predicted_post_p1_res,
        timing_provenance=snap_timing_prov,
        backend_revision=snap_backend_rev,
        stage0_wall_ms=stage0_wall_ms,
        stage1_wall_ms=stage1_wall_ms,
        p1_reported_ms=p1_reported_ms,
        execution_reported_ms=exec_reported_ms,
        controller_wall_ms=controller_wall_ms,
        reference_eval_wall_ms=ref_eval_wall_ms,
        total_critical_path_ms=total_cp_ms,
        pre_p1_cache=pre_cache,
        post_p1_cache=post_p1_cache,
        post_exec_cache=post_exec_cache,
        p1_wave1_positive_units=p1_wave1_positive_units,
        p1_cheap_winner=p1_cheap_winner,
        p1_cpps_max_rival_pos_units=p1_cpps_max_rival_pos_units,
        p1_lazy_row_w2_excess=p1_lazy_row_w2_excess,
    )
    if not verify_record_route_commit(rec):
        raise RuntimeError("Internal integrity error: emitted SealedCohortRecord failed route-commit self-verification.")
    return rec, tuple(ordered_batch_outcomes)


def run_sealed_cohort_policy(
    cohort_id: str,
    tasks: Sequence[TaskDescriptor],
    M: int,
    tie_ranks: Sequence[int],
    regime: str,
    policy_arm: str,
    backend: CohortExecutionBackend,
    model: Optional[ProspectiveSelectorModel] = None,
    regime_b_config: Optional[RegimeBConfig] = None,
    harness_roster_sha256: str = "",
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    selector_seed_stage0: int = 9001,
    selector_seed_stage1: int = 9002,
    audit_seed_provider: Optional[Callable[[CommittedRouteRecord], int]] = None,
    pre_audit_journal_callback: Optional[Callable[[CommittedRouteRecord], None]] = None,
    export_trajectories: bool = False,
    blind_release_mode: bool = True,
    evaluate_reference: bool = False,
    release_authorization: Optional[Phase2ReleaseAuthorization] = None,
    n_stage0_outer: int = 12,
    n_stage0_inner_select: Optional[int] = None,
    n_stage0_inner_eval: int = 4,
    n_stage1_mc: int = 16,
    use_family_blocks: bool = True,
) -> SealedCohortRecord:
    """
    Execute one cohort under a fixed or prospective policy arm with strict AppWorld test-split
    blinding, preflight validation, commit-before-audit manifest hashing, and single-domain timing.
    """
    rec, _ = _run_sealed_cohort_policy_internal(
        cohort_id=cohort_id,
        tasks=tasks,
        M=M,
        tie_ranks=tie_ranks,
        regime=regime,
        policy_arm=policy_arm,
        backend=backend,
        model=model,
        regime_b_config=regime_b_config,
        harness_roster_sha256=harness_roster_sha256,
        delta=delta,
        b_cells=b_cells,
        eta=eta,
        selector_seed_stage0=selector_seed_stage0,
        selector_seed_stage1=selector_seed_stage1,
        audit_seed_provider=audit_seed_provider,
        pre_audit_journal_callback=pre_audit_journal_callback,
        export_trajectories=export_trajectories,
        blind_release_mode=blind_release_mode,
        evaluate_reference=evaluate_reference,
        release_authorization=release_authorization,
        n_stage0_outer=n_stage0_outer,
        n_stage0_inner_select=n_stage0_inner_select,
        n_stage0_inner_eval=n_stage0_inner_eval,
        n_stage1_mc=n_stage1_mc,
        use_family_blocks=use_family_blocks,
    )
    return rec


@dataclass(frozen=True)
class ResidencyInterventionResult:
    """
    Causal same-matrix residency intervention pairing IDENTICAL cohorts, P1 outcomes,
    ordered cell outcomes, AND all audit verdict flags across randomized warm vs. cold residency.
    Explicitly distinguishes `invariance_scope='full_oracle_matrix'` (full census OR independent
    oracle matrix commitment verified on both states) from `'observed_path_only'`!
    When executed on a protected split with `blind_release_mode=True`, raw binary test labels are
    withheld (`outcomes_blinded=True`, `ordered_batch_outcomes=()`) while preserving full
    cryptographic trace-envelope and coordinate-structure verification.
    """
    cohort_id: str
    policy_arm: str
    execution_order: Tuple[str, str]
    audit_seed: Optional[int]
    achieved_warm_residency: float
    achieved_cold_residency: float
    warm_record: SealedCohortRecord
    cold_record: SealedCohortRecord
    invariance_scope: str  # "full_oracle_matrix" | "observed_path_only" | "score_only_unverified_trace"
    oracle_matrix_commitment_sha256: Optional[str]  # verified common full-oracle digest when full_matrix_invariance_verified
    execution_trace_digest_sha256: Optional[str]  # verified common token/action/tool/state digest when matched
    cell_trace_digests_sha256: Mapping[Tuple[int, int], str]  # verified per-cell trace digests for cross-arm checks
    observed_path_invariance_verified: bool
    full_matrix_invariance_verified: bool
    invariance_verified: bool
    invariance_failures: Tuple[str, ...]
    warm_to_cold_delta_ms: Optional[float]  # None whenever invariance_verified is False!
    purchased_cells: Tuple[Tuple[int, int], ...] = ()
    ordered_batch_outcomes: Tuple[Tuple[Tuple[Tuple[int, int], int], ...], ...] = ()
    backend_trace_digest_sha256: Optional[str] = None
    outcomes_blinded: bool = False
    ordered_batch_coords: Tuple[Tuple[Tuple[int, int], ...], ...] = ()

    def __post_init__(self) -> None:
        if type(self) is not ResidencyInterventionResult:
            raise TypeError("ResidencyInterventionResult subclasses are not permitted.")
        if type(self.cohort_id) is not str or not self.cohort_id:
            raise ValueError("cohort_id must be a non-empty strict str.")
        if self.policy_arm not in ("fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"):
            raise ValueError(f"Unsupported intervention policy_arm {self.policy_arm!r}.")
        if self.execution_order not in (("warm", "cold"), ("cold", "warm")):
            raise ValueError(f"Invalid execution_order {self.execution_order!r}.")
        if self.policy_arm == "fixed_full_no_proxy":
            if self.audit_seed is not None:
                raise ValueError(
                    f"fixed_full_no_proxy full census uses no random sampling; audit_seed must be None, got {self.audit_seed!r}."
                )
        else:
            if not _is_strict_int(self.audit_seed) or self.audit_seed < 0:
                raise ValueError(f"audit_seed must be nonnegative strict int, got {self.audit_seed!r}.")
        for bname in (
            "observed_path_invariance_verified",
            "full_matrix_invariance_verified",
            "invariance_verified",
            "outcomes_blinded",
        ):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"ResidencyInterventionResult.{bname} must be strict bool.")
        if type(self.warm_record) is not SealedCohortRecord or type(self.cold_record) is not SealedCohortRecord:
            raise ValueError("warm_record and cold_record must be exact SealedCohortRecord instances.")
        _revalidate_exact_dataclass(self.warm_record, SealedCohortRecord)
        _revalidate_exact_dataclass(self.cold_record, SealedCohortRecord)
        if not verify_record_route_commit(self.warm_record) or not verify_record_route_commit(self.cold_record):
            raise ValueError(
                "Contradictory ResidencyInterventionResult: warm_record or cold_record failed route-commit verification."
            )
        if self.warm_record.model_fingerprint_sha256 != self.cold_record.model_fingerprint_sha256:
            raise ValueError(
                "Contradictory ResidencyInterventionResult: warm_record and cold_record model_fingerprint_sha256 disagree."
            )
        _validate_unit_float(self.achieved_warm_residency, "achieved_warm_residency", allow_fraction=False)
        _validate_unit_float(self.achieved_cold_residency, "achieved_cold_residency", allow_fraction=False)
        # Reconcile claimed achieved residency directly against sealed cache observations!
        rec_warm_cache = (
            self.warm_record.post_p1_cache
            if self.warm_record.post_p1_cache is not None
            else self.warm_record.pre_p1_cache
        )
        rec_cold_cache = (
            self.cold_record.post_p1_cache
            if self.cold_record.post_p1_cache is not None
            else self.cold_record.pre_p1_cache
        )
        if not math.isclose(
            float(self.achieved_warm_residency),
            float(rec_warm_cache.estimated_task_residency),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ) or not math.isclose(
            float(self.achieved_cold_residency),
            float(rec_cold_cache.estimated_task_residency),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Contradictory ResidencyInterventionResult: claimed achieved residency "
                f"({self.achieved_warm_residency}, {self.achieved_cold_residency}) disagrees with sealed "
                f"cache snapshots ({rec_warm_cache.estimated_task_residency}, {rec_cold_cache.estimated_task_residency})."
            )
        if self.invariance_scope not in ("full_oracle_matrix", "observed_path_only", "score_only_unverified_trace"):
            raise ValueError(f"Invalid invariance_scope {self.invariance_scope!r}.")
        if not isinstance(self.invariance_failures, tuple) or any(
            type(f) is not str or not f for f in self.invariance_failures
        ):
            raise ValueError("invariance_failures must be a tuple of non-empty strings.")
        # Protected test splits MUST NEVER expose per-task raw binary labels in public intervention results!
        if self.warm_record.is_protected_test or self.cold_record.is_protected_test:
            if not self.outcomes_blinded or self.ordered_batch_outcomes != ():
                raise ValueError(
                    "Protected test split ResidencyInterventionResult MUST set outcomes_blinded=True "
                    "and ordered_batch_outcomes=() (per-task test labels may not be exposed)."
                )
        if self.outcomes_blinded:
            if not (self.warm_record.is_protected_test and self.cold_record.is_protected_test):
                raise ValueError("outcomes_blinded=True is only permitted for protected test splits.")
            if self.ordered_batch_outcomes != ():
                raise ValueError("outcomes_blinded=True cannot carry unblinded ordered_batch_outcomes.")

        if not self.invariance_verified:
            if self.warm_to_cold_delta_ms is not None:
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: invariance_verified=False requires "
                    "warm_to_cold_delta_ms=None."
                )
        else:
            if (
                not self.observed_path_invariance_verified
                or len(self.invariance_failures) > 0
                or self.warm_to_cold_delta_ms is None
                or self.execution_trace_digest_sha256 is None
            ):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: invariance_verified=True cannot coexist "
                    "with observed_path_invariance_verified=False, non-empty invariance_failures, or missing delta/trace."
                )
            t_wcd = type(self.warm_to_cold_delta_ms)
            if t_wcd is not int and t_wcd is not float:
                raise ValueError(f"warm_to_cold_delta_ms must be strict finite int/float, got {self.warm_to_cold_delta_ms!r}.")
            try:
                delta_f = float(self.warm_to_cold_delta_ms)
            except OverflowError as exc:
                raise ValueError(
                    f"warm_to_cold_delta_ms overflows float range, got {self.warm_to_cold_delta_ms!r}."
                ) from exc
            if not math.isfinite(delta_f):
                raise ValueError(f"warm_to_cold_delta_ms must be finite float, got {self.warm_to_cold_delta_ms!r}.")
            exp_delta = self.cold_record.total_critical_path_ms - self.warm_record.total_critical_path_ms
            if not math.isclose(delta_f, float(exp_delta), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Contradictory ResidencyInterventionResult: warm_to_cold_delta_ms={self.warm_to_cold_delta_ms} "
                    f"disagrees with cold - warm critical path ({exp_delta})."
                )

        if self.full_matrix_invariance_verified:
            if (
                not self.observed_path_invariance_verified
                or self.invariance_scope != "full_oracle_matrix"
                or type(self.oracle_matrix_commitment_sha256) is not str
                or not _SHA256_RE.match(self.oracle_matrix_commitment_sha256)
                or len(self.invariance_failures) > 0
            ):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: full_matrix_invariance_verified=True "
                    "requires observed_path_invariance_verified=True, full_oracle_matrix scope, valid oracle SHA, and zero failures."
                )
            if (
                self.policy_arm == "fixed_full_no_proxy"
                and self.oracle_matrix_commitment_sha256 != self.warm_record.outcome_digest_sha256
            ):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: oracle_matrix_commitment_sha256 disagrees "
                    "with completed full-census warm_record.outcome_digest_sha256."
                )

        if self.observed_path_invariance_verified:
            w_r = self.warm_record
            c_r = self.cold_record
            if float(self.achieved_warm_residency) <= float(self.achieved_cold_residency):
                raise ValueError(
                    f"Contradictory ResidencyInterventionResult: observed_path_invariance_verified=True requires "
                    f"achieved_warm_residency ({self.achieved_warm_residency}) > achieved_cold_residency ({self.achieved_cold_residency})."
                )
            if w_r.cohort_id != f"{self.cohort_id}_warm" or c_r.cohort_id != f"{self.cohort_id}_cold":
                raise ValueError("Contradictory ResidencyInterventionResult: warm/cold record cohort_id mismatch.")
            if w_r.policy_arm != self.policy_arm or c_r.policy_arm != self.policy_arm:
                raise ValueError("Contradictory ResidencyInterventionResult: warm/cold record policy_arm mismatch.")
            if w_r.audit_seed != self.audit_seed or c_r.audit_seed != self.audit_seed:
                raise ValueError("Contradictory ResidencyInterventionResult: warm/cold record audit_seed mismatch.")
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
                or w_r.p1_cheap_winner != c_r.p1_cheap_winner
                or w_r.p1_cpps_max_rival_pos_units != c_r.p1_cpps_max_rival_pos_units
                or w_r.p1_lazy_row_w2_excess != c_r.p1_lazy_row_w2_excess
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
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: warm_record and cold_record outcomes/settings/flags disagree."
                )
            if type(self.backend_trace_digest_sha256) is not str or not _SHA256_RE.match(self.backend_trace_digest_sha256):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: observed_path_invariance_verified=True requires "
                    "a valid 64-hex backend_trace_digest_sha256."
                )
            if type(self.execution_trace_digest_sha256) is not str or not _SHA256_RE.match(self.execution_trace_digest_sha256):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: observed_path_invariance_verified=True requires "
                    "a valid 64-hex execution_trace_digest_sha256."
                )
            if not isinstance(self.cell_trace_digests_sha256, Mapping):
                raise ValueError("cell_trace_digests_sha256 must be a Mapping.")
            for ck, cv in self.cell_trace_digests_sha256.items():
                if not (
                    type(ck) is tuple
                    and len(ck) == 2
                    and _is_strict_int(ck[0])
                    and _is_strict_int(ck[1])
                    and 0 <= ck[0] < w_r.n_tasks
                    and 0 <= ck[1] < w_r.n_candidates
                ):
                    raise ValueError(f"Invalid cell key {ck!r} in cell_trace_digests_sha256.")
                if type(cv) is not str or not _SHA256_RE.match(cv):
                    raise ValueError(f"Invalid 64-hex digest for {ck!r} in cell_trace_digests_sha256.")
            exp_env = compute_intervention_trace_envelope_sha256(
                backend_trace_digest_sha256=self.backend_trace_digest_sha256,
                cell_trace_digests_sha256=self.cell_trace_digests_sha256,
                outcome_digest_sha256=w_r.outcome_digest_sha256,
                ordered_batch_coords=self.ordered_batch_coords,
                oracle_matrix_commitment_sha256=self.oracle_matrix_commitment_sha256,
            )
            if self.execution_trace_digest_sha256 != exp_env:
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: execution_trace_digest_sha256 does not match "
                    "compute_intervention_trace_envelope_sha256(...)."
                )
            if not isinstance(self.purchased_cells, tuple) or len(self.purchased_cells) != w_r.paid_cells:
                raise ValueError(
                    f"Contradictory ResidencyInterventionResult: purchased_cells length ({len(self.purchased_cells) if isinstance(self.purchased_cells, tuple) else 'invalid'}) "
                    f"!= paid_cells ({w_r.paid_cells})."
                )
            p_set: set[Tuple[int, int]] = set()
            for ck in self.purchased_cells:
                if not (
                    type(ck) is tuple
                    and len(ck) == 2
                    and _is_strict_int(ck[0])
                    and _is_strict_int(ck[1])
                    and 0 <= ck[0] < w_r.n_tasks
                    and 0 <= ck[1] < w_r.n_candidates
                ):
                    raise ValueError(f"Invalid cell {ck!r} in purchased_cells.")
                if ck in p_set:
                    raise ValueError(f"Duplicate cell {ck!r} in purchased_cells.")
                p_set.add(ck)
            if not p_set.issubset(self.cell_trace_digests_sha256.keys()):
                raise ValueError(
                    "Contradictory ResidencyInterventionResult: cell_trace_digests_sha256 does not cover all purchased_cells."
                )
            if self.policy_arm != "fixed_full_no_proxy":
                if not self.outcomes_blinded:
                    if not isinstance(self.ordered_batch_outcomes, tuple) or not self.ordered_batch_outcomes:
                        raise ValueError(
                            "Contradictory ResidencyInterventionResult: non-blinded lazy intervention requires ordered_batch_outcomes."
                        )
                    obs_cells: set[Tuple[int, int]] = set()
                    obs_tasks: set[int] = set()
                    max_b_obs = 0
                    for batch in self.ordered_batch_outcomes:
                        if not isinstance(batch, tuple) or not batch:
                            raise ValueError("Malformed ordered_batch_outcomes batch.")
                        max_b_obs = max(max_b_obs, len(batch))
                        for item in batch:
                            if not (isinstance(item, tuple) and len(item) == 2):
                                raise ValueError("Malformed ordered_batch_outcomes entry.")
                            ck, val = item
                            if not (
                                type(ck) is tuple
                                and len(ck) == 2
                                and _is_strict_int(ck[0])
                                and _is_strict_int(ck[1])
                                and 0 <= ck[0] < w_r.n_tasks
                                and 0 <= ck[1] < w_r.n_candidates
                            ):
                                raise ValueError(f"Invalid cell {ck!r} in ordered_batch_outcomes.")
                            if not _is_strict_binary(val):
                                raise ValueError(f"Non-binary outcome {val!r} in ordered_batch_outcomes.")
                            if ck in obs_cells:
                                raise ValueError(f"Duplicate cell {ck!r} in ordered_batch_outcomes.")
                            obs_cells.add(ck)
                            obs_tasks.add(ck[0])
                    if (
                        obs_cells != p_set
                        or len(obs_tasks) != w_r.paid_tasks
                        or len(self.ordered_batch_outcomes) != w_r.paid_waves
                        or max_b_obs != w_r.max_executed_batch
                        or _hash_revealed_outcomes(self.ordered_batch_outcomes) != w_r.outcome_digest_sha256
                        or self.ordered_batch_coords != tuple(tuple(ck for ck, _ in b) for b in self.ordered_batch_outcomes)
                    ):
                        raise ValueError(
                            "Contradictory ResidencyInterventionResult: ordered_batch_outcomes disagrees with "
                            "purchased_cells, counters, or warm_record.outcome_digest_sha256."
                        )
                    if (
                        self.full_matrix_invariance_verified
                        and len(obs_cells) == w_r.n_tasks * w_r.n_candidates
                        and self.oracle_matrix_commitment_sha256
                        != _reconstruct_full_grid_digest(self.ordered_batch_outcomes, w_r.n_tasks, w_r.n_candidates)
                    ):
                        raise ValueError(
                            "Contradictory ResidencyInterventionResult: oracle_matrix_commitment_sha256 disagrees "
                            "with completed full-grid ordered_batch_outcomes."
                        )
                else:
                    if not isinstance(self.ordered_batch_coords, tuple) or not self.ordered_batch_coords:
                        raise ValueError(
                            "Contradictory ResidencyInterventionResult: blinded lazy intervention requires ordered_batch_coords."
                        )
                    obs_cells_b: set[Tuple[int, int]] = set()
                    obs_tasks_b: set[int] = set()
                    max_b_obs_b = 0
                    for batch_c in self.ordered_batch_coords:
                        if not isinstance(batch_c, tuple) or not batch_c:
                            raise ValueError("Malformed ordered_batch_coords batch.")
                        max_b_obs_b = max(max_b_obs_b, len(batch_c))
                        for ck in batch_c:
                            if not (
                                type(ck) is tuple
                                and len(ck) == 2
                                and _is_strict_int(ck[0])
                                and _is_strict_int(ck[1])
                                and 0 <= ck[0] < w_r.n_tasks
                                and 0 <= ck[1] < w_r.n_candidates
                            ):
                                raise ValueError(f"Invalid cell {ck!r} in ordered_batch_coords.")
                            if ck in obs_cells_b:
                                raise ValueError(f"Duplicate cell {ck!r} in ordered_batch_coords.")
                            obs_cells_b.add(ck)
                            obs_tasks_b.add(ck[0])
                    if (
                        obs_cells_b != p_set
                        or len(obs_tasks_b) != w_r.paid_tasks
                        or len(self.ordered_batch_coords) != w_r.paid_waves
                        or max_b_obs_b != w_r.max_executed_batch
                    ):
                        raise ValueError(
                            "Contradictory ResidencyInterventionResult: ordered_batch_coords disagrees with "
                            "purchased_cells or sealed record counters."
                        )
            else:
                if self.ordered_batch_coords != () or self.ordered_batch_outcomes != ():
                    raise ValueError(
                        "Contradictory ResidencyInterventionResult: fixed_full_no_proxy must have empty "
                        "ordered_batch_coords and ordered_batch_outcomes."
                    )


def run_same_matrix_residency_intervention(
    cohort_id: str,
    tasks: Sequence[TaskDescriptor],
    M: int,
    tie_ranks: Sequence[int],
    policy_arm: str,
    backend: CohortExecutionBackend,
    *,
    harness_roster_sha256: str,
    warm_residency: float = 0.95,
    cold_residency: float = 0.0,
    audit_seed: Optional[int] = 4242,
    order_seed: int = 77,
    delta: Any = Fr(1, 20),
    b_cells: int = 16,
    eta: Any = Fr(17, 20),
    evaluate_reference: bool = False,
    blind_release_mode: bool = True,
    release_authorization: Optional[Phase2ReleaseAuthorization] = None,
    require_full_matrix_commitment: bool = True,
) -> ResidencyInterventionResult:
    """
    Causally isolate cache occupancy on Regime A by replaying the EXACT SAME snapshotted cohort,
    policy arm, and fixed audit_seed across randomized warm vs. cold residency states via the
    backend's public treatment interface, verifying FULL outcome & verdict invariance!
    When `require_full_matrix_commitment=True` (default), a lazy audit without an independent
    full-oracle commitment (`oracle_matrix_commitment_sha256`) is labeled `observed_path_only`
    and sets `full_matrix_invariance_verified=False` and `invariance_verified=False`.
    """
    if policy_arm not in ("fixed_lazy_row", "fixed_atomic_cell", "fixed_full_no_proxy"):
        raise ValueError(f"Same-matrix intervention supports fixed arms, got {policy_arm!r}.")
    if not _is_strict_int(order_seed):
        raise ValueError("order_seed must be a strict int.")
    if policy_arm == "fixed_full_no_proxy":
        if audit_seed is not None and (not _is_strict_int(audit_seed) or audit_seed < 0):
            raise ValueError("audit_seed must be None or a nonnegative strict int for fixed_full_no_proxy.")
    else:
        if not _is_strict_int(audit_seed) or audit_seed < 0:
            raise ValueError("audit_seed (>= 0) must be a strict int for lazy arms.")
    if not isinstance(backend, CohortExecutionBackend):
        raise ValueError("backend must be a CohortExecutionBackend.")
    if "A_same_oracle_deterministic" not in backend.supported_regimes:
        raise BackendCapabilityError("Backend must support Regime A for same-matrix residency intervention.")
    if backend.timing_provenance not in VALID_TIMING_PROVENANCE:
        raise ValueError(f"Invalid backend.timing_provenance {backend.timing_provenance!r}.")
    if type(backend.backend_revision) is not str or not backend.backend_revision:
        raise ValueError("backend.backend_revision must be non-empty strict str.")
    if type(require_full_matrix_commitment) is not bool:
        raise ValueError("require_full_matrix_commitment must be strict bool.")

    w_res = _validate_unit_float(warm_residency, "warm_residency")
    c_res = _validate_unit_float(cold_residency, "cold_residency")
    if w_res <= c_res:
        raise ValueError(
            f"Same-matrix residency intervention requires meaningful contrast warm_residency > cold_residency, "
            f"got warm={w_res}, cold={c_res}."
        )

    # Snapshot ordered cohort and tie ranks ONCE before either run, and validate ALL run parameters
    # BEFORE applying any residency treatment to the backend!
    task_snap = _validate_task_descriptors(tasks, require_complete_families=True)
    clean_cohort_id = _validate_cohort_alias(cohort_id, task_snap)
    _validate_cohort_alias(f"{clean_cohort_id}_warm", task_snap)
    _validate_cohort_alias(f"{clean_cohort_id}_cold", task_snap)
    if type(harness_roster_sha256) is not str or not _SHA256_RE.match(harness_roster_sha256):
        raise ValueError("harness_roster_sha256 must be a strict 64-hex SHA-256 digest.")
    if type(evaluate_reference) is not bool or type(blind_release_mode) is not bool:
        raise ValueError("evaluate_reference and blind_release_mode must be strict bool.")
    if not _is_strict_int(M) or M < 2:
        raise ValueError(f"M must be strict int >= 2, got {M!r}.")
    if isinstance(tie_ranks, (str, bytes)):
        raise ValueError("tie_ranks must be a sequence of strict ints.")
    tr_snap = tuple(tie_ranks)
    if len(tr_snap) != M or any(not _is_strict_int(x) for x in tr_snap) or set(tr_snap) != set(range(M)):
        raise ValueError(f"tie_ranks must be strict permutation of 0..{M-1}.")
    _to_strict_unit_fraction(delta, "delta")
    _to_strict_unit_fraction(eta, "eta")
    min_b_iv = M if policy_arm == "fixed_lazy_row" else 1
    if not _is_strict_int(b_cells) or b_cells < min_b_iv:
        raise ValueError(f"b_cells must be strict int >= {min_b_iv} for policy_arm={policy_arm!r}, got {b_cells!r}.")

    # Enforce protected split hold BEFORE applying any residency treatment or touching the backend!
    split_name = task_snap[0].split
    if split_name == "test_challenge":
        raise ProtectedSplitComplianceError(
            "Split 'test_challenge' (417 tasks) is explicitly DEFERRED in docs/paper_spec_decaudit.md."
        )
    if split_name in PROTECTED_SPLITS:
        if type(release_authorization) is not Phase2ReleaseAuthorization:
            raise ProtectedSplitComplianceError(
                f"HOLD on protected AppWorld split {split_name!r}: refusing intervention without verified "
                f"Phase2ReleaseAuthorization bound to this harness_roster_sha256."
            )
        # Re-validate authorization invariants & cryptographic manifest_sha256 BEFORE touching backend residency!
        _revalidate_exact_dataclass(release_authorization, Phase2ReleaseAuthorization)
        backend_roster_sha = getattr(backend, "harness_roster_sha256", None)
        require_backend_roster_iv = (not isinstance(backend, SimulatedServingBackend)) or (
            getattr(backend, "timing_provenance", None) == "measured_wall"
        )
        if require_backend_roster_iv and (
            type(backend_roster_sha) is not str or not _SHA256_RE.match(backend_roster_sha)
        ):
            raise ProtectedSplitComplianceError(
                "Scored/measured backend must expose a valid 64-hex harness_roster_sha256 commitment."
            )
        if (
            release_authorization.approved_split != split_name
            or release_authorization.harness_roster_sha256 != harness_roster_sha256
            or (
                backend_roster_sha is not None
                and (
                    type(backend_roster_sha) is not str
                    or not _SHA256_RE.match(backend_roster_sha)
                    or backend_roster_sha != harness_roster_sha256
                    or release_authorization.harness_roster_sha256 != backend_roster_sha
                )
            )
        ):
            raise ProtectedSplitComplianceError(
                f"HOLD on protected AppWorld split {split_name!r}: refusing intervention without verified "
                f"Phase2ReleaseAuthorization bound to this harness_roster_sha256."
            )
        if evaluate_reference and blind_release_mode:
            raise ProtectedSplitComplianceError(
                f"Refusing immediate per-cohort reference evaluation on protected split {split_name!r} "
                f"while blind_release_mode=True."
            )
    else:
        backend_roster_sha_dev = getattr(backend, "harness_roster_sha256", None)
        require_backend_roster_iv_dev = (not isinstance(backend, SimulatedServingBackend)) or (
            getattr(backend, "timing_provenance", None) == "measured_wall"
        )
        if require_backend_roster_iv_dev and (
            type(backend_roster_sha_dev) is not str or not _SHA256_RE.match(backend_roster_sha_dev)
        ):
            raise ValueError(
                "Scored/measured backend must expose a valid 64-hex harness_roster_sha256 commitment."
            )
        if backend_roster_sha_dev is not None and (
            type(backend_roster_sha_dev) is not str
            or not _SHA256_RE.match(backend_roster_sha_dev)
            or backend_roster_sha_dev != harness_roster_sha256
        ):
            raise ValueError(
                "Caller harness_roster_sha256 does not match the backend's actual harness roster."
            )

    backend_roster_size_iv = getattr(backend, "harness_roster_size", None)
    require_backend_size_iv = (not isinstance(backend, SimulatedServingBackend)) or (
        getattr(backend, "timing_provenance", None) == "measured_wall"
    )
    if (require_backend_size_iv or backend_roster_size_iv is not None) and (
        not _is_strict_int(backend_roster_size_iv) or backend_roster_size_iv != M
    ):
        if split_name in PROTECTED_SPLITS:
            raise ProtectedSplitComplianceError(
                "Caller candidate count M does not match the backend's actual harness roster cardinality."
            )
        raise ValueError(
            f"Caller candidate count M={M} does not match backend harness_roster_size={backend_roster_size_iv!r}."
        )

    order: Tuple[str, str] = ("warm", "cold") if random.Random(order_seed).random() < 0.5 else ("cold", "warm")
    records: Dict[str, SealedCohortRecord] = {}
    batch_outcomes: Dict[str, Tuple[Tuple[Tuple[Tuple[int, int], int], ...], ...]] = {}
    purchased_cells_by_state: Dict[str, FrozenSet[Tuple[int, int]]] = {}
    oracle_commits: Dict[str, Optional[str]] = {}
    trace_digests: Dict[str, Optional[str]] = {}
    cell_traces: Dict[str, Optional[Dict[Tuple[int, int], str]]] = {}
    achieved: Dict[str, float] = {}

    for state_name in order:
        target_res = w_res if state_name == "warm" else c_res
        treat_snap, restore_token = backend.apply_residency_treatment(target_res, lock_post_p1_residency=True)
        try:
            if type(treat_snap) is not CacheResidencySnapshot:
                raise ValueError("apply_residency_treatment must return a CacheResidencySnapshot.")
            _revalidate_exact_dataclass(treat_snap, CacheResidencySnapshot)
            rec, b_out = _run_sealed_cohort_policy_internal(
                cohort_id=f"{clean_cohort_id}_{state_name}",
                tasks=task_snap,
                M=M,
                tie_ranks=tr_snap,
                regime="A_same_oracle_deterministic",
                policy_arm=policy_arm,
                backend=backend,
                harness_roster_sha256=harness_roster_sha256,
                delta=delta,
                b_cells=b_cells,
                eta=eta,
                audit_seed_provider=(None if policy_arm == "fixed_full_no_proxy" else (lambda _commit: audit_seed)),
                evaluate_reference=evaluate_reference,
                blind_release_mode=blind_release_mode,
                release_authorization=release_authorization,
                _check_oracle_commitment=False,
            )
            records[state_name] = rec
            batch_outcomes[state_name] = b_out
            if policy_arm == "fixed_full_no_proxy":
                purchased_cells_by_state[state_name] = frozenset(
                    (i, c) for i in range(len(task_snap)) for c in range(M)
                )
            else:
                purchased_cells_by_state[state_name] = frozenset(
                    coord for batch in b_out for (coord, _val) in batch
                )
            raw_oc = backend.oracle_matrix_commitment_sha256(task_snap)
            if raw_oc is not None and (type(raw_oc) is not str or not _SHA256_RE.match(raw_oc)):
                raise ValueError("oracle_matrix_commitment_sha256 must return None or a 64-hex SHA-256 digest.")
            oracle_commits[state_name] = raw_oc
            raw_td = backend.execution_trace_digest_sha256(task_snap)
            if raw_td is not None and (type(raw_td) is not str or not _SHA256_RE.match(raw_td)):
                raise ValueError("execution_trace_digest_sha256 must return None or a 64-hex SHA-256 digest.")
            trace_digests[state_name] = raw_td
            raw_ct = backend.cell_trace_digests_sha256(task_snap)
            if raw_ct is not None:
                if not isinstance(raw_ct, Mapping):
                    raise ValueError("cell_trace_digests_sha256 must return None or Mapping[(int, int), 64-hex str].")
                clean_ct: Dict[Tuple[int, int], str] = {}
                for ck, cv in raw_ct.items():
                    if not (
                        isinstance(ck, tuple)
                        and len(ck) == 2
                        and _is_strict_int(ck[0])
                        and _is_strict_int(ck[1])
                        and 0 <= ck[0] < len(task_snap)
                        and 0 <= ck[1] < M
                    ):
                        raise ValueError(f"Invalid or out-of-bounds cell key {ck!r} in cell_trace_digests_sha256.")
                    if type(cv) is not str or not _SHA256_RE.match(cv):
                        raise ValueError(f"Invalid 64-hex digest for cell {ck!r} in cell_trace_digests_sha256.")
                    clean_ct[ck] = cv
                cell_traces[state_name] = clean_ct
            else:
                cell_traces[state_name] = None
            eff_cache = rec.post_p1_cache if rec.post_p1_cache is not None else rec.pre_p1_cache
            achieved[state_name] = eff_cache.estimated_task_residency
        finally:
            backend.restore_residency_state(restore_token)

    w_rec = records["warm"]
    c_rec = records["cold"]
    obs_failures: List[str] = []

    if w_rec.timing_provenance != c_rec.timing_provenance:
        obs_failures.append(
            f"incompatible timing_provenance across residency states: warm={w_rec.timing_provenance!r} != cold={c_rec.timing_provenance!r}"
        )
    if w_rec.backend_revision != c_rec.backend_revision:
        obs_failures.append(
            f"incompatible backend_revision across residency states: warm={w_rec.backend_revision!r} != cold={c_rec.backend_revision!r}"
        )
    if achieved["warm"] <= achieved["cold"]:
        obs_failures.append(
            f"no achieved residency contrast: warm={achieved['warm']:.4f} <= cold={achieved['cold']:.4f}"
        )
    if w_rec.p1_matrix_sha256 != c_rec.p1_matrix_sha256:
        obs_failures.append("P1 proxy matrix digest mismatch across residency states")
    if (
        w_rec.p1_wave1_positive_units != c_rec.p1_wave1_positive_units
        or w_rec.p1_cheap_winner != c_rec.p1_cheap_winner
        or w_rec.p1_cpps_max_rival_pos_units != c_rec.p1_cpps_max_rival_pos_units
        or w_rec.p1_lazy_row_w2_excess != c_rec.p1_lazy_row_w2_excess
    ):
        obs_failures.append(
            f"P1 CPPS support geometry mismatch across residency states: "
            f"warm={(w_rec.p1_wave1_positive_units, w_rec.p1_cheap_winner, w_rec.p1_cpps_max_rival_pos_units, w_rec.p1_lazy_row_w2_excess)} "
            f"!= cold={(c_rec.p1_wave1_positive_units, c_rec.p1_cheap_winner, c_rec.p1_cpps_max_rival_pos_units, c_rec.p1_lazy_row_w2_excess)}"
        )
    if w_rec.outcome_digest_sha256 != c_rec.outcome_digest_sha256:
        obs_failures.append("returned cell outcome / full-matrix digest mismatch across residency states")
    if batch_outcomes["warm"] != batch_outcomes["cold"]:
        obs_failures.append("ordered batch coordinates or returned cell values mismatch across residency states")
    if w_rec.winner != c_rec.winner:
        obs_failures.append(f"winner mismatch: warm={w_rec.winner} != cold={c_rec.winner}")
    if w_rec.winner_cohort_tgc != c_rec.winner_cohort_tgc:
        obs_failures.append(f"winner_cohort_tgc mismatch: warm={w_rec.winner_cohort_tgc} != cold={c_rec.winner_cohort_tgc}")
    if w_rec.oracle_correct_vs_cohort_winner != c_rec.oracle_correct_vs_cohort_winner:
        obs_failures.append("oracle_correct_vs_cohort_winner mismatch across residency states")
    if (w_rec.paid_cells, w_rec.paid_tasks, w_rec.paid_waves, w_rec.max_executed_batch) != (
        c_rec.paid_cells, c_rec.paid_tasks, c_rec.paid_waves, c_rec.max_executed_batch
    ):
        obs_failures.append("paid (cells, tasks, waves, max_batch) mismatch across residency states")
    if (
        w_rec.early_certificate,
        w_rec.used_completion,
        w_rec.globally_determined,
        w_rec.determined_among_survivors,
        w_rec.used_statistical_elimination,
    ) != (
        c_rec.early_certificate,
        c_rec.used_completion,
        c_rec.globally_determined,
        c_rec.determined_among_survivors,
        c_rec.used_statistical_elimination,
    ):
        obs_failures.append("audit verdict/survivor/statistical-elimination flags mismatch across residency states")

    has_trace_digests = (trace_digests["warm"] is not None) and (trace_digests["cold"] is not None)
    common_trace_sha: Optional[str] = None
    if has_trace_digests:
        if trace_digests["warm"] != trace_digests["cold"]:
            obs_failures.append(
                "execution_trace_digest_sha256 mismatch across residency states (token/action/tool/state trajectory diverged)"
            )
        else:
            common_trace_sha = trace_digests["warm"]
    else:
        obs_failures.append(
            "missing execution_trace_digest_sha256: scores-only comparison cannot verify token/action/state identity"
        )

    common_cell_traces: Dict[Tuple[int, int], str] = {}
    has_complete_cell_traces = False
    if cell_traces["warm"] is None or cell_traces["cold"] is None:
        obs_failures.append(
            "missing cell_trace_digests_sha256: cannot verify per-cell token/action/state coverage"
        )
    else:
        missing_w = purchased_cells_by_state["warm"] - set(cell_traces["warm"].keys())
        missing_c = purchased_cells_by_state["cold"] - set(cell_traces["cold"].keys())
        if missing_w or missing_c:
            obs_failures.append(
                f"incomplete cell_trace_digests_sha256 coverage: missing purchased cells "
                f"(warm_missing={len(missing_w)}, cold_missing={len(missing_c)})"
            )
        elif cell_traces["warm"] != cell_traces["cold"]:
            obs_failures.append(
                "per-cell execution trace digest mismatch across residency states (shared cell token/action/state diverged)"
            )
        else:
            common_cell_traces = dict(cell_traces["warm"])
            has_complete_cell_traces = True

    # Contradictory full-oracle commitments ALWAYS fail invariance (even when require_full_matrix_commitment=False!),
    # regardless of whether the full N*M grid came from fixed_full_no_proxy OR a lazy arm buying all N*M cells!
    is_full_census = policy_arm == "fixed_full_no_proxy"
    obs_full_grid_sha: Dict[str, Optional[str]] = {}
    for st in ("warm", "cold"):
        if is_full_census:
            obs_full_grid_sha[st] = records[st].outcome_digest_sha256
        elif len(purchased_cells_by_state[st]) == len(task_snap) * M:
            obs_full_grid_sha[st] = _reconstruct_full_grid_digest(batch_outcomes[st], len(task_snap), M)
        else:
            obs_full_grid_sha[st] = None
    both_observed_full_grid = (obs_full_grid_sha["warm"] is not None) and (obs_full_grid_sha["cold"] is not None)

    has_oracle_commits = (oracle_commits["warm"] is not None) and (oracle_commits["cold"] is not None)
    oracle_contradiction = has_oracle_commits and (oracle_commits["warm"] != oracle_commits["cold"])
    if oracle_contradiction:
        obs_failures.append(
            "independent full-oracle matrix commitment mismatch across residency states (contradictory underlying matrix)"
        )
    if (
        (obs_full_grid_sha["warm"] is not None and oracle_commits["warm"] is not None and oracle_commits["warm"] != obs_full_grid_sha["warm"])
        or (obs_full_grid_sha["cold"] is not None and oracle_commits["cold"] is not None and oracle_commits["cold"] != obs_full_grid_sha["cold"])
    ):
        oracle_contradiction = True
        obs_failures.append(
            "full-census outcome_digest_sha256 contradicts independent oracle_matrix_commitment_sha256"
        )

    obs_ok = len(obs_failures) == 0
    all_failures = list(obs_failures)

    # Full-matrix commitment check (explicit or observed full grid covers all cells; partial lazy requires oracle digest!)
    common_oracle_sha: Optional[str] = None
    if not (has_trace_digests and has_complete_cell_traces):
        scope = "score_only_unverified_trace"
        full_ok = False
    elif oracle_contradiction:
        scope = "full_oracle_matrix"
        full_ok = False
    elif is_full_census or both_observed_full_grid or has_oracle_commits:
        scope = "full_oracle_matrix"
        full_ok = obs_ok
        if full_ok:
            common_oracle_sha = (
                oracle_commits["warm"]
                if has_oracle_commits
                else (obs_full_grid_sha["warm"] if both_observed_full_grid else w_rec.outcome_digest_sha256)
            )
    else:
        scope = "observed_path_only"
        full_ok = False
        if require_full_matrix_commitment:
            all_failures.append("observed_path_only: backend provided no independent oracle_matrix_commitment_sha256 for unqueried cells")

    # ALWAYS withhold raw binary per-task test labels on protected splits (regardless of blind_release_mode)!
    should_blind_outcomes = split_name in PROTECTED_SPLITS
    matched_batches = batch_outcomes["warm"] if batch_outcomes["warm"] == batch_outcomes["cold"] else ()
    matched_coords = tuple(tuple(coord for coord, _val in batch) for batch in matched_batches)

    inv_ok = (full_ok if require_full_matrix_commitment else obs_ok) and has_trace_digests and has_complete_cell_traces and (not oracle_contradiction)
    delta_ms = (c_rec.total_critical_path_ms - w_rec.total_critical_path_ms) if inv_ok else None
    envelope_trace_sha: Optional[str] = None
    if obs_ok and common_trace_sha is not None and has_complete_cell_traces:
        envelope_trace_sha = compute_intervention_trace_envelope_sha256(
            backend_trace_digest_sha256=common_trace_sha,
            cell_trace_digests_sha256=common_cell_traces,
            outcome_digest_sha256=w_rec.outcome_digest_sha256,
            ordered_batch_coords=matched_coords,
            oracle_matrix_commitment_sha256=common_oracle_sha,
        )

    effective_audit_seed: Optional[int] = None if policy_arm == "fixed_full_no_proxy" else audit_seed

    return ResidencyInterventionResult(
        cohort_id=clean_cohort_id,
        policy_arm=policy_arm,
        execution_order=order,
        audit_seed=effective_audit_seed,
        achieved_warm_residency=achieved["warm"],
        achieved_cold_residency=achieved["cold"],
        warm_record=w_rec,
        cold_record=c_rec,
        invariance_scope=scope,
        oracle_matrix_commitment_sha256=common_oracle_sha,
        execution_trace_digest_sha256=envelope_trace_sha,
        cell_trace_digests_sha256=MappingProxyType(common_cell_traces if obs_ok else {}),
        observed_path_invariance_verified=obs_ok,
        full_matrix_invariance_verified=full_ok,
        invariance_verified=inv_ok,
        invariance_failures=tuple(all_failures),
        warm_to_cold_delta_ms=delta_ms,
        purchased_cells=tuple(sorted(purchased_cells_by_state["warm"])) if purchased_cells_by_state["warm"] == purchased_cells_by_state["cold"] else (),
        ordered_batch_outcomes=() if should_blind_outcomes else matched_batches,
        backend_trace_digest_sha256=common_trace_sha if obs_ok else None,
        outcomes_blinded=should_blind_outcomes,
        ordered_batch_coords=matched_coords,
    )


def _serialize_cache_snapshot_allowlist(snap: CacheResidencySnapshot) -> Dict[str, Any]:
    if type(snap) is not CacheResidencySnapshot:
        raise TypeError(f"Expected exact CacheResidencySnapshot, got {type(snap).__name__}.")
    # Re-validate nested snapshot invariants before export (rejects post-construction bool/Fraction corruption!)
    _revalidate_exact_dataclass(snap, CacheResidencySnapshot)
    return {
        "phase": snap.phase,
        "estimated_task_residency": snap.estimated_task_residency,
        "global_prefix_hit_tokens": snap.global_prefix_hit_tokens,
        "task_specific_hit_tokens": snap.task_specific_hit_tokens,
        "task_specific_miss_tokens": snap.task_specific_miss_tokens,
        "cache_counter_scope": snap.cache_counter_scope,
    }


def _serialize_sealed_record_allowlist(rec: SealedCohortRecord) -> Dict[str, Any]:
    """Explicit hardcoded export allowlist (NEVER `asdict()`!) preventing subclass/nested field leakage."""
    if type(rec) is not SealedCohortRecord:
        raise TypeError(f"Only exact SealedCohortRecord may be exported, got {type(rec).__name__}.")
    # Re-validate invariants in case object was constructed via object.__new__
    _revalidate_exact_dataclass(rec, SealedCohortRecord)
    return {
        "cohort_id": rec.cohort_id,
        "split": rec.split,
        "is_protected_test": rec.is_protected_test,
        "regime": rec.regime,
        "regime_b_manifest_sha256": rec.regime_b_manifest_sha256,
        "policy_arm": rec.policy_arm,
        "stage0_action": rec.stage0_action,
        "final_action": rec.final_action,
        "n_tasks": rec.n_tasks,
        "n_families": rec.n_families,
        "n_candidates": rec.n_candidates,
        "tie_ranks": list(rec.tie_ranks),
        "delta_rational": rec.delta_rational,
        "eta_rational": rec.eta_rational,
        "b_cells": rec.b_cells,
        "use_family_blocks": rec.use_family_blocks,
        "n_stage0_outer": rec.n_stage0_outer,
        "n_stage0_inner_select": rec.n_stage0_inner_select,
        "n_stage0_inner_eval": rec.n_stage0_inner_eval,
        "n_stage1_mc": rec.n_stage1_mc,
        "ordered_task_manifest_sha256": rec.ordered_task_manifest_sha256,
        "harness_roster_sha256": rec.harness_roster_sha256,
        "model_fingerprint_sha256": rec.model_fingerprint_sha256,
        "p1_matrix_sha256": rec.p1_matrix_sha256,
        "p1_wave1_positive_units": rec.p1_wave1_positive_units,
        "p1_cheap_winner": rec.p1_cheap_winner,
        "p1_cpps_max_rival_pos_units": rec.p1_cpps_max_rival_pos_units,
        "p1_lazy_row_w2_excess": rec.p1_lazy_row_w2_excess,
        "outcome_digest_sha256": rec.outcome_digest_sha256,
        "route_commit_sha256": rec.route_commit_sha256,
        "selector_seed_stage0": rec.selector_seed_stage0,
        "selector_seed_stage1": rec.selector_seed_stage1,
        "audit_seed": rec.audit_seed,
        "audit_seed_source": rec.audit_seed_source,
        "winner": rec.winner,
        "winner_cohort_tgc": rec.winner_cohort_tgc,
        "oracle_correct_vs_cohort_winner": rec.oracle_correct_vs_cohort_winner,
        "paid_cells": rec.paid_cells,
        "paid_tasks": rec.paid_tasks,
        "paid_waves": rec.paid_waves,
        "max_executed_batch": rec.max_executed_batch,
        "early_certificate": rec.early_certificate,
        "used_completion": rec.used_completion,
        "globally_determined": rec.globally_determined,
        "determined_among_survivors": rec.determined_among_survivors,
        "used_statistical_elimination": rec.used_statistical_elimination,
        "predicted_post_p1_residency": rec.predicted_post_p1_residency,
        "timing_provenance": rec.timing_provenance,
        "backend_revision": rec.backend_revision,
        "stage0_wall_ms": rec.stage0_wall_ms,
        "stage1_wall_ms": rec.stage1_wall_ms,
        "p1_reported_ms": rec.p1_reported_ms,
        "execution_reported_ms": rec.execution_reported_ms,
        "controller_wall_ms": rec.controller_wall_ms,
        "reference_eval_wall_ms": rec.reference_eval_wall_ms,
        "total_critical_path_ms": rec.total_critical_path_ms,
        "pre_p1_cache": _serialize_cache_snapshot_allowlist(rec.pre_p1_cache),
        "post_p1_cache": (
            _serialize_cache_snapshot_allowlist(rec.post_p1_cache)
            if rec.post_p1_cache is not None
            else None
        ),
        "post_exec_cache": _serialize_cache_snapshot_allowlist(rec.post_exec_cache),
    }


def write_sealed_ledger_jsonl(path: pathlib.Path, records: Sequence[SealedCohortRecord]) -> int:
    """
    Atomically write validated exact `SealedCohortRecord` objects via an explicit allowlist
    (strict JSON, `allow_nan=False`, rejecting subclasses & non-allowlisted fields).
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = pathlib.Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            for rec in records:
                payload = _serialize_sealed_record_allowlist(rec)
                # Re-verify census & consistency invariants on export (catches post-init tampering!)
                _revalidate_exact_dataclass(rec, SealedCohortRecord)
                if not verify_serialized_record_route_commit(payload):
                    raise ValueError(
                        f"Refusing to export SealedCohortRecord for {rec.cohort_id!r}: route_commit_sha256 verification failed."
                    )
                fp.write(json.dumps(payload, allow_nan=False) + "\n")
                count += 1
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return count
