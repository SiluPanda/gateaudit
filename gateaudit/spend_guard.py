"""
GateAudit durable single-use cumulative spend guard (`fcntl.flock`-locked),
authoritative exposure quote calculator, strict state-machine ticket claim/revocation,
fail-closed ledger recovery validation, and strict-schema owner-evidence reconciliation.

State machine enforced atomically inside the single deployed Modal Spend Authority
(`gateaudit-spend-authority / handle_spend_op`, `max_containers=1`, concurrency=1):
  - `reserved` (BLOCKING) --(op="claim")--> `claimed` (BLOCKING)
  - `reserved` (BLOCKING) --(op="reconcile" + `aborted_before_dispatch`)--> `aborted_before_dispatch` (TERMINAL, ticket revoked!)
  - `claimed`  (BLOCKING) --(op="reconcile" + matching claim file + verified v2 owner marker)--> `completed_ok` | `failed_verified_stopped` (TERMINAL, monotonic non-reducible settled cost!)
  - `claimed`  (BLOCKING) --(missing/invalid claim or marker, timeout on ok, or disconnect)--> `unverified_stop` | `ambiguous_remote_disconnect` (BLOCKING, full exposure retained!)
"""
from __future__ import annotations

import copy
import datetime
from decimal import Decimal, InvalidOperation, ROUND_CEILING, localcontext as decimal_localcontext
import errno
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import time
from typing import Any, Dict, Mapping, Optional, Tuple, Union


HARD_MAX_PATH_D_ALLOC_MIN: int = 114  # 6840s * $4.7124/hr = $8.95356 -> $8.9536 <= $9.00
HARD_MAX_PATH_E_ALLOC_MIN: int = 82  # 4920s * $4.7124/hr = $6.44028 -> $6.4403 <= $9.00
HARD_MAX_PATH_E_RESUME_ALLOC_MIN: int = 108  # 6480s * $4.7124/hr = $8.48232 -> $8.4824 <= $9.00
HARD_MAX_PREFLIGHT_ALLOC_MIN: int = 10  # 600s * $4.7124/hr = $0.7854
AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR: float = 4.7124  # Verified Modal 1x H100 + 8 CPU + 48 GiB RAM
HARD_MAX_SINGLE_RUN_USD: float = 9.00
HARD_MAX_PATH_D_BUDGET_USD: float = 11.50  # Leaves $0.50 margin inside $12.00 initial cap
HARD_MAX_CUMULATIVE_BUDGET_USD: float = 19.50  # Explicit ceiling for user-authorized Path E completion
HARD_MAX_AUTHORIZED_OVERAGE_USD: float = 6.00  # Strict net billed overage cap above $30.00 Starter credit
REQUIRED_PATH_D_WORKERS: int = 8
REQUIRED_PATH_D_REGIME: str = "A_same_oracle_deterministic"
REQUIRED_PATH_D_AMENDMENT_ID: str = "S2-R1-PATH-D"
REQUIRED_PATH_E_WORKERS: int = 8
REQUIRED_PATH_E_REGIME: str = "A_same_oracle_deterministic"
REQUIRED_PATH_E_AMENDMENT_ID: str = "S2-R2-PATH-E"
BILLABLE_MODES: Tuple[str, ...] = ("preflight", "path_d_pilot", "path_e_pilot", "path_e_resume")


def _max_budget_for_mode(mode: str) -> float:
    return HARD_MAX_CUMULATIVE_BUDGET_USD if mode == "path_e_resume" else HARD_MAX_PATH_D_BUDGET_USD


def _authorized_overage_for_mode_frac(mode: str) -> Fraction:
    if mode == "path_e_resume":
        return Fraction(Decimal(str(HARD_MAX_AUTHORIZED_OVERAGE_USD)))
    return Fraction(0)

LEDGER_VERSION: str = "gateaudit_spend_ledger_v2"
TERMINAL_MARKER_VERSION: str = "gateaudit_terminal_marker_v2"
REQUIRED_TERMINAL_MARKER_KEYS: Tuple[str, ...] = (
    "version",
    "attempt_id",
    "mode",
    "owner_claimed",
    "alloc_start_utc",
    "terminal_utc",
    "ok",
    "driver_rc",
    "driver_timed_out",
    "final_summary_present",
    "pre_commit_container_ns",
    "pre_commit_container_s",
    "fatal_error",
    "driver_pg_verified_dead",
    "sglang_pg_verified_dead",
    "teardown_error",
)

BLOCKING_LEDGER_STATUSES: Tuple[str, ...] = (
    "pending",
    "reserved",
    "claimed",
    "ambiguous_remote_disconnect",
    "unverified_stop",
)
FINALIZED_TERMINAL_STATUSES: Tuple[str, ...] = (
    "completed_ok",
    "failed_verified_stopped",
    "aborted_before_dispatch",
)
ALL_KNOWN_LEDGER_STATUSES: Tuple[str, ...] = BLOCKING_LEDGER_STATUSES + FINALIZED_TERMINAL_STATUSES
BLOCKING_BILLING_STATUSES: Tuple[str, ...] = (
    "pending_run",
    "hold_unposted_or_unattributable_post_run_billing",
    "hold_unverifiable_post_run_billing",
    "hold_credit_only_policy_violation",
    "hold_cumulative_budget_ceiling_exceeded",
)
HARD_NON_CLEARABLE_BILLING_STATUSES: Tuple[str, ...] = (
    "hold_credit_only_policy_violation",
    "hold_cumulative_budget_ceiling_exceeded",
)
CLEARED_BILLING_STATUSES: Tuple[str, ...] = (
    "verified_zero_billed_attributed_credit_only",
    "not_applicable_zero_dispatch",
)
ALL_KNOWN_BILLING_STATUSES: Tuple[str, ...] = BLOCKING_BILLING_STATUSES + CLEARED_BILLING_STATUSES

# Explicitly pinned prior deployed Spend Authority SHA-256 revisions whose ALREADY-FINALIZED
# (`completed_ok` / `failed_verified_stopped`) rows may complete closed-hour provider billing
# settlement under an upgraded authority while preserving each row's original `authority_code_sha256`
# verbatim across ledger, ticket, and claim verification (never allowing `reserve`/`claim` on old tickets).
MIGRATED_PRIOR_AUTHORITY_CODE_SHA256: frozenset[str] = frozenset(
    {
        # S2-R35 deployed authority that executed Path D Attempt #1
        # (`path_d_pilot_v1_20261126T222536Z_4ccead13`, Modal app `ap-hoksSt7WcsEor3CCDiFO4I`).
        "8e6d80e9b0c7101ddb7cafada8af5f5580e1ee1be1f04240dc2eddaee22e033b",
        # S2-R36 deployed authority that executed Path D Attempt #2
        # (`path_d_pilot_v1_20261126T234348Z_78f567ff`, Modal app `ap-wB5p8u8hZ4tG2jR9kL3mN1`).
        "073bfbc96a0e59cb3349c4ec05b4360c86342433ea24f0789bee2e4ae1bdaad4",
        # S2-R38 deployed authority that executed Path E Attempt #1
        # (`path_e_pilot_v1_20261127T092035Z_6f28ec88`, Modal app `ap-F1cr3aaGaGreAqdKUNdQzk`).
        "a4c2ef77ee6d5b9c52e00711868fdfe1829c06efa4952502ccb24ec428aca219",
        "fb6a2315b31b586fdf4528f127207208d7a7ff29056d8ab51b4e08d7c20216a0",
    }
)
REQUIRED_H100_BILLING_RESOURCES: Tuple[str, ...] = ("H100", "CPU", "Memory")
MAX_PRE_BILLING_SNAPSHOT_AGE_SECONDS: int = 900  # 15 min max pre-query age bound to ticket/reservation!
_MAX_REPRESENTABLE_USD_FRACTION: Fraction = Fraction(10**12)  # Finite IEEE-754 / JSON monetary safety ceiling


def _safe_display_float(val: Union[Fraction, Decimal, int, float]) -> Optional[float]:
    """Convert numeric value to finite display float, returning None instead of raising OverflowError/Inf/NaN."""
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


class ReconcileRejectedAfterAdversePersistError(RuntimeError):
    """
    Raised when a reconciliation request is rejected (e.g. contradictory finalized compute status,
    lower replay cost, or invalid hard-hold clearance) AFTER independently valid higher cost
    exposure and/or a stronger billing HOLD was validated and persisted to the ledger.
    Volume-backed callers (e.g. `scripts/spend_authority.py`) MUST commit the Volume before re-raising!
    """

    def __init__(self, message: str, *, persisted_entry: Dict[str, Any]) -> None:
        super().__init__(message)
        self.persisted_entry = dict(persisted_entry)


def _no_duplicate_keys_object_pairs_hook(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key detected: {k!r}.")
        out[k] = v
    return out


def loads_json_exact(raw_text: str) -> Any:
    """
    Parse billing JSON preserving exact numeric lexemes verbatim as strings (`parse_float=str`)
    AND rejecting duplicate JSON keys at every nesting level (fixes S2-R18 P0-1 & S2-R19 P0-2)!
    """
    return json.loads(raw_text, parse_float=str, object_pairs_hook=_no_duplicate_keys_object_pairs_hook)


def loads_json_durable(raw_text: str) -> Any:
    """
    Parse durable spend-authority JSON records (ledger, admission tickets, claim records, terminal markers)
    preserving arbitrary-precision JSON decimals verbatim as `Decimal` (`parse_float=Decimal`) AND
    rejecting duplicate JSON keys at every nesting level (fixes S2-R19 P0-2)!
    """
    return json.loads(raw_text, parse_float=Decimal, object_pairs_hook=_no_duplicate_keys_object_pairs_hook)


_ADVERSE_DISCOUNT_KEYS = frozenset({"credits", "free_storage", "network_egress_allowance", "reservation_adjustment"})
_ADVERSE_OBJECT_KEYS = frozenset({"adjustments", "metered_cost_breakdown"})
_ADVERSE_EXACT_ZERO_POLICY_KEYS = frozenset({"billed_cost", "plan_cost"})


def _merge_adverse_duplicate_value(key: str, existing: Any, incoming: Any, *, credit_grant_usd: Fraction) -> Any:
    """
    Conservatively combine duplicate JSON keys for post-run adverse-evidence recovery only (fixes S2-R20 P0-3):
      - Merges dict/dict recursively;
      - On dict vs null/scalar/list conflicts for object keys (`adjustments`, `metered_cost_breakdown`),
        ALWAYS preserves the dict in EITHER order so nested violations (`plan_cost`, `credits`,
        `ephemeral_apps`) can NEVER be erased by a duplicate `null`/scalar;
      - On scalar financial keys, ALWAYS preserves valid numeric evidence over `null`/non-numeric
        duplicates in EITHER order, retaining nonzero exact-zero-policy violations and maximum exposure.
    """
    if isinstance(existing, dict) and isinstance(incoming, dict):
        merged = dict(existing)
        for sub_k, sub_v in incoming.items():
            if sub_k in merged:
                merged[sub_k] = _merge_adverse_duplicate_value(
                    sub_k, merged[sub_k], sub_v, credit_grant_usd=credit_grant_usd
                )
            else:
                merged[sub_k] = sub_v
        return merged

    if key in _ADVERSE_OBJECT_KEYS:
        if isinstance(existing, dict) and not isinstance(incoming, dict):
            return existing
        if isinstance(incoming, dict) and not isinstance(existing, dict):
            return incoming

    def _try_fr(v: Any) -> Optional[Fraction]:
        try:
            return _to_exact_fraction(v, key, allow_negative=True)
        except Exception:
            return None

    f1 = _try_fr(existing)
    f2 = _try_fr(incoming)
    if key in _ADVERSE_DISCOUNT_KEYS:
        if f1 is not None and f2 is not None:
            if key == "credits":
                # Positive credit adjustment is always a hard policy violation (most adverse).
                if f1 > 0 or f2 > 0:
                    return existing if f1 >= f2 else incoming
                # Exceeding the configured credit grant (more negative than -grant) is also a hard violation.
                if -f1 > credit_grant_usd or -f2 > credit_grant_usd:
                    return existing if f1 <= f2 else incoming
            # Smaller discount (larger signed value, closer to 0 or positive) is more adverse.
            return existing if f1 >= f2 else incoming
        if f1 is not None:
            return existing
        if f2 is not None:
            return incoming
        if isinstance(existing, dict) and not isinstance(incoming, dict):
            return existing
        if isinstance(incoming, dict) and not isinstance(existing, dict):
            return incoming
        return existing if existing is not None else incoming

    if key in _ADVERSE_EXACT_ZERO_POLICY_KEYS:
        if f1 is not None and f2 is not None:
            if f1 > 0 or f2 > 0:
                return existing if f1 >= f2 else incoming
            if f1 != 0:
                return existing
            if f2 != 0:
                return incoming
            return existing
        if f1 is not None:
            return existing
        if f2 is not None:
            return incoming

    # Cost / breakdown fields: preserve valid numeric values over null/non-numeric and retain max!
    if f1 is not None and f2 is not None:
        return existing if f1 >= f2 else incoming
    if f1 is not None:
        return existing
    if f2 is not None:
        return incoming
    if isinstance(existing, dict) and not isinstance(incoming, dict):
        return existing
    if isinstance(incoming, dict) and not isinstance(existing, dict):
        return incoming
    return existing if existing is not None else incoming


def loads_json_exact_adverse_merge(
    raw_text: str, *, credit_grant_usd: Union[float, int, Decimal, Fraction, str] = 30.0
) -> Any:
    """
    Post-run recovery parser invoked ONLY after `loads_json_exact` rejects duplicate JSON keys:
    keeps the most adverse value across duplicate keys at every nesting level in a strictly
    field-order-independent manner while preserving ALL plausible duplicate `object_id` values
    (in `__adverse_object_ids__`) and recording duplicated keys (in `__adverse_duplicate_keys__`)
    so billing can NEVER clear or lose target exposure due to JSON key ordering
    (fixes S2-R19 P0-2 & S2-R34 P0-1)!
    """
    grant_fr = _to_exact_fraction(credit_grant_usd, "credit_grant_usd", strict_positive=True)

    def _hook(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        dup_keys: set[str] = set()
        all_values_by_key: Dict[str, list[Any]] = {}
        for k, v in pairs:
            all_values_by_key.setdefault(k, []).append(v)
            if k in out:
                dup_keys.add(k)
                out[k] = _merge_adverse_duplicate_value(k, out[k], v, credit_grant_usd=grant_fr)
            else:
                out[k] = v
        if dup_keys:
            out["__adverse_duplicate_keys__"] = sorted(dup_keys)
        if "object_id" in dup_keys:
            str_ids = sorted(
                {str(x) for x in all_values_by_key.get("object_id", []) if type(x) is str and x.strip()}
            )
            if str_ids:
                out["object_id"] = str_ids[0]
                out["__adverse_object_ids__"] = str_ids
        for str_k in ("interval_start", "resource"):
            if str_k in dup_keys:
                str_vals = sorted(
                    {str(x) for x in all_values_by_key.get(str_k, []) if type(x) is str and x.strip()}
                )
                if str_vals:
                    out[str_k] = str_vals[0]
        return out

    return json.loads(raw_text, parse_float=str, object_pairs_hook=_hook)


def _sanitize_durable_decimals_for_json(obj: Any) -> Any:
    """
    Convert validated finite `Decimal` values back to JSON-native floats ONLY when conversion is
    strictly lossless (`Fraction(Decimal(str(float(d)))) == Fraction(d)`, fixes S2-R20 P0-5a).
    Any non-round-trippable high-precision `Decimal` raises `ValueError` instead of silently rounding.
    """
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal cannot be serialized: {obj!r}")
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite Decimal cannot be serialized: {obj!r}")
        if Fraction(Decimal(str(f))) != Fraction(obj):
            raise ValueError(
                f"Non-lossless Decimal cannot be serialized to JSON float without precision loss: "
                f"exact={obj!r} vs float_repr={f!r}."
            )
        return f
    if isinstance(obj, dict):
        return {k: _sanitize_durable_decimals_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_durable_decimals_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_durable_decimals_for_json(v) for v in obj)
    return obj


def _canonical_json_sha256(obj: Any) -> str:
    """Canonical 64-hex SHA-256 digest over a JSON-serializable structure (Decimal-safe)."""
    clean = _sanitize_durable_decimals_for_json(obj)
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_ledger_state_sha256(
    ledger: Mapping[str, Any], *, exclude_attempt_id: Optional[str] = None
) -> str:
    """
    Canonical 64-hex SHA-256 digest of a spend ledger's `attempts` map (optionally excluding one
    target attempt ID so `check_claim_admissible` and `claim` can verify no OTHER attempt was
    added or mutated since the pre-run billing snapshot was bound at `reserve`, fixes S2-R20 P0-1).
    """
    if not isinstance(ledger, Mapping) or not isinstance(ledger.get("attempts"), Mapping):
        raise ValueError("compute_ledger_state_sha256 requires a ledger mapping with dict 'attempts'.")
    filtered = {
        str(k): _sanitize_durable_decimals_for_json(v)
        for k, v in ledger["attempts"].items()
        if exclude_attempt_id is None or k != exclude_attempt_id
    }
    return _canonical_json_sha256(filtered)


def _prior_exact_cost_dec(entry: Mapping[str, Any], attempt_id: str) -> Decimal:
    """
    Return the authoritative prior reconciled exact Decimal cost for an attempt row.
    Prefers `reconciled_cost_usd_exact` when present (whose upward 4dp ceiling is already
    cross-checked against `reconciled_cost_usd` by `_validate_ledger_dict`), so identical exact
    replays (e.g. `"8.95361"` stored upward as `8.9537`) remain cleanly idempotent (fixes S2-R15 P1 #1).
    """
    if entry.get("reconciled_cost_usd_exact") is not None:
        return _to_exact_decimal(entry["reconciled_cost_usd_exact"], f"{attempt_id}.reconciled_cost_usd_exact")
    if entry.get("reconciled_cost_usd") is not None:
        return _to_exact_decimal(entry["reconciled_cost_usd"], f"{attempt_id}.reconciled_cost_usd")
    return Decimal("0")


def _prior_exact_cost_frac(entry: Mapping[str, Any], attempt_id: str) -> Fraction:
    return Fraction(_prior_exact_cost_dec(entry, attempt_id))
_ISO_UTC_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_valid_iso_utc(val: Any) -> bool:
    """Validate BOTH exact ISO-8601 UTC format AND real calendar/clock validity (rejects e.g. 2026-99-99T99:99:99Z)."""
    if type(val) is not str or not _ISO_UTC_RE.fullmatch(val):
        return False
    try:
        datetime.datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
        return True
    except ValueError:
        return False


def _parse_strict_iso_utc(val: Any, label: str) -> datetime.datetime:
    if not _is_valid_iso_utc(val):
        raise ValueError(f"{label} must be calendar-valid ISO UTC YYYY-MM-DDTHH:MM:SSZ, got {val!r}.")
    return datetime.datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


def _utc_cycle_end_dt(dt: datetime.datetime) -> datetime.datetime:
    next_year = dt.year + (1 if dt.month == 12 else 0)
    next_month = 1 if dt.month == 12 else (dt.month + 1)
    return datetime.datetime(next_year, next_month, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)


def _validate_pre_billing_snapshot_window(
    *,
    pre_queried_utc: Any,
    pre_cycle_month: Any,
    platform_timeout_s: int,
    now_dt: datetime.datetime,
    max_age_s: int = MAX_PRE_BILLING_SNAPSHOT_AGE_SECONDS,
    context_label: str = "BILLING GUARD REFUSED",
) -> Tuple[datetime.datetime, datetime.datetime, float]:
    """
    Validate pre-launch billing snapshot timestamp, UTC cycle identity, freshness (<= max_age_s),
    and remaining monthly billing cycle headroom (>= platform_timeout_s + 3600s) against `now_dt`
    (fixes S2-R19 P0-3a). Returns `(snap_dt, effective_deadline_dt, effective_deadline_epoch)`.
    """
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=datetime.timezone.utc)
    now_dt = now_dt.astimezone(datetime.timezone.utc)
    try:
        snap_dt = _parse_strict_iso_utc(pre_queried_utc, "billing_pre_queried_utc")
    except Exception as exc:
        raise RuntimeError(f"{context_label}: invalid billing_pre_queried_utc: {exc}") from exc
    snap_month = snap_dt.strftime("%Y-%m")
    if type(pre_cycle_month) is not str or pre_cycle_month != snap_month:
        raise RuntimeError(
            f"{context_label}: billing_pre_cycle_month={pre_cycle_month!r} does not match "
            f"billing_pre_queried_utc month {snap_month!r}."
        )
    now_month = now_dt.strftime("%Y-%m")
    if now_month != snap_month:
        raise RuntimeError(
            f"{context_label}: pre-run billing snapshot cycle ({snap_month}) differs from "
            f"current UTC billing cycle ({now_month}); stale cross-cycle snapshot refused."
        )
    if snap_dt > now_dt + datetime.timedelta(seconds=60):
        raise RuntimeError(
            f"{context_label}: billing_pre_queried_utc ({snap_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) "
            f"is in the future relative to current time ({now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})."
        )
    snap_expires_dt = snap_dt + datetime.timedelta(seconds=int(max_age_s))
    cycle_end_dt = _utc_cycle_end_dt(snap_dt)
    cycle_launch_cutoff_dt = cycle_end_dt - datetime.timedelta(seconds=int(platform_timeout_s) + 3600)
    eff_deadline_dt = min(snap_expires_dt, cycle_launch_cutoff_dt)
    if now_dt > snap_expires_dt:
        raise RuntimeError(
            f"{context_label}: pre-run billing snapshot ({snap_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) "
            f"expired at {snap_expires_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} (now={now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})."
        )
    if now_dt > cycle_launch_cutoff_dt:
        rem_s = (cycle_end_dt - now_dt).total_seconds()
        raise RuntimeError(
            f"{context_label}: monthly billing cycle ends at {cycle_end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} "
            f"({rem_s:.0f}s remaining < platform_timeout_s+3600s={int(platform_timeout_s) + 3600}s)."
        )
    return snap_dt, eff_deadline_dt, eff_deadline_dt.timestamp()


def _atomic_write_json(path: pathlib.Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    clean_obj = _sanitize_durable_decimals_for_json(obj)
    tmp.write_text(json.dumps(clean_obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_spend_guard_code_sha256(authority_script_path: Optional[pathlib.Path] = None) -> str:
    """Compute canonical SHA-256 of `spend_guard.py` (and optionally `spend_authority.py`) for revision attestation."""
    h = hashlib.sha256()
    h.update(pathlib.Path(__file__).read_bytes())
    if authority_script_path is not None:
        h.update(b"\n--AUTHORITY--\n")
        h.update(pathlib.Path(authority_script_path).read_bytes())
    return h.hexdigest()


def _to_exact_decimal(val: Any, label: str, *, strict_positive: bool = False, allow_negative: bool = False) -> Decimal:
    """Parse strict finite Decimal from int/float/Decimal/Fraction/str without binary float truncation."""
    if isinstance(val, Fraction):
        if strict_positive and val <= 0:
            raise ValueError(f"{label} must be > 0, got {val!r}.")
        if not allow_negative and val < 0:
            raise ValueError(f"{label} must be >= 0, got {val!r}.")
        return _exact_fraction_to_decimal(val)
    if type(val) is bool or val is None or not isinstance(val, (int, float, Decimal, str)):
        raise ValueError(f"{label} must be finite decimal value, got {val!r}.")
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label} is not a valid decimal: {val!r}.") from exc
    if not d.is_finite():
        raise ValueError(f"{label} must be finite, got {val!r}.")
    if strict_positive and d <= Decimal("0"):
        raise ValueError(f"{label} must be > 0, got {val!r}.")
    if not allow_negative and d < Decimal("0"):
        raise ValueError(f"{label} must be >= 0, got {val!r}.")
    return d


def _to_exact_fraction(val: Any, label: str, *, strict_positive: bool = False, allow_negative: bool = False) -> Fraction:
    """Parse strict finite exact rational `Fraction` with ZERO decimal-context precision loss."""
    if isinstance(val, Fraction):
        if strict_positive and val <= 0:
            raise ValueError(f"{label} must be > 0, got {val!r}.")
        if not allow_negative and val < 0:
            raise ValueError(f"{label} must be >= 0, got {val!r}.")
        return val
    return Fraction(_to_exact_decimal(val, label, strict_positive=strict_positive, allow_negative=allow_negative))


def _exact_fraction_to_decimal_str(val: Fraction, *, min_prec: int = 64) -> str:
    """
    Convert an exact rational `Fraction` to a lossless decimal string (fixes S2-R18 P0-1):
      - For any terminating base-10 fraction (denominator = 2^a * 5^b, covering ALL sums,
        differences, and finite decimal products such as `30 + 1e-28` or `30 + 1e-100`), returns
        the EXACT decimal string with ZERO Decimal-context precision limit!
      - For non-terminating fractions (e.g. division by 3600), rounds UP (`ROUND_CEILING`,
        so `Fraction(result) >= val` ALWAYS) at precision >= max(min_prec, digits + 24).
    """
    if val == 0:
        return "0"
    neg = val < 0
    aval = -val if neg else val
    num, den = aval.numerator, aval.denominator
    a = 0
    while den % 2 == 0:
        den //= 2
        a += 1
    b = 0
    while den % 5 == 0:
        den //= 5
        b += 1
    if den == 1:
        scale = max(a, b)
        scaled_num = num * (2 ** (scale - a)) * (5 ** (scale - b))
        s = str(scaled_num)
        if scale == 0:
            out = s
        elif len(s) <= scale:
            out = "0." + ("0" * (scale - len(s))) + s
        else:
            out = s[:-scale] + "." + s[-scale:]
        if "." in out:
            out = out.rstrip("0").rstrip(".") or "0"
        return ("-" + out) if neg else out
    num_digits = max(len(str(abs(val.numerator))), len(str(val.denominator)))
    with decimal_localcontext() as ctx:
        ctx.prec = max(min_prec, num_digits + 24)
        ctx.rounding = ROUND_CEILING
        dec = Decimal(val.numerator) / Decimal(val.denominator)
    return format(dec, "f")


def _exact_fraction_to_decimal(val: Fraction, *, min_prec: int = 64) -> Decimal:
    return Decimal(_exact_fraction_to_decimal_str(val, min_prec=min_prec))


def _ceil_frac_usd4(val: Fraction) -> Decimal:
    """Exact mathematical ceiling to $0.0001 using arbitrary-precision integer arithmetic."""
    if val <= 0:
        return Decimal("0.0000")
    scaled = val * 10000
    num, den = scaled.numerator, scaled.denominator
    q = (num + den - 1) // den
    return Decimal(f"{q // 10000}.{q % 10000:04d}")


def _ceil_usd4(d: Union[Decimal, Fraction]) -> Decimal:
    return _ceil_frac_usd4(d if isinstance(d, Fraction) else Fraction(d))


def compute_exact_duration_seconds_fraction(
    *,
    duration_ns: Any = None,
    duration_s: Any = None,
    label: str = "duration",
) -> Fraction:
    """
    Derive exact rational seconds from integer nanoseconds and/or exact decimal seconds,
    taking the conservative maximum when both are supplied (fixes S2-R19 P0-2)!
    """
    candidates: list[Fraction] = []
    if duration_ns is not None:
        if type(duration_ns) is not int or duration_ns < 0:
            raise ValueError(f"{label}_ns must be nonnegative strict int, got {duration_ns!r}.")
        candidates.append(Fraction(duration_ns, 1_000_000_000))
    if duration_s is not None:
        candidates.append(_to_exact_fraction(duration_s, f"{label}_s"))
    if not candidates:
        return Fraction(0)
    return max(candidates)


def compute_duration_cost_exact(
    seconds: Union[int, float, Decimal, Fraction, str],
    eff_rate_usd_hr: Union[int, float, Decimal, Fraction, str],
) -> Tuple[Fraction, Decimal, Decimal]:
    """Exact rational + upward-rounded Decimal + 4dp ceiling cost for `(seconds, eff_rate_usd_hr)`."""
    sec_frac = _to_exact_fraction(seconds, "seconds")
    rate_frac = _to_exact_fraction(eff_rate_usd_hr, "eff_rate_usd_hr", strict_positive=True)
    exact_frac = sec_frac * rate_frac / Fraction(3600)
    return exact_frac, _exact_fraction_to_decimal(exact_frac), _ceil_frac_usd4(exact_frac)


def _compute_exact_quote(timeout_s: int, eff_rate_dec: Union[Decimal, Fraction]) -> Tuple[Fraction, Decimal, Decimal]:
    """
    Exact rational + high-precision upward-rounded Decimal quote for `(timeout_s, eff_rate_dec)`
    (fixes S2-R17 P0-4 & S2-R18 P0-1):
      - `exact_frac = Fraction(eff_rate_dec) * Fraction(int(timeout_s), 3600)` has ZERO rounding loss
        for ANY finite decimal rate of ANY precision!
      - `ceil_quote_dec = _ceil_frac_usd4(exact_frac)` is the exact upward 4dp ceiling!
      - `exact_dec = _exact_fraction_to_decimal(exact_frac)` is EXACT for terminating quotes
        (including all `6840/3600 = 19/10` Path D quotes) and strictly conservative (`>= exact_frac`)
        for repeating quotes!
    """
    rate_frac = eff_rate_dec if isinstance(eff_rate_dec, Fraction) else Fraction(eff_rate_dec)
    exact_frac = rate_frac * Fraction(int(timeout_s), 3600)
    return exact_frac, _exact_fraction_to_decimal(exact_frac), _ceil_frac_usd4(exact_frac)


def _validate_finite_nonneg(val: Any, name: str, *, strict_positive: bool = False) -> Decimal:
    """Validate finite numeric durable JSON value (`int | float | Decimal`, rejecting `bool`/`str`) WITHOUT float64 loss."""
    if type(val) is bool or not isinstance(val, (int, float, Decimal)):
        raise RuntimeError(f"LEDGER CORRUPT: {name} must be finite number, got {val!r}.")
    if isinstance(val, float) and not math.isfinite(val):
        raise RuntimeError(f"LEDGER CORRUPT: {name} must be finite {'> 0' if strict_positive else '>= 0'}, got {val!r}.")
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val))
    except (InvalidOperation, ValueError) as exc:
        raise RuntimeError(f"LEDGER CORRUPT: {name} is not a valid finite decimal: {val!r}.") from exc
    if not d.is_finite() or (d <= Decimal("0") if strict_positive else d < Decimal("0")):
        raise RuntimeError(f"LEDGER CORRUPT: {name} must be finite {'> 0' if strict_positive else '>= 0'}, got {val!r}.")
    return d


def _require_canonical_usd4(dec: Decimal, name: str, *, err_prefix: str = "LEDGER CORRUPT") -> Decimal:
    """
    Require an authoritative 4dp durable USD field (`projected_max_usd`, `reconciled_cost_usd`,
    `estimated_run_cost_usd`) to be an exact integer multiple of $0.0001 AND lossless as JSON float
    (fixes S2-R20 P0-5a: rejects noncanonical precision like `8.95360000000000000001` before acceptance!).
    """
    fr = Fraction(dec)
    if (fr * 10000).denominator != 1:
        raise RuntimeError(
            f"{err_prefix}: {name}=${dec} has noncanonical precision (must be an exact multiple of $0.0001)."
        )
    f = float(dec)
    if not math.isfinite(f) or Fraction(Decimal(str(f))) != fr:
        raise RuntimeError(f"{err_prefix}: {name}=${dec} cannot round-trip losslessly as JSON float.")
    return dec


def _require_lossless_json_float(dec: Decimal, name: str, *, err_prefix: str = "LEDGER CORRUPT") -> Decimal:
    """Require a numeric durable JSON field to round-trip losslessly as IEEE-754 JSON float (S2-R20 P0-5a)."""
    f = float(dec)
    if not math.isfinite(f) or Fraction(Decimal(str(f))) != Fraction(dec):
        raise RuntimeError(
            f"{err_prefix}: {name}={dec!r} has non-lossless numeric precision for JSON float serialization."
        )
    return dec


def _list_guard_artifacts(guard_root: pathlib.Path) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    for sub in ("tickets", "claimed", "terminal"):
        d = guard_root / sub
        if d.is_dir():
            names = sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp"))
            if names:
                out[sub] = names
    return out


def _artifact_attempt_id(sub: str, filename: str) -> Optional[str]:
    if sub == "claimed" and filename.endswith(".claim.json"):
        return filename[: -len(".claim.json")]
    if sub in ("tickets", "terminal") and filename.endswith(".json"):
        return filename[: -len(".json")]
    return None


def bootstrap_spend_ledger(*, guard_root: pathlib.Path, ledger_path: pathlib.Path) -> Dict[str, Any]:
    """
    Explicit one-time spend-ledger bootstrap (fixes S2-R8 P0-1):
      - Refuses to initialize if `ledger_path` already exists.
      - Refuses to initialize if ANY pre-existing ticket/claim/terminal artifact exists under `guard_root`
        (preventing silent reset of cumulative spend history if the ledger file is ever lost!).
      - Atomically creates the v2 ledger via `O_CREAT | O_EXCL`.
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            if ledger_path.exists():
                raise RuntimeError(f"LEDGER ALREADY EXISTS at {ledger_path}; refusing re-bootstrap.")
            pre_existing = _list_guard_artifacts(guard_root)
            if pre_existing:
                raise RuntimeError(
                    f"LEDGER BOOTSTRAP REFUSED: pre-existing spend artifacts found under {guard_root}: {pre_existing}; "
                    f"refusing to reset cumulative spend history to zero."
                )
            initial = {
                "version": LEDGER_VERSION,
                "bootstrapped_utc": _utc_now_iso(),
                "cumulative_ceiling_usd": HARD_MAX_PATH_D_BUDGET_USD,
                "attempts": {},
            }
            payload = (json.dumps(initial, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            try:
                fd = os.open(str(ledger_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except OSError as exc:
                if exc.errno == errno.EEXIST:
                    raise RuntimeError(f"LEDGER ALREADY EXISTS at {ledger_path}; refusing re-bootstrap.") from exc
                raise
            try:
                os.write(fd, payload)
                os.fsync(fd)
            finally:
                os.close(fd)
            return initial
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _require_sha256_hex(val: Any, label: str) -> str:
    if type(val) is not str or not _SHA256_HEX_RE.fullmatch(val):
        raise ValueError(f"{label} must be a 64-char lowercase hex SHA-256 string, got {val!r}.")
    return val


def _verify_matching_ticket_record(
    guard_root: pathlib.Path,
    *,
    attempt_id: str,
    expected_mode: str,
    expected_authority_code_sha256: str,
    expected_platform_timeout_s: Optional[int] = None,
    expected_projected_max_usd_dec: Optional[Decimal] = None,
    expected_billing_pre_cycle_month: Optional[str] = None,
    expected_billing_pre_queried_utc: Optional[str] = None,
    expected_caller_budget_cap_usd_exact: Optional[str] = None,
    expected_remaining_free_credit_usd_exact: Optional[str] = None,
    expected_billing_pre_ledger_state_sha256: Optional[str] = None,
    expected_billing_pre_raw_summary_sha256: Optional[str] = None,
    require_exact_pre_snapshot_match: bool = False,
) -> Tuple[bool, str]:
    ticket_path = guard_root / "tickets" / f"{attempt_id}.json"
    if not ticket_path.is_file():
        return True, ""
    try:
        tk = loads_json_durable(ticket_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable ticket record {ticket_path.name}: {exc}"
    if (
        not isinstance(tk, dict)
        or tk.get("version") != "gateaudit_admission_ticket_v2"
        or tk.get("attempt_id") != attempt_id
        or tk.get("mode") != expected_mode
        or tk.get("authority_code_sha256") != expected_authority_code_sha256
    ):
        return (
            False,
            f"ticket record mismatch for {attempt_id!r} "
            f"(ticket_auth={tk.get('authority_code_sha256') if isinstance(tk, dict) else None!r}, "
            f"expected_auth={expected_authority_code_sha256!r}, expected_mode={expected_mode!r})",
        )
    if expected_platform_timeout_s is not None:
        tk_to = tk.get("platform_timeout_s")
        if type(tk_to) is not int or tk_to != expected_platform_timeout_s:
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: platform_timeout_s={tk_to!r} != {expected_platform_timeout_s}",
            )
    if expected_projected_max_usd_dec is not None:
        raw_tk_proj = tk.get("projected_max_usd")
        if type(raw_tk_proj) is bool or not isinstance(raw_tk_proj, (int, float, Decimal)):
            return False, f"ticket record mismatch for {attempt_id!r}: non-numeric projected_max_usd={raw_tk_proj!r}"
        try:
            tk_proj_dec = _require_canonical_usd4(
                _to_exact_decimal(raw_tk_proj, f"ticket[{attempt_id!r}].projected_max_usd", strict_positive=True),
                f"ticket[{attempt_id!r}].projected_max_usd",
            )
            tk_proj_fr = Fraction(tk_proj_dec)
        except Exception as exc:
            return False, f"ticket record mismatch for {attempt_id!r}: invalid projected_max_usd ({exc})"
        if tk_proj_fr != Fraction(expected_projected_max_usd_dec):
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: projected_max_usd=${_exact_fraction_to_decimal_str(tk_proj_fr)} "
                f"!= ledger ${expected_projected_max_usd_dec}",
            )
    if expected_caller_budget_cap_usd_exact is not None:
        tk_cap_raw = tk.get("caller_budget_cap_usd_exact")
        if type(tk_cap_raw) is not str or not tk_cap_raw.strip():
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: missing mandatory caller_budget_cap_usd_exact={tk_cap_raw!r}",
            )
        try:
            tk_cap_fr = _to_exact_fraction(tk_cap_raw, f"ticket[{attempt_id!r}].caller_budget_cap_usd_exact", strict_positive=True)
            exp_cap_fr = _to_exact_fraction(
                expected_caller_budget_cap_usd_exact, "expected_caller_budget_cap_usd_exact", strict_positive=True
            )
        except Exception as exc:
            return False, f"ticket record mismatch for {attempt_id!r}: invalid caller_budget_cap_usd_exact ({exc})"
        if tk_cap_fr != exp_cap_fr:
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: caller_budget_cap_usd_exact=${tk_cap_raw} "
                f"!= ledger ${expected_caller_budget_cap_usd_exact}",
            )
    explicit_snap = require_exact_pre_snapshot_match or (tk.get("billing_pre_snapshot_explicit") is True)
    if expected_remaining_free_credit_usd_exact is not None:
        tk_rem_raw = tk.get("remaining_free_credit_usd_exact")
        if tk_rem_raw is not None or explicit_snap:
            if type(tk_rem_raw) is not str or not tk_rem_raw.strip():
                return (
                    False,
                    f"ticket record mismatch for {attempt_id!r}: missing mandatory remaining_free_credit_usd_exact={tk_rem_raw!r}",
                )
            try:
                tk_rem_fr = _to_exact_fraction(tk_rem_raw, f"ticket[{attempt_id!r}].remaining_free_credit_usd_exact")
                exp_rem_fr = _to_exact_fraction(expected_remaining_free_credit_usd_exact, "expected_remaining_free_credit")
            except Exception as exc:
                return False, f"ticket record mismatch for {attempt_id!r}: invalid remaining_free_credit_usd_exact ({exc})"
            if tk_rem_fr != exp_rem_fr:
                return (
                    False,
                    f"ticket record mismatch for {attempt_id!r}: remaining_free_credit_usd_exact=${tk_rem_raw} "
                    f"!= ledger ${expected_remaining_free_credit_usd_exact}",
                )
    if expected_billing_pre_ledger_state_sha256 is not None:
        tk_rev = tk.get("billing_pre_ledger_state_sha256")
        if tk_rev is not None or explicit_snap:
            if type(tk_rev) is not str or tk_rev != expected_billing_pre_ledger_state_sha256:
                return (
                    False,
                    f"ticket record mismatch for {attempt_id!r}: billing_pre_ledger_state_sha256={tk_rev!r} "
                    f"!= ledger {expected_billing_pre_ledger_state_sha256!r}",
                )
    tk_rsum = tk.get("billing_pre_raw_summary_sha256")
    if expected_billing_pre_raw_summary_sha256 is not None or tk_rsum is not None or explicit_snap:
        if (
            type(tk_rsum) is not str
            or not _SHA256_HEX_RE.fullmatch(tk_rsum)
            or tk_rsum != expected_billing_pre_raw_summary_sha256
        ):
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: billing_pre_raw_summary_sha256={tk_rsum!r} "
                f"!= ledger {expected_billing_pre_raw_summary_sha256!r}",
            )
    if expected_billing_pre_cycle_month is not None:
        tk_cm = tk.get("billing_pre_cycle_month")
        if type(tk_cm) is not str or tk_cm != expected_billing_pre_cycle_month:
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: billing_pre_cycle_month={tk_cm!r} "
                f"!= ledger {expected_billing_pre_cycle_month!r}",
            )
    if expected_billing_pre_queried_utc is not None:
        tk_q = tk.get("billing_pre_queried_utc")
        if not _is_valid_iso_utc(tk_q):
            return False, f"ticket record mismatch for {attempt_id!r}: invalid billing_pre_queried_utc={tk_q!r}"
        if explicit_snap and tk_q != expected_billing_pre_queried_utc:
            return (
                False,
                f"ticket record mismatch for {attempt_id!r}: billing_pre_queried_utc={tk_q!r} "
                f"!= ledger {expected_billing_pre_queried_utc!r}",
            )
    return True, ""


def _validated_row_rate_and_exposure(
    rec: Dict[str, Any], aid: str
) -> Tuple[int, Decimal, Decimal, Decimal, Decimal]:
    """
    Validate ONE consistent exact rate, platform timeout, unrounded quote, 4dp ceiling quote,
    and single-run cap on a ledger row in exact `Fraction`/`Decimal` arithmetic WITHOUT float64
    truncation (fixes S2-R12 P0-1 & S2-R19 P0-2).
    Returns `(exp_timeout_s, eff_rate_dec, exact_quote_dec, ceil_quote_dec, p_max_dec)`.
    """
    md = rec.get("mode")
    if md not in BILLABLE_MODES:
        raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} has invalid mode={md!r}.")
    exp_timeout_s = platform_timeout_seconds_for_mode(md)
    raw_to = rec.get("platform_timeout_s")
    if type(raw_to) is not int or raw_to != exp_timeout_s:
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} missing or invalid platform_timeout_s={raw_to!r} (expected {exp_timeout_s})."
        )
    raw_rate_num = rec.get("effective_rate_usd_hr")
    raw_rate_exact = rec.get("effective_rate_usd_hr_exact")
    rate_num_dec = _require_lossless_json_float(
        _validate_finite_nonneg(
            raw_rate_num, f"attempts[{aid!r}].effective_rate_usd_hr", strict_positive=True
        ),
        f"attempts[{aid!r}].effective_rate_usd_hr",
    )
    if type(raw_rate_exact) is not str or not raw_rate_exact.strip():
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} missing or invalid effective_rate_usd_hr_exact={raw_rate_exact!r}."
        )
    try:
        rate_exact_dec = _to_exact_decimal(
            raw_rate_exact, f"attempts[{aid!r}].effective_rate_usd_hr_exact", strict_positive=True
        )
    except Exception as exc:
        raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} invalid effective_rate: {exc}") from exc
    min_rate_dec = Decimal(str(AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR))
    min_rate_fr = Fraction(min_rate_dec)
    rate_num_fr = Fraction(rate_num_dec)
    rate_exact_fr = Fraction(rate_exact_dec)
    if rate_num_fr < min_rate_fr or rate_exact_fr < min_rate_fr:
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} effective_rate below authoritative minimum ${min_rate_dec}/hr "
            f"(numeric={rate_num_dec}, exact={rate_exact_dec})."
        )
    exact_float_repr_fr = Fraction(Decimal(str(float(rate_exact_dec))))
    if rate_num_fr != rate_exact_fr and (
        rate_num_fr != exact_float_repr_fr or abs(rate_num_fr - rate_exact_fr) > Fraction(1, 10**12)
    ):
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} contradictory rate representations "
            f"(effective_rate_usd_hr={rate_num_dec!r}, effective_rate_usd_hr_exact={raw_rate_exact!r})."
        )
    eff_rate_dec = rate_exact_dec
    exact_quote_frac, exact_quote_dec, ceil_quote_dec = _compute_exact_quote(exp_timeout_s, eff_rate_dec)

    raw_unrounded = rec.get("unrounded_quote_usd_exact")
    if type(raw_unrounded) is not str or not raw_unrounded.strip():
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} missing or invalid unrounded_quote_usd_exact={raw_unrounded!r}."
        )
    try:
        unrounded_fr = _to_exact_fraction(
            raw_unrounded, f"attempts[{aid!r}].unrounded_quote_usd_exact", strict_positive=True
        )
    except Exception as exc:
        raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} invalid unrounded_quote_usd_exact: {exc}") from exc
    if unrounded_fr != Fraction(exact_quote_dec):
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} unrounded_quote_usd_exact=${raw_unrounded} "
            f"!= recomputed exact quote ${exact_quote_dec}."
        )

    p_max_dec = _require_canonical_usd4(
        _validate_finite_nonneg(rec.get("projected_max_usd"), f"attempts[{aid!r}].projected_max_usd", strict_positive=True),
        f"attempts[{aid!r}].projected_max_usd",
    )
    p_max_frac = Fraction(p_max_dec)
    single_cap_dec = Decimal(str(HARD_MAX_SINGLE_RUN_USD))
    single_cap_frac = Fraction(single_cap_dec)
    ceil_quote_frac = Fraction(ceil_quote_dec)
    if (
        exact_quote_frac > single_cap_frac
        or Fraction(exact_quote_dec) > single_cap_frac
        or ceil_quote_frac > single_cap_frac
        or p_max_frac > single_cap_frac
    ):
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} exposure exceeds single-run ceiling ${single_cap_dec} "
            f"(exact=${exact_quote_dec}, ceil=${ceil_quote_dec}, projected_max=${p_max_dec})."
        )
    if p_max_frac < ceil_quote_frac:
        raise RuntimeError(
            f"LEDGER CORRUPT: attempt {aid!r} projected_max_usd=${p_max_dec} "
            f"below recomputed authoritative quote ceiling ${ceil_quote_dec}."
        )
    return exp_timeout_s, eff_rate_dec, exact_quote_dec, ceil_quote_dec, p_max_dec


def _compute_owner_terminal_marker_duration_frac(
    tm: Mapping[str, Any],
    *,
    attempt_id: str,
    strict_corrupt: bool = False,
) -> Optional[Fraction]:
    """
    Single unified owner-duration measured-floor calculation shared across initial settlement,
    uncertain stops, ledger recovery validation, and finalized replay (fixes S2-R27 P0-1,
    S2-R28 P0-3, & S2-R33 P1 #2):
      max(pre_commit_container_s, pre_commit_container_ns / 1e9, max(0, (terminal_utc - alloc_start_utc) - 1)).
    Uses monotonic nanoseconds for exact sub-second duration and `(wall_s - 1)` as the guaranteed
    whole-second lower bound, keeping the `+1s` precision allowance on the reservation/upper-bound side.
    Excludes pre-allocation client queue time (`reserved_utc..alloc_start_utc`).
    """
    zero = Fraction(0)
    dur_candidates: list[Fraction] = []
    raw_dur = tm.get("pre_commit_container_s")
    raw_ns = tm.get("pre_commit_container_ns")
    if raw_dur is not None:
        if type(raw_dur) is bool or not isinstance(raw_dur, (int, float, Decimal)):
            if strict_corrupt:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker has invalid pre_commit_container_s={raw_dur!r}."
                )
        else:
            try:
                dur_candidates.append(_to_exact_fraction(raw_dur, "owner_dur_s"))
            except Exception as exc:
                if strict_corrupt:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker has invalid pre_commit_container_s={raw_dur!r}: {exc}"
                    ) from exc
    if raw_ns is not None:
        if type(raw_ns) is not int or raw_ns < 0:
            if strict_corrupt:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker has invalid pre_commit_container_ns={raw_ns!r}."
                )
        else:
            dur_candidates.append(Fraction(raw_ns, 1_000_000_000))
    raw_alloc = tm.get("alloc_start_utc")
    raw_term = tm.get("terminal_utc")
    if raw_alloc is not None and raw_term is not None:
        if _is_valid_iso_utc(raw_alloc) and _is_valid_iso_utc(raw_term):
            tm_alloc_dt = _parse_strict_iso_utc(raw_alloc, "terminal.alloc_start_utc")
            tm_end_dt = _parse_strict_iso_utc(raw_term, "terminal.terminal_utc")
            # Floor-truncated whole-second ISO UTC timestamps can exceed true elapsed duration by
            # up to <1s (e.g. 01:00:00.900 -> 01:10:01.100 lasts 600.2s while whole-second diff is
            # 601s). Use `(wall_s - 1)` as the guaranteed whole-second LOWER bound for the measured
            # minimum floor (with exact monotonic `pre_commit_container_ns / 1e9` giving the true
            # sub-second floor), while keeping the `+1s` precision allowance on the reservation /
            # upper-bound side (`alloc_to_end_s_upper_fr`) (fixes S2-R33 P1 #2)!
            wall_s_int = int((tm_end_dt - tm_alloc_dt).total_seconds())
            dur_candidates.append(max(zero, Fraction(wall_s_int - 1)))
        elif strict_corrupt:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker has invalid "
                f"alloc_start_utc={raw_alloc!r} / terminal_utc={raw_term!r}."
            )
    if not dur_candidates:
        return None
    return max(dur_candidates)


def _extract_optional_owner_duration_floor_dec(
    guard_root: pathlib.Path,
    *,
    attempt_id: str,
    expected_mode: str,
    eff_rate_dec: Decimal,
    strict_corrupt: bool,
) -> Decimal:
    """
    If `guard_root/terminal/<attempt_id>.json` exists, extract its conservative owner-duration cost floor
    via the single unified `_compute_owner_terminal_marker_duration_frac` rule (covering
    `pre_commit_container_s`, `pre_commit_container_ns`, and `alloc_start_utc..terminal_utc`),
    identically across initial settlement, uncertain stops, recovery, and finalized replay (fixes S2-R28 P0-3).
    """
    term_path = guard_root / "terminal" / f"{attempt_id}.json"
    if not term_path.is_file():
        return Decimal("0")
    try:
        tm = loads_json_durable(term_path.read_text(encoding="utf-8"))
    except Exception as exc:
        if strict_corrupt:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {attempt_id!r} has unreadable terminal marker {term_path.name}: {exc}"
            ) from exc
        return Decimal("0")
    if not isinstance(tm, dict):
        if strict_corrupt:
            raise RuntimeError(f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker is not a JSON object.")
        return Decimal("0")
    if tm.get("attempt_id") != attempt_id or tm.get("mode") != expected_mode:
        if strict_corrupt:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {attempt_id!r} terminal marker identity mismatch "
                f"(attempt_id={tm.get('attempt_id')!r}, mode={tm.get('mode')!r})."
            )
        return Decimal("0")
    dur_fr = _compute_owner_terminal_marker_duration_frac(
        tm, attempt_id=attempt_id, strict_corrupt=strict_corrupt
    )
    if dur_fr is None:
        return Decimal("0")
    return _exact_fraction_to_decimal(dur_fr * Fraction(eff_rate_dec) / Fraction(3600))


def _validate_ledger_dict(
    ledger: Any,
    *,
    guard_root: Optional[pathlib.Path] = None,
    ledger_label: str = "ledger",
    ignore_ticket_attempt_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly fail-closed spend-ledger validator used BOTH on recovery AND before committing any write:
      - Requires full bootstrap header (`version == LEDGER_VERSION`, valid ISO UTC `bootstrapped_utc`,
        exact `cumulative_ceiling_usd == HARD_MAX_PATH_D_BUDGET_USD`, and dict `attempts`).
      - Requires explicit `invoice_verified is False` AND valid 64-hex `authority_code_sha256` on EVERY row.
      - Cross-checks existing ticket/claim/terminal artifacts against the row's attempt-bound revision and
        applies the conservative owner-duration floor on BOTH settled AND uncertain stop rows!
    """
    if not isinstance(ledger, dict) or ledger.get("version") != LEDGER_VERSION:
        raise RuntimeError(
            f"LEDGER CORRUPT at {ledger_label}: unsupported or missing schema version={ledger.get('version') if isinstance(ledger, dict) else None!r} "
            f"(expected {LEDGER_VERSION!r})."
        )
    boot_utc = ledger.get("bootstrapped_utc")
    if not _is_valid_iso_utc(boot_utc):
        raise RuntimeError(
            f"LEDGER CORRUPT at {ledger_label}: missing or invalid bootstrap header bootstrapped_utc={boot_utc!r}."
        )
    if "cumulative_ceiling_usd" not in ledger:
        raise RuntimeError(f"LEDGER CORRUPT at {ledger_label}: missing bootstrap header cumulative_ceiling_usd.")
    hdr_ceil_dec = _validate_finite_nonneg(
        ledger["cumulative_ceiling_usd"], f"{ledger_label}.cumulative_ceiling_usd", strict_positive=True
    )
    allowed_hdr_ceils = (
        Fraction(Decimal(str(HARD_MAX_PATH_D_BUDGET_USD))),
        Fraction(Decimal(str(HARD_MAX_CUMULATIVE_BUDGET_USD))),
    )
    if Fraction(hdr_ceil_dec) not in allowed_hdr_ceils:
        raise RuntimeError(
            f"LEDGER CORRUPT at {ledger_label}: header cumulative_ceiling_usd=${hdr_ceil_dec} "
            f"!= pinned ceiling ${HARD_MAX_PATH_D_BUDGET_USD}."
        )
    if "attempts" not in ledger or not isinstance(ledger["attempts"], dict):
        raise RuntimeError(f"LEDGER CORRUPT at {ledger_label}: missing or non-dict top-level 'attempts'.")

    attempts = ledger["attempts"]
    for aid, rec in attempts.items():
        if type(aid) is not str or not aid or not isinstance(rec, dict):
            raise RuntimeError(f"LEDGER CORRUPT: malformed attempt entry key={aid!r}.")
        st = rec.get("status")
        if type(st) is not str or st not in ALL_KNOWN_LEDGER_STATUSES:
            raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} has unknown status={st!r}.")
        bst = rec.get("billing_status")
        if type(bst) is not str or bst not in ALL_KNOWN_BILLING_STATUSES:
            raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} has missing/unknown billing_status={bst!r}.")
        md = rec.get("mode")
        if md not in BILLABLE_MODES:
            raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} has invalid mode={md!r}.")
        exp_timeout_s, eff_rate_dec, _, recomputed_ceil_dec, p_max_dec = _validated_row_rate_and_exposure(rec, aid)
        rcost = rec.get("reconciled_cost_usd")
        if rcost is not None:
            rcost_dec = _require_canonical_usd4(
                _validate_finite_nonneg(rcost, f"attempts[{aid!r}].reconciled_cost_usd", strict_positive=False),
                f"attempts[{aid!r}].reconciled_cost_usd",
            )
        elif st in FINALIZED_TERMINAL_STATUSES or st in ("unverified_stop", "ambiguous_remote_disconnect"):
            raise RuntimeError(f"LEDGER CORRUPT: attempt {aid!r} (status={st!r}) has reconciled_cost_usd=None.")
        else:
            rcost_dec = Decimal("0")

        if "invoice_verified" not in rec or rec["invoice_verified"] is not False:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing/invalid invoice_verified={rec.get('invoice_verified')!r} (must be explicit False)."
            )
        auth_sha_rec = rec.get("authority_code_sha256")
        if type(auth_sha_rec) is not str or not _SHA256_HEX_RE.fullmatch(auth_sha_rec):
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid authority_code_sha256={auth_sha_rec!r}."
            )
        est_raw = rec.get("estimated_run_cost_usd")
        est_dec = (
            _require_canonical_usd4(
                _validate_finite_nonneg(est_raw, f"attempts[{aid!r}].estimated_run_cost_usd", strict_positive=False),
                f"attempts[{aid!r}].estimated_run_cost_usd",
            )
            if est_raw is not None
            else Decimal("0")
        )
        rcost_ex_raw = rec.get("reconciled_cost_usd_exact")
        if rcost_ex_raw is not None:
            if rcost is None or type(rcost_ex_raw) is not str or not rcost_ex_raw.strip():
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} has invalid reconciled_cost_usd_exact={rcost_ex_raw!r}."
                )
            try:
                rcost_ex_fr = _to_exact_fraction(rcost_ex_raw, f"attempts[{aid!r}].reconciled_cost_usd_exact")
            except Exception as exc:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid reconciled_cost_usd_exact: {exc}"
                ) from exc
            if Fraction(rcost_dec) != Fraction(_ceil_frac_usd4(rcost_ex_fr)):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} reconciled_cost_usd=${rcost_dec} "
                    f"!= ceil4(reconciled_cost_usd_exact=${rcost_ex_raw})=${_ceil_frac_usd4(rcost_ex_fr)}."
                )
            if st == "aborted_before_dispatch" and rcost_ex_fr != 0:
                raise RuntimeError(
                    f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} has nonzero reconciled_cost_usd_exact=${rcost_ex_raw}."
                )

        # Mandatory persisted caller budget cap on EVERY v2 row (fixes S2-R19 P1-2: never silently fall back!)
        cap_ex_raw = rec.get("caller_budget_cap_usd_exact")
        if type(cap_ex_raw) is not str or not cap_ex_raw.strip():
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid mandatory caller_budget_cap_usd_exact={cap_ex_raw!r}."
            )
        try:
            cap_ex_frac = _to_exact_fraction(cap_ex_raw, f"attempts[{aid!r}].caller_budget_cap_usd_exact", strict_positive=True)
        except Exception as exc:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} invalid caller_budget_cap_usd_exact: {exc}"
            ) from exc
        hard_cum_frac = _to_exact_fraction(_max_budget_for_mode(md), "HARD_MAX_BUDGET_USD", strict_positive=True)
        if cap_ex_frac > hard_cum_frac:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} caller_budget_cap_usd_exact=${cap_ex_raw} exceeds immutable ceiling."
            )
        if "caller_budget_cap_usd" in rec and rec["caller_budget_cap_usd"] is not None:
            cap_num_dec = _require_lossless_json_float(
                _validate_finite_nonneg(
                    rec["caller_budget_cap_usd"], f"attempts[{aid!r}].caller_budget_cap_usd", strict_positive=True
                ),
                f"attempts[{aid!r}].caller_budget_cap_usd",
            )
            cap_num_frac = Fraction(cap_num_dec)
            cap_ex_dec = _exact_fraction_to_decimal(cap_ex_frac)
            cap_float_repr_fr = Fraction(Decimal(str(float(cap_ex_dec))))
            if cap_num_frac > hard_cum_frac or (
                cap_num_frac != cap_ex_frac
                and (cap_num_frac != cap_float_repr_fr or abs(cap_num_frac - cap_ex_frac) > Fraction(1, 10**12))
            ):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} caller_budget_cap_usd={cap_num_dec!r} contradicts "
                    f"caller_budget_cap_usd_exact={cap_ex_raw!r}."
                )

        # Mandatory pre-launch billing snapshot & ledger-revision binding on EVERY v2 row (S2-R19 P0-3a & S2-R20 P0-1)
        pre_q_utc = rec.get("billing_pre_queried_utc")
        pre_cm = rec.get("billing_pre_cycle_month")
        pre_exp_utc = rec.get("billing_pre_expires_utc")
        pre_exp_ep = rec.get("billing_pre_expires_epoch")
        rem_free_ex = rec.get("remaining_free_credit_usd_exact")
        pre_rev_sha = rec.get("billing_pre_ledger_state_sha256")
        if not _is_valid_iso_utc(pre_q_utc):
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid billing_pre_queried_utc={pre_q_utc!r}."
            )
        if type(pre_cm) is not str or pre_cm != pre_q_utc[:7]:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} billing_pre_cycle_month={pre_cm!r} != {pre_q_utc[:7]!r}."
            )
        if not _is_valid_iso_utc(pre_exp_utc):
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid billing_pre_expires_utc={pre_exp_utc!r}."
            )
        pre_q_dt = _parse_strict_iso_utc(pre_q_utc, f"attempts[{aid!r}].billing_pre_queried_utc")
        pre_exp_dt = _parse_strict_iso_utc(pre_exp_utc, f"attempts[{aid!r}].billing_pre_expires_utc")
        if pre_exp_dt < pre_q_dt:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} billing_pre_expires_utc ({pre_exp_utc}) precedes billing_pre_queried_utc ({pre_q_utc})."
            )
        _require_lossless_json_float(
            _validate_finite_nonneg(pre_exp_ep, f"attempts[{aid!r}].billing_pre_expires_epoch", strict_positive=True),
            f"attempts[{aid!r}].billing_pre_expires_epoch",
        )
        if type(rem_free_ex) is not str or not rem_free_ex.strip():
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid remaining_free_credit_usd_exact={rem_free_ex!r}."
            )
        try:
            _to_exact_fraction(rem_free_ex, f"attempts[{aid!r}].remaining_free_credit_usd_exact")
        except Exception as exc:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} invalid remaining_free_credit_usd_exact: {exc}"
            ) from exc
        if type(pre_rev_sha) is not str or not _SHA256_HEX_RE.fullmatch(pre_rev_sha):
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} missing or invalid billing_pre_ledger_state_sha256={pre_rev_sha!r}."
            )
        pre_raw_sum_sha = rec.get("billing_pre_raw_summary_sha256")
        if (
            rec.get("billing_pre_snapshot_explicit") is True
            or pre_raw_sum_sha is not None
            or rec.get("billing_pre_raw_summary") is not None
            or rec.get("billing_pre_rates") is not None
        ):
            if type(pre_raw_sum_sha) is not str or not _SHA256_HEX_RE.fullmatch(pre_raw_sum_sha):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} missing or invalid billing_pre_raw_summary_sha256={pre_raw_sum_sha!r}."
                )
            if not isinstance(rec.get("billing_pre_raw_summary"), dict):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} missing dict billing_pre_raw_summary matching committed hash."
                )
            if not isinstance(rec.get("billing_pre_rates"), dict):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} missing dict billing_pre_rates for committed pre-snapshot."
                )
            if _canonical_json_sha256(rec["billing_pre_raw_summary"]) != pre_raw_sum_sha:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} billing_pre_raw_summary does not match committed billing_pre_raw_summary_sha256."
                )

        row_modal_app_id_raw = rec.get("modal_app_id")
        row_modal_app_id: Optional[str] = None
        if row_modal_app_id_raw is not None:
            if type(row_modal_app_id_raw) is not str or not row_modal_app_id_raw.strip():
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid modal_app_id={row_modal_app_id_raw!r}."
                )
            row_modal_app_id = row_modal_app_id_raw.strip()

        if bst == "verified_zero_billed_attributed_credit_only":
            if rec.get("billing_authority_verified") is not True:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} holds billing_status='verified_zero_billed_attributed_credit_only' "
                    f"without billing_authority_verified=True."
                )
            ver_post_q = rec.get("billing_verified_post_queried_utc")
            if not _is_valid_iso_utc(ver_post_q):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} verified billing row missing valid "
                    f"billing_verified_post_queried_utc={ver_post_q!r}."
                )
            attr_aid = rec.get("billing_attributed_app_id")
            if type(attr_aid) is not str or not attr_aid.strip():
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} verified billing row missing valid "
                    f"billing_attributed_app_id={attr_aid!r}."
                )
            if row_modal_app_id is not None and attr_aid.strip() != row_modal_app_id:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} billing_attributed_app_id={attr_aid!r} "
                    f"contradicts ledger modal_app_id={row_modal_app_id!r}."
                )
        elif rec.get("billing_authority_verified") is True:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} holds non-verified billing_status={bst!r} "
                f"with stale billing_authority_verified=True."
            )

        min_pq_raw = rec.get("billing_clearance_min_post_queried_utc")
        if min_pq_raw is not None and not _is_valid_iso_utc(min_pq_raw):
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} invalid billing_clearance_min_post_queried_utc={min_pq_raw!r}."
            )
        req_exp_raw = rec.get("billing_required_verified_exposure_exact")
        if req_exp_raw is not None:
            try:
                _to_exact_fraction(req_exp_raw, f"{aid}.billing_required_verified_exposure_exact", strict_positive=True)
            except Exception as exc:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_required_verified_exposure_exact={req_exp_raw!r}: {exc}"
                ) from exc
        posted_attr_raw = rec.get("billing_posted_attributed_cost_exact")
        if posted_attr_raw is not None:
            try:
                _to_exact_fraction(posted_attr_raw, f"{aid}.billing_posted_attributed_cost_exact")
            except Exception as exc:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_posted_attributed_cost_exact={posted_attr_raw!r}: {exc}"
                ) from exc
        unres_exp_raw = rec.get("billing_unresolved_allocation_exposure_exact")
        if unres_exp_raw is not None:
            try:
                _to_exact_fraction(unres_exp_raw, f"{aid}.billing_unresolved_allocation_exposure_exact")
            except Exception as exc:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_unresolved_allocation_exposure_exact={unres_exp_raw!r}: {exc}"
                ) from exc
        if bst == "verified_zero_billed_attributed_credit_only":
            if posted_attr_raw is None or unres_exp_raw is None:
                raise RuntimeError(
                    f"LEDGER CORRUPT: verified attempt {aid!r} missing required "
                    f"billing_posted_attributed_cost_exact / billing_unresolved_allocation_exposure_exact."
                )
        row_pc_ns_raw = rec.get("billing_post_commit_container_ns")
        row_pc_cost_dec = Decimal("0")
        if row_pc_ns_raw is not None:
            if type(row_pc_ns_raw) is not int or row_pc_ns_raw < 0:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_post_commit_container_ns={row_pc_ns_raw!r}."
                )
            row_pc_cost_dec = _exact_fraction_to_decimal(
                Fraction(row_pc_ns_raw, 1_000_000_000) * Fraction(eff_rate_dec) / Fraction(3600)
            )
        row_cmin_raw = rec.get("billing_container_min_cost_usd_exact")
        row_cmin_dec = row_pc_cost_dec
        if row_cmin_raw is not None:
            try:
                parsed_cmin_dec = _to_exact_decimal(row_cmin_raw, f"{aid}.billing_container_min_cost_usd_exact")
            except Exception as exc:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_container_min_cost_usd_exact={row_cmin_raw!r}: {exc}"
                ) from exc
            if parsed_cmin_dec < row_pc_cost_dec:
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} billing_container_min_cost_usd_exact=${parsed_cmin_dec} "
                    f"below billing_post_commit_container_ns derived floor ${row_pc_cost_dec}."
                )
            row_cmin_dec = max(row_cmin_dec, parsed_cmin_dec)
        if bst == "verified_zero_billed_attributed_credit_only" and row_cmin_dec > Decimal("0"):
            posted_fr_v = _to_exact_fraction(posted_attr_raw, f"{aid}.billing_posted_attributed_cost_exact")
            unres_fr_v = _to_exact_fraction(unres_exp_raw, f"{aid}.billing_unresolved_allocation_exposure_exact")
            if posted_fr_v + unres_fr_v < Fraction(row_cmin_dec):
                raise RuntimeError(
                    f"LEDGER CORRUPT: verified attempt {aid!r} posted+unresolved "
                    f"(${_exact_fraction_to_decimal_str(posted_fr_v + unres_fr_v)}) below persisted "
                    f"container duration floor (${row_cmin_dec})."
                )

        win_start_raw = rec.get("billing_window_start_utc")
        win_end_raw = rec.get("billing_window_end_utc")
        win_start_dt: Optional[datetime.datetime] = None
        win_end_dt: Optional[datetime.datetime] = None
        if win_start_raw is not None:
            if not _is_valid_iso_utc(win_start_raw):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_window_start_utc={win_start_raw!r}."
                )
            win_start_dt = _parse_strict_iso_utc(win_start_raw, f"{aid}.billing_window_start_utc")
        if win_end_raw is not None:
            if not _is_valid_iso_utc(win_end_raw):
                raise RuntimeError(
                    f"LEDGER CORRUPT: attempt {aid!r} invalid billing_window_end_utc={win_end_raw!r}."
                )
            win_end_dt = _parse_strict_iso_utc(win_end_raw, f"{aid}.billing_window_end_utc")
        if win_start_dt is not None and win_end_dt is not None and win_end_dt < win_start_dt:
            raise RuntimeError(
                f"LEDGER CORRUPT: attempt {aid!r} billing_window_end_utc ({win_end_raw}) "
                f"precedes billing_window_start_utc ({win_start_raw})."
            )
        if bst == "verified_zero_billed_attributed_credit_only":
            if win_start_dt is None or win_end_dt is None:
                raise RuntimeError(
                    f"LEDGER CORRUPT: verified attempt {aid!r} missing required "
                    f"billing_window_start_utc/billing_window_end_utc."
                )
            ver_post_dt_hdr = _parse_strict_iso_utc(
                rec["billing_verified_post_queried_utc"], f"{aid}.billing_verified_post_queried_utc"
            )
            win_end_closed_hr_dt = win_end_dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
            if ver_post_dt_hdr < win_end_closed_hr_dt:
                raise RuntimeError(
                    f"LEDGER CORRUPT: verified attempt {aid!r} billing_verified_post_queried_utc "
                    f"({rec['billing_verified_post_queried_utc']}) precedes closed UTC hour of "
                    f"billing_window_end_utc ({win_end_raw})."
                )

        if guard_root is not None and aid != ignore_ticket_attempt_id and st != "aborted_before_dispatch":
            tk_ok, tk_reason = _verify_matching_ticket_record(
                guard_root,
                attempt_id=aid,
                expected_mode=md,
                expected_authority_code_sha256=auth_sha_rec,
                expected_platform_timeout_s=exp_timeout_s,
                expected_projected_max_usd_dec=p_max_dec,
                expected_billing_pre_cycle_month=pre_cm,
                expected_billing_pre_queried_utc=pre_q_utc,
                expected_caller_budget_cap_usd_exact=cap_ex_raw,
                expected_remaining_free_credit_usd_exact=rem_free_ex,
                expected_billing_pre_ledger_state_sha256=pre_rev_sha,
                expected_billing_pre_raw_summary_sha256=pre_raw_sum_sha,
                require_exact_pre_snapshot_match=bool(rec.get("billing_pre_snapshot_explicit") is True),
            )
            if not tk_ok:
                raise RuntimeError(f"LEDGER CORRUPT: {tk_reason}.")

        if st == "aborted_before_dispatch":
            if bst != "not_applicable_zero_dispatch":
                raise RuntimeError(
                    f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} has invalid billing_status={bst!r}."
                )
            if rec.get("claimed_utc") is not None:
                raise RuntimeError(
                    f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} has non-null claimed_utc={rec.get('claimed_utc')!r}."
                )
            if rec.get("dispatch_confirmed_not_started") is not True:
                raise RuntimeError(
                    f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} missing dispatch_confirmed_not_started=True attestation."
                )
            rec_utc = rec.get("reconciled_utc")
            if not _is_valid_iso_utc(rec_utc):
                raise RuntimeError(f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} missing valid reconciled_utc={rec_utc!r}.")
            if est_dec != Decimal("0") or rcost_dec != Decimal("0"):
                raise RuntimeError(
                    f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} has nonzero cost "
                    f"(estimated=${est_dec}, reconciled=${rcost_dec})."
                )
            if guard_root is not None:
                forbidden_subs = [
                    ("claimed", f"{aid}.claim.json"),
                    ("terminal", f"{aid}.json"),
                ]
                if aid != ignore_ticket_attempt_id:
                    forbidden_subs.append(("tickets", f"{aid}.json"))
                for sub_name, fname in forbidden_subs:
                    if (guard_root / sub_name / fname).exists():
                        raise RuntimeError(
                            f"LEDGER CORRUPT: aborted_before_dispatch attempt {aid!r} contradicts durable artifact {sub_name}/{fname}."
                        )
        elif st == "reserved":
            if bst != "pending_run":
                raise RuntimeError(f"LEDGER CORRUPT: reserved attempt {aid!r} has invalid billing_status={bst!r}.")
            if rec.get("claimed_utc") is not None:
                raise RuntimeError(f"LEDGER CORRUPT: reserved attempt {aid!r} has non-null claimed_utc.")
            if (
                rec.get("reconciled_cost_usd") is not None
                or rec.get("estimated_run_cost_usd") is not None
                or rec.get("reconciled_utc") is not None
            ):
                raise RuntimeError(
                    f"LEDGER CORRUPT: reserved attempt {aid!r} has contradictory pre-settlement cost/reconciliation fields "
                    f"(estimated={rec.get('estimated_run_cost_usd')!r}, reconciled={rec.get('reconciled_cost_usd')!r}, "
                    f"reconciled_utc={rec.get('reconciled_utc')!r})."
                )
            if guard_root is not None:
                for sub_name, fname in (("claimed", f"{aid}.claim.json"), ("terminal", f"{aid}.json")):
                    if (guard_root / sub_name / fname).exists():
                        raise RuntimeError(
                            f"LEDGER CORRUPT: reserved attempt {aid!r} contradicts durable artifact {sub_name}/{fname}."
                        )
        elif st == "claimed":
            if bst != "pending_run":
                raise RuntimeError(f"LEDGER CORRUPT: claimed attempt {aid!r} has invalid billing_status={bst!r}.")
            cl_utc = rec.get("claimed_utc")
            if not _is_valid_iso_utc(cl_utc):
                raise RuntimeError(f"LEDGER CORRUPT: claimed attempt {aid!r} missing valid claimed_utc={cl_utc!r}.")
            if (
                rec.get("reconciled_cost_usd") is not None
                or rec.get("estimated_run_cost_usd") is not None
                or rec.get("reconciled_utc") is not None
            ):
                raise RuntimeError(
                    f"LEDGER CORRUPT: claimed attempt {aid!r} has contradictory pre-settlement cost/reconciliation fields "
                    f"(estimated={rec.get('estimated_run_cost_usd')!r}, reconciled={rec.get('reconciled_cost_usd')!r}, "
                    f"reconciled_utc={rec.get('reconciled_utc')!r})."
                )
            if guard_root is not None:
                claim_ok, claim_reason = _verify_matching_claim_record(
                    guard_root,
                    attempt_id=aid,
                    expected_mode=md,
                    expected_authority_code_sha256=auth_sha_rec,
                    expected_platform_timeout_s=exp_timeout_s,
                    expected_projected_max_usd_dec=p_max_dec,
                    expected_modal_app_id=row_modal_app_id,
                    expected_claimed_utc=cl_utc,
                )
                if not claim_ok:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: claimed attempt {aid!r} inconsistent with durable claim evidence ({claim_reason})."
                    )
        elif st in ("unverified_stop", "ambiguous_remote_disconnect"):
            if bst not in BLOCKING_BILLING_STATUSES:
                raise RuntimeError(
                    f"LEDGER CORRUPT: {st} attempt {aid!r} cannot hold cleared billing_status={bst!r}."
                )
            rec_utc = rec.get("reconciled_utc")
            if not _is_valid_iso_utc(rec_utc):
                raise RuntimeError(f"LEDGER CORRUPT: {st} attempt {aid!r} missing valid reconciled_utc={rec_utc!r}.")
            owner_min_dec = Decimal("0")
            if guard_root is not None:
                if (guard_root / "claimed" / f"{aid}.claim.json").exists():
                    claim_ok, claim_reason = _verify_matching_claim_record(
                        guard_root,
                        attempt_id=aid,
                        expected_mode=md,
                        expected_authority_code_sha256=auth_sha_rec,
                        expected_platform_timeout_s=exp_timeout_s,
                        expected_projected_max_usd_dec=p_max_dec,
                        expected_modal_app_id=row_modal_app_id,
                        expected_claimed_utc=(rec.get("claimed_utc") if _is_valid_iso_utc(rec.get("claimed_utc")) else None),
                    )
                    if not claim_ok:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: {st} attempt {aid!r} contradicts durable claim evidence ({claim_reason})."
                        )
                owner_min_dec = _extract_optional_owner_duration_floor_dec(
                    guard_root,
                    attempt_id=aid,
                    expected_mode=md,
                    eff_rate_dec=eff_rate_dec,
                    strict_corrupt=False,
                )
            required_floor_dec = max(p_max_dec, recomputed_ceil_dec, est_dec, owner_min_dec, row_cmin_dec)
            if rcost_dec < required_floor_dec:
                raise RuntimeError(
                    f"LEDGER CORRUPT: {st} attempt {aid!r} reconciled_cost_usd=${rcost_dec} "
                    f"below conservative reservation/duration/estimate floor ${required_floor_dec}."
                )
        elif st in ("completed_ok", "failed_verified_stopped"):
            if bst in ("pending_run", "not_applicable_zero_dispatch"):
                raise RuntimeError(
                    f"LEDGER CORRUPT: terminal attempt {aid!r} has invalid billing_status={bst!r}."
                )
            cl_utc = rec.get("claimed_utc")
            rec_utc = rec.get("reconciled_utc")
            if not _is_valid_iso_utc(cl_utc):
                raise RuntimeError(f"LEDGER CORRUPT: terminal attempt {aid!r} missing valid claimed_utc={cl_utc!r}.")
            if not _is_valid_iso_utc(rec_utc):
                raise RuntimeError(f"LEDGER CORRUPT: terminal attempt {aid!r} missing valid reconciled_utc={rec_utc!r}.")
            verified_zero_unresolved = False
            posted_attr_floor_dec = Decimal("0")
            if (
                bst == "verified_zero_billed_attributed_credit_only"
                and rec.get("billing_authority_verified") is True
                and rec.get("billing_posted_attributed_cost_exact") is not None
                and rec.get("billing_required_verified_exposure_exact") is None
            ):
                posted_attr_fr_val = _to_exact_fraction(
                    rec["billing_posted_attributed_cost_exact"],
                    f"{aid}.billing_posted_attributed_cost_exact",
                )
                posted_attr_floor_dec = _exact_fraction_to_decimal(posted_attr_fr_val)
                unres_raw_val = rec.get("billing_unresolved_allocation_exposure_exact")
                if unres_raw_val is not None:
                    unres_fr_val = _to_exact_fraction(
                        unres_raw_val,
                        f"{aid}.billing_unresolved_allocation_exposure_exact",
                    )
                    if unres_fr_val == 0:
                        verified_zero_unresolved = True
                    elif unres_fr_val <= Fraction(1, 10):
                        posted_attr_floor_dec = _exact_fraction_to_decimal(posted_attr_fr_val + unres_fr_val)
                        verified_zero_unresolved = True
            rec_floor_cands = [est_dec, row_cmin_dec, posted_attr_floor_dec]
            if not verified_zero_unresolved:
                rec_floor_cands.extend([p_max_dec, recomputed_ceil_dec])
            rec_floor_dec = max(rec_floor_cands)
            if rcost_dec < rec_floor_dec:
                raise RuntimeError(
                    f"LEDGER CORRUPT: terminal attempt {aid!r} reconciled_cost_usd=${rcost_dec} "
                    f"below recorded reservation/duration/estimate floor ${rec_floor_dec}."
                )
            if guard_root is not None:
                claim_ok, claim_reason = _verify_matching_claim_record(
                    guard_root,
                    attempt_id=aid,
                    expected_mode=md,
                    expected_authority_code_sha256=auth_sha_rec,
                    expected_platform_timeout_s=exp_timeout_s,
                    expected_projected_max_usd_dec=p_max_dec,
                    expected_modal_app_id=row_modal_app_id,
                    expected_claimed_utc=cl_utc,
                )
                if not claim_ok:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: terminal attempt {aid!r} inconsistent with durable claim evidence ({claim_reason})."
                    )
                term_path = guard_root / "terminal" / f"{aid}.json"
                if not term_path.is_file():
                    raise RuntimeError(
                        f"LEDGER CORRUPT: terminal attempt {aid!r} missing durable terminal marker {term_path.name}."
                    )
                try:
                    tm = loads_json_durable(term_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: terminal attempt {aid!r} has unreadable terminal marker: {exc}"
                    ) from exc
                clean_ok, fail_reason, owner_dur_frac = _validate_owner_terminal_marker(
                    tm, attempt_id=aid, expected_mode=md
                )
                if not clean_ok:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: terminal attempt {aid!r} has invalid terminal marker ({fail_reason})."
                    )
                if st == "completed_ok" and not (
                    tm["ok"] is True
                    and tm["driver_rc"] == 0
                    and tm["driver_timed_out"] is False
                    and tm["final_summary_present"] is True
                    and tm["fatal_error"] is None
                ):
                    raise RuntimeError(
                        f"LEDGER CORRUPT: completed_ok attempt {aid!r} contradicts terminal marker evidence."
                    )
                owner_min_dec = _exact_fraction_to_decimal(owner_dur_frac * Fraction(eff_rate_dec) / Fraction(3600))
                dur_floor_cands = [owner_min_dec, est_dec, row_cmin_dec, posted_attr_floor_dec]
                if not verified_zero_unresolved:
                    dur_floor_cands.extend([p_max_dec, recomputed_ceil_dec])
                required_floor_dec = max(dur_floor_cands)
                if Fraction(rcost_dec) < Fraction(required_floor_dec):
                    raise RuntimeError(
                        f"LEDGER CORRUPT: terminal attempt {aid!r} reconciled_cost_usd=${rcost_dec} "
                        f"below durable reservation/duration/estimate floor ${required_floor_dec}."
                    )
                if bst == "verified_zero_billed_attributed_credit_only":
                    # Bind verified billing clearance to durable claim/marker app identity, claim timestamp
                    # equality, AND exact earliest-start/latest-end durable window bounds on recovery
                    # (fixes S2-R25 P0-2 & S2-R26 P0-3)!
                    attr_aid_str = str(rec["billing_attributed_app_id"]).strip()
                    tm_aid_raw = tm.get("modal_app_id")
                    tm_aid_str = tm_aid_raw.strip() if (type(tm_aid_raw) is str and tm_aid_raw.strip()) else None
                    cl_aid_str: Optional[str] = None
                    cl_claimed_rec_dt: Optional[datetime.datetime] = None
                    cl_path_rec = guard_root / "claimed" / f"{aid}.claim.json"
                    if cl_path_rec.is_file():
                        try:
                            cl_obj_rec = loads_json_durable(cl_path_rec.read_text(encoding="utf-8"))
                            if isinstance(cl_obj_rec, dict):
                                if type(cl_obj_rec.get("modal_app_id")) is str and cl_obj_rec["modal_app_id"].strip():
                                    cl_aid_str = cl_obj_rec["modal_app_id"].strip()
                                if _is_valid_iso_utc(cl_obj_rec.get("claimed_utc")):
                                    cl_claimed_rec_dt = _parse_strict_iso_utc(
                                        cl_obj_rec["claimed_utc"], f"{aid}.claim.claimed_utc"
                                    )
                        except Exception:
                            pass
                    dur_app_id = tm_aid_str or cl_aid_str
                    if dur_app_id is None:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} lacks durable owner-marker or claim-bound modal_app_id."
                        )
                    if attr_aid_str != dur_app_id or (tm_aid_str is not None and attr_aid_str != tm_aid_str) or (cl_aid_str is not None and attr_aid_str != cl_aid_str):
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} billing_attributed_app_id={attr_aid_str!r} "
                            f"contradicts durable modal_app_id (marker={tm_aid_str!r}, claim={cl_aid_str!r})."
                        )
                    ledger_claimed_rec_dt = _parse_strict_iso_utc(cl_utc, f"{aid}.claimed_utc")
                    if cl_claimed_rec_dt is None or cl_claimed_rec_dt != ledger_claimed_rec_dt:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} durable claim claimed_utc contradicts ledger claimed_utc ({cl_utc})."
                        )
                    tm_alloc_rec_dt = _parse_strict_iso_utc(tm["alloc_start_utc"], f"{aid}.tm.alloc_start_utc")
                    tm_end_rec_dt = _parse_strict_iso_utc(tm["terminal_utc"], f"{aid}.tm.terminal_utc")
                    ver_post_rec_dt = _parse_strict_iso_utc(
                        rec["billing_verified_post_queried_utc"], f"{aid}.billing_verified_post_queried_utc"
                    )
                    earliest_dur_start_dt = min(ledger_claimed_rec_dt, cl_claimed_rec_dt, tm_alloc_rec_dt, tm_end_rec_dt)
                    latest_dur_end_dt = max(tm_end_rec_dt, ledger_claimed_rec_dt, cl_claimed_rec_dt)
                    dur_closed_hr_dt = latest_dur_end_dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
                    if ver_post_rec_dt < dur_closed_hr_dt:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} billing_verified_post_queried_utc "
                            f"({rec['billing_verified_post_queried_utc']}) precedes closed UTC hour of durable "
                            f"window end ({latest_dur_end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})."
                        )
                    if win_end_dt is None or latest_dur_end_dt > win_end_dt:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} durable window end "
                            f"({latest_dur_end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) exceeds recorded "
                            f"billing_window_end_utc ({win_end_raw})."
                        )
                    if win_start_dt is None or earliest_dur_start_dt < win_start_dt:
                        raise RuntimeError(
                            f"LEDGER CORRUPT: verified attempt {aid!r} durable earliest start "
                            f"({earliest_dur_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) precedes recorded "
                            f"billing_window_start_utc ({win_start_raw})."
                        )

    if guard_root is not None:
        artifacts = _list_guard_artifacts(guard_root)
        for sub, names in artifacts.items():
            for fname in names:
                a_id = _artifact_attempt_id(sub, fname)
                if a_id is None or a_id not in attempts:
                    raise RuntimeError(
                        f"LEDGER CORRUPT: orphaned guard artifact {sub}/{fname} has no matching attempt in ledger."
                    )
    return ledger


def _load_validated_ledger(
    ledger_path: pathlib.Path, *, guard_root: Optional[pathlib.Path] = None
) -> Dict[str, Any]:
    if not ledger_path.is_file():
        orphan_note = ""
        if guard_root is not None:
            orphans = _list_guard_artifacts(guard_root)
            if orphans:
                orphan_note = f" (pre-existing guard artifacts present: {orphans})"
        raise RuntimeError(
            f"LEDGER MISSING: required spend ledger does not exist at {ledger_path}{orphan_note}; "
            f"refusing implicit reset to zero. Bootstrap explicitly once on a clean guard directory."
        )
    raw = ledger_path.read_text(encoding="utf-8")
    try:
        ledger = loads_json_durable(raw)
    except Exception as exc:
        raise RuntimeError(f"LEDGER CORRUPT at {ledger_path}: invalid or duplicate-key JSON ({exc}).") from exc
    return _validate_ledger_dict(ledger, guard_root=guard_root, ledger_label=str(ledger_path))


def platform_timeout_seconds_for_mode(mode: str) -> int:
    if mode == "path_d_pilot":
        return HARD_MAX_PATH_D_ALLOC_MIN * 60
    if mode == "path_e_pilot":
        return HARD_MAX_PATH_E_ALLOC_MIN * 60
    if mode == "path_e_resume":
        return HARD_MAX_PATH_E_RESUME_ALLOC_MIN * 60
    if mode == "preflight":
        return HARD_MAX_PREFLIGHT_ALLOC_MIN * 60
    raise ValueError(f"Unsupported billable mode {mode!r}.")


def compute_authoritative_exposure_exact(
    mode: str, observed_all_in_rate_usd_hr: Optional[Union[str, Decimal, int, float]] = None
) -> Tuple[int, Decimal, Decimal, Decimal]:
    """
    Exact arbitrary-precision Decimal exposure calculation (fixes S2-R9 P0-2):
    returns `(platform_timeout_s, eff_rate_dec, exact_unrounded_quote_dec, ceil_4dp_quote_dec)`.
    """
    timeout_s = platform_timeout_seconds_for_mode(mode)
    eff_rate_dec = Decimal(str(AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR))
    if observed_all_in_rate_usd_hr is not None:
        obs_dec = _to_exact_decimal(
            observed_all_in_rate_usd_hr, "observed_all_in_rate_usd_hr", strict_positive=True
        )
        if obs_dec > eff_rate_dec:
            eff_rate_dec = obs_dec
    _, exact_quote_dec, ceil_quote_dec = _compute_exact_quote(timeout_s, eff_rate_dec)
    return timeout_s, eff_rate_dec, exact_quote_dec, ceil_quote_dec


def compute_authoritative_exposure_usd(
    mode: str, observed_all_in_rate_usd_hr: Optional[Union[str, Decimal, int, float]] = None
) -> Tuple[int, float, float]:
    """
    Authoritatively derive `(platform_timeout_s, effective_rate_usd_hr, projected_max_usd)` using exact
    `Decimal` arithmetic with upward 4dp ceiling (NEVER rounds down — fixes S2-R8/S2-R9 P0-2).
    """
    timeout_s, eff_rate_dec, _, ceil_quote_dec = compute_authoritative_exposure_exact(
        mode, observed_all_in_rate_usd_hr
    )
    return timeout_s, float(eff_rate_dec), float(ceil_quote_dec)


def validate_launch_limits(
    *,
    mode: str,
    max_allocation_minutes: Any,
    max_budget_usd: Any,
    num_workers: Any,
    regime: str,
    amendment_id: str,
) -> Tuple[int, float]:
    """Fail-closed validation of positive finite launch limits and fixed Path D / Path E production parameters."""
    if mode not in BILLABLE_MODES:
        raise ValueError(
            f"Unsupported billable mode {mode!r}; expected 'preflight', 'path_d_pilot', or 'path_e_pilot'."
        )
    max_allowed_min = (
        HARD_MAX_PREFLIGHT_ALLOC_MIN
        if mode == "preflight"
        else (
            HARD_MAX_PATH_E_ALLOC_MIN
            if mode == "path_e_pilot"
            else (HARD_MAX_PATH_E_RESUME_ALLOC_MIN if mode == "path_e_resume" else HARD_MAX_PATH_D_ALLOC_MIN)
        )
    )
    if type(max_allocation_minutes) is not int or max_allocation_minutes < 1:
        raise ValueError(f"max_allocation_minutes must be positive strict int >= 1, got {max_allocation_minutes!r}.")
    if max_allocation_minutes > max_allowed_min:
        raise ValueError(
            f"max_allocation_minutes={max_allocation_minutes} exceeds immutable ceiling {max_allowed_min} for mode={mode!r}."
        )
    if type(max_budget_usd) is bool or not isinstance(max_budget_usd, (int, float)):
        raise ValueError(f"max_budget_usd must be finite positive number, got {max_budget_usd!r}.")
    bud = float(max_budget_usd)
    if not math.isfinite(bud) or bud <= 0.0:
        raise ValueError(f"max_budget_usd must be strictly positive finite number, got {max_budget_usd!r}.")
    max_bud_for_mode = _max_budget_for_mode(mode)
    if bud > max_bud_for_mode:
        raise ValueError(
            f"max_budget_usd=${bud:.2f} exceeds immutable cumulative ceiling ${max_bud_for_mode:.2f}."
        )
    if mode == "path_d_pilot":
        if type(num_workers) is not int or num_workers != REQUIRED_PATH_D_WORKERS:
            raise ValueError(f"Path D requires num_workers={REQUIRED_PATH_D_WORKERS}, got {num_workers!r}.")
        if regime != REQUIRED_PATH_D_REGIME:
            raise ValueError(f"Path D requires regime={REQUIRED_PATH_D_REGIME!r}, got {regime!r}.")
        if amendment_id != REQUIRED_PATH_D_AMENDMENT_ID:
            raise ValueError(f"Path D requires amendment_id={REQUIRED_PATH_D_AMENDMENT_ID!r}, got {amendment_id!r}.")
    elif mode in ("path_e_pilot", "path_e_resume"):
        if type(num_workers) is not int or num_workers != REQUIRED_PATH_E_WORKERS:
            raise ValueError(f"Path E requires num_workers={REQUIRED_PATH_E_WORKERS}, got {num_workers!r}.")
        if regime != REQUIRED_PATH_E_REGIME:
            raise ValueError(f"Path E requires regime={REQUIRED_PATH_E_REGIME!r}, got {regime!r}.")
        if amendment_id != REQUIRED_PATH_E_AMENDMENT_ID:
            raise ValueError(f"Path E requires amendment_id={REQUIRED_PATH_E_AMENDMENT_ID!r}, got {amendment_id!r}.")
    return max_allocation_minutes, bud


def _check_account_admission_invariants(
    attempts: Mapping[str, Any],
    *,
    target_attempt_id: str,
    target_exposure_dec: Union[Decimal, Fraction],
    ceiling_dec: Union[Decimal, Fraction],
) -> Decimal:
    """
    Shared account-wide admission invariant enforced on BOTH `reserve` AND `claim` / pre-dispatch check
    (fixes S2-R16 P0-2 & S2-R18 P0-1/P1):
      - Counts every OTHER attempt (`aid != target_attempt_id`) exactly once in exact `Fraction` arithmetic;
      - Refuses admission/claim if ANY other attempt holds a blocking compute status OR a blocking
        `billing_status` HOLD (e.g. an intervening late-evidence hard policy/budget HOLD on a prior run!);
      - Refuses admission/claim if `other_committed + target_exposure > ceiling`.
    Returns exact `other_committed_dec`.
    """
    committed_frac = Fraction(0)
    blocking_attempts: list[str] = []
    for aid, rec in attempts.items():
        if aid == target_attempt_id:
            continue
        st = str(rec["status"])
        bst = str(rec.get("billing_status") or "")
        p_frac = _to_exact_fraction(rec["projected_max_usd"], f"{aid}.projected_max_usd", strict_positive=True)
        r_usd = rec.get("reconciled_cost_usd")
        r_exact = rec.get("reconciled_cost_usd_exact")
        if r_usd is not None:
            r_frac = _to_exact_fraction(r_usd, f"{aid}.reconciled_cost_usd")
            if r_exact is not None:
                r_frac = max(r_frac, _to_exact_fraction(r_exact, f"{aid}.reconciled_cost_usd_exact"))
        else:
            r_frac = None
        if st in BLOCKING_LEDGER_STATUSES:
            blocking_attempts.append(f"{aid}({st})")
            committed_frac += max(p_frac, r_frac) if r_frac is not None else p_frac
        elif bst in BLOCKING_BILLING_STATUSES:
            blocking_attempts.append(f"{aid}(billing:{bst})")
            committed_frac += max(p_frac, r_frac) if r_frac is not None else p_frac
        else:
            committed_frac += r_frac if r_frac is not None else Fraction(0)

    target_frac = target_exposure_dec if isinstance(target_exposure_dec, Fraction) else Fraction(target_exposure_dec)
    ceil_frac = ceiling_dec if isinstance(ceiling_dec, Fraction) else Fraction(ceiling_dec)
    if blocking_attempts:
        raise RuntimeError(
            f"BILLING GUARD REFUSED: unresolved/active attempt(s) or billing HOLD(s) present: {blocking_attempts}. "
            f"Confirm remote container termination and resolve all billing HOLDs before authorizing another GPU launch."
        )
    if committed_frac + target_frac > ceil_frac:
        committed_str = _exact_fraction_to_decimal_str(committed_frac)
        target_str = _exact_fraction_to_decimal_str(target_frac)
        total_str = _exact_fraction_to_decimal_str(committed_frac + target_frac)
        ceil_str = _exact_fraction_to_decimal_str(ceil_frac)
        raise RuntimeError(
            f"BILLING GUARD REFUSED: cumulative spend committed=${committed_str} + "
            f"projected_platform_max=${target_str} = ${total_str} "
            f"> cumulative ceiling ${ceil_str}."
        )
    return _exact_fraction_to_decimal(committed_frac)


def _check_snapshot_credit_headroom(
    attempts: Mapping[str, Any],
    *,
    target_attempt_id: str,
    target_exposure_frac: Fraction,
    remaining_free_credit_frac: Fraction,
    snapshot_dt: datetime.datetime,
    snapshot_cycle_month: str,
    context_label: str = "BILLING GUARD REFUSED",
) -> Fraction:
    """
    Conservatively debit ANY other non-zero-dispatch attempt whose spend is NOT proven already posted
    before `snapshot_dt` against `remaining_free_credit_frac` (fixes S2-R20 P0-1):
      - An attempt is proven already reflected in `snapshot_dt` ONLY when it is finalized
        (`completed_ok` / `failed_verified_stopped`), authority-verified
        (`billing_status == "verified_zero_billed_attributed_credit_only"` and `billing_authority_verified is True`),
        AND ALL of its activity/verification timestamps (`reserved_utc`, `claimed_utc`, `reconciled_utc`,
        `billing_verified_post_queried_utc`) are strictly BEFORE `snapshot_dt`!
      - Any other non-`aborted_before_dispatch` attempt in the same billing cycle (or with timestamps
        `>= snapshot_dt`) has its conservative full exposure `max(projected_max_usd, reconciled_cost_usd)`
        debited from `remaining_free_credit_frac` before comparing `target_exposure_frac`!
    Returns `effective_remaining_free_credit_frac`.
    """
    unreflected_frac = Fraction(0)
    unreflected_ids: list[str] = []
    for aid, rec in attempts.items():
        if aid == target_attempt_id:
            continue
        st = str(rec.get("status") or "")
        if st == "aborted_before_dispatch":
            continue
        bst = str(rec.get("billing_status") or "")
        p_frac = _to_exact_fraction(rec["projected_max_usd"], f"{aid}.projected_max_usd", strict_positive=True)
        r_usd = rec.get("reconciled_cost_usd")
        r_ex = rec.get("reconciled_cost_usd_exact")
        r_frac = Fraction(0)
        if r_usd is not None:
            r_frac = _to_exact_fraction(r_usd, f"{aid}.reconciled_cost_usd")
            if r_ex is not None:
                r_frac = max(r_frac, _to_exact_fraction(r_ex, f"{aid}.reconciled_cost_usd_exact"))
        row_exposure = max(p_frac, r_frac)

        # Check whether attempt timestamps place it in an earlier billing cycle than snapshot_cycle_month
        ts_dts: list[datetime.datetime] = []
        for ts_key in (
            "reserved_utc",
            "claimed_utc",
            "reconciled_utc",
            "billing_window_end_utc",
            "billing_verified_post_queried_utc",
        ):
            raw_ts = rec.get(ts_key)
            if raw_ts is not None and _is_valid_iso_utc(raw_ts):
                ts_dts.append(_parse_strict_iso_utc(raw_ts, f"{aid}.{ts_key}"))
        rec_cycles = {dt.strftime("%Y-%m") for dt in ts_dts}
        if rec.get("billing_pre_cycle_month"):
            rec_cycles.add(str(rec["billing_pre_cycle_month"]))
        if rec_cycles and snapshot_cycle_month not in rec_cycles and max(rec_cycles) < snapshot_cycle_month:
            continue

        is_verified_before_snapshot = (
            st in ("completed_ok", "failed_verified_stopped")
            and bst == "verified_zero_billed_attributed_credit_only"
            and rec.get("billing_authority_verified") is True
            and _is_valid_iso_utc(rec.get("billing_verified_post_queried_utc"))
            and bool(ts_dts)
            and all(dt < snapshot_dt for dt in ts_dts)
        )
        if not is_verified_before_snapshot:
            unreflected_frac += row_exposure
            unreflected_ids.append(f"{aid}(${_exact_fraction_to_decimal_str(row_exposure)})")
        else:
            # Even after verified clearance, continue debiting any unresolved allocation exposure
            # not yet covered by posted attributed charges against new credit snapshots (fixes S2-R27 P0-1)!
            unres_raw = rec.get("billing_unresolved_allocation_exposure_exact")
            if unres_raw is None:
                unreflected_frac += row_exposure
                unreflected_ids.append(f"{aid}:missing_unresolved(${_exact_fraction_to_decimal_str(row_exposure)})")
            else:
                unres_fr = _to_exact_fraction(unres_raw, f"{aid}.billing_unresolved_allocation_exposure_exact")
                if unres_fr > 0:
                    unreflected_frac += unres_fr
                    unreflected_ids.append(f"{aid}:unresolved(${_exact_fraction_to_decimal_str(unres_fr)})")

    eff_remaining = remaining_free_credit_frac - unreflected_frac
    if target_exposure_frac > eff_remaining:
        raise RuntimeError(
            f"{context_label}: platform-timeout quote=${_exact_fraction_to_decimal_str(target_exposure_frac)} > "
            f"effective remaining free credit=${_exact_fraction_to_decimal_str(eff_remaining)} "
            f"(snapshot_remaining=${_exact_fraction_to_decimal_str(remaining_free_credit_frac)} minus "
            f"intervening/unreflected ledger exposure=${_exact_fraction_to_decimal_str(unreflected_frac)} "
            f"from {unreflected_ids}); re-query live billing summary."
        )
    return eff_remaining


def reserve_path_d_spend_slot(
    *,
    ledger_path: pathlib.Path,
    attempt_id: str,
    projected_max_usd: Union[float, Decimal, str],
    remaining_free_credit_usd: Union[float, Decimal, str],
    guard_root: Optional[pathlib.Path] = None,
    mode: str = "path_d_pilot",
    caller_budget_cap_usd: Union[float, Decimal, str] = HARD_MAX_PATH_D_BUDGET_USD,
    cumulative_ceiling_usd: Union[float, Decimal, str] = HARD_MAX_PATH_D_BUDGET_USD,
    single_run_ceiling_usd: Union[float, Decimal, str] = HARD_MAX_SINGLE_RUN_USD,
    platform_timeout_s: Optional[int] = None,
    effective_rate_usd_hr: Union[float, Decimal, str] = AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR,
    ticket_token: str = "",
    authority_code_sha256: str = "",
    billing_pre_queried_utc: Optional[str] = None,
    billing_pre_cycle_month: Optional[str] = None,
    billing_pre_ledger_state_sha256: Optional[str] = None,
    billing_pre_raw_summary: Optional[Mapping[str, Any]] = None,
    billing_pre_rates: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime.datetime] = None,
    max_pre_snapshot_age_s: int = MAX_PRE_BILLING_SNAPSHOT_AGE_SECONDS,
    require_explicit_pre_snapshot: bool = False,
) -> Dict[str, Any]:
    """
    Atomically reserve a single-use spend slot (`status="reserved"`) in an explicitly bootstrapped,
    validated, file-locked durable cumulative ledger (`fcntl.flock`) using exact rational comparisons,
    pre-run billing snapshot cycle/freshness/expiry binding, committed raw pre-snapshot validation,
    ledger-revision binding, and conservative intervening-credit debit (fixes S2-R19..S2-R21).
    """
    if mode not in BILLABLE_MODES:
        raise ValueError(f"Unsupported billable mode {mode!r}.")
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Invalid attempt_id: {attempt_id!r}")
    auth_sha = _require_sha256_hex(authority_code_sha256, "authority_code_sha256")
    proj_dec = _to_exact_decimal(projected_max_usd, "projected_max_usd", strict_positive=True)
    rem_free_dec = _to_exact_decimal(remaining_free_credit_usd, "remaining_free_credit_usd")
    exp_timeout_s = platform_timeout_seconds_for_mode(mode)
    if platform_timeout_s is not None:
        if type(platform_timeout_s) is not int or platform_timeout_s != exp_timeout_s:
            raise ValueError(
                f"platform_timeout_s={platform_timeout_s!r} does not match authoritative {exp_timeout_s}s for mode={mode!r}."
            )
    eff_timeout_s = exp_timeout_s
    now_dt = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=datetime.timezone.utc)
    now_dt = now_dt.astimezone(datetime.timezone.utc)

    explicit_pre_snap = (
        (billing_pre_queried_utc is not None)
        or (billing_pre_cycle_month is not None)
        or (billing_pre_ledger_state_sha256 is not None)
        or (billing_pre_raw_summary is not None)
    )
    if require_explicit_pre_snapshot and (
        not billing_pre_queried_utc
        or not billing_pre_cycle_month
        or not billing_pre_ledger_state_sha256
        or not isinstance(billing_pre_raw_summary, Mapping)
        or not isinstance(billing_pre_rates, Mapping)
    ):
        raise RuntimeError(
            "BILLING GUARD REFUSED: reserve requires explicit billing_pre_queried_utc, "
            "billing_pre_cycle_month, billing_pre_ledger_state_sha256, billing_pre_raw_summary, and billing_pre_rates."
        )
    if billing_pre_ledger_state_sha256 is not None:
        _require_sha256_hex(billing_pre_ledger_state_sha256, "billing_pre_ledger_state_sha256")
    eff_pre_q = billing_pre_queried_utc if billing_pre_queried_utc is not None else now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_pre_cm = billing_pre_cycle_month if billing_pre_cycle_month is not None else now_dt.strftime("%Y-%m")
    snap_dt, snap_deadline_dt, snap_deadline_ep = _validate_pre_billing_snapshot_window(
        pre_queried_utc=eff_pre_q,
        pre_cycle_month=eff_pre_cm,
        platform_timeout_s=eff_timeout_s,
        now_dt=now_dt,
        max_age_s=max_pre_snapshot_age_s,
        context_label="BILLING GUARD REFUSED",
    )

    committed_raw_sum: Optional[Dict[str, Any]] = None
    committed_raw_rates: Optional[Dict[str, Any]] = None
    committed_raw_sum_sha: Optional[str] = None
    mode_overage_fr = _authorized_overage_for_mode_frac(mode)
    mode_max_bud_dec = Decimal(str(_max_budget_for_mode(mode)))
    rate_in_dec = _to_exact_decimal(effective_rate_usd_hr, "effective_rate_usd_hr", strict_positive=True)
    if billing_pre_raw_summary is not None or billing_pre_rates is not None:
        if not isinstance(billing_pre_raw_summary, Mapping) or not isinstance(billing_pre_rates, Mapping):
            raise RuntimeError("BILLING GUARD REFUSED: billing_pre_raw_summary and billing_pre_rates must both be mappings.")
        committed_raw_sum = copy.deepcopy(dict(billing_pre_raw_summary))
        committed_raw_rates = copy.deepcopy(dict(billing_pre_rates))
        parsed_pre_auth = parse_and_validate_modal_billing(
            committed_raw_sum,
            committed_raw_rates,
            platform_timeout_s=eff_timeout_s,
            now_utc=snap_dt,
            enforce_free_credit_policy=True,
            authorized_overage_usd=_exact_fraction_to_decimal_str(mode_overage_fr),
        )
        parsed_rem_fr = _to_exact_fraction(
            parsed_pre_auth["remaining_free_credit_exact"], "parsed_pre_auth.remaining_free_credit_exact"
        )
        if Fraction(rem_free_dec) > parsed_rem_fr + mode_overage_fr:
            raise RuntimeError(
                f"BILLING GUARD REFUSED: caller remaining_free_credit=${rem_free_dec} exceeds "
                f"authority-parsed raw pre-snapshot headroom ${parsed_pre_auth['remaining_free_credit_exact']}."
            )
        parsed_rate_dec = _to_exact_decimal(
            parsed_pre_auth["rates_usd_per_hr"]["container_all_in_exact"], "parsed_pre_auth.rate", strict_positive=True
        )
        if parsed_rate_dec > rate_in_dec:
            rate_in_dec = parsed_rate_dec
        committed_raw_sum_sha = _canonical_json_sha256(committed_raw_sum)

    min_rate_dec = Decimal(str(AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR))
    eff_rate_dec = max(min_rate_dec, rate_in_dec)
    unrounded_quote_frac, unrounded_quote_dec, ceil_quote_dec = _compute_exact_quote(eff_timeout_s, eff_rate_dec)
    eff_proj_dec = max(_ceil_usd4(proj_dec), ceil_quote_dec)
    eff_single_dec = min(
        _to_exact_decimal(single_run_ceiling_usd, "single_run_ceiling_usd", strict_positive=True),
        Decimal(str(HARD_MAX_SINGLE_RUN_USD)),
    )
    eff_single_frac = Fraction(eff_single_dec)
    if (
        unrounded_quote_frac > eff_single_frac
        or eff_proj_dec > eff_single_dec
        or unrounded_quote_dec > eff_single_dec
    ):
        raise RuntimeError(
            f"BILLING GUARD REFUSED: platform-timeout quote (exact=${unrounded_quote_dec}, ceil=${eff_proj_dec}) > "
            f"single-run dollar ceiling ${eff_single_dec}."
        )
    eff_ceiling_dec = min(
        _to_exact_decimal(caller_budget_cap_usd, "caller_budget_cap_usd", strict_positive=True),
        _to_exact_decimal(cumulative_ceiling_usd, "cumulative_ceiling_usd", strict_positive=True),
        mode_max_bud_dec,
    )
    rem_free_frac = Fraction(rem_free_dec) + mode_overage_fr
    target_exp_frac = max(Fraction(eff_proj_dec), unrounded_quote_frac)
    if (
        unrounded_quote_frac > rem_free_frac
        or Fraction(eff_proj_dec) > rem_free_frac
        or Fraction(unrounded_quote_dec) > rem_free_frac
    ):
        raise RuntimeError(
            f"BILLING GUARD REFUSED: platform-timeout quote=${eff_proj_dec} > "
            f"remaining_free_credit=${rem_free_dec}."
        )

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            ledger = _load_validated_ledger(ledger_path, guard_root=guard_root)
            attempts: Dict[str, Any] = ledger["attempts"]
            if attempt_id in attempts:
                raise RuntimeError(f"Duplicate single-use attempt_id {attempt_id!r} refused.")
            # Re-sample authority clock under the exclusive lock AFTER ledger validation so
            # pre-snapshot freshness, month-end cutoff, and reserved_utc reflect the post-load clock (S2-R26 P0-2)!
            if now_utc is None:
                now_dt = datetime.datetime.now(datetime.timezone.utc)
                eff_pre_q = billing_pre_queried_utc if billing_pre_queried_utc is not None else now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                eff_pre_cm = billing_pre_cycle_month if billing_pre_cycle_month is not None else now_dt.strftime("%Y-%m")
                snap_dt, snap_deadline_dt, snap_deadline_ep = _validate_pre_billing_snapshot_window(
                    pre_queried_utc=eff_pre_q,
                    pre_cycle_month=eff_pre_cm,
                    platform_timeout_s=eff_timeout_s,
                    now_dt=now_dt,
                    max_age_s=max_pre_snapshot_age_s,
                    context_label="BILLING GUARD REFUSED",
                )

            committed_dec = _check_account_admission_invariants(
                attempts,
                target_attempt_id=attempt_id,
                target_exposure_dec=target_exp_frac,
                ceiling_dec=eff_ceiling_dec,
            )
            current_ledger_sha = compute_ledger_state_sha256(ledger)
            if billing_pre_ledger_state_sha256 is not None and current_ledger_sha != billing_pre_ledger_state_sha256:
                raise RuntimeError(
                    f"BILLING GUARD REFUSED: spend ledger revision changed since pre-run billing snapshot "
                    f"(expected {billing_pre_ledger_state_sha256}, current {current_ledger_sha}); "
                    f"re-query live billing summary before reserving."
                )
            bound_ledger_sha = (
                billing_pre_ledger_state_sha256 if billing_pre_ledger_state_sha256 is not None else current_ledger_sha
            )
            _check_snapshot_credit_headroom(
                attempts,
                target_attempt_id=attempt_id,
                target_exposure_frac=target_exp_frac,
                remaining_free_credit_frac=rem_free_frac,
                snapshot_dt=snap_dt,
                snapshot_cycle_month=eff_pre_cm,
                context_label="BILLING GUARD REFUSED",
            )

            entry: Dict[str, Any] = {
                "attempt_id": attempt_id,
                "mode": mode,
                "status": "reserved",
                "billing_status": "pending_run",
                "reserved_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "claimed_utc": None,
                "projected_max_usd": float(eff_proj_dec),
                "unrounded_quote_usd_exact": str(unrounded_quote_dec),
                "effective_rate_usd_hr": float(eff_rate_dec),
                "effective_rate_usd_hr_exact": str(eff_rate_dec),
                "caller_budget_cap_usd": float(eff_ceiling_dec),
                "caller_budget_cap_usd_exact": _exact_fraction_to_decimal_str(Fraction(eff_ceiling_dec)),
                "remaining_free_credit_usd_exact": _exact_fraction_to_decimal_str(Fraction(rem_free_dec)),
                "billing_pre_queried_utc": snap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "billing_pre_cycle_month": eff_pre_cm,
                "billing_pre_expires_utc": snap_deadline_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "billing_pre_expires_epoch": round(snap_deadline_ep, 3),
                "billing_pre_ledger_state_sha256": bound_ledger_sha,
                "billing_pre_snapshot_explicit": bool(explicit_pre_snap or require_explicit_pre_snapshot),
                "platform_timeout_s": eff_timeout_s,
                "ticket_token_sha16": ticket_token[:16] if ticket_token else "",
                "authority_code_sha256": auth_sha,
                "cumulative_committed_before_usd": _exact_fraction_to_decimal_str(Fraction(committed_dec)),
                "estimated_run_cost_usd": None,
                "reconciled_cost_usd": None,
                "invoice_verified": False,
                "reconciled_utc": None,
            }
            if committed_raw_sum is not None and committed_raw_rates is not None and committed_raw_sum_sha is not None:
                entry["billing_pre_raw_summary"] = committed_raw_sum
                entry["billing_pre_rates"] = committed_raw_rates
                entry["billing_pre_raw_summary_sha256"] = committed_raw_sum_sha
            candidate = copy.deepcopy(ledger)
            candidate["attempts"][attempt_id] = entry
            candidate["cumulative_committed_before_usd"] = float(_ceil_frac_usd4(Fraction(committed_dec)))
            candidate["cumulative_reserved_total_usd"] = float(
                _ceil_frac_usd4(Fraction(committed_dec) + Fraction(eff_proj_dec))
            )
            _validate_ledger_dict(candidate, guard_root=guard_root, ledger_label=str(ledger_path))
            _atomic_write_json(ledger_path, candidate)
            return _sanitize_durable_decimals_for_json(dict(entry))
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _compute_ledger_cumulative_committed_frac(
    ledger: Dict[str, Any], *, include_unclaimed_reserved: bool = True
) -> Fraction:
    total = Fraction(0)
    for aid, rec in ledger.get("attempts", {}).items():
        st = str(rec.get("status") or "")
        if not include_unclaimed_reserved and st == "reserved":
            continue
        p_frac = _to_exact_fraction(rec["projected_max_usd"], f"{aid}.projected_max_usd", strict_positive=True)
        r_usd = rec.get("reconciled_cost_usd")
        r_ex = rec.get("reconciled_cost_usd_exact")
        r_frac: Optional[Fraction] = None
        if r_usd is not None:
            r_frac = _to_exact_fraction(r_usd, f"{aid}.reconciled_cost_usd")
            if r_ex is not None:
                r_frac = max(r_frac, _to_exact_fraction(r_ex, f"{aid}.reconciled_cost_usd_exact"))
        if st in BLOCKING_LEDGER_STATUSES or str(rec.get("billing_status") or "") in BLOCKING_BILLING_STATUSES:
            total += max(p_frac, r_frac) if r_frac is not None else p_frac
        else:
            total += r_frac if r_frac is not None else Fraction(0)
    return total


def _compute_ledger_cumulative_committed_dec(ledger: Dict[str, Any]) -> Decimal:
    return _exact_fraction_to_decimal(_compute_ledger_cumulative_committed_frac(ledger))


def _apply_reconcile_locked(
    *,
    ledger_path: pathlib.Path,
    ledger: Dict[str, Any],
    attempt_id: str,
    status: str,
    req_cost: Union[float, int, Decimal, Fraction, str],
    note: str,
    estimated_run_cost_usd: Optional[Union[float, int, Decimal, Fraction, str]] = None,
    cost_basis: Optional[str] = None,
    guard_root: Optional[pathlib.Path] = None,
    ignore_ticket_attempt_id: Optional[str] = None,
    dispatch_confirmed_not_started: bool = False,
    billing_status: Optional[str] = None,
    billing_clearance_verified_by_authority: bool = False,
    billing_verified_post_queried_utc: Optional[str] = None,
    billing_attributed_app_id: Optional[str] = None,
    billing_posted_attributed_cost_exact: Optional[str] = None,
    billing_unresolved_allocation_exposure_exact: Optional[str] = None,
    clearance_refusal_reason: Optional[str] = None,
    adverse_discovered_billing_status: Optional[str] = None,
    caller_observed_cost_usd: Optional[Union[float, int, Decimal, Fraction, str]] = None,
    has_billing_evidence: bool = False,
    observed_window_start_utc: Optional[str] = None,
    observed_window_end_utc: Optional[str] = None,
    observed_post_commit_container_ns: Optional[int] = None,
    observed_container_min_cost_exact: Optional[str] = None,
    billing_settled_by_authority_code_sha256: Optional[str] = None,
    now_utc: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    if attempt_id not in ledger["attempts"]:
        raise RuntimeError(f"RECONCILE REFUSED: unknown attempt_id={attempt_id!r}.")
    if type(dispatch_confirmed_not_started) is not bool:
        raise ValueError(
            f"dispatch_confirmed_not_started must be strict bool, got {dispatch_confirmed_not_started!r}."
        )
    # Separate validation of caller disposition and ancillary metadata (`note`) from persisting
    # independently established adverse billing evidence (fixes S2-R23 P0-3 & S2-R25 P0-3)!
    invalid_note_type = note is not None and type(note) is not str
    safe_note: str = note if type(note) is str else ""
    unrecognized_caller_bst = billing_status is not None and (
        type(billing_status) is not str or billing_status not in ALL_KNOWN_BILLING_STATUSES
    )
    now_iso = (
        now_utc.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if now_utc is not None
        else _utc_now_iso()
    )
    req_cost_frac = _to_exact_fraction(req_cost, "req_cost")
    req_cost_str = _exact_fraction_to_decimal_str(req_cost_frac)
    candidate = copy.deepcopy(ledger)
    entry = candidate["attempts"][attempt_id]
    cur_status = str(entry["status"])
    cur_bst = str(entry.get("billing_status") or "pending_run")
    prior_cost_frac = _prior_exact_cost_frac(entry, attempt_id)
    prior_cost_str = _exact_fraction_to_decimal_str(prior_cost_frac)
    row_proj_max_frac = _to_exact_fraction(entry["projected_max_usd"], f"{attempt_id}.projected_max_usd")

    # Monotonic non-shrinking observed billing window bounds (fixes S2-R24 P0-2):
    # earliest observed start, latest observed end; replays can NEVER shrink a previously observed window!
    prior_win_start_raw = entry.get("billing_window_start_utc")
    prior_win_end_raw = entry.get("billing_window_end_utc")
    prior_win_start_dt = (
        _parse_strict_iso_utc(prior_win_start_raw, "entry.billing_window_start_utc")
        if _is_valid_iso_utc(prior_win_start_raw)
        else None
    )
    prior_win_end_dt = (
        _parse_strict_iso_utc(prior_win_end_raw, "entry.billing_window_end_utc")
        if _is_valid_iso_utc(prior_win_end_raw)
        else None
    )
    obs_win_start_dt = (
        _parse_strict_iso_utc(observed_window_start_utc, "observed_window_start_utc")
        if _is_valid_iso_utc(observed_window_start_utc)
        else None
    )
    obs_win_end_dt = (
        _parse_strict_iso_utc(observed_window_end_utc, "observed_window_end_utc")
        if _is_valid_iso_utc(observed_window_end_utc)
        else None
    )
    merged_win_start_dt = (
        min(dt for dt in (prior_win_start_dt, obs_win_start_dt) if dt is not None)
        if (prior_win_start_dt is not None or obs_win_start_dt is not None)
        else None
    )
    merged_win_end_dt = (
        max(dt for dt in (prior_win_end_dt, obs_win_end_dt) if dt is not None)
        if (prior_win_end_dt is not None or obs_win_end_dt is not None)
        else None
    )
    if merged_win_start_dt is not None and merged_win_end_dt is not None and merged_win_end_dt < merged_win_start_dt:
        merged_win_end_dt = merged_win_start_dt
    merged_win_start_iso = (
        merged_win_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if merged_win_start_dt is not None else None
    )
    merged_win_end_iso = (
        merged_win_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if merged_win_end_dt is not None else None
    )
    window_bounds_strictly_expanded = (
        (prior_win_start_dt is not None and merged_win_start_dt is not None and merged_win_start_dt < prior_win_start_dt)
        or (prior_win_end_dt is not None and merged_win_end_dt is not None and merged_win_end_dt > prior_win_end_dt)
    )
    window_bounds_changed = (
        (merged_win_start_iso is not None and merged_win_start_iso != prior_win_start_raw)
        or (merged_win_end_iso is not None and merged_win_end_iso != prior_win_end_raw)
    )

    def _apply_window_bounds_to_entry() -> None:
        if merged_win_start_iso is not None:
            entry["billing_window_start_utc"] = merged_win_start_iso
        if merged_win_end_iso is not None:
            entry["billing_window_end_utc"] = merged_win_end_iso

    # Monotonic non-shrinking persisted container-duration floor & exact post-commit ns (fixes S2-R29 P0-1):
    # once validated on an attempt, neither omitting nor lowering timing evidence on replay can shorten it!
    prior_pc_ns_raw = entry.get("billing_post_commit_container_ns")
    prior_pc_ns: Optional[int] = (
        prior_pc_ns_raw if (type(prior_pc_ns_raw) is int and prior_pc_ns_raw >= 0) else None
    )
    obs_pc_ns: Optional[int] = (
        observed_post_commit_container_ns
        if (type(observed_post_commit_container_ns) is int and observed_post_commit_container_ns >= 0)
        else None
    )
    merged_pc_ns: Optional[int] = (
        max(x for x in (prior_pc_ns, obs_pc_ns) if x is not None)
        if (prior_pc_ns is not None or obs_pc_ns is not None)
        else None
    )
    prior_cmin_raw = entry.get("billing_container_min_cost_usd_exact")
    prior_cmin_fr: Optional[Fraction] = None
    if prior_cmin_raw is not None:
        try:
            prior_cmin_fr = _to_exact_fraction(prior_cmin_raw, "entry.billing_container_min_cost_usd_exact")
        except Exception:
            prior_cmin_fr = None
    obs_cmin_fr: Optional[Fraction] = None
    if observed_container_min_cost_exact is not None:
        try:
            cand_obs_cmin = _to_exact_fraction(
                observed_container_min_cost_exact, "observed_container_min_cost_exact"
            )
            if cand_obs_cmin > Fraction(0):
                obs_cmin_fr = cand_obs_cmin
        except Exception:
            obs_cmin_fr = None
    merged_cmin_fr: Optional[Fraction] = (
        max(x for x in (prior_cmin_fr, obs_cmin_fr) if x is not None)
        if (prior_cmin_fr is not None or obs_cmin_fr is not None)
        else None
    )
    merged_cmin_str: Optional[str] = (
        _exact_fraction_to_decimal_str(merged_cmin_fr) if merged_cmin_fr is not None else None
    )
    container_floor_increased = (
        (merged_pc_ns is not None and (prior_pc_ns is None or merged_pc_ns > prior_pc_ns))
        or (merged_cmin_fr is not None and (prior_cmin_fr is None or merged_cmin_fr > prior_cmin_fr))
    )

    def _apply_container_floor_to_entry() -> None:
        if merged_pc_ns is not None:
            entry["billing_post_commit_container_ns"] = merged_pc_ns
        if merged_cmin_str is not None:
            entry["billing_container_min_cost_usd_exact"] = merged_cmin_str

    def _clear_stale_verified_metadata(*, record_invalidation_revision: bool = False) -> None:
        old_ver_pq = entry.get("billing_verified_post_queried_utc")
        if record_invalidation_revision and _is_valid_iso_utc(old_ver_pq):
            prev_min_pq = entry.get("billing_clearance_min_post_queried_utc")
            if _is_valid_iso_utc(prev_min_pq):
                if _parse_strict_iso_utc(old_ver_pq, "old_ver_pq") > _parse_strict_iso_utc(prev_min_pq, "prev_min_pq"):
                    entry["billing_clearance_min_post_queried_utc"] = old_ver_pq
            else:
                entry["billing_clearance_min_post_queried_utc"] = old_ver_pq
        entry["billing_authority_verified"] = False
        entry.pop("billing_verified_post_queried_utc", None)
        entry.pop("billing_verified_utc", None)

    def _record_required_verified_exposure(exp_frac: Fraction) -> None:
        prev_req = entry.get("billing_required_verified_exposure_exact")
        eff_req = exp_frac
        if prev_req is not None:
            try:
                eff_req = max(eff_req, _to_exact_fraction(prev_req, "prev_required_verified_exposure"))
            except Exception:
                pass
        entry["billing_required_verified_exposure_exact"] = _exact_fraction_to_decimal_str(eff_req)

    # Respect row-persisted tighter caller cap alongside ledger and global ceilings (fixes S2-R25 P1)!
    row_max_bud_val = _max_budget_for_mode(str(entry.get("mode") or "path_d_pilot"))
    ceiling_frac = min(
        _to_exact_fraction(
            ledger.get("cumulative_ceiling_usd", HARD_MAX_PATH_D_BUDGET_USD),
            "ledger.cumulative_ceiling_usd",
            strict_positive=True,
        ),
        _to_exact_fraction(row_max_bud_val, "HARD_MAX_BUDGET_USD", strict_positive=True),
        _to_exact_fraction(
            entry.get("caller_budget_cap_usd_exact", row_max_bud_val),
            "row.caller_budget_cap_usd_exact",
            strict_positive=True,
        ),
    )
    _severity_rank = {
        "verified_zero_billed_attributed_credit_only": 0,
        "hold_unposted_or_unattributable_post_run_billing": 1,
        "hold_unverifiable_post_run_billing": 2,
        "hold_cumulative_budget_ceiling_exceeded": 3,
        "hold_credit_only_policy_violation": 4,
    }
    attempted_unverified_clearance = (
        billing_status == "verified_zero_billed_attributed_credit_only"
        and (
            not billing_clearance_verified_by_authority
            or not _is_valid_iso_utc(billing_verified_post_queried_utc)
            or type(billing_attributed_app_id) is not str
            or not billing_attributed_app_id.strip()
        )
    )

    if cur_status in FINALIZED_TERMINAL_STATUSES:
        if cur_status == "aborted_before_dispatch":
            caller_obs_ab = (
                _to_exact_fraction(caller_observed_cost_usd, "caller_observed_cost_usd")
                if caller_observed_cost_usd is not None
                else req_cost_frac
            )
            if (
                status != "aborted_before_dispatch"
                or req_cost_frac != 0
                or caller_obs_ab != 0
                or dispatch_confirmed_not_started is not True
                or (billing_status is not None and billing_status != "not_applicable_zero_dispatch")
                or has_billing_evidence
            ):
                raise RuntimeError(
                    f"RECONCILE REFUSED: finalized aborted_before_dispatch attempt {attempt_id!r} "
                    f"is idempotent only at exact $0.00 with dispatch_confirmed_not_started=True, "
                    f"compatible billing_status, and no billing_evidence "
                    f"(got status={status!r}, cost=${req_cost_str}, billing_status={billing_status!r}, "
                    f"has_billing_evidence={has_billing_evidence!r}, "
                    f"dispatch_confirmed_not_started={dispatch_confirmed_not_started!r})."
                )
            return _sanitize_durable_decimals_for_json(dict(entry))
        # Keep finalized compute status strictly immutable, BUT merge any independently valid adverse
        # billing evidence (higher exact cost, expanded window, and/or stronger billing HOLD) BEFORE
        # rejecting a contradictory compute-status replay, unrecognized/invalid billing disposition,
        # lower replay cost, hard-hold clearance, or unverified clearance attempt (fixes S2-R17..S2-R24)!
        next_bst = cur_bst if billing_status is None else billing_status
        adverse_ev_bst: Optional[str] = (
            adverse_discovered_billing_status
            if (
                adverse_discovered_billing_status in BLOCKING_BILLING_STATUSES
                and adverse_discovered_billing_status != "pending_run"
            )
            else None
        )
        invalid_terminal_bst = unrecognized_caller_bst or (next_bst in ("pending_run", "not_applicable_zero_dispatch"))
        # Fold independently established adverse evidence BEFORE rejecting invalid/unrecognized caller
        # disposition (fixes S2-R21 P0-4 & S2-R23 P0-3!).
        if adverse_ev_bst is not None and (
            invalid_terminal_bst or _severity_rank.get(adverse_ev_bst, 0) > _severity_rank.get(next_bst, 0)
        ):
            next_bst_for_merge = adverse_ev_bst
        else:
            next_bst_for_merge = cur_bst if invalid_terminal_bst else next_bst
        attempted_status_change = status != cur_status
        caller_obs_frac = (
            _to_exact_fraction(caller_observed_cost_usd, "caller_observed_cost_usd")
            if caller_observed_cost_usd is not None
            else req_cost_frac
        )
        posted_attr_fr_opt: Optional[Fraction] = None
        if billing_posted_attributed_cost_exact is not None:
            try:
                posted_attr_fr_opt = _to_exact_fraction(
                    billing_posted_attributed_cost_exact, "billing_posted_attributed_cost_exact"
                )
            except Exception:
                posted_attr_fr_opt = None
        unres_alloc_fr_opt: Optional[Fraction] = None
        if billing_unresolved_allocation_exposure_exact is not None:
            try:
                unres_alloc_fr_opt = _to_exact_fraction(
                    billing_unresolved_allocation_exposure_exact,
                    "billing_unresolved_allocation_exposure_exact",
                )
            except Exception:
                unres_alloc_fr_opt = None
        # Settling a temporary open-hour reservation hold (`hold_unposted_or_unattributable_post_run_billing`
        # conservatively held at `<= projected_max_usd` while the UTC hour was still open) down to the
        # authority-verified closed-hour provider invoice (`H100 + CPU + Memory`, zero unresolved allocation
        # exposure, never previously verified, no overspend or escalated fence) is permitted ONLY when
        # ALL preconditions hold simultaneously; already-verified rows, hard holds, unverified stops,
        # overspends, and under-reported caller costs remain strictly monotonic/rejected.
        is_verified_reservation_hold_settlement = (
            cur_status in ("completed_ok", "failed_verified_stopped")
            and not attempted_status_change
            and cur_bst in (
                "hold_unposted_or_unattributable_post_run_billing",
                "hold_unverifiable_post_run_billing",
            )
            and entry.get("billing_authority_verified") is not True
            and entry.get("billing_required_verified_exposure_exact") is None
            and prior_cost_frac <= row_proj_max_frac
            and billing_clearance_verified_by_authority is True
            and next_bst_for_merge == "verified_zero_billed_attributed_credit_only"
            and not invalid_terminal_bst
            and not invalid_note_type
            and posted_attr_fr_opt is not None
            and unres_alloc_fr_opt is not None
            and unres_alloc_fr_opt <= Fraction(1, 10)
            and req_cost_frac >= posted_attr_fr_opt + unres_alloc_fr_opt
            and caller_obs_frac >= posted_attr_fr_opt + unres_alloc_fr_opt
            and (merged_cmin_fr is None or req_cost_frac >= merged_cmin_fr)
            and (merged_cmin_fr is None or caller_obs_frac >= merged_cmin_fr)
        )
        if is_verified_reservation_hold_settlement:
            attempted_cost_decrease = False
            lower_req_str = _exact_fraction_to_decimal_str(min(req_cost_frac, caller_obs_frac))
            merged_cost_frac = max(
                req_cost_frac,
                posted_attr_fr_opt + unres_alloc_fr_opt,  # type: ignore[operator]
                (merged_cmin_fr if merged_cmin_fr is not None else Fraction(0)),
            )
            has_higher_cost = False
        else:
            attempted_cost_decrease = (req_cost_frac < prior_cost_frac) or (caller_obs_frac < prior_cost_frac)
            lower_req_str = _exact_fraction_to_decimal_str(min(req_cost_frac, caller_obs_frac))
            merged_cost_frac = max(
                prior_cost_frac,
                req_cost_frac,
                (merged_cmin_fr if merged_cmin_fr is not None else Fraction(0)),
            )
            has_higher_cost = merged_cost_frac > prior_cost_frac
        # Stale clearance invalidation (fixes S2-R24 P0-3): higher exposure or an expanded billing window
        # on an already-verified row CANNOT inherit stale billing_authority_verified=True / old timestamp!
        stale_clearance_invalidated = (
            cur_bst == "verified_zero_billed_attributed_credit_only"
            and (has_higher_cost or window_bounds_strictly_expanded or container_floor_increased)
            and not billing_clearance_verified_by_authority
        )
        attempted_hard_hold_clear = (not invalid_terminal_bst) and (
            (
                cur_bst == "hold_credit_only_policy_violation"
                and next_bst not in HARD_NON_CLEARABLE_BILLING_STATUSES
            )
            or (
                cur_bst == "hold_cumulative_budget_ceiling_exceeded"
                and next_bst not in HARD_NON_CLEARABLE_BILLING_STATUSES
            )
        )
        # Never allow transitioning to verified without authority verification (fixes S2-R20 P0-2 & S2-R24 P0-3)!
        # Allow evidence-free idempotent replay ONLY when exact exposure, window bounds, AND container floor are unchanged!
        is_already_verified_idempotent = (
            cur_bst == "verified_zero_billed_attributed_credit_only"
            and not has_higher_cost
            and not window_bounds_strictly_expanded
            and not container_floor_increased
            and not attempted_status_change
            and not attempted_cost_decrease
            and not invalid_terminal_bst
            and billing_status in (None, "verified_zero_billed_attributed_credit_only")
            and entry.get("billing_authority_verified") is True
            and _is_valid_iso_utc(entry.get("billing_verified_post_queried_utc"))
            and type(entry.get("billing_attributed_app_id")) is str
            and bool(entry.get("billing_attributed_app_id", "").strip())
            and (adverse_discovered_billing_status is None or adverse_discovered_billing_status == "verified_zero_billed_attributed_credit_only")
            and clearance_refusal_reason is None
        )
        effective_unverified_clearance = attempted_unverified_clearance and not is_already_verified_idempotent
        if cur_bst == "hold_credit_only_policy_violation" or next_bst_for_merge == "hold_credit_only_policy_violation":
            merged_bst = "hold_credit_only_policy_violation"
        elif cur_bst == "hold_cumulative_budget_ceiling_exceeded" or next_bst_for_merge == "hold_cumulative_budget_ceiling_exceeded":
            merged_bst = "hold_cumulative_budget_ceiling_exceeded"
        elif invalid_terminal_bst:
            merged_bst = (
                adverse_ev_bst
                if (adverse_ev_bst is not None and _severity_rank.get(adverse_ev_bst, 0) > _severity_rank.get(cur_bst, 0))
                else cur_bst
            )
        elif attempted_status_change or attempted_cost_decrease or effective_unverified_clearance:
            merged_bst = (
                next_bst_for_merge
                if _severity_rank.get(next_bst_for_merge, 0) > _severity_rank.get(cur_bst, 0)
                else cur_bst
            )
        else:
            merged_bst = next_bst_for_merge

        if stale_clearance_invalidated and merged_bst == "verified_zero_billed_attributed_credit_only":
            merged_bst = "hold_unverifiable_post_run_billing"

        has_stronger_hold = _severity_rank.get(merged_bst, 0) > _severity_rank.get(cur_bst, 0)
        any_rejection = (
            attempted_status_change
            or invalid_terminal_bst
            or attempted_cost_decrease
            or attempted_hard_hold_clear
            or effective_unverified_clearance
            or invalid_note_type
        )
        verified_accounting_changed = (
            not any_rejection
            and merged_bst == "verified_zero_billed_attributed_credit_only"
            and billing_clearance_verified_by_authority
            and (
                (
                    billing_posted_attributed_cost_exact is not None
                    and entry.get("billing_posted_attributed_cost_exact") != billing_posted_attributed_cost_exact
                )
                or (
                    billing_unresolved_allocation_exposure_exact is not None
                    and entry.get("billing_unresolved_allocation_exposure_exact")
                    != billing_unresolved_allocation_exposure_exact
                )
                or (
                    billing_verified_post_queried_utc is not None
                    and entry.get("billing_verified_post_queried_utc") != billing_verified_post_queried_utc
                )
                or (
                    billing_attributed_app_id is not None
                    and entry.get("billing_attributed_app_id") != billing_attributed_app_id
                )
            )
        )
        has_higher_unresolved_exposure = False
        if billing_unresolved_allocation_exposure_exact is not None:
            try:
                _new_unres_fr = _to_exact_fraction(billing_unresolved_allocation_exposure_exact, "new_unres")
                _cur_unres_raw = entry.get("billing_unresolved_allocation_exposure_exact")
                _cur_unres_fr = (
                    _to_exact_fraction(_cur_unres_raw, "cur_unres")
                    if _cur_unres_raw is not None
                    else Fraction(0)
                )
                has_higher_unresolved_exposure = _new_unres_fr > _cur_unres_fr
            except Exception:
                has_higher_unresolved_exposure = False
        needs_persist = (
            has_higher_cost
            or has_stronger_hold
            or stale_clearance_invalidated
            or window_bounds_changed
            or container_floor_increased
            or verified_accounting_changed
            or has_higher_unresolved_exposure
            or (not any_rejection and merged_bst != cur_bst)
        )
        if needs_persist:
            # Finalized compute `entry["status"]` stays strictly immutable (`cur_status`).
            entry["reconciled_cost_usd"] = float(_ceil_frac_usd4(merged_cost_frac))
            entry["reconciled_cost_usd_exact"] = _exact_fraction_to_decimal_str(merged_cost_frac)
            entry["billing_status"] = merged_bst
            _apply_window_bounds_to_entry()
            _apply_container_floor_to_entry()
            if merged_bst == "verified_zero_billed_attributed_credit_only" and billing_clearance_verified_by_authority:
                entry["billing_authority_verified"] = True
                entry["billing_verified_post_queried_utc"] = billing_verified_post_queried_utc
                entry["billing_attributed_app_id"] = billing_attributed_app_id
                entry["billing_verified_utc"] = now_iso
                if billing_posted_attributed_cost_exact is not None:
                    entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
                if billing_unresolved_allocation_exposure_exact is not None:
                    entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
                entry.pop("billing_required_verified_exposure_exact", None)
            elif merged_bst == "verified_zero_billed_attributed_credit_only" and has_higher_unresolved_exposure:
                if billing_posted_attributed_cost_exact is not None:
                    entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
                if billing_unresolved_allocation_exposure_exact is not None:
                    entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
            elif merged_bst != "verified_zero_billed_attributed_credit_only":
                _clear_stale_verified_metadata(record_invalidation_revision=stale_clearance_invalidated)
                if billing_posted_attributed_cost_exact is not None:
                    entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
                if billing_unresolved_allocation_exposure_exact is not None:
                    entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
                if (stale_clearance_invalidated and has_higher_cost) or (
                    has_higher_cost and not billing_clearance_verified_by_authority and merged_cost_frac > row_proj_max_frac
                ):
                    _record_required_verified_exposure(merged_cost_frac)
            if is_verified_reservation_hold_settlement:
                entry["estimated_run_cost_usd"] = float(_ceil_frac_usd4(merged_cost_frac))
                entry["cost_basis"] = cost_basis or "authority_verified_closed_hour_provider_billing"
                if (
                    billing_settled_by_authority_code_sha256 is not None
                    and billing_settled_by_authority_code_sha256 != entry.get("authority_code_sha256")
                ):
                    entry["billing_settled_by_authority_code_sha256"] = billing_settled_by_authority_code_sha256
            else:
                if estimated_run_cost_usd is not None:
                    prior_est_frac = _to_exact_fraction(entry.get("estimated_run_cost_usd") or 0.0, "prior_est")
                    req_est_frac = _to_exact_fraction(estimated_run_cost_usd, "estimated_run_cost_usd")
                    entry["estimated_run_cost_usd"] = float(_ceil_frac_usd4(max(prior_est_frac, req_est_frac)))
                if cost_basis is not None:
                    entry["cost_basis"] = cost_basis
            total_after_frac = _compute_ledger_cumulative_committed_frac(candidate, include_unclaimed_reserved=False)
            if total_after_frac > ceiling_frac and entry["billing_status"] != "hold_credit_only_policy_violation":
                entry["billing_status"] = "hold_cumulative_budget_ceiling_exceeded"
                _clear_stale_verified_metadata(record_invalidation_revision=True)
            entry["cumulative_committed_usd"] = float(_ceil_frac_usd4(total_after_frac))
            entry["cumulative_budget_exceeded"] = bool(total_after_frac > ceiling_frac)
            candidate["cumulative_committed_after_usd"] = float(_ceil_frac_usd4(total_after_frac))
            entry["reconciled_utc"] = now_iso
            if safe_note:
                entry["note"] = safe_note
            _validate_ledger_dict(
                candidate,
                guard_root=guard_root,
                ledger_label=str(ledger_path),
                ignore_ticket_attempt_id=ignore_ticket_attempt_id,
            )
            _atomic_write_json(ledger_path, candidate)

        def _raise_rejected(msg: str, *, use_value_error_if_no_persist: bool = False) -> None:
            if needs_persist:
                raise ReconcileRejectedAfterAdversePersistError(
                    msg, persisted_entry=_sanitize_durable_decimals_for_json(entry)
                )
            if use_value_error_if_no_persist:
                raise ValueError(msg)
            raise RuntimeError(msg)

        if invalid_note_type:
            _raise_rejected(
                f"Invalid reconciliation note (must be str, got {type(note).__name__}: {note!r}) "
                f"(any higher cost exposure / stronger billing HOLD was persisted).",
                use_value_error_if_no_persist=True,
            )

        if attempted_status_change:
            _raise_rejected(
                f"RECONCILE REFUSED: attempt_id={attempt_id!r} already finalized as "
                f"({cur_status}, ${prior_cost_str}); refusing compute-status replay ({status}, ${req_cost_str}) "
                f"(any higher cost exposure / stronger billing HOLD was persisted)."
            )
        if invalid_terminal_bst:
            if unrecognized_caller_bst:
                _raise_rejected(
                    f"Unsupported billing_status={billing_status!r} for terminal attempt {attempt_id!r} "
                    f"(any higher cost exposure / stronger billing HOLD was persisted).",
                    use_value_error_if_no_persist=True,
                )
            _raise_rejected(
                f"RECONCILE REFUSED: terminal attempt {attempt_id!r} cannot transition to billing_status={next_bst!r} "
                f"(any higher cost exposure / stronger billing HOLD was persisted)."
            )
        if attempted_cost_decrease:
            _raise_rejected(
                f"RECONCILE REFUSED: attempt_id={attempt_id!r} already finalized at exact ${prior_cost_str}; "
                f"refusing lower replay cost ${lower_req_str} (stronger adverse HOLD persisted if present)."
            )
        if attempted_hard_hold_clear:
            _raise_rejected(
                f"RECONCILE REFUSED: hard policy/budget hold {cur_bst!r} on {attempt_id!r} "
                f"cannot be cleared to {next_bst!r} (any higher cost exposure was persisted)."
            )
        if effective_unverified_clearance:
            _raise_rejected(
                f"RECONCILE REFUSED: cannot clear {attempt_id!r} to 'verified_zero_billed_attributed_credit_only' "
                f"without authority-verified attempt-bound and cycle-bound post-run billing evidence"
                + (f" ({clearance_refusal_reason})" if clearance_refusal_reason else "")
                + "."
            )
        return _sanitize_durable_decimals_for_json(dict(entry))

    if status == "aborted_before_dispatch":
        if invalid_note_type:
            raise ValueError(f"Invalid reconciliation note (must be str, got {type(note).__name__}: {note!r}).")
        if (
            cur_status != "reserved"
            or entry.get("claimed_utc") is not None
            or entry.get("reconciled_cost_usd") is not None
            or entry.get("estimated_run_cost_usd") is not None
            or entry.get("reconciled_utc") is not None
            or prior_cost_frac != 0
            or req_cost_frac != 0
            or dispatch_confirmed_not_started is not True
            or cur_bst in HARD_NON_CLEARABLE_BILLING_STATUSES
            or (billing_status is not None and billing_status != "not_applicable_zero_dispatch")
            or has_billing_evidence
        ):
            raise RuntimeError(
                f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} requires reserved unclaimed status "
                f"with no stored cost/reconciliation evidence, exact $0.00 cost, compatible billing_status, "
                f"no billing_evidence, and dispatch_confirmed_not_started=True "
                f"(got status={cur_status!r}, prior=${prior_cost_str}, cost=${req_cost_str}, "
                f"cur_billing_status={cur_bst!r}, req_billing_status={billing_status!r}, "
                f"has_billing_evidence={has_billing_evidence!r}, "
                f"dispatch_confirmed_not_started={dispatch_confirmed_not_started!r})."
            )
        entry["dispatch_confirmed_not_started"] = True
        eff_billing_status = "not_applicable_zero_dispatch"
        final_exact_frac = Fraction(0)
        final_cost = 0.0
    else:
        final_exact_frac = max(
            prior_cost_frac,
            req_cost_frac,
            (merged_cmin_fr if merged_cmin_fr is not None else Fraction(0)),
        )
        final_cost = float(_ceil_frac_usd4(final_exact_frac))

        def _persist_adverse_non_finalized_and_raise(reject_msg: str) -> None:
            has_adv_bst = (
                adverse_discovered_billing_status in BLOCKING_BILLING_STATUSES
                and adverse_discovered_billing_status != "pending_run"
            )
            has_adv_cost = final_exact_frac > prior_cost_frac and cur_status in (
                "claimed",
                "unverified_stop",
                "ambiguous_remote_disconnect",
            )
            has_adv_win = window_bounds_changed and cur_status in (
                "claimed",
                "unverified_stop",
                "ambiguous_remote_disconnect",
            )
            has_adv_floor = container_floor_increased and cur_status in (
                "claimed",
                "unverified_stop",
                "ambiguous_remote_disconnect",
            )
            if not (has_adv_bst or has_adv_cost or has_adv_win or has_adv_floor):
                return
            persist_bst_nf = (
                adverse_discovered_billing_status
                if has_adv_bst
                else (
                    cur_bst
                    if (cur_bst in BLOCKING_BILLING_STATUSES and cur_bst != "pending_run")
                    else "hold_unposted_or_unattributable_post_run_billing"
                )
            )
            if (
                cur_bst in HARD_NON_CLEARABLE_BILLING_STATUSES
                and _severity_rank.get(cur_bst, 0) >= _severity_rank.get(persist_bst_nf, 0)
            ):
                persist_bst_nf = cur_bst
            entry["status"] = status
            entry["billing_status"] = persist_bst_nf
            _clear_stale_verified_metadata()
            _apply_window_bounds_to_entry()
            _apply_container_floor_to_entry()
            if billing_posted_attributed_cost_exact is not None:
                entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
            if billing_unresolved_allocation_exposure_exact is not None:
                entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
            entry["reconciled_cost_usd"] = final_cost
            entry["reconciled_cost_usd_exact"] = _exact_fraction_to_decimal_str(final_exact_frac)
            if estimated_run_cost_usd is not None:
                entry["estimated_run_cost_usd"] = float(
                    _ceil_frac_usd4(_to_exact_fraction(estimated_run_cost_usd, "estimated_run_cost_usd"))
                )
            if cost_basis is not None:
                entry["cost_basis"] = cost_basis
            entry["invoice_verified"] = False
            entry["reconciled_utc"] = now_iso
            total_after_frac = _compute_ledger_cumulative_committed_frac(candidate, include_unclaimed_reserved=False)
            if total_after_frac > ceiling_frac and entry["billing_status"] != "hold_credit_only_policy_violation":
                entry["billing_status"] = "hold_cumulative_budget_ceiling_exceeded"
                _clear_stale_verified_metadata()
            entry["cumulative_committed_usd"] = float(_ceil_frac_usd4(total_after_frac))
            entry["cumulative_budget_exceeded"] = bool(total_after_frac > ceiling_frac)
            candidate["cumulative_committed_after_usd"] = float(_ceil_frac_usd4(total_after_frac))
            _validate_ledger_dict(
                candidate,
                guard_root=guard_root,
                ledger_label=str(ledger_path),
                ignore_ticket_attempt_id=ignore_ticket_attempt_id,
            )
            _atomic_write_json(ledger_path, candidate)
            raise ReconcileRejectedAfterAdversePersistError(
                reject_msg,
                persisted_entry=_sanitize_durable_decimals_for_json(entry),
            )

        if invalid_note_type:
            _persist_adverse_non_finalized_and_raise(
                f"Invalid reconciliation note (must be str, got {type(note).__name__}: {note!r}) "
                f"(independently established adverse billing evidence was persisted)."
            )
            raise ValueError(f"Invalid reconciliation note (must be str, got {type(note).__name__}: {note!r}).")

        if unrecognized_caller_bst:
            _persist_adverse_non_finalized_and_raise(
                f"Unsupported billing_status={billing_status!r} for status={status!r} "
                f"(independently established adverse billing evidence was persisted)."
            )
            raise ValueError(f"Unsupported billing_status={billing_status!r}.")

        if status in ("unverified_stop", "ambiguous_remote_disconnect"):
            eff_billing_status = (
                billing_status
                if (billing_status in BLOCKING_BILLING_STATUSES and billing_status != "pending_run")
                else "hold_unposted_or_unattributable_post_run_billing"
            )
        else:
            if billing_status is None:
                eff_billing_status = (
                    cur_bst
                    if cur_bst in HARD_NON_CLEARABLE_BILLING_STATUSES
                    else "hold_unposted_or_unattributable_post_run_billing"
                )
            elif billing_status in ("pending_run", "not_applicable_zero_dispatch"):
                _persist_adverse_non_finalized_and_raise(
                    f"RECONCILE REFUSED: invalid terminal billing_status={billing_status!r} for status={status!r} "
                    f"(discovered hold was persisted)."
                )
                raise ValueError(f"Invalid terminal billing_status={billing_status!r} for status={status!r}.")
            else:
                eff_billing_status = billing_status
        if (
            adverse_discovered_billing_status in BLOCKING_BILLING_STATUSES
            and _severity_rank.get(adverse_discovered_billing_status, 0) > _severity_rank.get(eff_billing_status, 0)
        ):
            eff_billing_status = adverse_discovered_billing_status

        if attempted_unverified_clearance and status not in ("unverified_stop", "ambiguous_remote_disconnect"):
            unver_msg = (
                f"RECONCILE REFUSED: cannot set {attempt_id!r} billing_status='verified_zero_billed_attributed_credit_only' "
                f"without authority-verified attempt-bound and cycle-bound post-run billing evidence"
                + (f" ({clearance_refusal_reason})" if clearance_refusal_reason else "")
                + "."
            )
            _persist_adverse_non_finalized_and_raise(unver_msg)
            raise RuntimeError(unver_msg)

        # Universal hard-hold monotonicity across ALL compute statuses (including recovery of
        # `unverified_stop` / `ambiguous_remote_disconnect`, fixes S2-R15/S2-R17 P0-3 & S2-R18 P0-2):
        # Retain the strongest established hard hold; NEVER clear a hard hold to a clearable status,
        # and persist+commit any higher cost exposure under the same lock before refusing an invalid clear!
        refuse_hard_clear_msg: Optional[str] = None
        if cur_bst == "hold_credit_only_policy_violation":
            if billing_status is not None and billing_status not in HARD_NON_CLEARABLE_BILLING_STATUSES:
                refuse_hard_clear_msg = (
                    f"RECONCILE REFUSED: hard credit-only policy hold {cur_bst!r} on {attempt_id!r} "
                    f"(prior status={cur_status!r}) cannot be cleared or downgraded to {billing_status!r}."
                )
            eff_billing_status = "hold_credit_only_policy_violation"
        elif cur_bst == "hold_cumulative_budget_ceiling_exceeded":
            if billing_status is not None and billing_status not in HARD_NON_CLEARABLE_BILLING_STATUSES:
                refuse_hard_clear_msg = (
                    f"RECONCILE REFUSED: hard budget ceiling hold {cur_bst!r} on {attempt_id!r} "
                    f"(prior status={cur_status!r}) cannot be cleared or downgraded to {billing_status!r}."
                )
            if eff_billing_status != "hold_credit_only_policy_violation":
                eff_billing_status = "hold_cumulative_budget_ceiling_exceeded"
        if refuse_hard_clear_msg is not None:
            if (
                final_exact_frac > prior_cost_frac
                or _severity_rank.get(eff_billing_status, 0) > _severity_rank.get(cur_bst, 0)
                or window_bounds_changed
                or container_floor_increased
            ):
                entry["reconciled_cost_usd"] = final_cost
                entry["reconciled_cost_usd_exact"] = _exact_fraction_to_decimal_str(final_exact_frac)
                entry["billing_status"] = eff_billing_status
                _clear_stale_verified_metadata()
                _apply_window_bounds_to_entry()
                _apply_container_floor_to_entry()
                total_after_frac = _compute_ledger_cumulative_committed_frac(candidate)
                entry["cumulative_committed_usd"] = float(_ceil_frac_usd4(total_after_frac))
                entry["cumulative_budget_exceeded"] = bool(total_after_frac > ceiling_frac)
                candidate["cumulative_committed_after_usd"] = float(_ceil_frac_usd4(total_after_frac))
                entry["reconciled_utc"] = now_iso
                _validate_ledger_dict(
                    candidate,
                    guard_root=guard_root,
                    ledger_label=str(ledger_path),
                    ignore_ticket_attempt_id=ignore_ticket_attempt_id,
                )
                _atomic_write_json(ledger_path, candidate)
                raise ReconcileRejectedAfterAdversePersistError(
                    refuse_hard_clear_msg, persisted_entry=_sanitize_durable_decimals_for_json(entry)
                )
            raise RuntimeError(refuse_hard_clear_msg)
    entry["status"] = status
    entry["billing_status"] = eff_billing_status
    if status != "aborted_before_dispatch":
        _apply_window_bounds_to_entry()
        _apply_container_floor_to_entry()
    if eff_billing_status == "verified_zero_billed_attributed_credit_only" and billing_clearance_verified_by_authority:
        entry["billing_authority_verified"] = True
        entry["billing_verified_post_queried_utc"] = billing_verified_post_queried_utc
        entry["billing_attributed_app_id"] = billing_attributed_app_id
        entry["billing_verified_utc"] = now_iso
        if billing_posted_attributed_cost_exact is not None:
            entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
        if billing_unresolved_allocation_exposure_exact is not None:
            entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
    elif eff_billing_status != "verified_zero_billed_attributed_credit_only":
        _clear_stale_verified_metadata()
        if billing_posted_attributed_cost_exact is not None:
            entry["billing_posted_attributed_cost_exact"] = billing_posted_attributed_cost_exact
        if billing_unresolved_allocation_exposure_exact is not None:
            entry["billing_unresolved_allocation_exposure_exact"] = billing_unresolved_allocation_exposure_exact
        if (
            status != "aborted_before_dispatch"
            and final_exact_frac > row_proj_max_frac
            and not billing_clearance_verified_by_authority
        ):
            _record_required_verified_exposure(final_exact_frac)
    entry["reconciled_cost_usd"] = final_cost
    entry["reconciled_cost_usd_exact"] = _exact_fraction_to_decimal_str(final_exact_frac)
    if estimated_run_cost_usd is not None:
        entry["estimated_run_cost_usd"] = (
            0.0
            if status == "aborted_before_dispatch"
            else float(_ceil_frac_usd4(_to_exact_fraction(estimated_run_cost_usd, "estimated_run_cost_usd")))
        )
    if cost_basis is not None:
        entry["cost_basis"] = cost_basis
    entry["invoice_verified"] = False
    entry["reconciled_utc"] = now_iso
    if safe_note:
        entry["note"] = safe_note
    total_after_frac = _compute_ledger_cumulative_committed_frac(candidate, include_unclaimed_reserved=False)
    if status != "aborted_before_dispatch" and total_after_frac > ceiling_frac:
        if entry["billing_status"] != "hold_credit_only_policy_violation":
            entry["billing_status"] = "hold_cumulative_budget_ceiling_exceeded"
            _clear_stale_verified_metadata(record_invalidation_revision=True)
    if eff_billing_status == "verified_zero_billed_attributed_credit_only" and billing_clearance_verified_by_authority and entry["billing_status"] == "verified_zero_billed_attributed_credit_only":
        entry.pop("billing_required_verified_exposure_exact", None)
    entry["cumulative_committed_usd"] = float(_ceil_frac_usd4(total_after_frac))
    entry["cumulative_budget_exceeded"] = bool(total_after_frac > ceiling_frac)
    candidate["cumulative_committed_after_usd"] = float(_ceil_frac_usd4(total_after_frac))
    _validate_ledger_dict(
        candidate,
        guard_root=guard_root,
        ledger_label=str(ledger_path),
        ignore_ticket_attempt_id=ignore_ticket_attempt_id,
    )
    _atomic_write_json(ledger_path, candidate)
    if invalid_note_type:
        raise ReconcileRejectedAfterAdversePersistError(
            f"Invalid reconciliation note (must be str, got {type(note).__name__}: {note!r}); "
            f"financial state transition was persisted.",
            persisted_entry=_sanitize_durable_decimals_for_json(entry),
        )
    return _sanitize_durable_decimals_for_json(dict(entry))


def reconcile_path_d_spend_slot(
    *,
    ledger_path: pathlib.Path,
    attempt_id: str,
    status: str,
    reconciled_cost_usd: Union[float, int, Decimal, str],
    note: str = "",
    dispatch_confirmed_not_started: bool = False,
    billing_status: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Atomically update a validated spend slot enforcing monotonic non-reducible settled costs,
    separate persisted billing disposition, and idempotent finalized terminal states.
    """
    valid_statuses = (
        "completed_ok",
        "failed_verified_stopped",
        "unverified_stop",
        "ambiguous_remote_disconnect",
        "aborted_before_dispatch",
    )
    if status not in valid_statuses:
        raise ValueError(f"Unsupported spend ledger terminal/reconciliation status: {status!r}")
    req_cost_dec = _to_exact_decimal(reconciled_cost_usd, "reconciled_cost_usd")
    if type(dispatch_confirmed_not_started) is not bool:
        raise ValueError(
            f"dispatch_confirmed_not_started must be strict bool, got {dispatch_confirmed_not_started!r}."
        )

    lock_path = ledger_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            ledger = _load_validated_ledger(ledger_path, guard_root=None)
            return _apply_reconcile_locked(
                ledger_path=ledger_path,
                ledger=ledger,
                attempt_id=attempt_id,
                status=status,
                req_cost=req_cost_dec,
                note=note,
                dispatch_confirmed_not_started=dispatch_confirmed_not_started,
                billing_status=billing_status,
            )
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _validate_owner_terminal_marker(
    tm: Any, *, attempt_id: str, expected_mode: str
) -> Tuple[bool, str, Fraction]:
    """
    Strictly validate a versioned owner terminal marker (`gateaudit_terminal_marker_v2`, fixes S2-R7..S2-R24).
    Validates ALL 16 mandatory keys including mandatory non-null calendar-valid `alloc_start_utc` and
    mandatory strict nonnegative integer `pre_commit_container_ns` cross-checked against exact
    `pre_commit_container_s`, exact mode binding, strict types, calendar-valid ISO UTC `terminal_utc`,
    and internal success consistency (`ok=True` MUST have `driver_rc==0`, `driver_timed_out=False`,
    `final_summary_present=True`, `fatal_error is None`, `teardown_error is None`)!
    """
    zero = Fraction(0)
    if not isinstance(tm, dict):
        return False, "terminal marker is not a JSON object", zero
    missing = [k for k in REQUIRED_TERMINAL_MARKER_KEYS if k not in tm]
    if missing:
        return False, f"terminal marker missing mandatory key(s): {missing}", zero
    if tm["version"] != TERMINAL_MARKER_VERSION:
        return False, f"terminal marker version={tm['version']!r} != {TERMINAL_MARKER_VERSION!r}", zero
    if type(tm["attempt_id"]) is not str or tm["attempt_id"] != attempt_id:
        return False, f"terminal marker attempt_id={tm['attempt_id']!r} != {attempt_id!r}", zero
    if type(tm["mode"]) is not str or tm["mode"] != expected_mode:
        return False, f"terminal marker mode={tm['mode']!r} != {expected_mode!r}", zero
    if not _is_valid_iso_utc(tm["terminal_utc"]):
        return False, f"terminal marker terminal_utc invalid: {tm['terminal_utc']!r}", zero
    if not _is_valid_iso_utc(tm["alloc_start_utc"]):
        return False, f"terminal marker alloc_start_utc missing/invalid: {tm['alloc_start_utc']!r}", zero
    tm_alloc_dt = _parse_strict_iso_utc(tm["alloc_start_utc"], "terminal.alloc_start_utc")
    tm_end_dt = _parse_strict_iso_utc(tm["terminal_utc"], "terminal.terminal_utc")
    if tm_alloc_dt > tm_end_dt + datetime.timedelta(seconds=60):
        return (
            False,
            f"terminal marker alloc_start_utc ({tm['alloc_start_utc']}) postdates terminal_utc ({tm['terminal_utc']})",
            zero,
        )
    if type(tm["owner_claimed"]) is not bool or tm["owner_claimed"] is not True:
        return False, f"terminal marker owner_claimed={tm['owner_claimed']!r} != True", zero
    if type(tm["ok"]) is not bool:
        return False, f"terminal marker ok has non-bool type {type(tm['ok']).__name__}", zero
    if type(tm["driver_rc"]) is not int:
        return False, f"terminal marker driver_rc has non-int type {type(tm['driver_rc']).__name__}", zero
    if type(tm["driver_timed_out"]) is not bool:
        return False, f"terminal marker driver_timed_out has non-bool type {type(tm['driver_timed_out']).__name__}", zero
    if type(tm["final_summary_present"]) is not bool:
        return False, f"terminal marker final_summary_present has non-bool type {type(tm['final_summary_present']).__name__}", zero
    if tm["fatal_error"] is not None and type(tm["fatal_error"]) is not str:
        return False, f"terminal marker fatal_error must be None or str, got {type(tm['fatal_error']).__name__}", zero
    dur = tm["pre_commit_container_s"]
    if type(dur) is bool or not isinstance(dur, (int, float, Decimal)):
        return False, f"terminal marker pre_commit_container_s invalid: {dur!r}", zero
    try:
        dur_s_fr = _to_exact_fraction(dur, "pre_commit_container_s")
    except Exception:
        return False, f"terminal marker pre_commit_container_s invalid: {dur!r}", zero
    raw_ns = tm["pre_commit_container_ns"]
    if type(raw_ns) is not int or raw_ns < 0:
        return (
            False,
            f"terminal marker pre_commit_container_ns must be strict nonnegative int, got {raw_ns!r}",
            dur_s_fr,
        )
    ns_s_fr = Fraction(raw_ns, 1_000_000_000)
    # Use the single unified owner-duration helper shared with recovery, uncertain stops, and replay
    # (fixes S2-R27 P0-1 & S2-R28 P0-3).
    unified_dur = _compute_owner_terminal_marker_duration_frac(
        tm, attempt_id=attempt_id, strict_corrupt=False
    )
    dur_fr = unified_dur if unified_dur is not None else max(dur_s_fr, ns_s_fr)
    if abs(ns_s_fr - dur_s_fr) > Fraction(1, 100):
        return (
            False,
            f"terminal marker pre_commit_container_ns ({raw_ns} ns) contradicts pre_commit_container_s ({dur!r} s)",
            dur_fr,
        )
    if type(tm["driver_pg_verified_dead"]) is not bool or tm["driver_pg_verified_dead"] is not True:
        return False, f"terminal marker driver_pg_verified_dead={tm['driver_pg_verified_dead']!r} != True", dur_fr
    if type(tm["sglang_pg_verified_dead"]) is not bool or tm["sglang_pg_verified_dead"] is not True:
        return False, f"terminal marker sglang_pg_verified_dead={tm['sglang_pg_verified_dead']!r} != True", dur_fr
    if tm["teardown_error"] is not None:
        return False, f"terminal marker teardown_error={tm['teardown_error']!r} != None", dur_fr
    # Internal consistency check: `ok=True` MUST NEVER contradict fatal_error, timeout, rc!=0, or missing summary!
    if tm["ok"] is True:
        if tm["driver_rc"] != 0 or tm["driver_timed_out"] is not False or tm["final_summary_present"] is not True or tm["fatal_error"] is not None:
            return (
                False,
                f"contradictory terminal marker ok=True with rc={tm['driver_rc']}, timed_out={tm['driver_timed_out']}, "
                f"summary={tm['final_summary_present']}, fatal_error={tm['fatal_error']!r}",
                dur_fr,
            )
    return True, "", dur_fr


def _verify_matching_claim_record(
    guard_root: pathlib.Path,
    *,
    attempt_id: str,
    expected_mode: str,
    expected_authority_code_sha256: Optional[str] = None,
    expected_platform_timeout_s: Optional[int] = None,
    expected_projected_max_usd_dec: Optional[Decimal] = None,
    expected_modal_app_id: Optional[str] = None,
    expected_claimed_utc: Optional[str] = None,
) -> Tuple[bool, str]:
    claim_path = guard_root / "claimed" / f"{attempt_id}.claim.json"
    if not claim_path.is_file():
        return False, f"missing durable claim record {claim_path.name}"
    try:
        cl = loads_json_durable(claim_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable claim record: {exc}"
    if not isinstance(cl, dict) or cl.get("attempt_id") != attempt_id or cl.get("mode") != expected_mode:
        return False, f"claim record mismatch: {cl!r} (expected attempt_id={attempt_id!r}, mode={expected_mode!r})"
    if not _is_valid_iso_utc(cl.get("claimed_utc")):
        return False, f"claim record missing valid claimed_utc={cl.get('claimed_utc')!r}"
    if expected_claimed_utc is not None and cl.get("claimed_utc") != expected_claimed_utc:
        return (
            False,
            f"claim record claimed_utc={cl.get('claimed_utc')!r} != expected ledger claimed_utc={expected_claimed_utc!r}",
        )
    cl_auth = cl.get("authority_code_sha256")
    if expected_authority_code_sha256 is not None:
        if cl_auth != expected_authority_code_sha256:
            return (
                False,
                f"claim record authority_code_sha256={cl_auth!r} != expected {expected_authority_code_sha256!r}",
            )
    elif type(cl_auth) is not str or not _SHA256_HEX_RE.fullmatch(cl_auth):
        return False, f"claim record missing valid authority_code_sha256={cl_auth!r}"
    if expected_platform_timeout_s is not None:
        cl_to = cl.get("platform_timeout_s")
        if type(cl_to) is not int or cl_to != expected_platform_timeout_s:
            return (
                False,
                f"claim record platform_timeout_s={cl_to!r} != expected {expected_platform_timeout_s}",
            )
    if expected_projected_max_usd_dec is not None:
        raw_cl_proj = cl.get("projected_max_usd")
        if type(raw_cl_proj) is bool or not isinstance(raw_cl_proj, (int, float, Decimal)):
            return False, f"claim record non-numeric projected_max_usd={raw_cl_proj!r}"
        try:
            cl_proj_dec = _require_canonical_usd4(
                _to_exact_decimal(raw_cl_proj, f"claim[{attempt_id!r}].projected_max_usd", strict_positive=True),
                f"claim[{attempt_id!r}].projected_max_usd",
            )
            cl_proj_fr = Fraction(cl_proj_dec)
        except Exception as exc:
            return False, f"claim record invalid projected_max_usd ({exc})"
        if cl_proj_fr != Fraction(expected_projected_max_usd_dec):
            return (
                False,
                f"claim record projected_max_usd=${_exact_fraction_to_decimal_str(cl_proj_fr)} != expected ${expected_projected_max_usd_dec}",
            )
    cl_app_raw = cl.get("modal_app_id")
    cl_app_id: Optional[str] = None
    if cl_app_raw is not None:
        if type(cl_app_raw) is not str or not cl_app_raw.strip():
            return False, f"claim record invalid modal_app_id={cl_app_raw!r}"
        cl_app_id = cl_app_raw.strip()
    if expected_modal_app_id is not None and cl_app_id != expected_modal_app_id:
        return (
            False,
            f"claim record modal_app_id={cl_app_id!r} != expected {expected_modal_app_id!r}",
        )
    return True, ""


def _compute_other_committed_frac(
    attempts: Mapping[str, Any], *, exclude_attempt_id: str, include_unclaimed_reserved: bool = False
) -> Fraction:
    total = Fraction(0)
    for aid, rec in attempts.items():
        if aid == exclude_attempt_id:
            continue
        st = str(rec.get("status") or "")
        if not include_unclaimed_reserved and st == "reserved":
            continue
        bst = str(rec.get("billing_status") or "")
        p_frac = _to_exact_fraction(rec["projected_max_usd"], f"{aid}.projected_max_usd", strict_positive=True)
        r_usd = rec.get("reconciled_cost_usd")
        r_ex = rec.get("reconciled_cost_usd_exact")
        r_frac: Optional[Fraction] = None
        if r_usd is not None:
            r_frac = _to_exact_fraction(r_usd, f"{aid}.reconciled_cost_usd")
            if r_ex is not None:
                r_frac = max(r_frac, _to_exact_fraction(r_ex, f"{aid}.reconciled_cost_usd_exact"))
        if st in BLOCKING_LEDGER_STATUSES or bst in BLOCKING_BILLING_STATUSES:
            total += max(p_frac, r_frac) if r_frac is not None else p_frac
        else:
            total += r_frac if r_frac is not None else Fraction(0)
    return total


def _verify_billing_evidence_at_authority(
    *,
    guard_root: pathlib.Path,
    ledger: Mapping[str, Any],
    attempt_id: str,
    rec_now: Mapping[str, Any],
    p_max_dec: Decimal,
    obs_cost_dec: Decimal,
    prior_cost_dec: Decimal,
    owner_min_dec: Decimal,
    billing_evidence: Any,
    now_utc: Optional[datetime.datetime] = None,
) -> Tuple[
    bool,
    Optional[str],
    Decimal,
    Optional[str],
    Optional[str],
    str,
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
]:
    """
    Authority-side independent verification of attempt-bound, cycle-bound post-run billing evidence
    (fixes S2-R20..S2-R27):
      - Unconditionally requires `billing_evidence.attempt_id == attempt_id`, a durable
        owner-marker or claim-bound `modal_app_id` matching `billing_evidence.app_id`, AND a
        non-null calendar-valid `alloc_start_utc` on the owner terminal marker before clearing.
      - Evaluates over a monotonic non-shrinking resource window: earliest durable/previously-observed
        start and latest previously-observed/newly-submitted client-return or terminal end bound.
      - Separately tracks provider-posted attributed charges (`billing_posted_attributed_cost_exact`)
        and unresolved container allocation exposure (`billing_unresolved_allocation_exposure_exact`,
        bounded strictly from `alloc_start_utc`, never pricing client queue time).
      - Independently validates and parses the COMPLETE raw pre-run and post-run Modal summary
        schemas (`metered_cost`, `billed_cost`, `adjustments.{credits, plan_cost, free_storage,
        network_egress_allowance}`, `metered_cost_breakdown.{ephemeral_apps, deployed_apps}`),
        verifying committed `billing_pre_raw_summary_sha256` when present and deriving grant usage,
        offsets, policy violations, and deltas directly from the ledger-committed raw baseline!
      - Cross-checks caller-derived fields on `billing_pre` and `billing_post` so contradictory or
        incomplete raw evidence can NEVER clear and observed policy violations are NEVER erased.
      - Runs `apply_post_run_billing_compliance` INSIDE the authority to derive both exact cost
        exposure and authoritative compliance disposition.
    Returns `(verified_ok, derived_billing_status, derived_cost_dec, verified_post_started_utc,
      app_id, reason, window_start_utc, window_end_utc, posted_attr_cost_exact,
      unresolved_alloc_exposure_exact, eff_post_commit_container_ns, eff_container_min_cost_exact)`.
    """
    zero_dec = Decimal("0")
    zero_fr = Fraction(0)
    prior_row_pc_ns_raw = rec_now.get("billing_post_commit_container_ns")
    prior_row_pc_ns: Optional[int] = (
        prior_row_pc_ns_raw if (type(prior_row_pc_ns_raw) is int and prior_row_pc_ns_raw >= 0) else None
    )
    prior_row_cmin_dec = zero_dec
    if rec_now.get("billing_container_min_cost_usd_exact") is not None:
        try:
            prior_row_cmin_dec = _to_exact_decimal(
                rec_now["billing_container_min_cost_usd_exact"], "row.billing_container_min_cost_usd_exact"
            )
        except Exception:
            prior_row_cmin_dec = zero_dec
    if not isinstance(billing_evidence, Mapping):
        base_cmin_dec = max(owner_min_dec, prior_row_cmin_dec)
        return (
            False,
            "hold_unverifiable_post_run_billing",
            max(obs_cost_dec, prior_cost_dec, base_cmin_dec),
            None,
            None,
            "missing or non-mapping billing_evidence",
            None,
            None,
            None,
            _exact_fraction_to_decimal_str(max(Fraction(obs_cost_dec), Fraction(prior_cost_dec), Fraction(base_cmin_dec), Fraction(p_max_dec))),
            prior_row_pc_ns,
            (_exact_fraction_to_decimal_str(Fraction(base_cmin_dec)) if base_cmin_dec > zero_dec else None),
        )

    binding_errors: list[str] = []
    raw_summary_policy_violations: list[str] = []

    # 1. Unconditional attempt_id binding (fixes S2-R21 P0-2)
    if billing_evidence.get("attempt_id") != attempt_id:
        binding_errors.append(
            f"billing_evidence.attempt_id={billing_evidence.get('attempt_id')!r} != expected {attempt_id!r}"
        )

    ev_app_id_raw = billing_evidence.get("app_id")
    ev_app_id = ev_app_id_raw.strip() if (type(ev_app_id_raw) is str and ev_app_id_raw.strip()) else None
    if ev_app_id is None:
        binding_errors.append("billing_evidence missing valid non-empty app_id")
    else:
        prior_attr_app = rec_now.get("billing_attributed_app_id")
        if type(prior_attr_app) is str and prior_attr_app.strip() and ev_app_id != prior_attr_app:
            binding_errors.append(
                f"billing_evidence app_id={ev_app_id!r} contradicts stored billing_attributed_app_id={prior_attr_app!r}"
            )

    # 2. Mandatory durable owner-marker or claim-bound modal_app_id & durable window timestamps (fixes S2-R21 P0-2 & S2-R23 P0-1)
    term_dt: Optional[datetime.datetime] = None
    tm_alloc_start_dt: Optional[datetime.datetime] = None
    tm_app_id: Optional[str] = None
    tm_fatal_err: Optional[str] = None
    tm_ok_flag: Optional[bool] = None
    term_path = guard_root / "terminal" / f"{attempt_id}.json"
    if term_path.is_file():
        try:
            tm_ev = loads_json_durable(term_path.read_text(encoding="utf-8"))
            if isinstance(tm_ev, dict):
                raw_tm_app = tm_ev.get("modal_app_id")
                if type(raw_tm_app) is str and raw_tm_app.strip():
                    tm_app_id = raw_tm_app.strip()
                if type(tm_ev.get("fatal_error")) is str:
                    tm_fatal_err = tm_ev["fatal_error"]
                if type(tm_ev.get("ok")) is bool:
                    tm_ok_flag = tm_ev["ok"]
                if _is_valid_iso_utc(tm_ev.get("terminal_utc")):
                    term_dt = _parse_strict_iso_utc(tm_ev["terminal_utc"], "terminal_utc")
                if _is_valid_iso_utc(tm_ev.get("alloc_start_utc")):
                    tm_alloc_start_dt = _parse_strict_iso_utc(tm_ev["alloc_start_utc"], "terminal.alloc_start_utc")
        except Exception:
            pass

    cl_app_id: Optional[str] = None
    cl_claimed_dt: Optional[datetime.datetime] = None
    claim_path = guard_root / "claimed" / f"{attempt_id}.claim.json"
    if claim_path.is_file():
        try:
            cl_ev = loads_json_durable(claim_path.read_text(encoding="utf-8"))
            if isinstance(cl_ev, dict):
                raw_cl_app = cl_ev.get("modal_app_id")
                if type(raw_cl_app) is str and raw_cl_app.strip():
                    cl_app_id = raw_cl_app.strip()
                if _is_valid_iso_utc(cl_ev.get("claimed_utc")):
                    cl_claimed_dt = _parse_strict_iso_utc(cl_ev["claimed_utc"], "claim.claimed_utc")
        except Exception:
            pass

    row_app_id_raw = rec_now.get("modal_app_id")
    row_app_id = row_app_id_raw.strip() if (type(row_app_id_raw) is str and row_app_id_raw.strip()) else None

    durable_app_sources: Dict[str, str] = {}
    if tm_app_id is not None:
        durable_app_sources["terminal_marker"] = tm_app_id
    if cl_app_id is not None:
        durable_app_sources["claim_record"] = cl_app_id
    if row_app_id is not None:
        durable_app_sources["ledger_row"] = row_app_id
    if len(set(durable_app_sources.values())) > 1:
        binding_errors.append(
            f"contradictory durable modal_app_id records for {attempt_id!r}: {durable_app_sources!r}"
        )

    durable_owner_or_claim_app_id = tm_app_id or cl_app_id
    if durable_owner_or_claim_app_id is None:
        binding_errors.append(
            f"attempt {attempt_id!r} lacks a durable owner-marker or claim-bound modal_app_id; "
            f"billing attribution cannot be cleared without container-bound app identity"
        )
    elif ev_app_id is not None and ev_app_id != durable_owner_or_claim_app_id:
        binding_errors.append(
            f"billing_evidence app_id={ev_app_id!r} != durable owner/claim modal_app_id={durable_owner_or_claim_app_id!r}"
        )
    if row_app_id is not None and ev_app_id is not None and ev_app_id != row_app_id:
        binding_errors.append(
            f"billing_evidence app_id={ev_app_id!r} != ledger modal_app_id={row_app_id!r}"
        )

    claimed_utc_raw = rec_now.get("claimed_utc")
    claimed_dt: Optional[datetime.datetime] = None
    if not _is_valid_iso_utc(claimed_utc_raw):
        binding_errors.append(f"ledger attempt {attempt_id!r} missing valid claimed_utc for billing clearance")
    else:
        claimed_dt = _parse_strict_iso_utc(claimed_utc_raw, "claimed_utc")
    if claimed_dt is not None and cl_claimed_dt is not None and cl_claimed_dt != claimed_dt:
        binding_errors.append(
            f"durable claim record claimed_utc ({cl_claimed_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) != "
            f"ledger claimed_utc ({claimed_utc_raw})"
        )

    if tm_alloc_start_dt is None:
        binding_errors.append(
            f"attempt {attempt_id!r} owner terminal marker missing non-null calendar-valid alloc_start_utc "
            f"(cannot substitute claimed_utc for allocation start)"
        )

    row_win_start_dt: Optional[datetime.datetime] = (
        _parse_strict_iso_utc(rec_now["billing_window_start_utc"], "row.billing_window_start_utc")
        if _is_valid_iso_utc(rec_now.get("billing_window_start_utc"))
        else None
    )
    row_win_end_dt: Optional[datetime.datetime] = (
        _parse_strict_iso_utc(rec_now["billing_window_end_utc"], "row.billing_window_end_utc")
        if _is_valid_iso_utc(rec_now.get("billing_window_end_utc"))
        else None
    )

    durable_start_candidates = [dt for dt in (claimed_dt, cl_claimed_dt, tm_alloc_start_dt, term_dt, row_win_start_dt) if dt is not None]
    durable_start_dt: Optional[datetime.datetime] = min(durable_start_candidates) if durable_start_candidates else None

    ev_start = billing_evidence.get("run_started_utc")
    ev_finish = billing_evidence.get("run_finished_utc")
    start_dt: Optional[datetime.datetime] = None
    finish_dt: Optional[datetime.datetime] = None
    # Parse run_started_utc and run_finished_utc INDEPENDENTLY so an invalid start can NEVER
    # drop a valid client-return finish bound from durable window retention (fixes S2-R25 P0-2)!
    if not _is_valid_iso_utc(ev_start):
        binding_errors.append(f"billing_evidence missing/invalid ISO UTC run_started_utc ({ev_start!r})")
    else:
        start_dt = _parse_strict_iso_utc(ev_start, "billing_evidence.run_started_utc")
    if not _is_valid_iso_utc(ev_finish):
        binding_errors.append(f"billing_evidence missing/invalid ISO UTC run_finished_utc ({ev_finish!r})")
    else:
        finish_dt = _parse_strict_iso_utc(ev_finish, "billing_evidence.run_finished_utc")
    if start_dt is not None and finish_dt is not None and finish_dt < start_dt:
        binding_errors.append(f"billing_evidence run_finished_utc ({ev_finish}) < run_started_utc ({ev_start})")
    if finish_dt is not None:
        if claimed_dt is not None and finish_dt < claimed_dt - datetime.timedelta(seconds=60):
            binding_errors.append(
                f"billing_evidence run_finished_utc ({ev_finish}) precedes ledger claimed_utc ({claimed_utc_raw})"
            )
        if term_dt is not None and finish_dt < term_dt - datetime.timedelta(seconds=60):
            binding_errors.append(
                f"billing_evidence run_finished_utc ({ev_finish}) precedes owner terminal_utc ({term_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
            )
        if row_win_end_dt is not None and finish_dt < row_win_end_dt:
            binding_errors.append(
                f"billing_evidence run_finished_utc ({ev_finish}) shrinks previously observed "
                f"billing_window_end_utc ({row_win_end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
            )
    if start_dt is not None and durable_start_dt is not None and (
        start_dt.replace(minute=0, second=0, microsecond=0)
        > durable_start_dt.replace(minute=0, second=0, microsecond=0)
        or start_dt > durable_start_dt + datetime.timedelta(seconds=60)
    ):
        binding_errors.append(
            f"billing_evidence run_started_utc ({ev_start}) postdates durable container start/claim "
            f"({durable_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
        )

    ev_res_start = billing_evidence.get("resource_window_started_utc")
    ev_res_finish = billing_evidence.get("resource_window_finished_utc")
    ev_res_start_dt: Optional[datetime.datetime] = None
    ev_res_finish_dt: Optional[datetime.datetime] = None
    if tm_alloc_start_dt is not None and claimed_dt is not None and tm_alloc_start_dt > claimed_dt + datetime.timedelta(seconds=60):
        binding_errors.append(
            f"owner terminal marker alloc_start_utc ({tm_alloc_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) "
            f"postdates ledger claimed_utc ({claimed_utc_raw}) by >60s"
        )
    if ev_res_start is not None:
        if not _is_valid_iso_utc(ev_res_start):
            binding_errors.append(f"billing_evidence invalid resource_window_started_utc={ev_res_start!r}")
        else:
            ev_res_start_dt = _parse_strict_iso_utc(ev_res_start, "billing_evidence.resource_window_started_utc")
            if tm_alloc_start_dt is not None:
                if ev_res_start_dt != tm_alloc_start_dt:
                    binding_errors.append(
                        f"billing_evidence resource_window_started_utc ({ev_res_start}) != owner terminal marker "
                        f"alloc_start_utc ({tm_alloc_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
                    )
            elif durable_start_dt is not None and ev_res_start_dt > durable_start_dt:
                binding_errors.append(
                    f"billing_evidence resource_window_started_utc ({ev_res_start}) postdates durable container "
                    f"start/claim ({durable_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
                )
    if ev_res_finish is not None:
        if not _is_valid_iso_utc(ev_res_finish):
            binding_errors.append(f"billing_evidence invalid resource_window_finished_utc={ev_res_finish!r}")
        else:
            ev_res_finish_dt = _parse_strict_iso_utc(ev_res_finish, "billing_evidence.resource_window_finished_utc")

    # Derive monotonic non-shrinking authoritative resource window at the authority so submitted bounds
    # can NEVER omit an hour containing durable alloc_start_utc/claimed_utc OR drop a previously observed
    # client-return end bound on replay (fixes S2-R23 P0-1 & S2-R24 P0-1/P0-2)!
    auth_res_start_cands = [dt for dt in (durable_start_dt, ev_res_start_dt, row_win_start_dt) if dt is not None]
    auth_res_start_dt: Optional[datetime.datetime] = min(auth_res_start_cands) if auth_res_start_cands else start_dt
    auth_run_start_cands = [dt for dt in (start_dt, auth_res_start_dt) if dt is not None]
    auth_run_start_dt: Optional[datetime.datetime] = min(auth_run_start_cands) if auth_run_start_cands else None
    auth_end_cands = [dt for dt in (finish_dt, ev_res_finish_dt, term_dt, row_win_end_dt) if dt is not None]
    auth_end_dt: Optional[datetime.datetime] = max(auth_end_cands) if auth_end_cands else None
    if auth_run_start_dt is not None and auth_end_dt is not None and auth_end_dt < auth_run_start_dt:
        auth_end_dt = auth_run_start_dt
    auth_run_start_iso: Optional[str] = (
        auth_run_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if auth_run_start_dt is not None else None
    )
    auth_run_end_iso: Optional[str] = (
        auth_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if auth_end_dt is not None else None
    )
    auth_res_start_iso: Optional[str] = (
        auth_res_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if auth_res_start_dt is not None else None
    )

    # Cap effective credit grant at operator-configured $30.00 (caller may only tighten, never loosen)
    eff_grant_fr = Fraction(30)
    ev_pre = billing_evidence.get("billing_pre")
    if isinstance(ev_pre, Mapping):
        caller_grant_raw = ev_pre.get("credit_grant_exact", ev_pre.get("credit_grant_usd"))
        if caller_grant_raw is not None:
            try:
                cg_fr = _to_exact_fraction(caller_grant_raw, "ev_pre.credit_grant", strict_positive=True)
                if cg_fr > eff_grant_fr:
                    binding_errors.append(
                        f"billing_evidence.billing_pre credit_grant=${_exact_fraction_to_decimal_str(cg_fr)} "
                        f"exceeds configured Starter grant $30"
                    )
                else:
                    eff_grant_fr = cg_fr
            except Exception as exc:
                binding_errors.append(f"invalid billing_pre.credit_grant: {exc}")
    eff_grant_dec = _exact_fraction_to_decimal(eff_grant_fr)

    row_mode_auth = str(rec_now.get("mode") or "path_d_pilot")
    row_overage_fr = _authorized_overage_for_mode_frac(row_mode_auth)

    def _check_raw_signed_zero_fields(raw_sum_obj: Mapping[str, Any], label_prefix: str) -> None:
        if "billed_cost" in raw_sum_obj and raw_sum_obj.get("billed_cost") is not None:
            try:
                rb = _to_exact_fraction(raw_sum_obj["billed_cost"], f"{label_prefix}.billed_cost", allow_negative=True)
                if row_overage_fr > zero_fr:
                    if rb < zero_fr or rb > row_overage_fr:
                        raw_summary_policy_violations.append(
                            f"{label_prefix}.billed_cost=${_exact_fraction_to_decimal_str(rb)} outside [0, ${_exact_fraction_to_decimal_str(row_overage_fr)}]"
                        )
                elif rb != zero_fr:
                    raw_summary_policy_violations.append(
                        f"{label_prefix}.billed_cost=${_exact_fraction_to_decimal_str(rb)} is nonzero"
                    )
            except Exception:
                pass
        raw_adj = raw_sum_obj.get("adjustments")
        if isinstance(raw_adj, Mapping):
            if "plan_cost" in raw_adj and raw_adj.get("plan_cost") is not None:
                try:
                    rp = _to_exact_fraction(raw_adj["plan_cost"], f"{label_prefix}.adjustments.plan_cost", allow_negative=True)
                    if rp != zero_fr:
                        raw_summary_policy_violations.append(
                            f"{label_prefix}.adjustments.plan_cost=${_exact_fraction_to_decimal_str(rp)} is nonzero"
                        )
                except Exception:
                    pass
            if "credits" in raw_adj and raw_adj.get("credits") is not None:
                try:
                    rc = _to_exact_fraction(raw_adj["credits"], f"{label_prefix}.adjustments.credits", allow_negative=True)
                    if rc > zero_fr:
                        raw_summary_policy_violations.append(
                            f"{label_prefix}.adjustments.credits=${_exact_fraction_to_decimal_str(rc)} is positive"
                        )
                except Exception:
                    pass

    def _cross_check_derived_against_parsed(
        caller_obj: Mapping[str, Any], parsed_obj: Optional[Mapping[str, Any]], label_prefix: str
    ) -> None:
        for fk, allow_neg, zero_policy in (
            ("billed_cost_exact", True, True),
            ("plan_cost_exact", True, True),
            ("metered_cost_exact", False, False),
            ("compute_metered_exact", False, False),
            ("credits_used_exact", False, False),
        ):
            if fk in caller_obj and caller_obj[fk] is not None:
                try:
                    cf = _to_exact_fraction(caller_obj[fk], f"{label_prefix}.{fk}", allow_negative=allow_neg)
                    if zero_policy:
                        if fk == "billed_cost_exact" and row_overage_fr > zero_fr:
                            if cf < zero_fr or cf > row_overage_fr:
                                raw_summary_policy_violations.append(
                                    f"{label_prefix}.{fk}={caller_obj[fk]!r} exceeds authorized overage"
                                )
                        elif cf != zero_fr:
                            raw_summary_policy_violations.append(
                                f"{label_prefix}.{fk}={caller_obj[fk]!r} is nonzero"
                            )
                    if parsed_obj is not None and fk in parsed_obj and parsed_obj[fk] is not None:
                        pf = _to_exact_fraction(parsed_obj[fk], f"{label_prefix}.raw.{fk}", allow_negative=allow_neg)
                        if cf != pf:
                            binding_errors.append(
                                f"{label_prefix}.{fk} (${_exact_fraction_to_decimal_str(cf)}) "
                                f"contradicts raw_summary (${_exact_fraction_to_decimal_str(pf)})"
                            )
                except Exception as exc:
                    binding_errors.append(f"invalid {label_prefix}.{fk}: {exc}")
        if "plan_cost_usd" in caller_obj and caller_obj["plan_cost_usd"] is not None and "plan_cost_exact" not in caller_obj:
            try:
                cp = _to_exact_fraction(caller_obj["plan_cost_usd"], f"{label_prefix}.plan_cost_usd", allow_negative=True)
                if cp != zero_fr:
                    raw_summary_policy_violations.append(
                        f"{label_prefix}.plan_cost_usd={caller_obj['plan_cost_usd']!r} is nonzero"
                    )
                if parsed_obj is not None and "plan_cost_exact" in parsed_obj:
                    pp = _to_exact_fraction(parsed_obj["plan_cost_exact"], f"{label_prefix}.raw.plan_cost_exact", allow_negative=True)
                    if cp != pp:
                        binding_errors.append(f"{label_prefix}.plan_cost_usd contradicts raw_summary.adjustments.plan_cost")
            except Exception as exc:
                binding_errors.append(f"invalid {label_prefix}.plan_cost_usd: {exc}")
        if "credits_positive_adjustment_exact" in caller_obj and caller_obj["credits_positive_adjustment_exact"] is not None:
            try:
                cpos = _to_exact_fraction(
                    caller_obj["credits_positive_adjustment_exact"],
                    f"{label_prefix}.credits_positive_adjustment_exact",
                    allow_negative=True,
                )
                if cpos > zero_fr:
                    raw_summary_policy_violations.append(
                        f"{label_prefix}.credits_positive_adjustment_exact={caller_obj['credits_positive_adjustment_exact']!r} is positive"
                    )
            except Exception as exc:
                binding_errors.append(f"invalid {label_prefix}.credits_positive_adjustment_exact: {exc}")

    # 3. Complete independent authority-side validation & parsing of billing_pre (fixes S2-R21 P0-3 & S2-R23 P0-2):
    #    ALWAYS parse the ledger-committed raw pre-summary first and use it as the authoritative baseline
    #    for all post-run deltas so a mismatched caller submission can NEVER reduce exposure or weaken HOLDs!
    row_pre_cm = rec_now.get("billing_pre_cycle_month")
    row_pre_q = rec_now.get("billing_pre_queried_utc")
    row_rem_ex = rec_now.get("remaining_free_credit_usd_exact")
    committed_raw_pre_sha = rec_now.get("billing_pre_raw_summary_sha256")
    committed_raw_pre_sum = rec_now.get("billing_pre_raw_summary")
    committed_pre_parsed: Optional[Dict[str, Any]] = None
    if isinstance(committed_raw_pre_sum, Mapping) and type(row_pre_q) is str:
        _check_raw_signed_zero_fields(committed_raw_pre_sum, "committed.billing_pre.raw_summary")
        committed_pre_parsed, committed_pre_err = parse_post_run_modal_billing_best_effort(
            summary_obj=dict(committed_raw_pre_sum),
            summary_queried_utc=row_pre_q,
            summary_started_utc=row_pre_q,
            rates_obj=None,
            require_rates=False,
            credit_grant_usd=eff_grant_dec,
        )
        if committed_pre_err is not None:
            binding_errors.append(f"committed billing_pre_raw_summary invalid/incomplete: {committed_pre_err}")
        if committed_pre_parsed is not None:
            committed_pre_parsed["credit_grant_exact"] = _exact_fraction_to_decimal_str(eff_grant_fr)
            committed_pre_parsed["credit_grant_usd"] = float(eff_grant_dec)
    caller_pre_parsed: Optional[Dict[str, Any]] = None
    pre_raw_hash_mismatched = False

    if not isinstance(ev_pre, Mapping):
        binding_errors.append("billing_evidence missing mapping billing_pre")
    else:
        ev_pre_q_start = ev_pre.get("queried_started_utc", ev_pre.get("queried_utc"))
        ev_pre_q_end = ev_pre.get("queried_utc", ev_pre_q_start)
        ev_pre_cm = ev_pre.get("billing_cycle_month")
        if not _is_valid_iso_utc(ev_pre_q_start) or not _is_valid_iso_utc(ev_pre_q_end):
            binding_errors.append(
                f"billing_evidence.billing_pre has invalid query timestamps ({ev_pre_q_start!r}, {ev_pre_q_end!r})"
            )
        else:
            if ev_pre_cm is not None and ev_pre_cm != ev_pre_q_start[:7]:
                binding_errors.append(
                    f"billing_evidence.billing_pre cycle_month ({ev_pre_cm!r}) != query month ({ev_pre_q_start[:7]!r})"
                )
            if row_pre_cm is not None and ev_pre_q_start[:7] != row_pre_cm:
                binding_errors.append(
                    f"billing_evidence.billing_pre cycle ({ev_pre_q_start[:7]!r}) != ledger billing_pre_cycle_month ({row_pre_cm!r})"
                )
            if rec_now.get("billing_pre_snapshot_explicit") is True and row_pre_q is not None and ev_pre_q_start != row_pre_q:
                binding_errors.append(
                    f"billing_evidence.billing_pre queried timestamp ({ev_pre_q_start!r}) != ledger billing_pre_queried_utc ({row_pre_q!r})"
                )

        raw_pre_sum = ev_pre.get("raw_summary")
        if not isinstance(raw_pre_sum, Mapping):
            binding_errors.append("billing_evidence.billing_pre missing raw_summary mapping")
            _cross_check_derived_against_parsed(ev_pre, None, "billing_pre")
        else:
            if committed_raw_pre_sha is not None or rec_now.get("billing_pre_snapshot_explicit") is True:
                if type(committed_raw_pre_sha) is not str or not _SHA256_HEX_RE.fullmatch(committed_raw_pre_sha):
                    binding_errors.append(
                        f"ledger attempt {attempt_id!r} missing valid committed billing_pre_raw_summary_sha256"
                    )
                else:
                    try:
                        ev_pre_raw_sha = _canonical_json_sha256(dict(raw_pre_sum))
                    except Exception as exc:
                        binding_errors.append(f"billing_pre.raw_summary unhashable: {exc}")
                        pre_raw_hash_mismatched = True
                    else:
                        if ev_pre_raw_sha != committed_raw_pre_sha:
                            pre_raw_hash_mismatched = True
                            binding_errors.append(
                                f"billing_evidence.billing_pre.raw_summary sha256={ev_pre_raw_sha!r} "
                                f"!= committed ledger billing_pre_raw_summary_sha256={committed_raw_pre_sha!r}"
                            )
            _check_raw_signed_zero_fields(raw_pre_sum, "billing_pre.raw_summary")
            auth_pre_parsed, auth_pre_err = parse_post_run_modal_billing_best_effort(
                summary_obj=dict(raw_pre_sum),
                summary_queried_utc=(ev_pre_q_end if type(ev_pre_q_end) is str else None),
                summary_started_utc=(ev_pre_q_start if type(ev_pre_q_start) is str else None),
                rates_obj=None,
                require_rates=False,
                credit_grant_usd=eff_grant_dec,
            )
            if auth_pre_err is not None:
                binding_errors.append(f"billing_pre.raw_summary invalid/incomplete: {auth_pre_err}")

            _cross_check_derived_against_parsed(ev_pre, auth_pre_parsed, "billing_pre")

            if auth_pre_parsed is not None:
                auth_pre_parsed["credit_grant_exact"] = _exact_fraction_to_decimal_str(eff_grant_fr)
                auth_pre_parsed["credit_grant_usd"] = float(eff_grant_dec)
                pre_billed_fr = (
                    _to_exact_fraction(auth_pre_parsed["billed_cost_exact"], "pre.billed", allow_negative=True)
                    if "billed_cost_exact" in auth_pre_parsed
                    else None
                )
                pre_plan_fr = (
                    _to_exact_fraction(auth_pre_parsed["plan_cost_exact"], "pre.plan", allow_negative=True)
                    if "plan_cost_exact" in auth_pre_parsed
                    else None
                )
                pre_pos_cr_fr = (
                    _to_exact_fraction(auth_pre_parsed["credits_positive_adjustment_exact"], "pre.pos_cr")
                    if "credits_positive_adjustment_exact" in auth_pre_parsed
                    else None
                )
                pre_credits_fr = (
                    _to_exact_fraction(auth_pre_parsed["credits_used_exact"], "pre.credits")
                    if "credits_used_exact" in auth_pre_parsed
                    else None
                )
                pre_free_st_fr = (
                    _to_exact_fraction(auth_pre_parsed["free_storage_offset_exact"], "pre.free_storage")
                    if "free_storage_offset_exact" in auth_pre_parsed
                    else None
                )
                pre_egress_fr = (
                    _to_exact_fraction(auth_pre_parsed["network_egress_allowance_offset_exact"], "pre.egress")
                    if "network_egress_allowance_offset_exact" in auth_pre_parsed
                    else None
                )
                pre_metered_fr = (
                    _to_exact_fraction(auth_pre_parsed["metered_cost_exact"], "pre.metered")
                    if "metered_cost_exact" in auth_pre_parsed
                    else None
                )
                pre_comp_lb_fr = (
                    _to_exact_fraction(auth_pre_parsed["compute_metered_lower_bound_exact"], "pre.comp_lb")
                    if "compute_metered_lower_bound_exact" in auth_pre_parsed
                    else None
                )
                pre_brk_lb_fr = (
                    _to_exact_fraction(auth_pre_parsed["metered_cost_lower_bound_exact"], "pre.brk_lb")
                    if "metered_cost_lower_bound_exact" in auth_pre_parsed
                    else None
                )
                pre_recon = _reconcile_credit_and_offset_evidence(
                    billed_fr=pre_billed_fr,
                    plan_fr=pre_plan_fr,
                    credits_positive_adj_fr=pre_pos_cr_fr,
                    credits_used_fr=pre_credits_fr,
                    free_storage_fr=pre_free_st_fr,
                    egress_allow_fr=pre_egress_fr,
                    metered_top_fr=pre_metered_fr,
                    compute_lb_fr=pre_comp_lb_fr,
                    breakdown_sum_lb_fr=pre_brk_lb_fr,
                    grant_fr=eff_grant_fr,
                    same_cycle_or_has_usage=True,
                    authorized_overage_fr=row_overage_fr,
                )
                for pv in pre_recon["policy_violations"]:
                    raw_summary_policy_violations.append(f"billing_pre.raw_summary: {pv}")
                for rd in pre_recon["reconciliation_discrepancies"]:
                    binding_errors.append(f"billing_pre.raw_summary: {rd}")
                if pre_recon["grant_usage_fr"] is not None:
                    auth_pre_rem_fr = max(zero_fr, eff_grant_fr - pre_recon["grant_usage_fr"])
                    auth_pre_parsed["remaining_free_credit_exact"] = _exact_fraction_to_decimal_str(auth_pre_rem_fr)
                    if rec_now.get("billing_pre_snapshot_explicit") is True and row_rem_ex is not None:
                        try:
                            row_rem_fr = _to_exact_fraction(row_rem_ex, "row.remaining_free_credit_usd_exact")
                            if row_rem_fr > auth_pre_rem_fr:
                                binding_errors.append(
                                    f"ledger remaining_free_credit_usd_exact (${row_rem_ex}) exceeds "
                                    f"raw_summary headroom (${_exact_fraction_to_decimal_str(auth_pre_rem_fr)})"
                                )
                        except Exception as exc:
                            binding_errors.append(f"invalid ledger remaining_free_credit_usd_exact: {exc}")
                    ev_pre_rem = ev_pre.get("remaining_free_credit_exact")
                    if ev_pre_rem is not None:
                        try:
                            ev_pre_rem_fr = _to_exact_fraction(ev_pre_rem, "ev_pre.remaining_free_credit_exact")
                            if ev_pre_rem_fr != auth_pre_rem_fr:
                                binding_errors.append(
                                    f"billing_pre.remaining_free_credit_exact (${ev_pre_rem}) "
                                    f"contradicts raw_summary (${_exact_fraction_to_decimal_str(auth_pre_rem_fr)})"
                                )
                            if rec_now.get("billing_pre_snapshot_explicit") is True and row_rem_ex is not None:
                                if ev_pre_rem_fr != _to_exact_fraction(row_rem_ex, "row.remaining_free_credit_usd_exact"):
                                    binding_errors.append(
                                        f"billing_evidence.billing_pre remaining_free_credit_exact (${ev_pre_rem}) "
                                        f"!= ledger (${row_rem_ex})"
                                    )
                        except Exception as exc:
                            binding_errors.append(f"invalid billing_pre.remaining_free_credit_exact: {exc}")
                caller_pre_parsed = auth_pre_parsed

    # ALWAYS use the ledger-committed raw pre-summary as the primary baseline when present (fixes S2-R23 P0-2)!
    auth_pre_for_eval: Optional[Dict[str, Any]] = (
        committed_pre_parsed if committed_pre_parsed is not None else caller_pre_parsed
    )

    # 4. Complete independent authority-side validation & parsing of billing_post (fixes S2-R21 P0-3)
    ev_post = billing_evidence.get("billing_post")
    auth_post_for_eval: Optional[Mapping[str, Any]] = None
    extra_caller_post_cost_fr = zero_fr
    if isinstance(ev_post, Mapping):
        raw_post_sum = ev_post.get("raw_summary")
        if not isinstance(raw_post_sum, Mapping):
            binding_errors.append("billing_evidence.billing_post missing raw_summary mapping")
            _cross_check_derived_against_parsed(ev_post, None, "billing_post")
            # Retain caller ev_post ONLY for adverse cost/violation discovery while binding_errors blocks clearance!
            auth_post_for_eval = ev_post
        else:
            _check_raw_signed_zero_fields(raw_post_sum, "billing_post.raw_summary")
            auth_post_parsed, auth_post_err = parse_post_run_modal_billing_best_effort(
                summary_obj=dict(raw_post_sum),
                summary_queried_utc=(ev_post.get("queried_utc") if type(ev_post.get("queried_utc")) is str else None),
                summary_started_utc=(
                    ev_post.get("queried_started_utc") if type(ev_post.get("queried_started_utc")) is str else None
                ),
                rates_obj=None,
                require_rates=False,
                credit_grant_usd=eff_grant_dec,
            )
            if auth_post_err is not None:
                binding_errors.append(f"billing_post.raw_summary invalid/incomplete: {auth_post_err}")
            if auth_post_parsed is not None:
                auth_post_parsed["credit_grant_exact"] = _exact_fraction_to_decimal_str(eff_grant_fr)
                auth_post_parsed["credit_grant_usd"] = float(eff_grant_dec)
                if ev_post.get("billing_cycle_ambiguous") is True:
                    auth_post_parsed["billing_cycle_ambiguous"] = True
            _cross_check_derived_against_parsed(ev_post, auth_post_parsed, "billing_post")
            # Never discard higher caller-reported spend if ev_post contradicts raw_post_sum upward!
            if auth_pre_for_eval is not None and auth_post_parsed is not None:
                if (
                    auth_pre_for_eval.get("billing_cycle_month") is not None
                    and auth_pre_for_eval.get("billing_cycle_month") == auth_post_parsed.get("billing_cycle_month")
                    and auth_post_parsed.get("billing_cycle_ambiguous") is not True
                ):
                    for ck_delta in ("metered_cost_exact", "compute_metered_exact", "credits_used_exact"):
                        if ck_delta in ev_post and ck_delta in auth_pre_for_eval:
                            try:
                                c_post_f = _to_exact_fraction(ev_post[ck_delta], f"ev_post.{ck_delta}")
                                c_pre_f = _to_exact_fraction(auth_pre_for_eval[ck_delta], f"auth_pre.{ck_delta}")
                                if abs(c_post_f) > _MAX_REPRESENTABLE_USD_FRACTION:
                                    binding_errors.append(
                                        f"ev_post.{ck_delta} exceeds finite representable monetary bound: {ev_post[ck_delta]!r}"
                                    )
                                else:
                                    extra_caller_post_cost_fr = max(extra_caller_post_cost_fr, c_post_f - c_pre_f)
                            except Exception:
                                pass
            auth_post_for_eval = auth_post_parsed

    row_to_s_auth, row_rate_dec_auth, _, _, _ = _validated_row_rate_and_exposure(rec_now, attempt_id)
    # Reuse any previously persisted container-duration floor & exact post_commit_container_ns
    # monotonically so omitting or lowering timing fields on replay can NEVER shorten the
    # established allocation bound (fixes S2-R29 P0-1)!
    ev_cont_min_dec = max(owner_min_dec, prior_row_cmin_dec)
    eff_post_commit_ns: Optional[int] = prior_row_pc_ns
    post_commit_cost_fr = zero_fr
    if eff_post_commit_ns is not None:
        prior_pc_cost_dec = _exact_fraction_to_decimal(
            Fraction(eff_post_commit_ns, 1_000_000_000) * Fraction(row_rate_dec_auth) / Fraction(3600)
        )
        post_commit_cost_fr = max(post_commit_cost_fr, Fraction(prior_pc_cost_dec))
        ev_cont_min_dec = max(ev_cont_min_dec, prior_pc_cost_dec)
    raw_post_commit_ns = billing_evidence.get("post_commit_container_ns")
    if raw_post_commit_ns is not None:
        if type(raw_post_commit_ns) is not int or raw_post_commit_ns < 0:
            binding_errors.append(
                f"invalid billing_evidence.post_commit_container_ns: must be strict nonnegative int, got {raw_post_commit_ns!r}"
            )
        else:
            pc_s_fr = Fraction(raw_post_commit_ns, 1_000_000_000)
            pc_cost_dec = _exact_fraction_to_decimal(pc_s_fr * Fraction(row_rate_dec_auth) / Fraction(3600))
            if Fraction(pc_cost_dec) > _MAX_REPRESENTABLE_USD_FRACTION:
                binding_errors.append(
                    "billing_evidence.post_commit_container_ns cost exceeds finite representable monetary bound"
                )
            else:
                eff_post_commit_ns = (
                    max(eff_post_commit_ns, raw_post_commit_ns)
                    if eff_post_commit_ns is not None
                    else raw_post_commit_ns
                )
                post_commit_cost_fr = max(post_commit_cost_fr, Fraction(pc_cost_dec))
                ev_cont_min_dec = max(ev_cont_min_dec, pc_cost_dec)
    if billing_evidence.get("container_min_cost_usd") is not None:
        try:
            cmin_cand = _to_exact_decimal(
                billing_evidence.get("container_min_cost_usd"), "billing_evidence.container_min_cost_usd"
            )
            if Fraction(cmin_cand) > _MAX_REPRESENTABLE_USD_FRACTION:
                binding_errors.append(
                    f"billing_evidence.container_min_cost_usd exceeds finite representable monetary bound"
                )
            else:
                ev_cont_min_dec = max(ev_cont_min_dec, cmin_cand)
        except Exception as exc:
            binding_errors.append(f"invalid billing_evidence.container_min_cost_usd: {exc}")

    other_committed_frac = _compute_other_committed_frac(ledger["attempts"], exclude_attempt_id=attempt_id)
    eff_cap_frac = min(
        _to_exact_fraction(ledger["cumulative_ceiling_usd"], "ledger.cumulative_ceiling_usd", strict_positive=True),
        _to_exact_fraction(_max_budget_for_mode(row_mode_auth), "HARD_MAX_BUDGET_USD", strict_positive=True),
        _to_exact_fraction(rec_now["caller_budget_cap_usd_exact"], "row.caller_budget_cap_usd_exact", strict_positive=True),
    )

    can_settle_open_hour_hold = (
        str(rec_now.get("status") or "") in ("completed_ok", "failed_verified_stopped")
        and str(rec_now.get("billing_status") or "") in (
            "hold_unposted_or_unattributable_post_run_billing",
            "hold_unverifiable_post_run_billing",
        )
        and rec_now.get("billing_authority_verified") is not True
        and rec_now.get("billing_required_verified_exposure_exact") is None
        and Fraction(prior_cost_dec) <= Fraction(p_max_dec)
    )
    ev_obs_floor_dec = max(
        obs_cost_dec,
        (Decimal("0") if can_settle_open_hour_hold else prior_cost_dec),
        owner_min_dec,
        ev_cont_min_dec,
        _exact_fraction_to_decimal(extra_caller_post_cost_fr),
    )
    ev_res: Dict[str, Any] = {}
    if tm_fatal_err:
        ev_res["fatal_error"] = tm_fatal_err
    if tm_ok_flag is not None:
        ev_res["ok"] = tm_ok_flag
    ev_cost_dec = apply_post_run_billing_compliance(
        ev_res,
        billing_pre=auth_pre_for_eval,
        billing_post=auth_post_for_eval,
        billing_error=(
            str(billing_evidence.get("billing_error"))
            if billing_evidence.get("billing_error") is not None
            else None
        ),
        observed_cost=ev_obs_floor_dec,
        auth_projected_max_usd=p_max_dec,
        app_id=ev_app_id,
        run_started_utc=auth_run_start_iso,
        run_finished_utc=auth_run_end_iso,
        resource_window_started_utc=auth_res_start_iso,
        resource_window_finished_utc=auth_run_end_iso,
        billing_report_rows=(
            billing_evidence.get("billing_report_rows")
            if isinstance(billing_evidence.get("billing_report_rows"), list)
            else None
        ),
        billing_report_error=(
            str(billing_evidence.get("billing_report_error"))
            if billing_evidence.get("billing_report_error") is not None
            else None
        ),
        container_min_cost_usd=ev_cont_min_dec,
        cumulative_committed_before_usd=_exact_fraction_to_decimal_str(other_committed_frac),
        cumulative_budget_ceiling_usd=_exact_fraction_to_decimal_str(eff_cap_frac),
        authorized_overage_usd=_exact_fraction_to_decimal_str(row_overage_fr),
    )

    derived_status = str(ev_res.get("billing_compliance_status") or "hold_unverifiable_post_run_billing")
    derived_reason = str(ev_res.get("billing_compliance_reason") or "")
    # If caller submitted a mismatched pre-summary in addition to the committed ledger baseline,
    # also inspect it strictly conservatively (max exposure, max HOLD severity — NEVER reducing!)
    if committed_pre_parsed is not None and caller_pre_parsed is not None and pre_raw_hash_mismatched:
        _sec_sev = {
            "verified_zero_billed_attributed_credit_only": 0,
            "hold_unposted_or_unattributable_post_run_billing": 1,
            "hold_unverifiable_post_run_billing": 2,
            "hold_cumulative_budget_ceiling_exceeded": 3,
            "hold_credit_only_policy_violation": 4,
        }
        sec_res: Dict[str, Any] = {}
        sec_cost_dec = apply_post_run_billing_compliance(
            sec_res,
            billing_pre=caller_pre_parsed,
            billing_post=auth_post_for_eval,
            billing_error=(
                str(billing_evidence.get("billing_error"))
                if billing_evidence.get("billing_error") is not None
                else None
            ),
            observed_cost=ev_obs_floor_dec,
            auth_projected_max_usd=p_max_dec,
            app_id=ev_app_id,
            run_started_utc=auth_run_start_iso,
            run_finished_utc=auth_run_end_iso,
            resource_window_started_utc=auth_res_start_iso,
            resource_window_finished_utc=auth_run_end_iso,
            billing_report_rows=(
                billing_evidence.get("billing_report_rows")
                if isinstance(billing_evidence.get("billing_report_rows"), list)
                else None
            ),
            billing_report_error=(
                str(billing_evidence.get("billing_report_error"))
                if billing_evidence.get("billing_report_error") is not None
                else None
            ),
            container_min_cost_usd=ev_cont_min_dec,
            cumulative_committed_before_usd=_exact_fraction_to_decimal_str(other_committed_frac),
            cumulative_budget_ceiling_usd=_exact_fraction_to_decimal_str(eff_cap_frac),
        )
        ev_cost_dec = max(ev_cost_dec, sec_cost_dec)
        sec_status = str(sec_res.get("billing_compliance_status") or "hold_unverifiable_post_run_billing")
        if _sec_sev.get(sec_status, 0) > _sec_sev.get(derived_status, 0):
            derived_status = sec_status
            sec_reason = str(sec_res.get("billing_compliance_reason") or "")
            if sec_reason:
                derived_reason = "; ".join([r for r in (derived_reason, sec_reason) if r])
    post_started_utc: Optional[str] = None
    post_started_dt: Optional[datetime.datetime] = None
    post_queried_dt: Optional[datetime.datetime] = None
    if isinstance(auth_post_for_eval, Mapping):
        if _is_valid_iso_utc(auth_post_for_eval.get("queried_started_utc")):
            post_started_utc = str(auth_post_for_eval["queried_started_utc"])
            post_started_dt = _parse_strict_iso_utc(post_started_utc, "auth_post.queried_started_utc")
        if _is_valid_iso_utc(auth_post_for_eval.get("queried_utc")):
            post_queried_dt = _parse_strict_iso_utc(auth_post_for_eval["queried_utc"], "auth_post.queried_utc")

    # Authority clock verification (fixes S2-R25 P0-2): reject post-query timestamps later than
    # authority time AND reject clearing an hour that has not yet closed by the authority's clock!
    auth_now_dt = (
        now_utc.astimezone(datetime.timezone.utc)
        if now_utc is not None
        else datetime.datetime.now(datetime.timezone.utc)
    )
    unclosed_hour_reason: Optional[str] = None
    if auth_end_dt is not None:
        req_closed_hr_dt = auth_end_dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
        if auth_now_dt < req_closed_hr_dt:
            unclosed_hour_reason = (
                f"authority clock ({auth_now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) precedes closed UTC hour "
                f"boundary ({req_closed_hr_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) for run window end"
            )
    if post_started_dt is not None and post_started_dt > auth_now_dt:
        binding_errors.append(
            f"billing_post.queried_started_utc ({post_started_utc}) is in the future relative to "
            f"authority time ({auth_now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
        )
    if post_queried_dt is not None and post_queried_dt > auth_now_dt:
        binding_errors.append(
            f"billing_post.queried_utc ({post_queried_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}) is in the future "
            f"relative to authority time ({auth_now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')})"
        )

    # Invalidation revision & exposure-reconciliation verification (fixes S2-R25 P0-1 & S2-R26 P0-1):
    # Compute THIS transaction's proposed exposure and window expansion BEFORE deciding clearance so an
    # old or lower-amount billing report CANNOT clear a newly increased exposure or expanded window —
    # whether escalation and evidence arrive in separate requests OR combined in ONE single request!
    proposed_cost_fr = max(
        Fraction(prior_cost_dec),
        Fraction(obs_cost_dec),
        Fraction(ev_cost_dec),
        Fraction(ev_cont_min_dec),
    )
    cur_is_verified = (
        str(rec_now.get("billing_status") or "") == "verified_zero_billed_attributed_credit_only"
        and rec_now.get("billing_authority_verified") is True
    )
    tx_cost_increased = proposed_cost_fr > Fraction(prior_cost_dec)
    tx_win_expanded = (
        (auth_res_start_dt is not None and row_win_start_dt is not None and auth_res_start_dt < row_win_start_dt)
        or (auth_end_dt is not None and row_win_end_dt is not None and auth_end_dt > row_win_end_dt)
    )
    min_pq_cands: list[Tuple[datetime.datetime, str]] = []
    min_pq_str = rec_now.get("billing_clearance_min_post_queried_utc")
    if _is_valid_iso_utc(min_pq_str):
        min_pq_cands.append(
            (_parse_strict_iso_utc(min_pq_str, "row.billing_clearance_min_post_queried_utc"), str(min_pq_str))
        )
    if cur_is_verified and (tx_cost_increased or tx_win_expanded):
        cur_ver_pq_str = rec_now.get("billing_verified_post_queried_utc")
        if _is_valid_iso_utc(cur_ver_pq_str):
            min_pq_cands.append(
                (_parse_strict_iso_utc(cur_ver_pq_str, "row.billing_verified_post_queried_utc"), str(cur_ver_pq_str))
            )
    if min_pq_cands:
        req_min_pq_dt, req_min_pq_str = max(min_pq_cands, key=lambda x: x[0])
        if post_started_dt is None or post_started_dt <= req_min_pq_dt:
            binding_errors.append(
                f"billing_post.queried_started_utc ({post_started_utc!r}) must be strictly newer than "
                f"invalidated/prior clearance timestamp ({req_min_pq_str}) to re-clear billing"
            )

    if cur_is_verified and not (tx_cost_increased or tx_win_expanded):
        cur_ver_pq_str = rec_now.get("billing_verified_post_queried_utc")
        if _is_valid_iso_utc(cur_ver_pq_str):
            cur_ver_pq_dt = _parse_strict_iso_utc(cur_ver_pq_str, "row.billing_verified_post_queried_utc")
            if post_started_dt is None or post_started_dt < cur_ver_pq_dt:
                binding_errors.append(
                    f"billing_post.queried_started_utc ({post_started_utc!r}) predates already-verified "
                    f"billing snapshot ({cur_ver_pq_str})"
                )

    # Keep exact app-attribution requirements strictly separate from Modal's <= $0.01 whole-cent
    # workspace quantization cushion (both `credits` AND top-level `metered_cost` when exact
    # breakdown deltas reconcile!), while retaining the full cent-rounded workspace delta in
    # `proposed_cost_fr` so the $11.50 cumulative cap is NEVER relaxed (fixes S2-R31 P0-2 & S2-R32 P0-1)!
    cent_fr = Fraction(1, 100)
    ev_exact_attr_raw = ev_res.get("billing_provider_non_credit_exposure_exact")
    if ev_exact_attr_raw is None:
        ev_exact_attr_raw = ev_res.get("billing_exact_attribution_exposure_exact")
    ev_exact_attr_fr = (
        _to_exact_fraction(ev_exact_attr_raw, "ev_res.billing_provider_non_credit_exposure_exact")
        if ev_exact_attr_raw is not None
        else Fraction(ev_cost_dec)
    )
    ev_exact_attr_fr = max(ev_exact_attr_fr, Fraction(ev_cont_min_dec), Fraction(owner_min_dec))
    ev_credits_delta_raw = ev_res.get("billing_credits_delta_exact")
    ev_credits_delta_fr: Optional[Fraction] = (
        _to_exact_fraction(ev_credits_delta_raw, "ev_res.billing_credits_delta_exact")
        if ev_credits_delta_raw is not None
        else None
    )
    ev_metered_delta_raw = ev_res.get("billing_metered_delta_exact")
    ev_metered_delta_fr: Optional[Fraction] = (
        _to_exact_fraction(ev_metered_delta_raw, "ev_res.billing_metered_delta_exact")
        if ev_metered_delta_raw is not None
        else None
    )
    ev_breakdown_delta_raw = ev_res.get("billing_breakdown_delta_exact")
    ev_breakdown_delta_fr: Optional[Fraction] = (
        _to_exact_fraction(ev_breakdown_delta_raw, "ev_res.billing_breakdown_delta_exact")
        if ev_breakdown_delta_raw is not None
        else None
    )
    ws_cent_ceiling_cands: list[Fraction] = []
    if (
        ev_credits_delta_fr is not None
        and ev_credits_delta_fr > ev_exact_attr_fr
        and (ev_credits_delta_fr - ev_exact_attr_fr) <= cent_fr
    ):
        ws_cent_ceiling_cands.append(ev_credits_delta_fr)
    if (
        ev_metered_delta_fr is not None
        and ev_breakdown_delta_fr is not None
        and ev_metered_delta_fr > ev_exact_attr_fr
        and (ev_metered_delta_fr - ev_exact_attr_fr) <= cent_fr
        and (ev_metered_delta_fr - ev_breakdown_delta_fr) <= cent_fr
    ):
        ws_cent_ceiling_cands.append(ev_metered_delta_fr)
    ws_cent_ceiling_fr: Optional[Fraction] = max(ws_cent_ceiling_cands) if ws_cent_ceiling_cands else None
    is_cent_quantized_ws_only = ws_cent_ceiling_fr is not None
    tx_exact_attr_fr = ev_exact_attr_fr
    if ev_credits_delta_fr is not None and (ev_credits_delta_fr - ev_exact_attr_fr) > cent_fr:
        tx_exact_attr_fr = max(tx_exact_attr_fr, ev_credits_delta_fr)
    if ev_metered_delta_fr is not None and (
        ev_breakdown_delta_fr is None
        or (ev_metered_delta_fr - ev_breakdown_delta_fr) > cent_fr
        or (ev_metered_delta_fr - ev_exact_attr_fr) > cent_fr
    ):
        tx_exact_attr_fr = max(tx_exact_attr_fr, ev_metered_delta_fr)
    if not is_cent_quantized_ws_only or Fraction(obs_cost_dec) > ws_cent_ceiling_fr:  # type: ignore[operator]
        tx_exact_attr_fr = max(tx_exact_attr_fr, Fraction(obs_cost_dec))
    if not can_settle_open_hour_hold and (
        not is_cent_quantized_ws_only or Fraction(prior_cost_dec) > ws_cent_ceiling_fr  # type: ignore[operator]
    ):
        tx_exact_attr_fr = max(tx_exact_attr_fr, Fraction(prior_cost_dec))
    tx_attr_cost_increased = (
        tx_exact_attr_fr > Fraction(prior_cost_dec)
        if not is_cent_quantized_ws_only
        else (tx_exact_attr_fr > max(Fraction(p_max_dec), Fraction(prior_row_cmin_dec)))
    )

    eff_req_exp_fr: Optional[Fraction] = None
    req_ver_exp_raw = rec_now.get("billing_required_verified_exposure_exact")
    if req_ver_exp_raw is not None:
        try:
            eff_req_exp_fr = _to_exact_fraction(
                req_ver_exp_raw, "row.billing_required_verified_exposure_exact", strict_positive=True
            )
        except Exception as exc:
            binding_errors.append(f"invalid row billing_required_verified_exposure_exact: {exc}")
    if (cur_is_verified and tx_attr_cost_increased) or (tx_exact_attr_fr > Fraction(p_max_dec)):
        eff_req_exp_fr = max(eff_req_exp_fr, tx_exact_attr_fr) if eff_req_exp_fr is not None else tx_exact_attr_fr
    if eff_req_exp_fr is not None:
        attr_tot_raw = ev_res.get("billing_attributed_app_cost_exact")
        if attr_tot_raw is None:
            binding_errors.append(
                f"provider billing report missing attributed total cost needed to reconcile escalated/invalidated "
                f"exposure (${_exact_fraction_to_decimal_str(eff_req_exp_fr)})"
            )
        else:
            try:
                attr_tot_fr = _to_exact_fraction(attr_tot_raw, "ev_res.billing_attributed_app_cost_exact")
            except Exception as exc:
                binding_errors.append(f"invalid attributed total cost: {exc}")
            else:
                if attr_tot_fr < eff_req_exp_fr:
                    binding_errors.append(
                        f"provider-attributed billing report (${_exact_fraction_to_decimal_str(attr_tot_fr)}) "
                        f"does not reconcile required escalated/invalidated exposure "
                        f"(${_exact_fraction_to_decimal_str(eff_req_exp_fr)})"
                    )

    if raw_summary_policy_violations:
        derived_status = "hold_credit_only_policy_violation"
        derived_reason = "; ".join(
            raw_summary_policy_violations
            + binding_errors
            + ([unclosed_hour_reason] if unclosed_hour_reason else [])
            + ([derived_reason] if derived_reason else [])
        )
    elif binding_errors:
        if derived_status not in HARD_NON_CLEARABLE_BILLING_STATUSES:
            derived_status = "hold_unverifiable_post_run_billing"
        derived_reason = "; ".join(
            binding_errors
            + ([unclosed_hour_reason] if unclosed_hour_reason else [])
            + ([derived_reason] if derived_reason else [])
        )
    elif unclosed_hour_reason is not None:
        if derived_status == "verified_zero_billed_attributed_credit_only":
            derived_status = "hold_unposted_or_unattributable_post_run_billing"
        derived_reason = "; ".join([unclosed_hour_reason] + ([derived_reason] if derived_reason else []))

    # Record posted qualifying compute separately from unresolved container allocation exposure
    # (fixes S2-R27 P0-1, S2-R28 P0-2, S2-R28 P0-3, & S2-R31 P0-1/P0-2):
    # - Container allocation exposure starts strictly at `tm_alloc_start_dt` (NEVER pricing pre-allocation
    #   client queue time!), preserves any exact `post_commit_container_ns`, compares against the EXACT
    #   unrounded duration cost (never promoting $0.786709 to $0.7868 before comparing against 8dp
    #   provider resource rows!), and adds a conservative `+1s` timestamp-precision margin to whole-second
    #   ISO UTC intervals (`alloc_start_utc..auth_end_dt`, capped by `platform_timeout_s`).
    # - Debit container compute exposure ONLY by unambiguous qualifying posted compute (`H100 + CPU + Memory`
    #   in the required UTC hours, excluding duplicated/ambiguous hourly rows and non-compute egress!).
    alloc_to_end_cost_fr = zero_fr
    if tm_alloc_start_dt is not None and auth_end_dt is not None:
        raw_wall_s_fr = max(zero_fr, Fraction(int((auth_end_dt - tm_alloc_start_dt).total_seconds())))
        # Add +1s precision upper bound for floor-truncated whole-second ISO UTC timestamps
        # whenever container exit is bounded by whole-second timestamps (capped at platform_timeout_s).
        alloc_to_end_s_upper_fr = min(
            Fraction(int(row_to_s_auth)),
            raw_wall_s_fr + Fraction(1),
        )
        alloc_to_end_cost_fr = alloc_to_end_s_upper_fr * Fraction(row_rate_dec_auth) / Fraction(3600)
    posted_compute_fr: Optional[Fraction] = None
    raw_posted_compute = ev_res.get("billing_attributed_qualifying_compute_cost_exact")
    if raw_posted_compute is not None:
        try:
            cand_comp = _to_exact_fraction(
                raw_posted_compute, "ev_res.billing_attributed_qualifying_compute_cost_exact"
            )
            if cand_comp >= zero_fr:
                posted_compute_fr = cand_comp
        except Exception:
            posted_compute_fr = None
    posted_total_fr: Optional[Fraction] = None
    raw_posted_total = ev_res.get("billing_attributed_app_cost_exact")
    if raw_posted_total is not None:
        try:
            cand_tot = _to_exact_fraction(raw_posted_total, "ev_res.billing_attributed_app_cost_exact")
            if cand_tot >= zero_fr:
                posted_total_fr = cand_tot
        except Exception:
            posted_total_fr = None
    adverse_rep_fr = zero_fr
    raw_adverse_rep = ev_res.get("billing_report_adverse_exposure_exact")
    if raw_adverse_rep is not None:
        try:
            cand_adv = _to_exact_fraction(raw_adverse_rep, "ev_res.billing_report_adverse_exposure_exact")
            if cand_adv > zero_fr:
                adverse_rep_fr = cand_adv
        except Exception:
            adverse_rep_fr = zero_fr
    alloc_compute_upper_fr = max(
        Fraction(ev_cont_min_dec),
        post_commit_cost_fr,
        alloc_to_end_cost_fr,
    )
    if posted_compute_fr is not None:
        unresolved_compute_fr = max(zero_fr, alloc_compute_upper_fr - posted_compute_fr)
        if tx_exact_attr_fr > Fraction(p_max_dec):
            unresolved_escalated_fr = (
                max(zero_fr, tx_exact_attr_fr - posted_total_fr)
                if posted_total_fr is not None
                else tx_exact_attr_fr
            )
        else:
            unresolved_escalated_fr = zero_fr
        unresolved_adverse_fr = (
            max(zero_fr, adverse_rep_fr - posted_total_fr)
            if (adverse_rep_fr > zero_fr and posted_total_fr is not None)
            else adverse_rep_fr
        )
        unresolved_alloc_fr = max(unresolved_compute_fr, unresolved_escalated_fr, unresolved_adverse_fr)
        posted_attr_exact_str: Optional[str] = _exact_fraction_to_decimal_str(posted_compute_fr)
    else:
        unresolved_alloc_fr = max(alloc_compute_upper_fr, Fraction(p_max_dec), tx_exact_attr_fr, adverse_rep_fr)
        posted_attr_exact_str = None
    unresolved_alloc_exact_str = _exact_fraction_to_decimal_str(unresolved_alloc_fr)

    verified_ok = (
        not raw_summary_policy_violations
        and not binding_errors
        and unclosed_hour_reason is None
        and ev_res.get("billing_compliance_passed") is True
        and derived_status == "verified_zero_billed_attributed_credit_only"
        and post_started_utc is not None
        and ev_app_id is not None
        and durable_owner_or_claim_app_id is not None
        and ev_app_id == durable_owner_or_claim_app_id
        and tm_alloc_start_dt is not None
        and posted_attr_exact_str is not None
        and posted_total_fr is not None
    )
    eff_container_min_exact_str: Optional[str] = (
        _exact_fraction_to_decimal_str(Fraction(ev_cont_min_dec)) if ev_cont_min_dec > zero_dec else None
    )
    return (
        verified_ok,
        derived_status,
        max(ev_cost_dec, zero_dec),
        (post_started_utc if verified_ok else None),
        (ev_app_id if verified_ok else None),
        derived_reason,
        auth_res_start_iso,
        auth_run_end_iso,
        posted_attr_exact_str,
        unresolved_alloc_exact_str,
        eff_post_commit_ns,
        eff_container_min_exact_str,
    )


def reconcile_with_owner_terminal_evidence(
    *,
    guard_root: pathlib.Path,
    ledger_path: pathlib.Path,
    attempt_id: str,
    requested_status: str,
    observed_cost_usd: Union[float, int, Decimal, str],
    note: str = "",
    expected_authority_code_sha256: str = "",
    dispatch_confirmed_not_started: bool = False,
    billing_status: Optional[str] = None,
    billing_evidence: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    Authority-side claim-verified, strict-schema, monotonic, revision-bound, ticket-revoking reconciliation
    (fixes S2-R7..S2-R12 & S2-R20 P0-2):
      - Requires explicit 64-hex `expected_authority_code_sha256` matching stored ledger, ticket (if present),
        AND claim record (if present) BEFORE mutating any row or revoking any ticket.
      - `aborted_before_dispatch`: allowed ONLY from `reserved` (never `claimed`), REQUIRING exact
        `observed_cost_usd == Decimal("0")` (no epsilon) AND explicit `dispatch_confirmed_not_started=True`
        on BOTH first abort AND replay (absence of a claim record alone does NOT prove dispatch never began);
        refuses before any ticket revocation or ledger mutation when evidence conflicts.
      - `completed_ok` / `failed_verified_stopped`: REQUIRES durable matching revision-bound claim record
        (`claimed_utc` AND `<attempt_id>.claim.json`) PLUS strict `gateaudit_terminal_marker_v2`.
      - Transitioning `billing_status` to `verified_zero_billed_attributed_credit_only` (initial OR replay!)
        REQUIRES attempt-bound, cycle-bound `billing_evidence` independently verified INSIDE the authority;
        a caller-supplied status string alone can NEVER clear a HOLD!
      - Uses ONE validated exact rate (`_validated_row_rate_and_exposure`) for conservative owner-duration
        cost floors across BOTH settled AND uncertain stop rows, AND validates the full proposed post-transition
        ledger state BEFORE committing!
    """
    valid_statuses = (
        "completed_ok",
        "failed_verified_stopped",
        "unverified_stop",
        "ambiguous_remote_disconnect",
        "aborted_before_dispatch",
    )
    unrecognized_req_status = (type(requested_status) is not str) or (requested_status not in valid_statuses)
    scalar_validation_errors: list[str] = []
    if note is not None and type(note) is not str:
        scalar_validation_errors.append(
            f"note must be str, got {type(note).__name__}: {note!r}."
        )
    if type(dispatch_confirmed_not_started) is not bool:
        scalar_validation_errors.append(
            f"dispatch_confirmed_not_started must be strict bool, got {dispatch_confirmed_not_started!r}."
        )
    obs_cost_dec: Optional[Decimal] = None
    if observed_cost_usd is None:
        scalar_validation_errors.append("Authority reconcile requires explicit non-None observed_cost_usd.")
    else:
        try:
            obs_cost_cand = _to_exact_decimal(observed_cost_usd, "observed_cost_usd")
            if Fraction(obs_cost_cand) > _MAX_REPRESENTABLE_USD_FRACTION:
                scalar_validation_errors.append(
                    f"observed_cost_usd exceeds finite representable monetary bound: {observed_cost_usd!r}"
                )
            else:
                obs_cost_dec = obs_cost_cand
        except Exception as exc:
            scalar_validation_errors.append(f"Invalid observed_cost_usd: {exc}")
    safe_note_str: str = note if type(note) is str else ""

    # Only fail before the lock when no billing_evidence was supplied; when billing_evidence is present,
    # validate attempt identity + authority revision under the lock and persist/commit any independently
    # established adverse HOLD, higher exposure, or expanded window BEFORE rejecting the malformed caller
    # status/scalar (fixes S2-R23 P0-3 & S2-R24 P0-4)!
    if billing_evidence is None:
        if unrecognized_req_status:
            raise ValueError(f"Unsupported spend ledger terminal/reconciliation status: {requested_status!r}")
        if scalar_validation_errors:
            raise ValueError("; ".join(scalar_validation_errors))

    exp_auth = _require_sha256_hex(expected_authority_code_sha256, "expected_authority_code_sha256")

    lock_path = ledger_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            ledger = _load_validated_ledger(ledger_path, guard_root=guard_root)
            if attempt_id not in ledger["attempts"]:
                if unrecognized_req_status:
                    raise ValueError(f"Unsupported spend ledger terminal/reconciliation status: {requested_status!r}")
                if scalar_validation_errors:
                    raise ValueError("; ".join(scalar_validation_errors))
                raise RuntimeError(f"RECONCILE REFUSED: unknown attempt_id={attempt_id!r}.")
            rec_now = ledger["attempts"][attempt_id]
            cur_status = str(rec_now["status"])
            stored_auth = rec_now.get("authority_code_sha256")
            row_expected_auth = exp_auth
            if stored_auth != exp_auth:
                if (
                    cur_status in ("completed_ok", "failed_verified_stopped")
                    and type(stored_auth) is str
                    and stored_auth in MIGRATED_PRIOR_AUTHORITY_CODE_SHA256
                ):
                    row_expected_auth = stored_auth
                else:
                    raise RuntimeError(
                        f"RECONCILE REFUSED: stored attempt authority_code_sha256={stored_auth!r} "
                        f"!= expected {exp_auth!r}."
                    )
            exp_mode = str(rec_now["mode"])
            exp_timeout_s, eff_rate_dec, _, _, p_max_dec = _validated_row_rate_and_exposure(rec_now, attempt_id)
            tk_ok, tk_reason = _verify_matching_ticket_record(
                guard_root,
                attempt_id=attempt_id,
                expected_mode=exp_mode,
                expected_authority_code_sha256=row_expected_auth,
                expected_platform_timeout_s=exp_timeout_s,
                expected_projected_max_usd_dec=p_max_dec,
                expected_caller_budget_cap_usd_exact=rec_now.get("caller_budget_cap_usd_exact"),
                expected_remaining_free_credit_usd_exact=rec_now.get("remaining_free_credit_usd_exact"),
                expected_billing_pre_ledger_state_sha256=rec_now.get("billing_pre_ledger_state_sha256"),
                expected_billing_pre_raw_summary_sha256=rec_now.get("billing_pre_raw_summary_sha256"),
                require_exact_pre_snapshot_match=bool(rec_now.get("billing_pre_snapshot_explicit") is True),
            )
            if not tk_ok:
                raise RuntimeError(f"RECONCILE REFUSED: {tk_reason}.")
            if (guard_root / "claimed" / f"{attempt_id}.claim.json").exists():
                cl_ok_pre, cl_reason_pre = _verify_matching_claim_record(
                    guard_root,
                    attempt_id=attempt_id,
                    expected_mode=exp_mode,
                    expected_authority_code_sha256=row_expected_auth,
                    expected_platform_timeout_s=exp_timeout_s,
                    expected_projected_max_usd_dec=p_max_dec,
                    expected_modal_app_id=rec_now.get("modal_app_id"),
                    expected_claimed_utc=(
                        rec_now.get("claimed_utc") if _is_valid_iso_utc(rec_now.get("claimed_utc")) else None
                    ),
                )
                if not cl_ok_pre:
                    raise RuntimeError(f"RECONCILE REFUSED: {cl_reason_pre}.")

            reserved_max_dec = p_max_dec
            prior_cost_dec = _prior_exact_cost_dec(rec_now, attempt_id)
            term_path = guard_root / "terminal" / f"{attempt_id}.json"
            opt_owner_min_dec = _extract_optional_owner_duration_floor_dec(
                guard_root,
                attempt_id=attempt_id,
                expected_mode=exp_mode,
                eff_rate_dec=eff_rate_dec,
                strict_corrupt=False,
            )

            if unrecognized_req_status or scalar_validation_errors:
                # Persist independently verified adverse billing evidence BEFORE rejecting an
                # unrecognized requested_status or malformed caller scalar on an already-claimed/
                # finalized attempt (fixes S2-R23 P0-3 & S2-R24 P0-4)!
                reject_reason_parts: list[str] = []
                if unrecognized_req_status:
                    reject_reason_parts.append(
                        f"Unsupported spend ledger terminal/reconciliation status: {requested_status!r}"
                    )
                reject_reason_parts.extend(scalar_validation_errors)
                reject_reason_msg = "; ".join(reject_reason_parts)

                if cur_status not in ("reserved", "aborted_before_dispatch") and billing_evidence is not None:
                    eff_obs_for_ev = obs_cost_dec if obs_cost_dec is not None else prior_cost_dec
                    (
                        _ur_ok,
                        ur_derived_bst,
                        ur_cost_dec,
                        _ur_ps,
                        _ur_app,
                        _ur_rsn,
                        ur_win_start,
                        ur_win_end,
                        ur_posted_exact,
                        ur_unres_exact,
                        ur_pc_ns,
                        ur_cmin_exact,
                    ) = _verify_billing_evidence_at_authority(
                        guard_root=guard_root,
                        ledger=ledger,
                        attempt_id=attempt_id,
                        rec_now=rec_now,
                        p_max_dec=p_max_dec,
                        obs_cost_dec=eff_obs_for_ev,
                        prior_cost_dec=prior_cost_dec,
                        owner_min_dec=opt_owner_min_dec,
                        billing_evidence=billing_evidence,
                        now_utc=now_utc,
                    )
                    ur_adv_bst = (
                        ur_derived_bst
                        if (ur_derived_bst in BLOCKING_BILLING_STATUSES and ur_derived_bst != "pending_run")
                        else None
                    )
                    ur_cmin_dec_val = (
                        _to_exact_decimal(ur_cmin_exact, "ur_cmin_exact") if ur_cmin_exact is not None else Decimal("0")
                    )
                    ur_target_cost = max(
                        eff_obs_for_ev,
                        ur_cost_dec,
                        prior_cost_dec,
                        ur_cmin_dec_val,
                        (reserved_max_dec if cur_status == "claimed" else Decimal("0")),
                    )
                    _ur_sev = {
                        "verified_zero_billed_attributed_credit_only": 0,
                        "hold_unposted_or_unattributable_post_run_billing": 1,
                        "hold_unverifiable_post_run_billing": 2,
                        "hold_cumulative_budget_ceiling_exceeded": 3,
                        "hold_credit_only_policy_violation": 4,
                    }
                    cur_bst_ur = str(rec_now.get("billing_status") or "pending_run")
                    ur_stronger_hold = ur_adv_bst is not None and (
                        cur_status == "claimed"
                        or _ur_sev.get(ur_adv_bst, 0) > _ur_sev.get(cur_bst_ur, 0)
                    )
                    prior_ws_ur = rec_now.get("billing_window_start_utc")
                    prior_we_ur = rec_now.get("billing_window_end_utc")
                    ur_win_expanded = (
                        (
                            _is_valid_iso_utc(ur_win_start)
                            and (
                                not _is_valid_iso_utc(prior_ws_ur)
                                or _parse_strict_iso_utc(ur_win_start, "ur_win_start")
                                < _parse_strict_iso_utc(prior_ws_ur, "prior_ws_ur")
                            )
                        )
                        or (
                            _is_valid_iso_utc(ur_win_end)
                            and (
                                not _is_valid_iso_utc(prior_we_ur)
                                or _parse_strict_iso_utc(ur_win_end, "ur_win_end")
                                > _parse_strict_iso_utc(prior_we_ur, "prior_we_ur")
                            )
                        )
                    )
                    prior_pc_ur = rec_now.get("billing_post_commit_container_ns")
                    prior_cm_ur = rec_now.get("billing_container_min_cost_usd_exact")
                    ur_floor_increased = (
                        (ur_pc_ns is not None and (type(prior_pc_ur) is not int or ur_pc_ns > prior_pc_ur))
                        or (
                            ur_cmin_exact is not None
                            and (
                                prior_cm_ur is None
                                or _to_exact_fraction(ur_cmin_exact, "ur_cmin") > _to_exact_fraction(prior_cm_ur, "prior_cm_ur")
                            )
                        )
                    )
                    if ur_stronger_hold or ur_target_cost > prior_cost_dec or ur_win_expanded or ur_floor_increased:
                        ur_persist_status = "unverified_stop" if cur_status == "claimed" else cur_status
                        ur_persisted = _apply_reconcile_locked(
                            ledger_path=ledger_path,
                            ledger=ledger,
                            attempt_id=attempt_id,
                            status=ur_persist_status,
                            req_cost=ur_target_cost,
                            caller_observed_cost_usd=ur_target_cost,
                            note=safe_note_str,
                            estimated_run_cost_usd=ur_target_cost,
                            guard_root=guard_root,
                            dispatch_confirmed_not_started=False,
                            billing_status=None,
                            adverse_discovered_billing_status=ur_adv_bst,
                            billing_posted_attributed_cost_exact=ur_posted_exact,
                            billing_unresolved_allocation_exposure_exact=ur_unres_exact,
                            has_billing_evidence=True,
                            observed_window_start_utc=ur_win_start,
                            observed_window_end_utc=ur_win_end,
                            observed_post_commit_container_ns=ur_pc_ns,
                            observed_container_min_cost_exact=ur_cmin_exact,
                            now_utc=now_utc,
                        )
                        raise ReconcileRejectedAfterAdversePersistError(
                            f"{reject_reason_msg} (independently established adverse billing evidence was persisted).",
                            persisted_entry=ur_persisted,
                        )
                raise ValueError(reject_reason_msg)

            assert obs_cost_dec is not None
            if cur_status in FINALIZED_TERMINAL_STATUSES:
                replay_cost_dec = obs_cost_dec
                ev_verified = False
                ev_post_start_utc: Optional[str] = None
                ev_app_id: Optional[str] = None
                ev_refusal_reason: Optional[str] = None
                ev_adverse_status: Optional[str] = None
                ev_win_start_utc: Optional[str] = None
                ev_win_end_utc: Optional[str] = None
                ev_posted_exact: Optional[str] = None
                ev_unres_exact: Optional[str] = None
                ev_pc_ns: Optional[int] = None
                ev_cmin_exact: Optional[str] = (
                    _exact_fraction_to_decimal_str(Fraction(opt_owner_min_dec))
                    if (cur_status != "aborted_before_dispatch" and opt_owner_min_dec > Decimal("0"))
                    else None
                )
                # Even on evidence-free finalized replays, inspect durable terminal marker bounds
                # so an expanded durable marker window invalidates stale clearance (fixes S2-R25 P0-2)!
                if cur_status != "aborted_before_dispatch" and term_path.is_file():
                    try:
                        tm_rp = loads_json_durable(term_path.read_text(encoding="utf-8"))
                        if isinstance(tm_rp, dict):
                            if _is_valid_iso_utc(tm_rp.get("alloc_start_utc")):
                                ev_win_start_utc = str(tm_rp["alloc_start_utc"])
                            if _is_valid_iso_utc(tm_rp.get("terminal_utc")):
                                ev_win_end_utc = str(tm_rp["terminal_utc"])
                    except Exception:
                        pass
                if cur_status != "aborted_before_dispatch" and (
                    billing_evidence is not None
                    or (
                        billing_status == "verified_zero_billed_attributed_credit_only"
                        and (
                            str(rec_now.get("billing_status") or "") != "verified_zero_billed_attributed_credit_only"
                            or obs_cost_dec > prior_cost_dec
                        )
                    )
                ):
                    (
                        ev_verified,
                        ev_derived_status,
                        ev_cost_dec,
                        ev_post_start_utc,
                        ev_app_id,
                        ev_reason,
                        ev_win_start_ev,
                        ev_win_end_ev,
                        ev_posted_exact,
                        ev_unres_exact,
                        ev_pc_ns,
                        ev_cmin_exact_ev,
                    ) = _verify_billing_evidence_at_authority(
                        guard_root=guard_root,
                        ledger=ledger,
                        attempt_id=attempt_id,
                        rec_now=rec_now,
                        p_max_dec=p_max_dec,
                        obs_cost_dec=obs_cost_dec,
                        prior_cost_dec=prior_cost_dec,
                        owner_min_dec=opt_owner_min_dec,
                        billing_evidence=billing_evidence,
                        now_utc=now_utc,
                    )
                    if ev_cmin_exact_ev is not None:
                        ev_cmin_exact = ev_cmin_exact_ev
                    if ev_win_start_ev is not None:
                        ev_win_start_utc = ev_win_start_ev
                    if ev_win_end_ev is not None:
                        ev_win_end_utc = ev_win_end_ev
                    if billing_evidence is not None:
                        replay_cost_dec = max(replay_cost_dec, ev_cost_dec)
                    if not ev_verified:
                        ev_refusal_reason = ev_reason
                        if billing_evidence is not None and ev_derived_status in BLOCKING_BILLING_STATUSES:
                            ev_adverse_status = ev_derived_status
                return _apply_reconcile_locked(
                    ledger_path=ledger_path,
                    ledger=ledger,
                    attempt_id=attempt_id,
                    status=requested_status,
                    req_cost=replay_cost_dec,
                    caller_observed_cost_usd=obs_cost_dec,
                    note=note,
                    estimated_run_cost_usd=(Decimal("0") if cur_status == "aborted_before_dispatch" else replay_cost_dec),
                    guard_root=guard_root,
                    dispatch_confirmed_not_started=dispatch_confirmed_not_started,
                    billing_status=billing_status,
                    billing_clearance_verified_by_authority=ev_verified,
                    billing_verified_post_queried_utc=ev_post_start_utc,
                    billing_attributed_app_id=ev_app_id,
                    billing_posted_attributed_cost_exact=ev_posted_exact,
                    billing_unresolved_allocation_exposure_exact=ev_unres_exact,
                    clearance_refusal_reason=ev_refusal_reason,
                    adverse_discovered_billing_status=ev_adverse_status,
                    has_billing_evidence=(billing_evidence is not None),
                    observed_window_start_utc=ev_win_start_utc,
                    observed_window_end_utc=ev_win_end_utc,
                    observed_post_commit_container_ns=ev_pc_ns,
                    observed_container_min_cost_exact=ev_cmin_exact,
                    billing_settled_by_authority_code_sha256=exp_auth,
                    now_utc=now_utc,
                )

            eff_status = requested_status
            eff_cost_dec = max(prior_cost_dec, obs_cost_dec)
            est_cost_dec = obs_cost_dec
            cost_basis = "conservative_reserved_ceiling_held_without_attempt_invoice"
            eff_note = note
            revoke_ticket = False
            eff_owner_min_dec = opt_owner_min_dec

            if requested_status in ("completed_ok", "failed_verified_stopped"):
                claim_ok, claim_reason = _verify_matching_claim_record(
                    guard_root,
                    attempt_id=attempt_id,
                    expected_mode=exp_mode,
                    expected_authority_code_sha256=exp_auth,
                    expected_platform_timeout_s=exp_timeout_s,
                    expected_projected_max_usd_dec=p_max_dec,
                    expected_modal_app_id=rec_now.get("modal_app_id"),
                    expected_claimed_utc=(
                        rec_now.get("claimed_utc") if _is_valid_iso_utc(rec_now.get("claimed_utc")) else None
                    ),
                )
                if not claim_ok or rec_now.get("claimed_utc") is None:
                    eff_status = "unverified_stop"
                    eff_cost_dec = max(eff_cost_dec, opt_owner_min_dec, reserved_max_dec)
                    est_cost_dec = max(est_cost_dec, opt_owner_min_dec, reserved_max_dec)
                    eff_note = (
                        f"authority_forced_unverified_stop: unclaimed reservation cannot settle cleanly "
                        f"(claimed_utc={rec_now.get('claimed_utc')!r}, {claim_reason}); {note}"
                    ).strip("; ")
                elif not term_path.is_file():
                    eff_status = "unverified_stop"
                    eff_cost_dec = max(eff_cost_dec, reserved_max_dec)
                    est_cost_dec = max(est_cost_dec, reserved_max_dec)
                    eff_note = f"authority_forced_unverified_stop: missing owner terminal marker {term_path.name}; {note}".strip("; ")
                else:
                    try:
                        tm = loads_json_durable(term_path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        tm = None
                        clean_ok, fail_reason, owner_dur_frac = False, f"unreadable terminal marker: {exc}", Fraction(0)
                    else:
                        clean_ok, fail_reason, owner_dur_frac = _validate_owner_terminal_marker(
                            tm, attempt_id=attempt_id, expected_mode=exp_mode
                        )
                    owner_min_dec = max(
                        opt_owner_min_dec,
                        _exact_fraction_to_decimal(owner_dur_frac * Fraction(eff_rate_dec) / Fraction(3600)),
                    )
                    eff_owner_min_dec = owner_min_dec
                    est_cost_dec = max(obs_cost_dec, owner_min_dec)
                    # Keep estimated run cost distinct from invoice settlement, and NEVER release
                    # unverified headroom back into the cumulative cap from a non-invoice estimate!
                    eff_cost_dec = max(eff_cost_dec, owner_min_dec, reserved_max_dec)
                    cost_basis = "estimated_duration_and_workspace_delta_not_attempt_invoice_full_reservation_held"
                    if not clean_ok:
                        eff_status = "unverified_stop"
                        eff_cost_dec = max(eff_cost_dec, owner_min_dec, reserved_max_dec)
                        eff_note = f"authority_forced_unverified_stop: {fail_reason}; {note}".strip("; ")
                    elif requested_status == "completed_ok" and not (
                        tm["ok"] is True
                        and tm["driver_rc"] == 0
                        and tm["driver_timed_out"] is False
                        and tm["final_summary_present"] is True
                        and tm["fatal_error"] is None
                    ):
                        eff_status = "failed_verified_stopped"
                        eff_note = (
                            f"authority_downgraded_to_failed_verified_stopped: ok={tm['ok']}, rc={tm['driver_rc']}, "
                            f"timed_out={tm['driver_timed_out']}, summary={tm['final_summary_present']}; {note}"
                        ).strip("; ")
            elif requested_status in ("ambiguous_remote_disconnect", "unverified_stop"):
                eff_cost_dec = max(eff_cost_dec, opt_owner_min_dec, reserved_max_dec)
                est_cost_dec = max(est_cost_dec, opt_owner_min_dec, reserved_max_dec)
            elif requested_status == "aborted_before_dispatch":
                claim_path = guard_root / "claimed" / f"{attempt_id}.claim.json"
                if cur_status != "reserved" or rec_now.get("claimed_utc") is not None or claim_path.exists() or term_path.exists():
                    eff_status = "unverified_stop"
                    eff_cost_dec = max(eff_cost_dec, opt_owner_min_dec, reserved_max_dec)
                    est_cost_dec = max(est_cost_dec, opt_owner_min_dec, reserved_max_dec)
                    eff_note = f"authority_forced_unverified_stop: cannot abort status={cur_status!r} / claimed={claim_path.exists()}; {note}".strip("; ")
                else:
                    if (
                        rec_now.get("reconciled_cost_usd") is not None
                        or rec_now.get("estimated_run_cost_usd") is not None
                        or rec_now.get("reconciled_utc") is not None
                        or prior_cost_dec != Decimal("0")
                    ):
                        raise RuntimeError(
                            f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} contradicts stored cost/"
                            f"reconciliation evidence (reconciled={rec_now.get('reconciled_cost_usd')!r}, "
                            f"estimated={rec_now.get('estimated_run_cost_usd')!r}); reservation remains blocking and ticket untouched."
                        )
                    if obs_cost_dec != Decimal("0"):
                        raise RuntimeError(
                            f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} requires exact $0.00 "
                            f"observed_cost_usd (got ${obs_cost_dec}); reservation remains blocking and ticket untouched."
                        )
                    if dispatch_confirmed_not_started is not True:
                        raise RuntimeError(
                            f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} requires explicit "
                            f"dispatch_confirmed_not_started=True (absence of a claim record alone does not prove "
                            f"dispatch never began); reservation remains blocking and ticket untouched."
                        )
                    if billing_status is not None and billing_status != "not_applicable_zero_dispatch":
                        raise RuntimeError(
                            f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} contradicts "
                            f"billing_status={billing_status!r} (expected None or 'not_applicable_zero_dispatch'); "
                            f"reservation remains blocking and ticket untouched."
                        )
                    if billing_evidence is not None:
                        raise RuntimeError(
                            f"RECONCILE REFUSED: aborted_before_dispatch for {attempt_id!r} contradicts supplied "
                            f"billing_evidence (zero-dispatch abort cannot carry run billing evidence); "
                            f"reservation remains blocking and ticket untouched."
                        )
                    revoke_ticket = True
                    est_cost_dec = Decimal("0")
                    eff_cost_dec = Decimal("0")
                    cost_basis = "unclaimed_ticket_revoked_confirmed_zero_dispatch"

            ev_verified_init = False
            ev_post_start_init: Optional[str] = None
            ev_app_id_init: Optional[str] = None
            ev_refusal_init: Optional[str] = None
            ev_adverse_init: Optional[str] = None
            ev_win_start_init: Optional[str] = None
            ev_win_end_init: Optional[str] = None
            ev_posted_init: Optional[str] = None
            ev_unres_init: Optional[str] = None
            ev_pc_ns_init: Optional[int] = None
            ev_cmin_init: Optional[str] = (
                _exact_fraction_to_decimal_str(Fraction(eff_owner_min_dec))
                if (eff_status != "aborted_before_dispatch" and eff_owner_min_dec > Decimal("0"))
                else None
            )
            if eff_status != "aborted_before_dispatch" and (
                billing_evidence is not None or billing_status == "verified_zero_billed_attributed_credit_only"
            ):
                (
                    ev_verified_init,
                    ev_derived_init,
                    ev_cost_init,
                    ev_post_start_init,
                    ev_app_id_init,
                    ev_reason_init,
                    ev_win_start_init,
                    ev_win_end_init,
                    ev_posted_init,
                    ev_unres_init,
                    ev_pc_ns_init,
                    ev_cmin_init_ev,
                ) = _verify_billing_evidence_at_authority(
                    guard_root=guard_root,
                    ledger=ledger,
                    attempt_id=attempt_id,
                    rec_now=rec_now,
                    p_max_dec=p_max_dec,
                    obs_cost_dec=obs_cost_dec,
                    prior_cost_dec=prior_cost_dec,
                    owner_min_dec=eff_owner_min_dec,
                    billing_evidence=billing_evidence,
                    now_utc=now_utc,
                )
                if ev_cmin_init_ev is not None:
                    ev_cmin_init = ev_cmin_init_ev
                if billing_evidence is not None:
                    eff_cost_dec = max(eff_cost_dec, ev_cost_init)
                    est_cost_dec = max(est_cost_dec, ev_cost_init)
                if not ev_verified_init:
                    ev_refusal_init = ev_reason_init
                    if billing_evidence is not None and ev_derived_init in BLOCKING_BILLING_STATUSES:
                        ev_adverse_init = ev_derived_init

            if revoke_ticket:
                # Validate proposed post-abort ledger BEFORE unlinking ticket so rejection leaves ticket untouched!
                pre_cand = copy.deepcopy(ledger)
                pre_entry = pre_cand["attempts"][attempt_id]
                pre_entry["status"] = "aborted_before_dispatch"
                pre_entry["billing_status"] = "not_applicable_zero_dispatch"
                pre_entry["dispatch_confirmed_not_started"] = True
                pre_entry["reconciled_cost_usd"] = 0.0
                pre_entry["reconciled_cost_usd_exact"] = "0"
                pre_entry["estimated_run_cost_usd"] = 0.0
                pre_entry["invoice_verified"] = False
                pre_entry["reconciled_utc"] = (
                    now_utc.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if now_utc is not None
                    else _utc_now_iso()
                )
                _validate_ledger_dict(
                    pre_cand,
                    guard_root=guard_root,
                    ledger_label=str(ledger_path),
                    ignore_ticket_attempt_id=attempt_id,
                )
                ticket_path = guard_root / "tickets" / f"{attempt_id}.json"
                if ticket_path.exists():
                    ticket_path.unlink()

            return _apply_reconcile_locked(
                ledger_path=ledger_path,
                ledger=ledger,
                attempt_id=attempt_id,
                status=eff_status,
                req_cost=(Decimal("0") if eff_status == "aborted_before_dispatch" else eff_cost_dec),
                note=eff_note,
                estimated_run_cost_usd=est_cost_dec,
                cost_basis=cost_basis,
                guard_root=guard_root,
                dispatch_confirmed_not_started=dispatch_confirmed_not_started,
                billing_status=("not_applicable_zero_dispatch" if eff_status == "aborted_before_dispatch" else billing_status),
                billing_clearance_verified_by_authority=ev_verified_init,
                billing_verified_post_queried_utc=ev_post_start_init,
                billing_attributed_app_id=ev_app_id_init,
                billing_posted_attributed_cost_exact=ev_posted_init,
                billing_unresolved_allocation_exposure_exact=ev_unres_init,
                clearance_refusal_reason=ev_refusal_init,
                adverse_discovered_billing_status=ev_adverse_init,
                has_billing_evidence=(billing_evidence is not None),
                observed_window_start_utc=ev_win_start_init,
                observed_window_end_utc=ev_win_end_init,
                observed_post_commit_container_ns=ev_pc_ns_init,
                observed_container_min_cost_exact=ev_cmin_init,
                now_utc=now_utc,
            )
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def build_volume_admission_ticket(
    *,
    attempt_id: str,
    mode: str,
    max_allocation_minutes: int,
    platform_timeout_s: int,
    projected_max_usd: float,
    ticket_token: str,
    ttl_seconds: float = 900.0,
    authority_code_sha256: str = "",
    caller_budget_cap_usd: Union[float, int, Decimal, str] = HARD_MAX_PATH_D_BUDGET_USD,
    remaining_free_credit_usd: Optional[Union[float, int, Decimal, str]] = None,
    billing_pre_queried_utc: Optional[str] = None,
    billing_pre_cycle_month: Optional[str] = None,
    billing_pre_ledger_state_sha256: Optional[str] = None,
    billing_pre_raw_summary_sha256: Optional[str] = None,
    now_utc: Optional[datetime.datetime] = None,
    max_pre_snapshot_age_s: int = MAX_PRE_BILLING_SNAPSHOT_AGE_SECONDS,
    require_explicit_pre_snapshot: bool = False,
) -> Dict[str, Any]:
    auth_sha = _require_sha256_hex(authority_code_sha256, "authority_code_sha256")
    cap_fr = _to_exact_fraction(caller_budget_cap_usd, "caller_budget_cap_usd", strict_positive=True)
    hard_cum_fr = _to_exact_fraction(_max_budget_for_mode(mode), "HARD_MAX_BUDGET_USD", strict_positive=True)
    eff_cap_fr = min(cap_fr, hard_cum_fr)
    now_dt = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=datetime.timezone.utc)
    now_dt = now_dt.astimezone(datetime.timezone.utc)
    now_ep = now_dt.timestamp()
    explicit_pre_snap = (
        (billing_pre_queried_utc is not None)
        or (billing_pre_cycle_month is not None)
        or (billing_pre_ledger_state_sha256 is not None)
        or (billing_pre_raw_summary_sha256 is not None)
    )
    if require_explicit_pre_snapshot and (
        not billing_pre_queried_utc
        or not billing_pre_cycle_month
        or not billing_pre_ledger_state_sha256
        or not billing_pre_raw_summary_sha256
        or remaining_free_credit_usd is None
    ):
        raise RuntimeError(
            "BILLING GUARD REFUSED: ticket creation requires explicit billing_pre_queried_utc, "
            "billing_pre_cycle_month, billing_pre_ledger_state_sha256, billing_pre_raw_summary_sha256, "
            "and remaining_free_credit_usd."
        )
    if billing_pre_ledger_state_sha256 is not None:
        _require_sha256_hex(billing_pre_ledger_state_sha256, "billing_pre_ledger_state_sha256")
    if billing_pre_raw_summary_sha256 is not None:
        _require_sha256_hex(billing_pre_raw_summary_sha256, "billing_pre_raw_summary_sha256")
    rem_free_ex: Optional[str] = None
    if remaining_free_credit_usd is not None:
        rem_free_ex = _exact_fraction_to_decimal_str(
            _to_exact_fraction(remaining_free_credit_usd, "remaining_free_credit_usd")
        )
    eff_pre_q = billing_pre_queried_utc if billing_pre_queried_utc is not None else now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_pre_cm = billing_pre_cycle_month if billing_pre_cycle_month is not None else now_dt.strftime("%Y-%m")
    snap_dt, snap_deadline_dt, snap_deadline_ep = _validate_pre_billing_snapshot_window(
        pre_queried_utc=eff_pre_q,
        pre_cycle_month=eff_pre_cm,
        platform_timeout_s=int(platform_timeout_s),
        now_dt=now_dt,
        max_age_s=max_pre_snapshot_age_s,
        context_label="BILLING GUARD REFUSED",
    )
    eff_expires_ep = min(now_ep + float(ttl_seconds), snap_deadline_ep)
    ticket_out: Dict[str, Any] = {
        "version": "gateaudit_admission_ticket_v2",
        "attempt_id": attempt_id,
        "mode": mode,
        "max_allocation_minutes": int(max_allocation_minutes),
        "platform_timeout_s": int(platform_timeout_s),
        "projected_max_usd": float(_ceil_usd4(_to_exact_decimal(projected_max_usd, "projected_max_usd", strict_positive=True))),
        "caller_budget_cap_usd_exact": _exact_fraction_to_decimal_str(eff_cap_fr),
        "ticket_token": ticket_token,
        "authority_code_sha256": auth_sha,
        "billing_pre_queried_utc": snap_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "billing_pre_cycle_month": eff_pre_cm,
        "billing_pre_expires_utc": snap_deadline_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "billing_pre_expires_epoch": round(snap_deadline_ep, 3),
        "billing_pre_snapshot_explicit": bool(explicit_pre_snap or require_explicit_pre_snapshot),
        "issued_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_epoch": round(now_ep, 3),
        "expires_epoch": round(eff_expires_ep, 3),
    }
    if rem_free_ex is not None:
        ticket_out["remaining_free_credit_usd_exact"] = rem_free_ex
    if billing_pre_ledger_state_sha256 is not None:
        ticket_out["billing_pre_ledger_state_sha256"] = billing_pre_ledger_state_sha256
    if billing_pre_raw_summary_sha256 is not None:
        ticket_out["billing_pre_raw_summary_sha256"] = billing_pre_raw_summary_sha256
    return ticket_out


def _validate_ticket_pre_snapshot_and_expiry(
    ticket: Mapping[str, Any],
    *,
    attempt_id: str,
    platform_timeout_s: int,
    now_val: float,
    ledger_entry: Optional[Mapping[str, Any]] = None,
) -> None:
    """Re-verify ticket expiry AND bound pre-run billing snapshot cycle/age/headroom at `now_val` (S2-R19 P0-3a)."""
    raw_exp = ticket.get("expires_epoch")
    if (
        type(raw_exp) is bool
        or not isinstance(raw_exp, (int, float, Decimal))
        or not math.isfinite(float(raw_exp))
        or now_val > float(raw_exp)
    ):
        raise RuntimeError(f"ADMISSION REFUSED: ticket expired or invalid for attempt_id={attempt_id!r}.")
    now_dt = datetime.datetime.fromtimestamp(now_val, tz=datetime.timezone.utc)
    tk_pre_q = ticket.get("billing_pre_queried_utc")
    tk_pre_cm = ticket.get("billing_pre_cycle_month")
    tk_pre_exp_ep = ticket.get("billing_pre_expires_epoch")
    if (
        type(tk_pre_exp_ep) is bool
        or not isinstance(tk_pre_exp_ep, (int, float, Decimal))
        or not math.isfinite(float(tk_pre_exp_ep))
        or now_val > float(tk_pre_exp_ep)
    ):
        raise RuntimeError(
            f"ADMISSION REFUSED: ticket pre-run billing snapshot expired or invalid for attempt_id={attempt_id!r}."
        )
    _validate_pre_billing_snapshot_window(
        pre_queried_utc=tk_pre_q,
        pre_cycle_month=tk_pre_cm,
        platform_timeout_s=platform_timeout_s,
        now_dt=now_dt,
        context_label="ADMISSION REFUSED",
    )
    if ledger_entry is not None:
        row_pre_q = ledger_entry.get("billing_pre_queried_utc")
        row_pre_cm = ledger_entry.get("billing_pre_cycle_month")
        row_pre_exp_ep = ledger_entry.get("billing_pre_expires_epoch")
        if (
            type(row_pre_exp_ep) is bool
            or not isinstance(row_pre_exp_ep, (int, float, Decimal))
            or not math.isfinite(float(row_pre_exp_ep))
            or now_val > float(row_pre_exp_ep)
        ):
            raise RuntimeError(
                f"ADMISSION REFUSED: ledger pre-run billing snapshot expired or invalid for attempt_id={attempt_id!r}."
            )
        _validate_pre_billing_snapshot_window(
            pre_queried_utc=row_pre_q,
            pre_cycle_month=row_pre_cm,
            platform_timeout_s=platform_timeout_s,
            now_dt=now_dt,
            context_label="ADMISSION REFUSED",
        )
        if tk_pre_cm != row_pre_cm:
            raise RuntimeError(
                f"ADMISSION REFUSED: ticket billing_pre_cycle_month ({tk_pre_cm!r}) != ledger ({row_pre_cm!r})."
            )
        if (
            ticket.get("billing_pre_snapshot_explicit") is True
            or ledger_entry.get("billing_pre_snapshot_explicit") is True
        ) and tk_pre_q != row_pre_q:
            raise RuntimeError(
                f"ADMISSION REFUSED: ticket billing_pre_queried_utc ({tk_pre_q!r}) != ledger ({row_pre_q!r})."
            )


def claim_volume_admission_ticket(
    *,
    guard_root: pathlib.Path,
    attempt_id: str,
    expected_mode: str,
    expected_max_allocation_minutes: int,
    expected_ticket_token: str,
    ledger_path: Optional[pathlib.Path] = None,
    now_epoch: Optional[float] = None,
    expected_authority_code_sha256: str = "",
    modal_app_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Authority-enforced single-use admission transition (`reserved -> claimed`):
      - Requires explicit 64-hex `expected_authority_code_sha256` matching ticket AND ledger entry.
      - Validates ticket fields via `loads_json_durable`, authoritative exact-Fraction exposure bounds,
        cryptographic token, expiry, bound pre-run billing snapshot freshness/cycle/headroom/raw-hash,
        AND mandatory persisted caller budget cap!
      - Atomically creates revision-bound `<attempt_id>.claim.json` via `O_CREAT | O_EXCL` (persisting
        the container's `modal_app_id` when available), validates the post-claim ledger state, and
        transitions ledger status to `"claimed"` with `claimed_utc`.
    """
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise RuntimeError(f"ADMISSION REFUSED: invalid attempt_id={attempt_id!r}.")
    if not expected_ticket_token or len(expected_ticket_token) < 16:
        raise RuntimeError("ADMISSION REFUSED: missing or invalid single-use ticket_token.")
    clean_modal_app_id: Optional[str] = None
    if modal_app_id is not None:
        if type(modal_app_id) is not str or not modal_app_id.strip():
            raise RuntimeError(f"ADMISSION REFUSED: invalid modal_app_id={modal_app_id!r}.")
        clean_modal_app_id = modal_app_id.strip()
    exp_auth = _require_sha256_hex(expected_authority_code_sha256, "expected_authority_code_sha256")
    ticket_path = guard_root / "tickets" / f"{attempt_id}.json"
    if not ticket_path.is_file():
        raise RuntimeError(
            f"ADMISSION REFUSED: single-use ticket missing or revoked at {ticket_path}. "
            f"Direct remote invocation or claiming a cancelled reservation is forbidden."
        )
    try:
        ticket = loads_json_durable(ticket_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"ADMISSION REFUSED: unreadable or duplicate-key ticket at {ticket_path}: {exc}") from exc
    if not isinstance(ticket, dict):
        raise RuntimeError("ADMISSION REFUSED: ticket JSON must be an object.")
    if ticket.get("version") != "gateaudit_admission_ticket_v2":
        raise RuntimeError(f"ADMISSION REFUSED: invalid ticket version: {ticket.get('version')!r}")
    if ticket.get("attempt_id") != attempt_id:
        raise RuntimeError("ADMISSION REFUSED: ticket attempt_id mismatch.")
    if ticket.get("mode") != expected_mode:
        raise RuntimeError(f"ADMISSION REFUSED: ticket mode={ticket.get('mode')!r} != {expected_mode!r}.")
    t_mins = ticket.get("max_allocation_minutes")
    if type(t_mins) is not int or t_mins != int(expected_max_allocation_minutes):
        raise RuntimeError("ADMISSION REFUSED: ticket max_allocation_minutes mismatch.")
    exp_timeout_s, _, _, min_ceil_dec = compute_authoritative_exposure_exact(expected_mode)
    t_to = ticket.get("platform_timeout_s")
    if type(t_to) is not int or t_to != exp_timeout_s:
        raise RuntimeError(
            f"ADMISSION REFUSED: ticket platform_timeout_s={t_to!r} != {exp_timeout_s}."
        )
    raw_usd = ticket.get("projected_max_usd")
    if type(raw_usd) is bool or not isinstance(raw_usd, (int, float, Decimal)):
        raise RuntimeError(f"ADMISSION REFUSED: invalid ticket projected_max_usd={raw_usd!r}.")
    try:
        t_usd_dec = _require_canonical_usd4(
            _to_exact_decimal(raw_usd, "ticket.projected_max_usd", strict_positive=True),
            "ticket.projected_max_usd",
            err_prefix="ADMISSION REFUSED",
        )
        t_usd_fr = Fraction(t_usd_dec)
    except Exception as exc:
        raise RuntimeError(f"ADMISSION REFUSED: invalid ticket projected_max_usd={raw_usd!r}: {exc}") from exc
    single_cap_dec = Decimal(str(HARD_MAX_SINGLE_RUN_USD))
    single_cap_fr = Fraction(single_cap_dec)
    if t_usd_fr < Fraction(min_ceil_dec) or t_usd_fr > single_cap_fr:
        raise RuntimeError(
            f"ADMISSION REFUSED: ticket projected_max_usd=${_exact_fraction_to_decimal_str(t_usd_fr)} outside authoritative range "
            f"[${min_ceil_dec}, ${single_cap_dec}]."
        )
    if ticket.get("ticket_token") != expected_ticket_token:
        raise RuntimeError("ADMISSION REFUSED: ticket_token cryptographic mismatch.")
    if ticket.get("authority_code_sha256") != exp_auth:
        raise RuntimeError(
            f"ADMISSION REFUSED: ticket authority_code_sha256={ticket.get('authority_code_sha256')!r} "
            f"!= expected {exp_auth!r}."
        )
    now_val = time.time() if now_epoch is None else float(now_epoch)
    _validate_ticket_pre_snapshot_and_expiry(
        ticket,
        attempt_id=attempt_id,
        platform_timeout_s=exp_timeout_s,
        now_val=now_val,
        ledger_entry=None,
    )

    if ledger_path is not None:
        lock_path = ledger_path.with_suffix(".lock")
        with lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                ledger = _load_validated_ledger(ledger_path, guard_root=guard_root)
                entry = ledger["attempts"].get(attempt_id)
                if entry is None:
                    raise RuntimeError(f"ADMISSION REFUSED: attempt_id={attempt_id!r} absent from spend ledger.")
                if entry.get("authority_code_sha256") != exp_auth:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ledger attempt authority_code_sha256={entry.get('authority_code_sha256')!r} "
                        f"!= expected {exp_auth!r}."
                    )
                if entry.get("status") != "reserved" or entry.get("mode") != expected_mode:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: attempt_id={attempt_id!r} has status={entry.get('status')!r}, "
                        f"mode={entry.get('mode')!r} (expected active 'reserved' with mode={expected_mode!r})."
                    )
                row_timeout_s, _, row_exact_dec, row_ceil_dec, row_pmax_dec = _validated_row_rate_and_exposure(
                    entry, attempt_id
                )
                # Re-sample authority clock under the exclusive lock AFTER ledger validation, immediately
                # before granting admission and recording `claimed_utc` (fixes S2-R26 P0-2)!
                now_val = time.time() if now_epoch is None else float(now_epoch)
                _validate_ticket_pre_snapshot_and_expiry(
                    ticket,
                    attempt_id=attempt_id,
                    platform_timeout_s=row_timeout_s,
                    now_val=now_val,
                    ledger_entry=entry,
                )
                if (
                    t_to != row_timeout_s
                    or t_usd_fr != Fraction(row_pmax_dec)
                    or t_usd_fr < Fraction(row_ceil_dec)
                    or Fraction(row_exact_dec) > single_cap_fr
                    or Fraction(row_ceil_dec) > single_cap_fr
                    or Fraction(row_pmax_dec) > single_cap_fr
                ):
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket/ledger exposure mismatch for {attempt_id!r} "
                        f"(ticket_timeout={t_to}, row_timeout={row_timeout_s}, ticket_max=${_exact_fraction_to_decimal_str(t_usd_fr)}, "
                        f"row_max=${row_pmax_dec}, row_ceil=${row_ceil_dec}, cap=${single_cap_dec})."
                    )
                # Re-verify ALL account-wide blocking HOLDs, ledger-revision binding, intervening credit
                # debit, AND cumulative exposure against MANDATORY caller cap (S2-R19 & S2-R20 P0-1)!
                ledger_ceiling_frac = min(
                    _to_exact_fraction(ledger["cumulative_ceiling_usd"], "cumulative_ceiling_usd", strict_positive=True),
                    _to_exact_fraction(_max_budget_for_mode(expected_mode), "HARD_MAX_BUDGET_USD", strict_positive=True),
                )
                row_cap_ex = entry.get("caller_budget_cap_usd_exact")
                if type(row_cap_ex) is not str or not row_cap_ex.strip():
                    raise RuntimeError(
                        f"ADMISSION REFUSED: attempt_id={attempt_id!r} missing mandatory caller_budget_cap_usd_exact."
                    )
                row_cap_fr = _to_exact_fraction(row_cap_ex, f"{attempt_id}.caller_budget_cap_usd_exact", strict_positive=True)
                tk_cap_ex = ticket.get("caller_budget_cap_usd_exact")
                if type(tk_cap_ex) is not str or not tk_cap_ex.strip():
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket for {attempt_id!r} missing mandatory caller_budget_cap_usd_exact."
                    )
                if _to_exact_fraction(tk_cap_ex, "ticket.caller_budget_cap_usd_exact", strict_positive=True) != row_cap_fr:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket caller_budget_cap_usd_exact=${tk_cap_ex} != ledger ${row_cap_ex}."
                    )
                ledger_ceiling_frac = min(ledger_ceiling_frac, row_cap_fr)
                target_exp_fr = max(Fraction(row_pmax_dec), Fraction(row_exact_dec))
                _check_account_admission_invariants(
                    ledger["attempts"],
                    target_attempt_id=attempt_id,
                    target_exposure_dec=target_exp_fr,
                    ceiling_dec=ledger_ceiling_frac,
                )
                row_rev_sha = entry.get("billing_pre_ledger_state_sha256")
                cur_other_sha = compute_ledger_state_sha256(ledger, exclude_attempt_id=attempt_id)
                if type(row_rev_sha) is not str or row_rev_sha != cur_other_sha:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: spend ledger state diverged since reservation billing snapshot "
                        f"for {attempt_id!r} (bound={row_rev_sha!r}, current={cur_other_sha!r}); re-query live billing."
                    )
                tk_rev_sha = ticket.get("billing_pre_ledger_state_sha256")
                if (tk_rev_sha is not None or entry.get("billing_pre_snapshot_explicit") is True) and tk_rev_sha != row_rev_sha:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket billing_pre_ledger_state_sha256={tk_rev_sha!r} != ledger {row_rev_sha!r}."
                    )
                row_raw_pre_sha = entry.get("billing_pre_raw_summary_sha256")
                tk_raw_pre_sha = ticket.get("billing_pre_raw_summary_sha256")
                if (row_raw_pre_sha is not None or tk_raw_pre_sha is not None) and tk_raw_pre_sha != row_raw_pre_sha:
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket billing_pre_raw_summary_sha256={tk_raw_pre_sha!r} != ledger {row_raw_pre_sha!r}."
                    )
                row_rem_ex = entry.get("remaining_free_credit_usd_exact")
                if type(row_rem_ex) is not str or not row_rem_ex.strip():
                    raise RuntimeError(
                        f"ADMISSION REFUSED: attempt_id={attempt_id!r} missing mandatory remaining_free_credit_usd_exact."
                    )
                row_rem_fr = _to_exact_fraction(row_rem_ex, f"{attempt_id}.remaining_free_credit_usd_exact")
                tk_rem_ex = ticket.get("remaining_free_credit_usd_exact")
                if tk_rem_ex is not None or entry.get("billing_pre_snapshot_explicit") is True:
                    if (
                        type(tk_rem_ex) is not str
                        or not tk_rem_ex.strip()
                        or _to_exact_fraction(tk_rem_ex, "ticket.remaining_free_credit_usd_exact") != row_rem_fr
                    ):
                        raise RuntimeError(
                            f"ADMISSION REFUSED: ticket remaining_free_credit_usd_exact={tk_rem_ex!r} != ledger {row_rem_ex!r}."
                        )
                row_snap_dt = _parse_strict_iso_utc(entry["billing_pre_queried_utc"], f"{attempt_id}.billing_pre_queried_utc")
                _check_snapshot_credit_headroom(
                    ledger["attempts"],
                    target_attempt_id=attempt_id,
                    target_exposure_frac=target_exp_fr,
                    remaining_free_credit_frac=row_rem_fr + _authorized_overage_for_mode_frac(expected_mode),
                    snapshot_dt=row_snap_dt,
                    snapshot_cycle_month=str(entry["billing_pre_cycle_month"]),
                    context_label="ADMISSION REFUSED",
                )
                claimed_dir = guard_root / "claimed"
                claimed_dir.mkdir(parents=True, exist_ok=True)
                claim_path = claimed_dir / f"{attempt_id}.claim.json"
                if now_epoch is None:
                    now_val = max(now_val, time.time())
                    _validate_ticket_pre_snapshot_and_expiry(
                        ticket,
                        attempt_id=attempt_id,
                        platform_timeout_s=row_timeout_s,
                        now_val=now_val,
                        ledger_entry=entry,
                    )
                claimed_utc = datetime.datetime.fromtimestamp(now_val, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                try:
                    fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except OSError as exc:
                    if exc.errno == errno.EEXIST:
                        raise RuntimeError(
                            f"ADMISSION REFUSED: single-use ticket for attempt_id={attempt_id!r} was ALREADY claimed."
                        ) from exc
                    raise
                try:
                    claim_obj: Dict[str, Any] = {
                        "attempt_id": attempt_id,
                        "authority_code_sha256": exp_auth,
                        "claimed_utc": claimed_utc,
                        "mode": expected_mode,
                        "platform_timeout_s": int(row_timeout_s),
                        "projected_max_usd": float(row_pmax_dec),
                    }
                    if clean_modal_app_id is not None:
                        claim_obj["modal_app_id"] = clean_modal_app_id
                    claim_payload = json.dumps(claim_obj, sort_keys=True) + "\n"
                    os.write(fd, claim_payload.encode("utf-8"))
                    os.fsync(fd)
                finally:
                    os.close(fd)
                candidate = copy.deepcopy(ledger)
                candidate["attempts"][attempt_id]["status"] = "claimed"
                candidate["attempts"][attempt_id]["claimed_utc"] = claimed_utc
                if clean_modal_app_id is not None:
                    candidate["attempts"][attempt_id]["modal_app_id"] = clean_modal_app_id
                _validate_ledger_dict(candidate, guard_root=guard_root, ledger_label=str(ledger_path))
                _atomic_write_json(ledger_path, candidate)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        return _sanitize_durable_decimals_for_json(dict(ticket))

    claimed_dir = guard_root / "claimed"
    claimed_dir.mkdir(parents=True, exist_ok=True)
    claim_path = claimed_dir / f"{attempt_id}.claim.json"
    try:
        fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise RuntimeError(
                f"ADMISSION REFUSED: single-use ticket for attempt_id={attempt_id!r} was ALREADY claimed."
            ) from exc
        raise
    try:
        claim_obj_no_ledger: Dict[str, Any] = {
            "attempt_id": attempt_id,
            "authority_code_sha256": exp_auth,
            "claimed_utc": _utc_now_iso(),
            "mode": expected_mode,
            "platform_timeout_s": int(t_to),
            "projected_max_usd": float(_exact_fraction_to_decimal(t_usd_fr)),
        }
        if clean_modal_app_id is not None:
            claim_obj_no_ledger["modal_app_id"] = clean_modal_app_id
        claim_payload = json.dumps(claim_obj_no_ledger, sort_keys=True) + "\n"
        os.write(fd, claim_payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return _sanitize_durable_decimals_for_json(dict(ticket))


def verify_attempt_admissible_for_claim(
    *,
    guard_root: pathlib.Path,
    ledger_path: pathlib.Path,
    attempt_id: str,
    expected_mode: str,
    expected_max_allocation_minutes: int,
    expected_ticket_token: str,
    expected_authority_code_sha256: str,
    now_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Read-only pre-dispatch admissibility gate checked right BEFORE `.remote()` (fixes S2-R16 P0-2 & S2-R19 P0-3a/P1-2):
    verifies under the ledger lock that the reservation ticket, revision, exact exposure, bound pre-run billing
    snapshot cycle/freshness/headroom, mandatory caller cap, AND all account-wide HOLD/cumulative-ceiling
    invariants remain admissible prior to spinning up a GPU container.
    """
    exp_auth = _require_sha256_hex(expected_authority_code_sha256, "expected_authority_code_sha256")
    ticket_path = guard_root / "tickets" / f"{attempt_id}.json"
    if not ticket_path.is_file():
        raise RuntimeError(f"ADMISSION REFUSED: missing admission ticket {ticket_path}.")
    try:
        ticket = loads_json_durable(ticket_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"ADMISSION REFUSED: unreadable or duplicate-key ticket {ticket_path}: {exc}") from exc
    if not isinstance(ticket, dict):
        raise RuntimeError("ADMISSION REFUSED: ticket JSON must be an object.")
    if ticket.get("attempt_id") != attempt_id or ticket.get("mode") != expected_mode:
        raise RuntimeError(f"ADMISSION REFUSED: ticket attempt_id/mode mismatch for {attempt_id!r}.")
    t_mins = ticket.get("max_allocation_minutes")
    if type(t_mins) is not int or t_mins != int(expected_max_allocation_minutes):
        raise RuntimeError(f"ADMISSION REFUSED: ticket max_allocation_minutes mismatch for {attempt_id!r}.")
    if ticket.get("ticket_token") != expected_ticket_token:
        raise RuntimeError("ADMISSION REFUSED: ticket_token cryptographic mismatch.")
    if ticket.get("authority_code_sha256") != exp_auth:
        raise RuntimeError("ADMISSION REFUSED: ticket authority_code_sha256 mismatch.")
    now_val = time.time() if now_epoch is None else float(now_epoch)
    t_to = ticket.get("platform_timeout_s")
    if type(t_to) is not int:
        raise RuntimeError(f"ADMISSION REFUSED: invalid ticket platform_timeout_s={t_to!r}.")
    raw_t_usd = ticket.get("projected_max_usd")
    if type(raw_t_usd) is bool or not isinstance(raw_t_usd, (int, float, Decimal)):
        raise RuntimeError(f"ADMISSION REFUSED: invalid ticket projected_max_usd={raw_t_usd!r}.")
    t_usd_dec = _require_canonical_usd4(
        _to_exact_decimal(raw_t_usd, "ticket.projected_max_usd", strict_positive=True),
        "ticket.projected_max_usd",
        err_prefix="ADMISSION REFUSED",
    )
    t_usd_fr = Fraction(t_usd_dec)
    single_cap_fr = Fraction(Decimal(str(HARD_MAX_SINGLE_RUN_USD)))
    _validate_ticket_pre_snapshot_and_expiry(
        ticket,
        attempt_id=attempt_id,
        platform_timeout_s=t_to,
        now_val=now_val,
        ledger_entry=None,
    )
    lock_path = ledger_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            ledger = _load_validated_ledger(ledger_path, guard_root=guard_root)
            entry = ledger["attempts"].get(attempt_id)
            if entry is None:
                raise RuntimeError(f"ADMISSION REFUSED: attempt_id={attempt_id!r} absent from spend ledger.")
            if entry.get("authority_code_sha256") != exp_auth:
                raise RuntimeError(f"ADMISSION REFUSED: ledger attempt authority_code_sha256 mismatch for {attempt_id!r}.")
            if entry.get("status") != "reserved" or entry.get("mode") != expected_mode:
                raise RuntimeError(f"ADMISSION REFUSED: attempt_id={attempt_id!r} status={entry.get('status')!r} is not reserved.")
            row_timeout_s, _, row_exact_dec, row_ceil_dec, row_pmax_dec = _validated_row_rate_and_exposure(entry, attempt_id)
            # Re-sample authority clock under the exclusive lock AFTER ledger validation, immediately
            # before granting pre-dispatch admissibility (fixes S2-R26 P0-2)!
            now_val = time.time() if now_epoch is None else float(now_epoch)
            _validate_ticket_pre_snapshot_and_expiry(
                ticket,
                attempt_id=attempt_id,
                platform_timeout_s=row_timeout_s,
                now_val=now_val,
                ledger_entry=entry,
            )
            if (
                t_to != row_timeout_s
                or t_usd_fr != Fraction(row_pmax_dec)
                or t_usd_fr < Fraction(row_ceil_dec)
                or Fraction(row_exact_dec) > single_cap_fr
                or Fraction(row_ceil_dec) > single_cap_fr
                or Fraction(row_pmax_dec) > single_cap_fr
            ):
                raise RuntimeError(f"ADMISSION REFUSED: ticket/ledger exposure mismatch for {attempt_id!r}.")
            ledger_ceiling_frac = min(
                _to_exact_fraction(ledger["cumulative_ceiling_usd"], "cumulative_ceiling_usd", strict_positive=True),
                _to_exact_fraction(_max_budget_for_mode(expected_mode), "HARD_MAX_BUDGET_USD", strict_positive=True),
            )
            row_cap_ex = entry.get("caller_budget_cap_usd_exact")
            if type(row_cap_ex) is not str or not row_cap_ex.strip():
                raise RuntimeError(
                    f"ADMISSION REFUSED: attempt_id={attempt_id!r} missing mandatory caller_budget_cap_usd_exact."
                )
            row_cap_fr = _to_exact_fraction(row_cap_ex, f"{attempt_id}.caller_budget_cap_usd_exact", strict_positive=True)
            tk_cap_ex = ticket.get("caller_budget_cap_usd_exact")
            if type(tk_cap_ex) is not str or not tk_cap_ex.strip():
                raise RuntimeError(
                    f"ADMISSION REFUSED: ticket for {attempt_id!r} missing mandatory caller_budget_cap_usd_exact."
                )
            if _to_exact_fraction(tk_cap_ex, "ticket.caller_budget_cap_usd_exact", strict_positive=True) != row_cap_fr:
                raise RuntimeError(
                    f"ADMISSION REFUSED: ticket caller_budget_cap_usd_exact=${tk_cap_ex} != ledger ${row_cap_ex}."
                )
            ledger_ceiling_frac = min(ledger_ceiling_frac, row_cap_fr)
            target_exp_fr = max(Fraction(row_pmax_dec), Fraction(row_exact_dec))
            other_committed = _check_account_admission_invariants(
                ledger["attempts"],
                target_attempt_id=attempt_id,
                target_exposure_dec=target_exp_fr,
                ceiling_dec=ledger_ceiling_frac,
            )
            row_rev_sha = entry.get("billing_pre_ledger_state_sha256")
            cur_other_sha = compute_ledger_state_sha256(ledger, exclude_attempt_id=attempt_id)
            if type(row_rev_sha) is not str or row_rev_sha != cur_other_sha:
                raise RuntimeError(
                    f"ADMISSION REFUSED: spend ledger state diverged since reservation billing snapshot "
                    f"for {attempt_id!r} (bound={row_rev_sha!r}, current={cur_other_sha!r}); re-query live billing."
                )
            tk_rev_sha = ticket.get("billing_pre_ledger_state_sha256")
            if (tk_rev_sha is not None or entry.get("billing_pre_snapshot_explicit") is True) and tk_rev_sha != row_rev_sha:
                raise RuntimeError(
                    f"ADMISSION REFUSED: ticket billing_pre_ledger_state_sha256={tk_rev_sha!r} != ledger {row_rev_sha!r}."
                )
            row_raw_pre_sha = entry.get("billing_pre_raw_summary_sha256")
            tk_raw_pre_sha = ticket.get("billing_pre_raw_summary_sha256")
            if (row_raw_pre_sha is not None or tk_raw_pre_sha is not None) and tk_raw_pre_sha != row_raw_pre_sha:
                raise RuntimeError(
                    f"ADMISSION REFUSED: ticket billing_pre_raw_summary_sha256={tk_raw_pre_sha!r} != ledger {row_raw_pre_sha!r}."
                )
            row_rem_ex = entry.get("remaining_free_credit_usd_exact")
            if type(row_rem_ex) is not str or not row_rem_ex.strip():
                raise RuntimeError(
                    f"ADMISSION REFUSED: attempt_id={attempt_id!r} missing mandatory remaining_free_credit_usd_exact."
                )
            row_rem_fr = _to_exact_fraction(row_rem_ex, f"{attempt_id}.remaining_free_credit_usd_exact")
            tk_rem_ex = ticket.get("remaining_free_credit_usd_exact")
            if tk_rem_ex is not None or entry.get("billing_pre_snapshot_explicit") is True:
                if (
                    type(tk_rem_ex) is not str
                    or not tk_rem_ex.strip()
                    or _to_exact_fraction(tk_rem_ex, "ticket.remaining_free_credit_usd_exact") != row_rem_fr
                ):
                    raise RuntimeError(
                        f"ADMISSION REFUSED: ticket remaining_free_credit_usd_exact={tk_rem_ex!r} != ledger {row_rem_ex!r}."
                    )
            row_snap_dt = _parse_strict_iso_utc(entry["billing_pre_queried_utc"], f"{attempt_id}.billing_pre_queried_utc")
            eff_rem_fr = _check_snapshot_credit_headroom(
                ledger["attempts"],
                target_attempt_id=attempt_id,
                target_exposure_frac=target_exp_fr,
                remaining_free_credit_frac=row_rem_fr + _authorized_overage_for_mode_frac(expected_mode),
                snapshot_dt=row_snap_dt,
                snapshot_cycle_month=str(entry["billing_pre_cycle_month"]),
                context_label="ADMISSION REFUSED",
            )
            return {
                "admissible": True,
                "attempt_id": attempt_id,
                "other_committed_usd_exact": str(other_committed),
                "projected_max_usd_exact": str(row_pmax_dec),
                "effective_remaining_free_credit_usd_exact": _exact_fraction_to_decimal_str(eff_rem_fr),
                "billing_pre_ledger_state_sha256": row_rev_sha,
            }
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def write_volume_terminal_marker(
    guard_root: pathlib.Path, attempt_id: str, payload: Dict[str, Any]
) -> pathlib.Path:
    out_p = guard_root / "terminal" / f"{attempt_id}.json"
    full = dict(payload)
    full.setdefault("version", TERMINAL_MARKER_VERSION)
    _atomic_write_json(out_p, full)
    return out_p


def _floor_frac_usd4(val: Fraction) -> Decimal:
    """Exact mathematical floor to $0.0001 using arbitrary-precision integer arithmetic."""
    if val <= 0:
        return Decimal("0.0000")
    scaled = val * 10000
    q = scaled.numerator // scaled.denominator
    return Decimal(f"{q // 10000}.{q % 10000:04d}")


def _reconcile_credit_and_offset_evidence(
    *,
    billed_fr: Optional[Fraction],
    plan_fr: Optional[Fraction],
    credits_positive_adj_fr: Optional[Fraction],
    credits_used_fr: Optional[Fraction],
    free_storage_fr: Optional[Fraction],
    egress_allow_fr: Optional[Fraction],
    metered_top_fr: Optional[Fraction],
    compute_lb_fr: Optional[Fraction],
    breakdown_sum_lb_fr: Optional[Fraction],
    grant_fr: Optional[Fraction],
    same_cycle_or_has_usage: bool,
    authorized_overage_fr: Fraction = Fraction(0),
) -> Dict[str, Any]:
    """
    ONE unified reconciliation rule shared by BOTH pre-run (`parse_and_validate_modal_billing`)
    and post-run (`apply_post_run_billing_compliance`) credit/offset checks (fixes S2-R19 P0-1):
      - Hard credit-only policy violations (`policy_violations` -> pre-run refuses, post-run emits
        non-clearable `hold_credit_only_policy_violation`):
          * exact `billed_cost != 0`, exact `plan_cost != 0`, positive (non-discount) `credits` adjustment,
          * zero applied credits when usage exists / same cycle,
          * applied credits lagging metered compute lower bound by `> $0.01` (Modal's cent-quantization quantum),
          * cycle credit/compute usage exceeding the configured credit grant (`$30.00`) before clamping.
      - Provider-total vs component-lower-bound vs cent-quantized offsets reconciliation
        (`reconciliation_discrepancies` -> pre-run refuses fail-closed, post-run classifies as
        `hold_unverifiable_post_run_billing` rather than a proven permanent policy breach while
        STILL retaining the higher spend evidence `effective_metered_fr = max(metered_top_fr, breakdown_sum_lb_fr)`!):
          * Allows `metered_top_fr` and `breakdown_sum_lb_fr` to exceed `total_offsets_fr` (and
            `breakdown_sum_lb_fr` to exceed `metered_top_fr`) by at most Modal's `$0.01` whole-cent
            credit quantization quantum (matching Modal's real live account receipt where
            `ephemeral+deployed = $15.80332478`, `credits = $15.80`, `breakdown = $15.86228318`,
            and `total_offsets = $15.85895840`, gap `$0.00332478 <= $0.01`).
          * Any excess `> $0.01` is flagged as an unresolved reconciliation discrepancy.
    """
    zero = Fraction(0)
    cent = Fraction(1, 100)
    policy_violations: list[str] = []
    reconciliation_discrepancies: list[str] = []

    if billed_fr is not None:
        if authorized_overage_fr > zero:
            if billed_fr < zero or billed_fr > authorized_overage_fr:
                policy_violations.append(
                    f"Billed Cost=${_exact_fraction_to_decimal_str(billed_fr)} outside authorized overage "
                    f"[0, ${_exact_fraction_to_decimal_str(authorized_overage_fr)}]"
                )
        elif billed_fr != zero:
            policy_violations.append(
                f"nonzero Billed Cost=${_exact_fraction_to_decimal_str(billed_fr)} detected "
                f"(free credits exhausted/expired or paid billing active)"
            )
    if plan_fr is not None and plan_fr != zero:
        policy_violations.append(
            f"nonzero paid plan_cost=${_exact_fraction_to_decimal_str(plan_fr)} detected"
        )
    if credits_positive_adj_fr is not None and credits_positive_adj_fr > zero:
        policy_violations.append(
            f"positive (non-discount) credits adjustment=${_exact_fraction_to_decimal_str(credits_positive_adj_fr)}"
        )
    if credits_used_fr is not None and credits_used_fr <= zero and same_cycle_or_has_usage:
        policy_violations.append(
            "zero applied credits observed in current cycle; cannot verify active free-credit offset"
        )
    billed_cov_fr = max(zero, billed_fr) if (authorized_overage_fr > zero and billed_fr is not None) else zero
    if compute_lb_fr is not None and credits_used_fr is not None:
        if compute_lb_fr - (credits_used_fr + billed_cov_fr) > cent:
            policy_violations.append(
                f"applied credits (${_exact_fraction_to_decimal_str(credits_used_fr)}) lag metered compute "
                f"(${_exact_fraction_to_decimal_str(compute_lb_fr)}) by more than Modal's $0.01 rounding quantum"
            )

    metered_candidates = [f for f in (metered_top_fr, breakdown_sum_lb_fr) if f is not None]
    effective_metered_fr: Optional[Fraction] = max(metered_candidates) if metered_candidates else None

    # Include net credit-consuming metered spend (`effective_metered - verified_non_credit_offsets`)
    # in grant usage so unoffset non-compute charges (e.g. $0.009 storage with free_storage=0) NEVER
    # turn the $0.01 cent-reconciliation tolerance into spendable grant headroom (fixes S2-R21 P0-1)!
    non_credit_offsets_fr = (free_storage_fr if free_storage_fr is not None else zero) + (
        egress_allow_fr if egress_allow_fr is not None else zero
    )
    net_credit_metered_fr: Optional[Fraction] = (
        max(zero, effective_metered_fr - non_credit_offsets_fr)
        if effective_metered_fr is not None
        else None
    )
    grant_candidates = [f for f in (credits_used_fr, compute_lb_fr, net_credit_metered_fr) if f is not None]
    grant_usage_fr: Optional[Fraction] = max(grant_candidates) if grant_candidates else None
    grant_exceeded = False
    eff_grant_cap_fr: Optional[Fraction] = (grant_fr + authorized_overage_fr) if grant_fr is not None else None
    if eff_grant_cap_fr is not None and grant_usage_fr is not None and grant_usage_fr > eff_grant_cap_fr:
        grant_exceeded = True
        policy_violations.append(
            f"cycle credit/metered usage (${_exact_fraction_to_decimal_str(grant_usage_fr)}) exceeds "
            f"configured credit grant (${_exact_fraction_to_decimal_str(eff_grant_cap_fr)}; "
            f"zero billed_cost does not confirm usage remained within the configured grant)"
        )

    total_offsets_fr: Optional[Fraction] = None
    if credits_used_fr is not None and free_storage_fr is not None and egress_allow_fr is not None:
        total_offsets_fr = credits_used_fr + free_storage_fr + egress_allow_fr + billed_cov_fr
        if metered_top_fr is not None and metered_top_fr > total_offsets_fr + cent:
            reconciliation_discrepancies.append(
                f"provider metered_cost (${_exact_fraction_to_decimal_str(metered_top_fr)}) exceeds "
                f"total free/credit offsets (${_exact_fraction_to_decimal_str(total_offsets_fr)}) "
                f"by more than Modal's $0.01 cent-quantization quantum"
            )
        if breakdown_sum_lb_fr is not None and breakdown_sum_lb_fr > total_offsets_fr + cent:
            reconciliation_discrepancies.append(
                f"metered_cost_breakdown lower bound (${_exact_fraction_to_decimal_str(breakdown_sum_lb_fr)}) exceeds "
                f"total free/credit offsets (${_exact_fraction_to_decimal_str(total_offsets_fr)}) "
                f"by more than Modal's $0.01 cent-quantization quantum"
            )
    if metered_top_fr is not None and breakdown_sum_lb_fr is not None:
        if breakdown_sum_lb_fr - metered_top_fr > cent:
            reconciliation_discrepancies.append(
                f"metered_cost_breakdown lower bound (${_exact_fraction_to_decimal_str(breakdown_sum_lb_fr)}) exceeds "
                f"provider top-level metered_cost (${_exact_fraction_to_decimal_str(metered_top_fr)}) "
                f"by more than Modal's $0.01 cent-quantization quantum"
            )

    return {
        "policy_violations": policy_violations,
        "reconciliation_discrepancies": reconciliation_discrepancies,
        "total_offsets_fr": total_offsets_fr,
        "effective_metered_fr": effective_metered_fr,
        "grant_usage_fr": grant_usage_fr,
        "grant_exceeded": grant_exceeded,
    }


def parse_and_validate_modal_billing(
    summary_obj: Dict[str, Any],
    rates_obj: Dict[str, Any],
    *,
    platform_timeout_s: int,
    container_cpu: Union[float, Decimal, str] = 8.0,
    container_mem_mib: int = 49152,
    now_utc: Optional[datetime.datetime] = None,
    summary_started_utc: Optional[datetime.datetime] = None,
    credit_grant_usd: Union[float, Decimal, str] = 30.00,
    enforce_free_credit_policy: bool = True,
    authorized_overage_usd: Union[float, Decimal, str] = 0.0,
) -> Dict[str, Any]:
    """
    Exact rational `Fraction` fail-closed parser & validator for `modal billing summary --json`
    and `rates --json` (fixes S2-R8, S2-R9, S2-R18 P0-1/P0-3, & S2-R19 P0-1/P0-3):
      - Requires EXACT zero `billed_cost == 0` and `plan_cost == 0` (rejects even `"0.00000001"`!).
      - Uses `_reconcile_credit_and_offset_evidence` (the exact same unified reconciliation rule
        as post-run billing compliance!).
      - Persists BOTH `queried_started_utc` and `queried_utc`, requiring both to fall in the SAME
        UTC monthly billing cycle with >= `platform_timeout_s + 3600s` remaining.
    """
    if not isinstance(summary_obj, dict) or not isinstance(rates_obj, dict):
        raise RuntimeError("Modal billing summary/rates JSON must be objects.")
    for req_top in ("metered_cost", "billed_cost", "adjustments", "metered_cost_breakdown"):
        if req_top not in summary_obj:
            raise RuntimeError(f"BILLING GUARD REFUSED: incomplete Modal billing summary missing required key {req_top!r}.")
    adj = summary_obj["adjustments"]
    brk = summary_obj["metered_cost_breakdown"]
    if not isinstance(adj, dict) or not isinstance(brk, dict):
        raise RuntimeError("Modal billing summary JSON 'adjustments' and 'metered_cost_breakdown' must be objects.")
    for req_adj in ("credits", "plan_cost", "free_storage", "network_egress_allowance"):
        if req_adj not in adj:
            raise RuntimeError(
                f"BILLING GUARD REFUSED: incomplete Modal billing adjustments missing required key {req_adj!r}."
            )
    for req_brk in ("ephemeral_apps", "deployed_apps"):
        if req_brk not in brk:
            raise RuntimeError(
                f"BILLING GUARD REFUSED: incomplete Modal metered_cost_breakdown missing required key {req_brk!r}."
            )
    for req_rate in ("gpu_hour_cost_h100", "cpu_hour_cost", "mem_gib_hour_cost"):
        if req_rate not in rates_obj:
            raise RuntimeError(f"BILLING GUARD REFUSED: incomplete Modal billing rates missing required key {req_rate!r}.")

    zero = Fraction(0)
    metered_fr = _to_exact_fraction(summary_obj["metered_cost"], "metered_cost")
    billed_fr = _to_exact_fraction(summary_obj["billed_cost"], "billed_cost")
    credits_raw_fr = _to_exact_fraction(adj["credits"], "adjustments.credits", allow_negative=True)
    credits_used_fr = (-credits_raw_fr) if credits_raw_fr <= zero else zero
    credits_pos_adj_fr = credits_raw_fr if credits_raw_fr > zero else None
    free_storage_raw = _to_exact_fraction(adj["free_storage"], "adjustments.free_storage", allow_negative=True)
    if free_storage_raw > zero:
        raise RuntimeError(
            f"BILLING GUARD REFUSED: positive adjustments.free_storage=${_exact_fraction_to_decimal_str(free_storage_raw)}."
        )
    free_storage_fr = -free_storage_raw
    egress_raw = _to_exact_fraction(
        adj["network_egress_allowance"], "adjustments.network_egress_allowance", allow_negative=True
    )
    if egress_raw > zero:
        raise RuntimeError(
            f"BILLING GUARD REFUSED: positive adjustments.network_egress_allowance=${_exact_fraction_to_decimal_str(egress_raw)}."
        )
    egress_allow_fr = -egress_raw
    plan_cost_fr = _to_exact_fraction(adj["plan_cost"], "adjustments.plan_cost")
    ephemeral_fr = _to_exact_fraction(brk["ephemeral_apps"], "metered_cost_breakdown.ephemeral_apps")
    deployed_fr = _to_exact_fraction(brk["deployed_apps"], "metered_cost_breakdown.deployed_apps")
    compute_metered_fr = ephemeral_fr + deployed_fr
    breakdown_parts: list[Fraction] = [ephemeral_fr, deployed_fr]
    for extra_k in ("volumes", "network_egress", "llm_tokens"):
        if extra_k in brk:
            breakdown_parts.append(_to_exact_fraction(brk[extra_k], f"metered_cost_breakdown.{extra_k}"))
    breakdown_sum_lb_fr = sum(breakdown_parts, zero)

    h100_fr = _to_exact_fraction(rates_obj["gpu_hour_cost_h100"], "gpu_hour_cost_h100", strict_positive=True)
    cpu_fr = _to_exact_fraction(rates_obj["cpu_hour_cost"], "cpu_hour_cost", strict_positive=True)
    mem_fr = _to_exact_fraction(rates_obj["mem_gib_hour_cost"], "mem_gib_hour_cost", strict_positive=True)
    cpu_mult_fr = _to_exact_fraction(container_cpu, "container_cpu", strict_positive=True)
    mem_gib_fr = Fraction(int(container_mem_mib), 1024)
    all_in_fr = h100_fr + cpu_mult_fr * cpu_fr + mem_gib_fr * mem_fr
    grant_fr = _to_exact_fraction(credit_grant_usd, "credit_grant_usd", strict_positive=True)

    now_dt = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=datetime.timezone.utc)
    now_dt = now_dt.astimezone(datetime.timezone.utc)
    if summary_started_utc is not None:
        start_dt_s = summary_started_utc
        if start_dt_s.tzinfo is None:
            start_dt_s = start_dt_s.replace(tzinfo=datetime.timezone.utc)
        start_dt_s = start_dt_s.astimezone(datetime.timezone.utc)
        if start_dt_s > now_dt:
            raise RuntimeError(
                f"BILLING GUARD REFUSED: summary_started_utc ({start_dt_s.isoformat()}) > now_utc ({now_dt.isoformat()})."
            )
        if start_dt_s.strftime("%Y-%m") != now_dt.strftime("%Y-%m"):
            raise RuntimeError(
                f"BILLING GUARD REFUSED: billing summary query straddled UTC month-end "
                f"({start_dt_s.strftime('%Y-%m-%dT%H:%M:%SZ')} -> {now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}); "
                f"cycle identity is ambiguous."
            )
    else:
        start_dt_s = now_dt
    cycle_end_dt = _utc_cycle_end_dt(now_dt)
    cycle_remaining_s = (cycle_end_dt - now_dt).total_seconds()

    auth_overage_fr = _to_exact_fraction(authorized_overage_usd, "authorized_overage_usd")
    recon = _reconcile_credit_and_offset_evidence(
        billed_fr=billed_fr,
        plan_fr=plan_cost_fr,
        credits_positive_adj_fr=credits_pos_adj_fr,
        credits_used_fr=credits_used_fr,
        free_storage_fr=free_storage_fr,
        egress_allow_fr=egress_allow_fr,
        metered_top_fr=metered_fr,
        compute_lb_fr=compute_metered_fr,
        breakdown_sum_lb_fr=breakdown_sum_lb_fr,
        grant_fr=grant_fr,
        same_cycle_or_has_usage=True,
        authorized_overage_fr=auth_overage_fr,
    )
    if enforce_free_credit_policy:
        if recon["policy_violations"]:
            raise RuntimeError(f"BILLING GUARD REFUSED: {'; '.join(recon['policy_violations'])}.")
        if recon["reconciliation_discrepancies"]:
            raise RuntimeError(f"BILLING GUARD REFUSED: {'; '.join(recon['reconciliation_discrepancies'])}.")
        if cycle_remaining_s < float(platform_timeout_s) + 3600.0:
            raise RuntimeError(
                f"BILLING GUARD REFUSED: monthly billing cycle ends at {cycle_end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} "
                f"({cycle_remaining_s:.0f}s remaining < platform_timeout_s+3600s={platform_timeout_s + 3600}s)."
            )

    effective_used_fr = (
        recon["grant_usage_fr"]
        if recon.get("grant_usage_fr") is not None
        else max(credits_used_fr, compute_metered_fr)
    )
    unclamped_remaining_fr = grant_fr - effective_used_fr
    remaining_fr = max(zero, unclamped_remaining_fr)
    all_in_exact_str = _exact_fraction_to_decimal_str(all_in_fr)
    return {
        "queried_started_utc": start_dt_s.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "queried_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "billing_cycle_month": now_dt.strftime("%Y-%m"),
        "billing_cycle_end_utc": cycle_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "billing_cycle_seconds_remaining": round(cycle_remaining_s, 1),
        "metered_cost_usd": float(metered_fr),
        "metered_cost_exact": _exact_fraction_to_decimal_str(metered_fr),
        "compute_metered_usd": float(compute_metered_fr),
        "compute_metered_exact": _exact_fraction_to_decimal_str(compute_metered_fr),
        "credits_used_usd": float(credits_used_fr),
        "credits_used_exact": _exact_fraction_to_decimal_str(credits_used_fr),
        "billed_cost_usd": float(billed_fr),
        "billed_cost_exact": _exact_fraction_to_decimal_str(billed_fr),
        "plan_cost_usd": float(plan_cost_fr),
        "plan_cost_exact": _exact_fraction_to_decimal_str(plan_cost_fr),
        "credit_grant_usd": float(grant_fr),
        "credit_grant_exact": _exact_fraction_to_decimal_str(grant_fr),
        "configured_credit_grant_exceeded": bool(effective_used_fr > grant_fr),
        "unclamped_remaining_free_credit_exact": _exact_fraction_to_decimal_str(unclamped_remaining_fr),
        "credit_grant_provenance": (
            "operator_configured_30usd_starter_monthly_grant_corroborated_at_query_time_by_exact_zero_billed_cost_"
            "and_full_credit_offset (Modal CLI exposes summary/rates/report only, not grant limit API)"
        ),
        "remaining_free_credit_est_usd": float(_floor_frac_usd4(remaining_fr)),
        "remaining_free_credit_exact": _exact_fraction_to_decimal_str(remaining_fr),
        "rates_usd_per_hr": {
            "h100": float(h100_fr),
            "h100_exact": _exact_fraction_to_decimal_str(h100_fr),
            "cpu_per_core": float(cpu_fr),
            "mem_per_gib": float(mem_fr),
            "container_all_in": float(all_in_fr),
            "container_all_in_exact": all_in_exact_str,
        },
        "raw_summary": summary_obj,
        "raw_rates": rates_obj,
    }


def query_pre_run_modal_billing_summary_and_rates(
    *,
    platform_timeout_s: int,
    container_cpu: Union[float, Decimal, str] = 8.0,
    container_mem_mib: int = 49152,
    credit_grant_usd: Union[float, Decimal, str] = 30.00,
    enforce_free_credit_policy: bool = True,
    authorized_overage_usd: Union[float, Decimal, str] = 0.0,
    timeout_s: int = 30,
) -> Dict[str, Any]:
    """
    Strict pre-launch CLI billing query (fixes S2-R18 P0-1 & P0-3):
      - Timestamps `modal billing summary --json` at its OWN start/finish boundary BEFORE calling
        `modal billing rates --json`, so a November summary followed by a December rates call is
        accurately dated November and a summary call straddling month-end is rejected!
      - Parses BOTH summary and rates via `loads_json_exact` (`parse_float=str`) so arbitrary-precision
        numeric JSON rates NEVER lose precision to IEEE-754 float64 before exact quote validation!
    """
    summary_start_dt = datetime.datetime.now(datetime.timezone.utc)
    sum_raw = subprocess.check_output(["modal", "billing", "summary", "--json"], text=True, timeout=timeout_s)
    summary_end_dt = datetime.datetime.now(datetime.timezone.utc)
    rates_raw = subprocess.check_output(["modal", "billing", "rates", "--json"], text=True, timeout=timeout_s)
    return parse_and_validate_modal_billing(
        loads_json_exact(sum_raw),
        loads_json_exact(rates_raw),
        platform_timeout_s=platform_timeout_s,
        container_cpu=container_cpu,
        container_mem_mib=container_mem_mib,
        now_utc=summary_end_dt,
        summary_started_utc=summary_start_dt,
        credit_grant_usd=credit_grant_usd,
        enforce_free_credit_policy=enforce_free_credit_policy,
        authorized_overage_usd=authorized_overage_usd,
    )


def parse_post_run_modal_billing_best_effort(
    *,
    summary_obj: Optional[Mapping[str, Any]],
    summary_queried_utc: Optional[str],
    summary_started_utc: Optional[str] = None,
    rates_obj: Optional[Mapping[str, Any]] = None,
    summary_error: Optional[str] = None,
    rates_error: Optional[str] = None,
    container_cpu: float = 8.0,
    container_mem_mib: int = 49152,
    credit_grant_usd: Union[float, int, Decimal, str] = 30.0,
    require_rates: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Post-run non-discarding exact rational billing normalizer (fixes S2-R16 P0-1, S2-R17 P0-2,
    & S2-R18 P0-1/P0-3):
      - Retains the raw summary as soon as `modal billing summary --json` returns, timestamped
        independently of `modal billing rates --json`, and flags UTC month-end straddles as
        `billing_cycle_ambiguous=True`!
      - Sums EVERY breakdown lower bound and rate combination in exact `Fraction` arithmetic
        (so `"30"` + `"1e-28"` NEVER truncates to `"30"` under default 28-digit Decimal context!).
      - Parses EACH field independently so rates failures or malformed optional fields NEVER
        discard higher spend or hard credit-policy violations!
    """
    errs: list[str] = []
    if summary_error:
        errs.append(f"summary_query: {summary_error}")
    if rates_error:
        errs.append(f"rates_query: {rates_error}")

    if summary_obj is None:
        return None, ("; ".join(errs) if errs else "missing post-run Modal billing summary")
    if not isinstance(summary_obj, Mapping):
        errs.append(f"summary JSON expected object, got {type(summary_obj).__name__}")
        return None, "; ".join(errs)

    zero = Fraction(0)
    eff_queried_utc = summary_queried_utc or _utc_now_iso()
    post_cycle_month: Optional[str] = None
    cycle_ambiguous = False
    q_end_dt: Optional[datetime.datetime] = None
    try:
        q_end_dt = _parse_iso_utc_dt(eff_queried_utc, "summary_queried_utc")
    except Exception as exc:
        errs.append(f"malformed summary_queried_utc: {exc}")
        cycle_ambiguous = True

    q_start_dt: Optional[datetime.datetime] = None
    month_end_straddle = False
    if summary_started_utc is None:
        errs.append("missing summary_started_utc bound for post-run billing summary")
    else:
        try:
            q_start_dt = _parse_iso_utc_dt(summary_started_utc, "summary_started_utc")
        except Exception as exc:
            errs.append(f"malformed summary_started_utc: {exc}")

    if q_end_dt is not None:
        if q_start_dt is not None:
            if q_start_dt > q_end_dt:
                cycle_ambiguous = True
                errs.append(
                    f"post-run billing summary summary_started_utc ({summary_started_utc}) > summary_queried_utc ({eff_queried_utc})"
                )
            elif q_start_dt.strftime("%Y-%m") != q_end_dt.strftime("%Y-%m"):
                cycle_ambiguous = True
                month_end_straddle = True
                errs.append(
                    f"post-run billing summary query straddled UTC month-end "
                    f"({summary_started_utc} -> {eff_queried_utc})"
                )
            else:
                post_cycle_month = q_end_dt.strftime("%Y-%m")
        else:
            # Missing/malformed `summary_started_utc` already blocks clearance via `errs`;
            # retain `q_end_dt` month ONLY when no month-end straddle occurred so same-cycle adverse deltas are preserved!
            post_cycle_month = q_end_dt.strftime("%Y-%m")
    grant_fr = _to_exact_fraction(credit_grant_usd, "credit_grant_usd", strict_positive=True)
    out: Dict[str, Any] = {
        "queried_started_utc": summary_started_utc,
        "queried_utc": eff_queried_utc,
        "credit_grant_usd": float(grant_fr),
        "credit_grant_exact": _exact_fraction_to_decimal_str(grant_fr),
        "raw_summary": dict(summary_obj),
    }
    if cycle_ambiguous or month_end_straddle:
        out["billing_cycle_ambiguous"] = True
    if post_cycle_month is not None:
        out["billing_cycle_month"] = post_cycle_month

    def _opt_fr(val: Any, label: str, *, allow_negative: bool = False, strict_positive: bool = False) -> Optional[Fraction]:
        try:
            fr = _to_exact_fraction(val, label, allow_negative=allow_negative, strict_positive=strict_positive)
        except Exception as exc:
            errs.append(f"{label}: {exc}")
            return None
        if abs(fr) > _MAX_REPRESENTABLE_USD_FRACTION or _safe_display_float(fr) is None:
            errs.append(f"{label}: exceeds finite representable monetary bound ({val!r})")
            return None
        return fr

    if "metered_cost" in summary_obj:
        mf = _opt_fr(summary_obj["metered_cost"], "metered_cost")
        if mf is not None:
            out["metered_cost_exact"] = _exact_fraction_to_decimal_str(mf)
            out["metered_cost_usd"] = _safe_display_float(mf)
    else:
        errs.append("summary missing metered_cost")

    if "billed_cost" in summary_obj:
        bf = _opt_fr(summary_obj["billed_cost"], "billed_cost")
        if bf is not None:
            out["billed_cost_exact"] = _exact_fraction_to_decimal_str(bf)
            out["billed_cost_usd"] = _safe_display_float(bf)
    else:
        errs.append("summary missing billed_cost")

    adj = summary_obj.get("adjustments")
    if isinstance(adj, Mapping):
        if "credits" in adj:
            cr = _opt_fr(adj["credits"], "adjustments.credits", allow_negative=True)
            if cr is not None:
                credits_used_fr = (-cr) if cr <= zero else zero
                out["credits_used_exact"] = _exact_fraction_to_decimal_str(credits_used_fr)
                out["credits_used_usd"] = _safe_display_float(credits_used_fr)
                if cr > zero:
                    out["credits_positive_adjustment_exact"] = _exact_fraction_to_decimal_str(cr)
        else:
            errs.append("adjustments missing credits")
        if "plan_cost" in adj:
            pc = _opt_fr(adj["plan_cost"], "adjustments.plan_cost")
            if pc is not None:
                out["plan_cost_exact"] = _exact_fraction_to_decimal_str(pc)
                out["plan_cost_usd"] = _safe_display_float(pc)
        else:
            errs.append("adjustments missing plan_cost")
        for req_a, out_k in (
            ("free_storage", "free_storage_offset_exact"),
            ("network_egress_allowance", "network_egress_allowance_offset_exact"),
        ):
            if req_a not in adj:
                errs.append(f"adjustments missing {req_a}")
            else:
                av = _opt_fr(adj[req_a], f"adjustments.{req_a}", allow_negative=True)
                if av is not None:
                    if av > zero:
                        errs.append(f"adjustments.{req_a} is positive ({_exact_fraction_to_decimal_str(av)})")
                        out[out_k] = "0"
                    else:
                        out[out_k] = _exact_fraction_to_decimal_str(-av)
    else:
        errs.append("summary missing/non-object adjustments")

    brk = summary_obj.get("metered_cost_breakdown")
    if isinstance(brk, Mapping):
        eph_f = _opt_fr(brk["ephemeral_apps"], "metered_cost_breakdown.ephemeral_apps") if "ephemeral_apps" in brk else None
        if "ephemeral_apps" not in brk:
            errs.append("metered_cost_breakdown missing ephemeral_apps")
        dep_f = _opt_fr(brk["deployed_apps"], "metered_cost_breakdown.deployed_apps") if "deployed_apps" in brk else None
        if "deployed_apps" not in brk:
            errs.append("metered_cost_breakdown missing deployed_apps")
        if eph_f is not None:
            out["ephemeral_apps_exact"] = _exact_fraction_to_decimal_str(eph_f)
        if dep_f is not None:
            out["deployed_apps_exact"] = _exact_fraction_to_decimal_str(dep_f)
        comp_parts = [f for f in (eph_f, dep_f) if f is not None]
        if comp_parts:
            comp_lb = sum(comp_parts, zero)
            out["compute_metered_lower_bound_exact"] = _exact_fraction_to_decimal_str(comp_lb)
        if eph_f is not None and dep_f is not None:
            compute_f = eph_f + dep_f
            out["compute_metered_exact"] = _exact_fraction_to_decimal_str(compute_f)
            out["compute_metered_usd"] = _safe_display_float(compute_f)
        all_brk_parts: list[Fraction] = list(comp_parts)
        for extra_k in ("volumes", "network_egress", "llm_tokens"):
            if extra_k in brk:
                ev = _opt_fr(brk[extra_k], f"metered_cost_breakdown.{extra_k}")
                if ev is not None:
                    all_brk_parts.append(ev)
        if all_brk_parts:
            out["metered_cost_lower_bound_exact"] = _exact_fraction_to_decimal_str(sum(all_brk_parts, zero))
    else:
        errs.append("summary missing/non-object metered_cost_breakdown")

    if rates_obj is not None:
        if not isinstance(rates_obj, Mapping):
            errs.append(f"rates JSON expected object, got {type(rates_obj).__name__}")
        else:
            h100_f = _opt_fr(rates_obj["gpu_hour_cost_h100"], "gpu_hour_cost_h100", strict_positive=True) if "gpu_hour_cost_h100" in rates_obj else None
            cpu_f = _opt_fr(rates_obj["cpu_hour_cost"], "cpu_hour_cost", strict_positive=True) if "cpu_hour_cost" in rates_obj else None
            mem_f = _opt_fr(rates_obj["mem_gib_hour_cost"], "mem_gib_hour_cost", strict_positive=True) if "mem_gib_hour_cost" in rates_obj else None
            for rk in ("gpu_hour_cost_h100", "cpu_hour_cost", "mem_gib_hour_cost"):
                if rk not in rates_obj:
                    errs.append(f"rates missing {rk}")
            if h100_f is not None and cpu_f is not None and mem_f is not None:
                cpu_m = _to_exact_fraction(container_cpu, "container_cpu", strict_positive=True)
                mem_g = Fraction(int(container_mem_mib), 1024)
                all_in_f = h100_f + cpu_m * cpu_f + mem_g * mem_f
                out["rates_usd_per_hr"] = {
                    "h100": float(h100_f),
                    "h100_exact": _exact_fraction_to_decimal_str(h100_f),
                    "cpu_per_core": float(cpu_f),
                    "mem_per_gib": float(mem_f),
                    "container_all_in": float(all_in_f),
                    "container_all_in_exact": _exact_fraction_to_decimal_str(all_in_f),
                }
    elif require_rates and rates_error is None:
        errs.append("missing post-run Modal billing rates")

    return out, ("; ".join(errs) if errs else None)


def query_post_run_modal_billing_summary_and_rates(
    *,
    container_cpu: float = 8.0,
    container_mem_mib: int = 49152,
    credit_grant_usd: float = 30.0,
    timeout_s: int = 30,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Post-run non-discarding exact-lexeme CLI billing query (fixes S2-R16 P0-1, S2-R18 P0-1/P0-3, & S2-R19 P0-2):
      - Captures start/finish UTC timestamps around `modal billing summary --json` independently of
        `modal billing rates --json` so month-end straddles and open-hour starts are detected and rates
        failures NEVER discard a valid post-run billing summary;
      - Parses BOTH JSON responses via `loads_json_exact` (`parse_float=str`, rejecting duplicate keys);
      - If duplicate JSON keys appear in the post-run summary, records the duplicate-key error (preventing
        clearance!) AND conservatively extracts adverse values via `loads_json_exact_adverse_merge` so a
        duplicate nonzero `billed_cost` or higher spend STILL triggers `hold_credit_only_policy_violation`!
    """
    raw_summary_obj: Optional[Dict[str, Any]] = None
    summary_started_utc: Optional[str] = None
    summary_queried_utc: Optional[str] = None
    summary_err: Optional[str] = None
    try:
        summary_started_utc = _utc_now_iso()
        sum_raw = subprocess.check_output(["modal", "billing", "summary", "--json"], text=True, timeout=timeout_s)
        summary_queried_utc = _utc_now_iso()
        try:
            raw_summary_obj = loads_json_exact(sum_raw)
        except ValueError as dup_exc:
            summary_err = str(dup_exc)
            if "Duplicate JSON key detected" in str(dup_exc):
                try:
                    raw_summary_obj = loads_json_exact_adverse_merge(sum_raw, credit_grant_usd=credit_grant_usd)
                except Exception:
                    raw_summary_obj = None
    except Exception as sexc:
        summary_err = str(sexc)

    raw_rates_obj: Optional[Dict[str, Any]] = None
    rates_err: Optional[str] = None
    try:
        rates_raw = subprocess.check_output(["modal", "billing", "rates", "--json"], text=True, timeout=timeout_s)
        raw_rates_obj = loads_json_exact(rates_raw)
    except Exception as rexc:
        rates_err = str(rexc)

    return parse_post_run_modal_billing_best_effort(
        summary_obj=raw_summary_obj,
        summary_queried_utc=summary_queried_utc,
        summary_started_utc=summary_started_utc,
        rates_obj=raw_rates_obj,
        summary_error=summary_err,
        rates_error=rates_err,
        container_cpu=container_cpu,
        container_mem_mib=container_mem_mib,
        credit_grant_usd=credit_grant_usd,
    )


def query_post_run_modal_billing_report(
    start_date_utc: str, *, timeout_s: int = 30
) -> Tuple[Optional[list[Dict[str, Any]]], Optional[str]]:
    """
    Query Modal hourly resource billing report preserving exact numeric lexemes and rejecting
    duplicate JSON keys while still recovering adverse row costs on duplicate-key errors (S2-R19 P0-2)!
    """
    try:
        raw = subprocess.check_output(
            [
                "modal",
                "billing",
                "report",
                "--start",
                start_date_utc,
                "--resolution",
                "h",
                "--show-resources",
                "--json",
            ],
            text=True,
            timeout=timeout_s,
        )
    except Exception as exc:
        return None, str(exc)
    report_err: Optional[str] = None
    try:
        rows = loads_json_exact(raw)
    except ValueError as dup_exc:
        report_err = str(dup_exc)
        if "Duplicate JSON key detected" in str(dup_exc):
            try:
                rows = loads_json_exact_adverse_merge(raw)
            except Exception:
                return None, report_err
        else:
            return None, report_err
    except Exception as exc:
        return None, str(exc)
    if not isinstance(rows, list):
        return None, f"Modal billing report expected JSON array, got {type(rows).__name__}"
    return rows, report_err


def _parse_iso_utc_dt(raw: Any, label: str) -> datetime.datetime:
    if type(raw) is not str or not raw.strip():
        raise ValueError(f"{label} must be non-empty ISO UTC timestamp string, got {raw!r}.")
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _required_utc_hours(start_dt: datetime.datetime, end_dt: datetime.datetime) -> set[datetime.datetime]:
    if end_dt < start_dt:
        raise ValueError(f"run_finished_utc ({end_dt.isoformat()}) precedes run_started_utc ({start_dt.isoformat()}).")
    cur = start_dt.replace(minute=0, second=0, microsecond=0)
    end_hr = end_dt.replace(minute=0, second=0, microsecond=0)
    hrs: set[datetime.datetime] = set()
    while cur <= end_hr:
        hrs.add(cur)
        cur += datetime.timedelta(hours=1)
    return hrs


def apply_post_run_billing_compliance(
    res: Dict[str, Any],
    *,
    billing_pre: Dict[str, Any],
    billing_post: Optional[Dict[str, Any]],
    billing_error: Optional[str],
    observed_cost: Union[float, int, Decimal, Fraction, str],
    auth_projected_max_usd: Union[float, int, Decimal, Fraction, str],
    app_id: Optional[str] = None,
    run_started_utc: Optional[str] = None,
    run_finished_utc: Optional[str] = None,
    resource_window_started_utc: Optional[str] = None,
    resource_window_finished_utc: Optional[str] = None,
    billing_report_rows: Optional[list[Dict[str, Any]]] = None,
    billing_report_error: Optional[str] = None,
    container_min_cost_usd: Optional[Union[float, int, Decimal, Fraction, str]] = None,
    cumulative_committed_before_usd: Union[float, int, Decimal, Fraction, str] = 0,
    cumulative_budget_ceiling_usd: Union[float, int, Decimal, Fraction, str] = HARD_MAX_PATH_D_BUDGET_USD,
    authorized_overage_usd: Union[float, int, Decimal, Fraction, str] = 0,
) -> Decimal:
    """
    Exact rational `Fraction` post-run credit-only billing compliance evaluator distinct from compute
    completion (fixes S2-R12..S2-R18 P0-1, P0-2, P0-3):
      - Evaluates EVERY evidence source independently in exact `Fraction` arithmetic (so `"30"+"1e-28"`
        NEVER truncates to `30` under default 28-digit Decimal context!).
      - Uses attested container `resource_window_started_utc` ONLY to exclude pre-allocation queue time
        when consistent with the client RPC window; NEVER shortens `finish_dt` using `pre_commit_utc`
        (which is sampled before container receipt write, marker write, and Volume commit!), so any
        trailing client return hour remains required and closed before clearing!
      - Binds `billing_pre`, run window, and `billing_post` to the SAME UTC monthly billing cycle
        before subtracting cycle-to-date workspace totals or clearing HOLD.
      - Keeps TWO separate report totals for `app_id`: `total_app_cost` vs `qualifying_compute_cost`
        (`H100`+`CPU`+`Memory` in required UTC hours).
      - Establishes hard credit-only policy violations (`billed_cost != 0`, `plan_cost != 0`, configured
        grant exceedance, etc.) at highest precedence so downstream errors can NEVER downgrade them!
    """
    zero = Fraction(0)
    cent = Fraction(1, 100)
    obs_fr = _to_exact_fraction(observed_cost, "observed_cost")
    proj_fr = _to_exact_fraction(auth_projected_max_usd, "auth_projected_max_usd", strict_positive=True)
    min_run_cost_fr = (
        _to_exact_fraction(container_min_cost_usd, "container_min_cost_usd")
        if container_min_cost_usd is not None
        else obs_fr
    )
    auth_over_fr = _to_exact_fraction(authorized_overage_usd, "authorized_overage_usd")
    max_cap_const = HARD_MAX_CUMULATIVE_BUDGET_USD if auth_over_fr > zero else HARD_MAX_PATH_D_BUDGET_USD
    prior_committed_fr = _to_exact_fraction(cumulative_committed_before_usd, "cumulative_committed_before_usd")
    ceiling_fr = min(
        _to_exact_fraction(cumulative_budget_ceiling_usd, "cumulative_budget_ceiling_usd", strict_positive=True),
        _to_exact_fraction(max_cap_const, "HARD_MAX_BUDGET_USD", strict_positive=True),
    )
    eff_observed_fr = obs_fr
    exact_non_credit_obs_fr = obs_fr
    provider_non_credit_obs_fr = min_run_cost_fr

    policy_violations: list[str] = []
    verification_errors: list[str] = []
    attribution_holds: list[str] = []

    def _try_exact_fr(raw_val: Any, label: str, *, allow_negative: bool = False) -> Optional[Fraction]:
        try:
            fr = _to_exact_fraction(raw_val, label, allow_negative=allow_negative)
        except Exception as exc:
            verification_errors.append(f"malformed {label}: {exc}")
            return None
        if abs(fr) > _MAX_REPRESENTABLE_USD_FRACTION or _safe_display_float(fr) is None:
            verification_errors.append(f"unrepresentable {label}: exceeds finite monetary bound ({raw_val!r})")
            return None
        return fr

    # --- Source 1: Run usage-window bounds (P0-3: attested start may exclude queue time; NEVER shorten end!) ---
    req_hours: Optional[set[datetime.datetime]] = None
    finish_dt: Optional[datetime.datetime] = None
    closed_boundary_dt: Optional[datetime.datetime] = None
    if run_started_utc is not None and run_finished_utc is not None:
        try:
            start_dt = _parse_iso_utc_dt(run_started_utc, "run_started_utc")
            finish_dt = _parse_iso_utc_dt(run_finished_utc, "run_finished_utc")
            if finish_dt < start_dt:
                raise ValueError(
                    f"run_finished_utc ({finish_dt.isoformat()}) precedes run_started_utc ({start_dt.isoformat()})."
                )
            eff_res_start_dt = start_dt
            eff_res_finish_dt = finish_dt
            if resource_window_started_utc is not None:
                att_start_dt = _parse_iso_utc_dt(resource_window_started_utc, "resource_window_started_utc")
                att_finish_dt: Optional[datetime.datetime] = None
                if resource_window_finished_utc is not None:
                    att_finish_dt = _parse_iso_utc_dt(resource_window_finished_utc, "resource_window_finished_utc")
                    if att_finish_dt < att_start_dt:
                        raise ValueError("resource_window_finished_utc precedes resource_window_started_utc.")
                # Require attested allocation start (and optional pre-commit timestamp) to be consistent with
                # client RPC window (±60s skew). Because `pre_commit_utc` is captured BEFORE container receipt
                # write, terminal marker write, Volume commit, and return, NEVER drop a trailing client hour!
                start_consistent = (
                    att_start_dt >= start_dt - datetime.timedelta(seconds=60)
                    and att_start_dt <= finish_dt + datetime.timedelta(seconds=60)
                )
                end_consistent = (
                    att_finish_dt is None
                    or att_finish_dt <= finish_dt + datetime.timedelta(seconds=60)
                )
                if start_consistent and end_consistent:
                    eff_res_start_dt = att_start_dt
                    eff_res_finish_dt = max(finish_dt, att_finish_dt) if att_finish_dt is not None else finish_dt
                    finish_dt = eff_res_finish_dt
                    res["billing_resource_window_source"] = "attested_start_to_client_return"
                else:
                    verification_errors.append(
                        f"attested container allocation window "
                        f"[{att_start_dt.isoformat()}, {att_finish_dt.isoformat() if att_finish_dt else 'None'}] "
                        f"inconsistent with client RPC window [{start_dt.isoformat()}, {finish_dt.isoformat()}]"
                    )
            else:
                res["billing_resource_window_source"] = "client_rpc_window"
            req_hours = _required_utc_hours(eff_res_start_dt, eff_res_finish_dt)
            closed_boundary_dt = max(req_hours) + datetime.timedelta(hours=1)
        except Exception as exc:
            verification_errors.append(f"malformed run usage-window bounds: {exc}")
    else:
        attribution_holds.append("missing run_started_utc/run_finished_utc usage window bounds")

    # --- Source 2: Pre/post workspace billing summary (each field parsed independently in exact Fraction!) ---
    metered_delta_fr: Optional[Fraction] = None
    breakdown_delta_fr: Optional[Fraction] = None
    credits_delta_fr: Optional[Fraction] = None
    compute_delta_fr: Optional[Fraction] = None
    ephemeral_delta_fr: Optional[Fraction] = None

    if billing_error is not None:
        res["billing_post_run_error"] = billing_error
        verification_errors.append(f"Post-run Modal billing query failed: {billing_error}")
    if billing_post is None:
        if "billing_post_run_error" not in res:
            res["billing_post_run_error"] = "missing post-run Modal billing snapshot"
        if billing_error is None:
            verification_errors.append("Post-run Modal billing query failed: missing post-run Modal billing snapshot")
    elif not isinstance(billing_post, Mapping) or not isinstance(billing_pre, Mapping):
        err_msg = "billing_pre and billing_post must be mappings"
        if "billing_post_run_error" not in res:
            res["billing_post_run_error"] = err_msg
        verification_errors.append(err_msg)
    else:
        res["billing_post_run"] = dict(billing_post)

        # 2a-0. Billing-cycle & post-query start-bound check BEFORE subtracting workspace cycle-to-date snapshots!
        same_billing_cycle = False
        pre_dt: Optional[datetime.datetime] = None
        post_dt: Optional[datetime.datetime] = None
        post_start_dt: Optional[datetime.datetime] = None
        pre_cycle_month: Optional[str] = None
        post_cycle_month: Optional[str] = None
        try:
            pre_dt = _parse_iso_utc_dt(billing_pre.get("queried_utc"), "billing_pre.queried_utc")
            post_dt = _parse_iso_utc_dt(billing_post.get("queried_utc"), "billing_post.queried_utc")
            pre_dt_month = pre_dt.strftime("%Y-%m")
            post_dt_month = post_dt.strftime("%Y-%m")
            raw_pre_cm = billing_pre.get("billing_cycle_month")
            raw_post_cm = billing_post.get("billing_cycle_month")
            cycle_meta_consistent = True
            straddle_or_order_invalid = False
            raw_post_start = billing_post.get("queried_started_utc")
            if raw_post_start is None:
                verification_errors.append("billing_post missing required queried_started_utc bound")
            else:
                try:
                    post_start_dt = _parse_iso_utc_dt(raw_post_start, "billing_post.queried_started_utc")
                except Exception as start_exc:
                    verification_errors.append(f"malformed billing_post.queried_started_utc: {start_exc}")
            if post_start_dt is not None:
                if post_start_dt > post_dt:
                    straddle_or_order_invalid = True
                    cycle_meta_consistent = False
                    verification_errors.append(
                        f"billing_post.queried_started_utc ({post_start_dt.isoformat()}) > queried_utc ({post_dt.isoformat()})"
                    )
                elif post_start_dt.strftime("%Y-%m") != post_dt_month:
                    straddle_or_order_invalid = True
                    cycle_meta_consistent = False
                    verification_errors.append(
                        f"post-run billing summary query straddled UTC month-end "
                        f"({post_start_dt.isoformat()} -> {post_dt.isoformat()})"
                    )
            if billing_post.get("billing_cycle_ambiguous") is True:
                straddle_or_order_invalid = True
                cycle_meta_consistent = False
                verification_errors.append("post-run billing summary query straddled UTC month-end or had invalid query bounds")
            if raw_pre_cm is not None and raw_pre_cm != pre_dt_month:
                cycle_meta_consistent = False
                verification_errors.append(
                    f"billing_pre.billing_cycle_month ({raw_pre_cm!r}) contradicts queried_utc month ({pre_dt_month!r})"
                )
            if raw_post_cm is not None and raw_post_cm != post_dt_month:
                cycle_meta_consistent = False
                verification_errors.append(
                    f"billing_post.billing_cycle_month ({raw_post_cm!r}) contradicts queried_utc month ({post_dt_month!r})"
                )
            pre_cycle_month = pre_dt_month
            post_cycle_month = post_dt_month
            res["billing_pre_cycle_month"] = pre_cycle_month
            res["billing_post_cycle_month"] = post_cycle_month
            run_cycle_months: set[str] = set()
            if req_hours is not None:
                run_cycle_months.update(h.strftime("%Y-%m") for h in req_hours)
            if run_started_utc is not None and run_finished_utc is not None:
                try:
                    run_cycle_months.add(_parse_iso_utc_dt(run_started_utc, "run_started_utc").strftime("%Y-%m"))
                    run_cycle_months.add(_parse_iso_utc_dt(run_finished_utc, "run_finished_utc").strftime("%Y-%m"))
                except Exception:
                    pass
            # Require a valid query START bound at or after pre-snapshot, run finish, AND closed-hour boundary
            # (fixes S2-R19 P0-3b: a summary requested at 03:59:59Z and returned at 04:00:01Z CANNOT clear a 03:50Z run!).
            eff_post_bound_dt = post_start_dt if post_start_dt is not None else post_dt
            if eff_post_bound_dt <= pre_dt:
                attribution_holds.append(
                    f"post-run billing queried_started_utc ({eff_post_bound_dt.isoformat()}) is not after pre-run snapshot ({pre_dt.isoformat()})"
                )
            if finish_dt is not None and eff_post_bound_dt < finish_dt:
                attribution_holds.append(
                    f"post-run billing queried_started_utc ({eff_post_bound_dt.isoformat()}) precedes run_finished_utc ({finish_dt.isoformat()})"
                )
            if closed_boundary_dt is not None and eff_post_bound_dt < closed_boundary_dt:
                attribution_holds.append(
                    f"last UTC hour overlapping run window was still open at post-run query start "
                    f"(queried_started_utc={eff_post_bound_dt.isoformat()} < closed_boundary={closed_boundary_dt.isoformat()})"
                )
            if (
                straddle_or_order_invalid
                or pre_cycle_month != post_cycle_month
                or (run_cycle_months and run_cycle_months != {pre_cycle_month})
            ):
                res["billing_cycle_rollover_detected"] = bool(
                    pre_cycle_month != post_cycle_month
                    or (run_cycle_months and run_cycle_months != {pre_cycle_month})
                )
                if res["billing_cycle_rollover_detected"]:
                    attribution_holds.append(
                        f"billing cycle rollover across pre-snapshot ({pre_cycle_month}), run ({sorted(run_cycle_months)}), "
                        f"and post-snapshot ({post_cycle_month}); cross-cycle workspace summary cannot clear an earlier cycle's run"
                    )
            else:
                res["billing_cycle_rollover_detected"] = False
                same_billing_cycle = cycle_meta_consistent
        except Exception as exc:
            verification_errors.append(f"malformed billing queried_utc timestamp: {exc}")

        # 2a. Independent workspace component extraction + exact-Fraction lower-bound preservation!
        metered_pre_fr = _try_exact_fr(billing_pre.get("metered_cost_exact"), "billing_pre.metered_cost_exact")
        metered_post_fr = (
            _try_exact_fr(billing_post.get("metered_cost_exact"), "billing_post.metered_cost_exact")
            if "metered_cost_exact" in billing_post
            else None
        )
        if "metered_cost_exact" not in billing_post:
            verification_errors.append("billing_post missing metered_cost_exact")

        credits_pre_fr = _try_exact_fr(billing_pre.get("credits_used_exact"), "billing_pre.credits_used_exact")
        credits_post_fr = (
            _try_exact_fr(billing_post.get("credits_used_exact"), "billing_post.credits_used_exact")
            if "credits_used_exact" in billing_post
            else None
        )
        if "credits_used_exact" not in billing_post:
            verification_errors.append("billing_post missing credits_used_exact")

        compute_pre_fr = _try_exact_fr(billing_pre.get("compute_metered_exact"), "billing_pre.compute_metered_exact")
        compute_post_fr = (
            _try_exact_fr(billing_post.get("compute_metered_exact"), "billing_post.compute_metered_exact")
            if "compute_metered_exact" in billing_post
            else None
        )
        if "compute_metered_exact" not in billing_post:
            verification_errors.append("billing_post missing compute_metered_exact")

        compute_post_lb_candidates: list[Fraction] = []
        breakdown_sum_lb_candidates: list[Fraction] = []
        if compute_post_fr is not None:
            compute_post_lb_candidates.append(compute_post_fr)
        if "compute_metered_lower_bound_exact" in billing_post:
            c_lb = _try_exact_fr(
                billing_post.get("compute_metered_lower_bound_exact"), "billing_post.compute_metered_lower_bound_exact"
            )
            if c_lb is not None:
                compute_post_lb_candidates.append(c_lb)
        if "metered_cost_lower_bound_exact" in billing_post:
            m_lb = _try_exact_fr(
                billing_post.get("metered_cost_lower_bound_exact"), "billing_post.metered_cost_lower_bound_exact"
            )
            if m_lb is not None:
                breakdown_sum_lb_candidates.append(m_lb)

        raw_post_bkd = (
            billing_post["raw_summary"]["metered_cost_breakdown"]
            if (
                isinstance(billing_post.get("raw_summary"), Mapping)
                and isinstance(billing_post["raw_summary"].get("metered_cost_breakdown"), Mapping)
            )
            else None
        )
        raw_pre_bkd = (
            billing_pre["raw_summary"]["metered_cost_breakdown"]
            if (
                isinstance(billing_pre.get("raw_summary"), Mapping)
                and isinstance(billing_pre["raw_summary"].get("metered_cost_breakdown"), Mapping)
            )
            else None
        )
        eph_post_direct: Optional[Fraction] = None
        if raw_post_bkd is not None:
            valid_comp_raw: list[Fraction] = []
            valid_all_raw: list[Fraction] = []
            for ck in ("ephemeral_apps", "deployed_apps"):
                if ck in raw_post_bkd:
                    fv = _try_exact_fr(raw_post_bkd[ck], f"post.{ck}")
                    if fv is not None:
                        valid_comp_raw.append(fv)
                        valid_all_raw.append(fv)
                        if ck == "ephemeral_apps":
                            eph_post_direct = fv
            for ek in ("volumes", "network_egress", "llm_tokens"):
                if ek in raw_post_bkd:
                    ev_f = _try_exact_fr(raw_post_bkd[ek], f"post.{ek}")
                    if ev_f is not None:
                        valid_all_raw.append(ev_f)
            if valid_comp_raw:
                compute_post_lb_candidates.append(sum(valid_comp_raw, zero))
            if valid_all_raw:
                breakdown_sum_lb_candidates.append(sum(valid_all_raw, zero))

        breakdown_sum_pre_fr: Optional[Fraction] = None
        if raw_pre_bkd is not None:
            valid_pre_all: list[Fraction] = []
            for pk in ("ephemeral_apps", "deployed_apps", "volumes", "network_egress", "llm_tokens"):
                if pk in raw_pre_bkd:
                    pv = _try_exact_fr(raw_pre_bkd.get(pk), f"pre.{pk}")
                    if pv is not None:
                        valid_pre_all.append(pv)
            if valid_pre_all:
                breakdown_sum_pre_fr = sum(valid_pre_all, zero)

        compute_post_lb_fr: Optional[Fraction] = max(compute_post_lb_candidates) if compute_post_lb_candidates else None
        breakdown_sum_lb_fr: Optional[Fraction] = (
            max(breakdown_sum_lb_candidates) if breakdown_sum_lb_candidates else None
        )
        metered_lb_all = [f for f in (metered_post_fr, breakdown_sum_lb_fr) if f is not None]
        metered_post_lb_fr: Optional[Fraction] = max(metered_lb_all) if metered_lb_all else None
        if compute_post_lb_fr is not None:
            res["billing_post_compute_lower_bound_exact"] = _exact_fraction_to_decimal_str(compute_post_lb_fr)
        if metered_post_lb_fr is not None:
            res["billing_post_metered_lower_bound_exact"] = _exact_fraction_to_decimal_str(metered_post_lb_fr)

        # Compute workspace cycle-to-date deltas ONLY when pre-snapshot, run, and post-snapshot share the SAME cycle!
        # Use strictly like-for-like deltas (top-level vs top-level, breakdown vs breakdown) so a pre-existing
        # provider rounding gap between pre breakdown sum and pre top-level metered_cost is NEVER falsely
        # counted as new run spend (fixes S2-R27 P1 #1)! Always retain the exact signed baseline difference
        # with explicit direction named in BOTH signs (fixes S2-R28 P1 #1).
        if metered_pre_fr is not None and breakdown_sum_pre_fr is not None:
            signed_pre_gap_fr = breakdown_sum_pre_fr - metered_pre_fr
            b_minus_m = _exact_fraction_to_decimal_str(signed_pre_gap_fr)
            m_minus_b = _exact_fraction_to_decimal_str(-signed_pre_gap_fr)
            res["billing_pre_baseline_breakdown_minus_metered_exact"] = b_minus_m
            res["billing_pre_baseline_metered_minus_breakdown_exact"] = m_minus_b
            res["billing_pre_baseline_rounding_gap_exact"] = b_minus_m
            res["billing_pre_baseline_rounding_gap_direction"] = (
                "breakdown_exceeds_metered"
                if signed_pre_gap_fr > zero
                else ("metered_exceeds_breakdown" if signed_pre_gap_fr < zero else "exact_match")
            )
        if same_billing_cycle:
            if breakdown_sum_pre_fr is not None and breakdown_sum_lb_fr is not None:
                breakdown_delta_fr = max(zero, breakdown_sum_lb_fr - breakdown_sum_pre_fr)
                res["billing_breakdown_delta_exact"] = _exact_fraction_to_decimal_str(breakdown_delta_fr)
                res["billing_breakdown_delta_usd"] = float(_ceil_frac_usd4(breakdown_delta_fr))
                eff_observed_fr = max(eff_observed_fr, breakdown_delta_fr)
                exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, breakdown_delta_fr)
                provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, breakdown_delta_fr)
            if metered_pre_fr is not None and metered_post_fr is not None:
                metered_delta_fr = max(zero, metered_post_fr - metered_pre_fr)
                res["billing_metered_delta_exact"] = _exact_fraction_to_decimal_str(metered_delta_fr)
                res["billing_metered_delta_usd"] = float(_ceil_frac_usd4(metered_delta_fr))
                eff_observed_fr = max(eff_observed_fr, metered_delta_fr)
                # Modal's top-level `metered_cost` is cent-quantized alongside `credits`
                # (fixes S2-R32 P0-1): when exact `breakdown_delta_fr` is available and
                # `metered_delta_fr` exceeds it strictly within <= $0.01, retain the full
                # cent-rounded value in `eff_observed_fr` (for cumulative budget & $11.50 cap!)
                # without inflating exact app-attribution exposure above the exact breakdown!
                metered_cent_explained_by_breakdown = (
                    breakdown_delta_fr is not None
                    and metered_delta_fr > breakdown_delta_fr
                    and (metered_delta_fr - breakdown_delta_fr) <= cent
                )
                if not metered_cent_explained_by_breakdown:
                    exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, metered_delta_fr)
                    provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, metered_delta_fr)
            if breakdown_sum_pre_fr is None and metered_pre_fr is not None and metered_post_lb_fr is not None:
                metered_lb_delta = max(zero, metered_post_lb_fr - metered_pre_fr)
                if metered_post_fr is None or metered_post_lb_fr > metered_post_fr:
                    res["billing_metered_delta_lower_bound_exact"] = _exact_fraction_to_decimal_str(metered_lb_delta)
                eff_observed_fr = max(eff_observed_fr, metered_lb_delta)
                exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, metered_lb_delta)
                provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, metered_lb_delta)

            if credits_pre_fr is not None and credits_post_fr is not None:
                credits_delta_fr = max(zero, credits_post_fr - credits_pre_fr)
                res["billing_credits_delta_exact"] = _exact_fraction_to_decimal_str(credits_delta_fr)
                res["billing_credits_delta_usd"] = float(_ceil_frac_usd4(credits_delta_fr))
                eff_observed_fr = max(eff_observed_fr, credits_delta_fr)

            if compute_pre_fr is not None and compute_post_fr is not None:
                compute_delta_fr = max(zero, compute_post_fr - compute_pre_fr)
                res["billing_compute_delta_exact"] = _exact_fraction_to_decimal_str(compute_delta_fr)
                res["billing_compute_delta_usd"] = float(_ceil_frac_usd4(compute_delta_fr))
                eff_observed_fr = max(eff_observed_fr, compute_delta_fr)
                exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, compute_delta_fr)
                provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, compute_delta_fr)
            if compute_pre_fr is not None and compute_post_lb_fr is not None:
                compute_lb_delta = max(zero, compute_post_lb_fr - compute_pre_fr)
                if compute_post_fr is None or compute_post_lb_fr > compute_post_fr:
                    res["billing_compute_delta_lower_bound_exact"] = _exact_fraction_to_decimal_str(compute_lb_delta)
                eff_observed_fr = max(eff_observed_fr, compute_lb_delta)
                exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, compute_lb_delta)
                provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, compute_lb_delta)

            if raw_pre_bkd is not None and eph_post_direct is not None:
                eph_pre = _try_exact_fr(raw_pre_bkd.get("ephemeral_apps"), "pre.ephemeral_apps")
                if eph_pre is not None:
                    ephemeral_delta_fr = max(zero, eph_post_direct - eph_pre)
                    res["billing_ephemeral_delta_exact"] = _exact_fraction_to_decimal_str(ephemeral_delta_fr)
                    res["billing_ephemeral_delta_usd"] = float(_ceil_frac_usd4(ephemeral_delta_fr))
                    eff_observed_fr = max(eff_observed_fr, ephemeral_delta_fr)
                    exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, ephemeral_delta_fr)
                    provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, ephemeral_delta_fr)

        # 2b. Unified credit-only policy & offset reconciliation (SAME rule as pre-run! Fixes S2-R19 P0-1)
        billed_fr = _try_exact_fr(billing_post.get("billed_cost_exact"), "billing_post.billed_cost_exact")
        if billed_fr is not None and billed_fr != zero:
            res["billing_post_run_nonzero_billed_alert"] = str(billing_post["billed_cost_exact"])

        plan_raw = billing_post.get("plan_cost_exact", billing_post.get("plan_cost_usd"))
        plan_fr = _try_exact_fr(plan_raw, "billing_post.plan_cost")
        if plan_fr is not None and plan_fr != zero:
            res["billing_post_run_nonzero_plan_alert"] = _exact_fraction_to_decimal_str(plan_fr)

        pos_cr_raw = billing_post.get("credits_positive_adjustment_exact")
        pos_cr_fr: Optional[Fraction] = None
        if pos_cr_raw is not None:
            pos_cr_fr = _try_exact_fr(pos_cr_raw, "billing_post.credits_positive_adjustment_exact")

        has_post_usage = (
            (compute_post_lb_fr is not None and compute_post_lb_fr > zero)
            or (metered_post_lb_fr is not None and metered_post_lb_fr > zero)
            or (billed_fr is not None and billed_fr != zero)
        )
        pre_grant_raw = billing_pre.get("credit_grant_exact", billing_pre.get("credit_grant_usd", 30.0))
        pre_grant_fr = _try_exact_fr(pre_grant_raw, "billing_pre.credit_grant")

        free_st_fr: Optional[Fraction] = None
        egress_al_fr: Optional[Fraction] = None
        raw_sum = billing_post.get("raw_summary")
        if isinstance(raw_sum, Mapping) and isinstance(raw_sum.get("adjustments"), Mapping):
            adj = raw_sum["adjustments"]
            free_st_raw = _try_exact_fr(adj.get("free_storage"), "adjustments.free_storage", allow_negative=True)
            egress_raw = _try_exact_fr(
                adj.get("network_egress_allowance"), "adjustments.network_egress_allowance", allow_negative=True
            )
            if free_st_raw is not None:
                free_st_fr = max(zero, -free_st_raw)
            if egress_raw is not None:
                egress_al_fr = max(zero, -egress_raw)

        recon = _reconcile_credit_and_offset_evidence(
            billed_fr=billed_fr,
            plan_fr=plan_fr,
            credits_positive_adj_fr=pos_cr_fr,
            credits_used_fr=credits_post_fr,
            free_storage_fr=free_st_fr,
            egress_allow_fr=egress_al_fr,
            metered_top_fr=metered_post_fr,
            compute_lb_fr=compute_post_lb_fr,
            breakdown_sum_lb_fr=breakdown_sum_lb_fr,
            grant_fr=pre_grant_fr,
            same_cycle_or_has_usage=(same_billing_cycle or has_post_usage),
            authorized_overage_fr=auth_over_fr,
        )
        policy_violations.extend(recon["policy_violations"])
        verification_errors.extend(recon["reconciliation_discrepancies"])

        if pre_grant_fr is not None and recon["grant_usage_fr"] is not None:
            post_grant_used_fr = recon["grant_usage_fr"]
            res["billing_post_run_configured_grant_exact"] = _exact_fraction_to_decimal_str(pre_grant_fr)
            res["billing_post_run_grant_usage_exact"] = _exact_fraction_to_decimal_str(post_grant_used_fr)
            res["billing_post_run_unclamped_grant_headroom_exact"] = _exact_fraction_to_decimal_str(
                pre_grant_fr - post_grant_used_fr
            )
            if recon["grant_exceeded"]:
                res["billing_post_run_configured_grant_exceeded"] = True
                res["billing_post_run_configured_grant_overage_exact"] = _exact_fraction_to_decimal_str(
                    post_grant_used_fr - pre_grant_fr
                )
            else:
                res["billing_post_run_configured_grant_exceeded"] = False

        if same_billing_cycle and obs_fr > zero:
            obs_str = _exact_fraction_to_decimal_str(obs_fr)
            if metered_delta_fr is not None and compute_delta_fr is not None:
                if metered_delta_fr <= zero or compute_delta_fr <= zero:
                    attribution_holds.append(
                        f"unchanged workspace billing snapshot (metered_delta=${_exact_fraction_to_decimal_str(metered_delta_fr)}, "
                        f"compute_delta=${_exact_fraction_to_decimal_str(compute_delta_fr)} vs observed=${obs_str}); "
                        f"attempt usage has not posted"
                    )
            if ephemeral_delta_fr is not None and ephemeral_delta_fr <= zero:
                attribution_holds.append(
                    f"zero ephemeral_apps delta (${_exact_fraction_to_decimal_str(ephemeral_delta_fr)}) vs observed=${obs_str}"
                )
            if credits_delta_fr is not None and compute_delta_fr is not None:
                billed_pre_fr = _try_exact_fr(billing_pre.get("billed_cost_exact", 0), "billing_pre.billed_cost_exact")
                billed_delta_cov = (
                    max(zero, (billed_fr or zero) - (billed_pre_fr or zero))
                    if auth_over_fr > zero
                    else zero
                )
                if credits_delta_fr + billed_delta_cov + cent < compute_delta_fr:
                    attribution_holds.append(
                        f"applied credit delta (${_exact_fraction_to_decimal_str(credits_delta_fr)}) does not cover "
                        f"newly posted compute (${_exact_fraction_to_decimal_str(compute_delta_fr)})"
                    )

    # --- Source 3: Attempt-attributed hourly provider billing report (ALWAYS scanned independently!) ---
    report_strict_parse_failed = billing_report_error is not None
    if billing_report_error is not None:
        res["billing_post_run_report_error"] = billing_report_error
        if "Duplicate JSON key" in billing_report_error:
            verification_errors.append(f"attempt-attributed billing report strict parse failed: {billing_report_error}")
        else:
            attribution_holds.append(f"attempt-attributed billing report query failed: {billing_report_error}")
    if not app_id or type(app_id) is not str:
        attribution_holds.append("missing modal app_id for attempt-level billing attribution")
    elif billing_report_rows is None or not isinstance(billing_report_rows, list):
        if billing_report_error is None:
            attribution_holds.append(
                "missing attempt-attributed provider billing report rows (workspace-only summary is unattributable)"
            )
    else:
        def _row_matches_target_app(r_obj: Any, target_id: str) -> Tuple[bool, bool]:
            if not isinstance(r_obj, Mapping):
                return False, False
            adv_ids = r_obj.get("__adverse_object_ids__")
            adv_dups = r_obj.get("__adverse_duplicate_keys__")
            has_adv_meta = bool(
                (isinstance(adv_ids, list) and len(adv_ids) > 0)
                or (isinstance(adv_dups, list) and len(adv_dups) > 0)
            )
            if isinstance(adv_ids, list) and target_id in adv_ids:
                return True, True
            if r_obj.get("object_id") == target_id:
                return True, has_adv_meta
            return False, False

        matched_rows_with_adv = [
            (r, is_adv)
            for r in billing_report_rows
            for matched, is_adv in (_row_matches_target_app(r, app_id),)
            if matched
        ]
        matched_rows = [r for r, _is_adv in matched_rows_with_adv]
        if any(is_adv for _r, is_adv in matched_rows_with_adv):
            report_strict_parse_failed = True
            verification_errors.append(
                f"billing report row(s) for {app_id!r} originated from duplicate-key adverse recovery; "
                f"reserving possible exposure without crediting posted compute"
            )
        if not matched_rows:
            attribution_holds.append(
                f"attempt app_id={app_id!r} not yet present in closed hourly provider billing report"
            )
        else:
            total_app_cost_fr = zero
            qualifying_compute_cost_fr = zero
            unidentified_row_costs_fr = zero
            covered_hours: set[datetime.datetime] = set()
            pos_resources_by_hr: Dict[datetime.datetime, set[str]] = {}
            req_res_set = set(REQUIRED_H100_BILLING_RESOURCES)
            # Establish unique hourly resource observation identity `(app_id, hour_bucket, resource)`
            # BEFORE summing (fixes S2-R31 P0-1, S2-R33 P0-1, & S2-R34 P0-1):
            #   - Possible exposure (`possible_report_exposure_fr`) preserves the largest credible
            #     single observation per `(hour, resource)` identity PLUS the largest credible single
            #     observation per normalized unidentified/malformed signature `(interval_sig, resource_sig)`
            #     so repeated copies of an identical malformed row do NOT sum/double-count exposure
            #     and duplicate `object_id` rows preserve target exposure independent of JSON field order!
            #   - Posted compute (`total_app_cost_fr`, `qualifying_compute_cost_fr`) credits ONLY
            #     unambiguous unique rows from a strict-parsed report (never summing duplicates or
            #     crediting ambiguous/unidentified/duplicate-key rows as verified payment!).
            rows_by_identity: Dict[Tuple[datetime.datetime, str], List[Tuple[int, Optional[Fraction]]]] = {}
            duplicate_identities: set[Tuple[datetime.datetime, str]] = set()
            unidentified_by_sig: Dict[Tuple[Tuple[str, Optional[str]], Tuple[str, Optional[str]]], List[Tuple[int, Optional[Fraction]]]] = {}
            for idx_mr, mr in enumerate(matched_rows):
                row_cost_fr = _try_exact_fr(mr.get("cost"), f"billing_report[{app_id!r}][{idx_mr}].cost")
                hr_bucket: Optional[datetime.datetime] = None
                try:
                    hr_dt = _parse_iso_utc_dt(
                        mr.get("interval_start"), f"billing_report[{app_id!r}][{idx_mr}].interval_start"
                    )
                    hr_bucket = hr_dt.replace(minute=0, second=0, microsecond=0)
                    covered_hours.add(hr_bucket)
                except Exception as exc:
                    verification_errors.append(f"malformed billing report interval_start: {exc}")
                res_name_raw = mr.get("resource")
                res_name = res_name_raw.strip() if (type(res_name_raw) is str and res_name_raw.strip()) else None
                if res_name is None:
                    verification_errors.append(
                        f"malformed billing report row {idx_mr} for {app_id!r}: missing resource name"
                    )
                if hr_bucket is not None and res_name is not None:
                    row_id_key = (hr_bucket, res_name)
                    if row_id_key in rows_by_identity:
                        duplicate_identities.add(row_id_key)
                    rows_by_identity.setdefault(row_id_key, []).append((idx_mr, row_cost_fr))
                elif row_cost_fr is not None:
                    raw_iv = mr.get("interval_start")
                    iv_sig: Tuple[str, Optional[str]] = (
                        ("hour", hr_bucket.strftime("%Y-%m-%dT%H:%M:%SZ"))
                        if hr_bucket is not None
                        else (
                            ("raw_interval", raw_iv.strip())
                            if type(raw_iv) is str
                            else ("non_str_interval", json.dumps(raw_iv, sort_keys=True, default=str))
                            if raw_iv is not None
                            else ("missing_interval", None)
                        )
                    )
                    res_sig: Tuple[str, Optional[str]] = (
                        ("resource", res_name)
                        if res_name is not None
                        else ("missing_resource", None)
                    )
                    unidentified_by_sig.setdefault((iv_sig, res_sig), []).append((idx_mr, row_cost_fr))

            for _u_sig, u_entries in sorted(unidentified_by_sig.items()):
                valid_u_costs = [c for _i, c in u_entries if c is not None]
                if valid_u_costs:
                    unidentified_row_costs_fr += max(valid_u_costs)

            possible_report_exposure_fr = unidentified_row_costs_fr
            for _id_key, id_entries in sorted(rows_by_identity.items()):
                valid_id_costs = [c for _i, c in id_entries if c is not None]
                if valid_id_costs:
                    possible_report_exposure_fr += max(valid_id_costs)

            if possible_report_exposure_fr > zero:
                eff_observed_fr = max(eff_observed_fr, possible_report_exposure_fr)
                exact_non_credit_obs_fr = max(exact_non_credit_obs_fr, possible_report_exposure_fr)
                provider_non_credit_obs_fr = max(provider_non_credit_obs_fr, possible_report_exposure_fr)

            if duplicate_identities:
                dup_labels = [
                    f"{hr_k.strftime('%Y-%m-%dT%H:%M:%SZ')}:{res_k}"
                    for hr_k, res_k in sorted(duplicate_identities)
                ]
                res["billing_report_has_duplicate_rows"] = True
                res["billing_report_duplicate_keys"] = dup_labels
                verification_errors.append(
                    f"duplicate/ambiguous hourly billing report observations for {app_id!r} "
                    f"(keys={dup_labels}); refusing to sum repeated rows to establish posted compute"
                )
            else:
                res["billing_report_has_duplicate_rows"] = False

            if report_strict_parse_failed or duplicate_identities or unidentified_row_costs_fr > zero:
                res["billing_report_adverse_exposure_exact"] = _exact_fraction_to_decimal_str(
                    possible_report_exposure_fr
                )

            if report_strict_parse_failed:
                # Adverse-merged or error-flagged report rows (e.g. duplicate JSON `"cost"` keys!)
                # reserve possible exposure above, while NEVER claiming verified posted compute or
                # reducing unresolved allocation exposure (fixes S2-R32 P1 #1)!
                res["billing_attributed_app_id"] = app_id
                res["billing_attributed_app_cost_exact"] = None
                res["billing_attributed_app_cost_usd"] = None
                res["billing_attributed_qualifying_compute_cost_exact"] = None
                res["billing_attributed_qualifying_compute_cost_usd"] = None
                res["billing_attributed_hours_utc"] = sorted(h.strftime("%Y-%m-%dT%H:%M:%SZ") for h in covered_hours)
                res["billing_attributed_resources_by_hour"] = {}
            else:
                for (hr_bucket, res_name), id_entries in sorted(rows_by_identity.items()):
                    if (hr_bucket, res_name) in duplicate_identities:
                        # Do NOT credit ambiguous repeated rows toward total_app_cost, qualifying compute,
                        # or required resource presence!
                        continue
                    _idx_u, row_cost_fr = id_entries[0]
                    if row_cost_fr is not None:
                        total_app_cost_fr += row_cost_fr
                        if row_cost_fr > zero:
                            pos_resources_by_hr.setdefault(hr_bucket, set()).add(res_name)
                        if req_hours is not None and hr_bucket in req_hours and res_name in req_res_set:
                            qualifying_compute_cost_fr += row_cost_fr

                total_app_str = _exact_fraction_to_decimal_str(total_app_cost_fr)
                qual_comp_str = _exact_fraction_to_decimal_str(qualifying_compute_cost_fr)
                res["billing_attributed_app_id"] = app_id
                res["billing_attributed_app_cost_exact"] = total_app_str
                res["billing_attributed_app_cost_usd"] = _safe_display_float(_ceil_frac_usd4(total_app_cost_fr))
                res["billing_attributed_qualifying_compute_cost_exact"] = qual_comp_str
                res["billing_attributed_qualifying_compute_cost_usd"] = _safe_display_float(_ceil_frac_usd4(qualifying_compute_cost_fr))
                res["billing_attributed_hours_utc"] = sorted(h.strftime("%Y-%m-%dT%H:%M:%SZ") for h in covered_hours)
                res["billing_attributed_resources_by_hour"] = {
                    h.strftime("%Y-%m-%dT%H:%M:%SZ"): sorted(rset)
                    for h, rset in sorted(pos_resources_by_hr.items())
                }
                if req_hours is not None:
                    if not req_hours.issubset(covered_hours):
                        missing_hrs = sorted(h.strftime("%Y-%m-%dT%H:%M:%SZ") for h in (req_hours - covered_hours))
                        attribution_holds.append(
                            f"provider billing report for {app_id!r} does not yet cover all UTC hours of run window (missing={missing_hrs})"
                        )
                    for r_hr in sorted(req_hours):
                        seen_r = pos_resources_by_hr.get(r_hr, set())
                        missing_res = sorted(req_res_set - seen_r)
                        if missing_res:
                            attribution_holds.append(
                                f"provider billing report for {app_id!r} hour {r_hr.strftime('%Y-%m-%dT%H:%M:%SZ')} "
                                f"missing positive allocated resource rows {missing_res} (seen={sorted(seen_r)})"
                            )
                failed_cutoff_grace_fr = (
                    Fraction(2, 100)
                    if (
                        res.get("ok") is False
                        or str(res.get("fatal_error") or "").startswith("KeyboardInterrupt")
                    )
                    else zero
                )
                if total_app_cost_fr <= zero:
                    attribution_holds.append(f"provider billing report for {app_id!r} shows zero cost (${total_app_str})")
                elif min_run_cost_fr > zero and qualifying_compute_cost_fr + failed_cutoff_grace_fr < min_run_cost_fr:
                    attribution_holds.append(
                        f"provider billing report qualifying allocated H100+CPU+Memory cost in run window "
                        f"(${qual_comp_str}; total app rows=${total_app_str}) for {app_id!r} "
                        f"is below minimum allocated duration cost (${_exact_fraction_to_decimal_str(min_run_cost_fr)}); "
                        f"posting appears incomplete"
                    )
                # Reconcile cent-quantized top-level metered_delta against exact component breakdown_delta
                # (fixes S2-R20 P0-4): when exact `breakdown_delta_fr` is available, require exact
                # `breakdown_delta_fr >= total_app_cost_fr` AND allow Modal's $0.01 cent-quantization
                # quantum on top-level `metered_delta_fr` while retaining the higher exact cost!
                if breakdown_delta_fr is not None:
                    if breakdown_delta_fr + failed_cutoff_grace_fr < total_app_cost_fr:
                        attribution_holds.append(
                            f"workspace exact breakdown delta (${_exact_fraction_to_decimal_str(breakdown_delta_fr)}) "
                            f"does not yet reflect total attributed app cost (${total_app_str})"
                        )
                    if metered_delta_fr is not None and metered_delta_fr + cent + failed_cutoff_grace_fr < total_app_cost_fr:
                        attribution_holds.append(
                            f"workspace metered delta (${_exact_fraction_to_decimal_str(metered_delta_fr)}) trails "
                            f"total attributed app cost (${total_app_str}) by more than Modal's $0.01 rounding quantum"
                        )
                elif metered_delta_fr is not None and metered_delta_fr + failed_cutoff_grace_fr < total_app_cost_fr:
                    attribution_holds.append(
                        f"workspace metered delta (${_exact_fraction_to_decimal_str(metered_delta_fr)}) does not yet reflect "
                        f"total attributed app cost (${total_app_str})"
                    )
                if compute_delta_fr is not None and compute_delta_fr + failed_cutoff_grace_fr < qualifying_compute_cost_fr:
                    attribution_holds.append(
                        f"workspace compute delta (${_exact_fraction_to_decimal_str(compute_delta_fr)}) does not yet reflect "
                        f"qualifying allocated compute cost (${qual_comp_str})"
                    )
                if ephemeral_delta_fr is not None and ephemeral_delta_fr + failed_cutoff_grace_fr < qualifying_compute_cost_fr:
                    attribution_holds.append(
                        f"workspace ephemeral_apps delta (${_exact_fraction_to_decimal_str(ephemeral_delta_fr)}) does not yet "
                        f"reflect qualifying allocated compute cost (${qual_comp_str})"
                    )

    # Expose exact app-attribution exposure target separately from cent-quantized workspace credit
    # delta (retaining > $0.01 unexplained credit jumps, while never forcing exact 8dp app rows to
    # cover Modal's <= $0.01 whole-cent credit quantization cushion; fixes S2-R31 P0-2)!
    exact_attr_target_fr = exact_non_credit_obs_fr
    if credits_delta_fr is not None and credits_delta_fr > exact_non_credit_obs_fr + cent:
        exact_attr_target_fr = max(exact_attr_target_fr, credits_delta_fr)
    res["billing_exact_attribution_exposure_exact"] = _exact_fraction_to_decimal_str(exact_attr_target_fr)
    res["billing_provider_non_credit_exposure_exact"] = _exact_fraction_to_decimal_str(provider_non_credit_obs_fr)

    # --- Unified Final Disposition (evaluated AFTER all available sources are processed in exact Fraction!) ---
    hold_cost_fr = max(eff_observed_fr, proj_fr)
    hold_cum_after_fr = prior_committed_fr + hold_cost_fr
    verified_cum_after_fr = prior_committed_fr + eff_observed_fr
    hold_cum_str = _exact_fraction_to_decimal_str(hold_cum_after_fr)
    verified_cum_str = _exact_fraction_to_decimal_str(verified_cum_after_fr)
    ceiling_str = _exact_fraction_to_decimal_str(ceiling_fr)

    # Priority 1: Established hard credit-only policy violation (NEVER downgraded by verification/attribution errors!)
    if policy_violations:
        res["billing_compliance_passed"] = False
        res["billing_compliance_status"] = "hold_credit_only_policy_violation"
        res["billing_compliance_reason"] = "; ".join(policy_violations + verification_errors)
        if verification_errors and "billing_post_run_error" not in res:
            res["billing_post_run_error"] = "; ".join(verification_errors)
        res["cumulative_exposure_after_exact"] = hold_cum_str
        res["budget_ceiling_exceeded"] = bool(hold_cum_after_fr > ceiling_fr)
        return _exact_fraction_to_decimal(hold_cost_fr)

    # Priority 2: Any verification error or attribution hold (preserving full validated exposure & cumulative check!)
    if verification_errors or attribution_holds:
        res["cumulative_exposure_after_exact"] = hold_cum_str
        res["budget_ceiling_exceeded"] = bool(hold_cum_after_fr > ceiling_fr)
        if verification_errors and "billing_post_run_error" not in res:
            res["billing_post_run_error"] = "; ".join(verification_errors)
        res["billing_compliance_passed"] = False
        if hold_cum_after_fr > ceiling_fr:
            res["billing_compliance_status"] = "hold_cumulative_budget_ceiling_exceeded"
            res["billing_compliance_reason"] = (
                f"Actual cumulative exposure (${hold_cum_str}) exceeds immutable budget ceiling (${ceiling_str}); "
                + "; ".join(verification_errors + attribution_holds)
            )
        elif verification_errors:
            res["billing_compliance_status"] = "hold_unverifiable_post_run_billing"
            res["billing_compliance_reason"] = "; ".join(verification_errors)
        else:
            res["billing_compliance_status"] = "hold_unposted_or_unattributable_post_run_billing"
            res["billing_compliance_reason"] = "; ".join(attribution_holds)
        return _exact_fraction_to_decimal(hold_cost_fr)

    # Priority 3: All checks passed — enforce cumulative budget ceiling against ACTUAL non-clamped exposure!
    if verified_cum_after_fr > ceiling_fr or hold_cum_after_fr > ceiling_fr:
        eff_cum_exceed_fr = max(verified_cum_after_fr, hold_cum_after_fr)
        eff_cum_str = _exact_fraction_to_decimal_str(eff_cum_exceed_fr)
        res["cumulative_exposure_after_exact"] = eff_cum_str
        res["budget_ceiling_exceeded"] = True
        res["billing_compliance_passed"] = False
        res["billing_compliance_status"] = "hold_cumulative_budget_ceiling_exceeded"
        res["billing_compliance_reason"] = (
            f"Actual cumulative exposure (${eff_cum_str}) exceeds immutable budget ceiling (${ceiling_str})."
        )
        return _exact_fraction_to_decimal(hold_cost_fr)

    res["cumulative_exposure_after_exact"] = verified_cum_str
    res["budget_ceiling_exceeded"] = False
    res["billing_compliance_passed"] = True
    res["billing_compliance_status"] = "verified_zero_billed_attributed_credit_only"
    res["billing_compliance_reason"] = None
    return _exact_fraction_to_decimal(eff_observed_fr)


def assert_post_run_cli_success(
    res: Dict[str, Any],
    *,
    mode: str,
    requested_status: str,
    remote_exc: Optional[BaseException],
    local_out: pathlib.Path,
) -> None:
    """
    Fail-closed post-run CLI exit gate (fixes S2-R12..S2-R14 P0-2, P0-3):
      - Requires clean remote completion, clean `completed_ok` authority settlement, `ok=True`,
        non-exceeded cumulative budget ceiling, AND explicit `billing_compliance_passed is True`.
      - Exits non-zero (`SystemExit("BILLING COMPLIANCE HOLD ...")` / `SystemExit("BUDGET CEILING HOLD ...")`)
        whenever credit-only billing fails, cannot be verified/attributed, or cumulative spend exceeds the cap.
    """
    if remote_exc is not None:
        raise SystemExit(
            f"Remote H100 call failed/disconnected ({res.get('remote_exception')}); account authority locked in "
            f"ambiguous_remote_disconnect. Reconciled receipt: {local_out}"
        )
    auth_rec_obj = res.get("account_ledger_reconciliation") or {}
    auth_final_status = auth_rec_obj.get("status")
    if "account_ledger_reconciliation_error" in res or auth_final_status != "completed_ok":
        raise SystemExit(
            f"H100 job {mode!r} did not settle cleanly in spend authority "
            f"(authority_status={auth_final_status!r}, rec_err={res.get('account_ledger_reconciliation_error')!r}, "
            f"ok={res.get('ok')}, driver_rc={res.get('driver_rc')}). Reconciled receipt: {local_out}"
        )
    if not res.get("ok", False):
        raise SystemExit(
            f"H100 job {mode!r} did not exit cleanly (requested_status={requested_status}, "
            f"driver_rc={res.get('driver_rc')}, timed_out={res.get('driver_timed_out')}, "
            f"drv_pg_dead={res.get('driver_pg_verified_dead')}, sgl_pg_dead={res.get('sglang_pg_verified_dead')}). "
            f"Reconciled receipt: {local_out}"
        )
    if res.get("budget_ceiling_exceeded") is True or auth_rec_obj.get("cumulative_budget_exceeded") is True:
        raise SystemExit(
            f"BUDGET CEILING HOLD for H100 job {mode!r} "
            f"(compute_status={auth_final_status!r}, "
            f"cumulative_exposure={res.get('cumulative_exposure_after_exact')!r}, "
            f"authority_cumulative={auth_rec_obj.get('cumulative_committed_usd')!r}, "
            f"billing_status={res.get('billing_compliance_status')!r}). "
            f"Reconciled receipt: {local_out}"
        )
    if (
        res.get("billing_compliance_passed") is not True
        or res.get("billing_compliance_status") != "verified_zero_billed_attributed_credit_only"
        or auth_rec_obj.get("billing_status") != "verified_zero_billed_attributed_credit_only"
        or auth_rec_obj.get("billing_authority_verified") is not True
    ):
        raise SystemExit(
            f"BILLING COMPLIANCE HOLD for H100 job {mode!r} "
            f"(compute_status={auth_final_status!r}, "
            f"billing_compliance_status={res.get('billing_compliance_status')!r}, "
            f"authority_billing_status={auth_rec_obj.get('billing_status')!r}, "
            f"authority_billing_verified={auth_rec_obj.get('billing_authority_verified')!r}, "
            f"reason={res.get('billing_compliance_reason')!r}, "
            f"nonzero_billed={res.get('billing_post_run_nonzero_billed_alert')!r}, "
            f"post_run_error={res.get('billing_post_run_error')!r}). "
            f"Reconciled receipt: {local_out}"
        )


def execute_spend_authority_op(
    *,
    vol: Any,
    guard_root: pathlib.Path,
    account_ledger: pathlib.Path,
    authority_sha: str,
    op: str,
    attempt_id: str = "",
    mode: str = "path_d_pilot",
    max_allocation_minutes: int = 114,
    remaining_free_credit_usd: Union[float, str, Decimal] = 0.0,
    caller_budget_cap_usd: Union[float, str, Decimal] = 11.50,
    observed_all_in_rate_usd_hr: Optional[Union[float, str, Decimal]] = None,
    num_workers: int = 8,
    regime: str = "A_same_oracle_deterministic",
    amendment_id: str = "S2-R1-PATH-D",
    ticket_token: str = "",
    requested_status: str = "",
    observed_cost_usd: Optional[Union[float, str, Decimal]] = None,
    note: str = "",
    expected_authority_code_sha256: str = "",
    dispatch_confirmed_not_started: bool = False,
    billing_status: Optional[str] = None,
    billing_pre_queried_utc: Optional[str] = None,
    billing_pre_cycle_month: Optional[str] = None,
    billing_pre_ledger_state_sha256: Optional[str] = None,
    billing_pre_raw_summary: Optional[Mapping[str, Any]] = None,
    billing_pre_rates: Optional[Mapping[str, Any]] = None,
    modal_app_id: Optional[str] = None,
    billing_evidence: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    Pure single-writer Spend Authority operation dispatcher backing `scripts/spend_authority.py`
    (fixes S2-R18..S2-R24):
      - Always `vol.reload()`s before reading/mutating;
      - Requires explicit `billing_pre_queried_utc`, `billing_pre_cycle_month`,
        `billing_pre_ledger_state_sha256`, AND raw pre-run billing snapshot (`billing_pre_raw_summary`
        + `billing_pre_rates`) on `reserve`, independently validating and committing the raw
        summary/rates objects plus `billing_pre_raw_summary_sha256` on the ledger row and committing
        `billing_pre_raw_summary_sha256` (alongside timestamp, cycle month, and revision hash) on
        the admission ticket, and re-checking them on `check_claim_admissible` and `claim`;
      - On `claim`, persists container-bound `modal_app_id` (when provided) onto `<attempt_id>.claim.json`
        and the ledger row;
      - On `reconcile`, forwards `billing_evidence` for authority-side verification before allowing
        any `verified_zero_billed_attributed_credit_only` clearance, merges adverse evidence before
        rejecting invalid/malformed caller dispositions or scalars, and catches
        `ReconcileRejectedAfterAdversePersistError` to call `vol.commit()` FIRST before re-raising!
    """
    if op in ("reserve", "check_claim_admissible", "claim", "reconcile"):
        if type(expected_authority_code_sha256) is not str or not _SHA256_HEX_RE.fullmatch(expected_authority_code_sha256):
            raise ValueError(
                f"Authority op={op!r} REQUIRES explicit 64-hex expected_authority_code_sha256 "
                f"(got {expected_authority_code_sha256!r})."
            )
    if expected_authority_code_sha256 and authority_sha != expected_authority_code_sha256:
        raise RuntimeError(
            f"AUTHORITY REVISION MISMATCH BEFORE MUTATION (op={op!r}): "
            f"running {authority_sha!r} != caller expected {expected_authority_code_sha256!r}."
        )

    vol.reload()

    if op == "bootstrap":
        ledger_obj = bootstrap_spend_ledger(guard_root=guard_root, ledger_path=account_ledger)
        vol.commit()
        return {
            "op": "bootstrap",
            "authority_code_sha256": authority_sha,
            "ledger": ledger_obj,
            "ledger_state_sha256": compute_ledger_state_sha256(ledger_obj),
        }

    if op == "upgrade_ceiling":
        lock_path = account_ledger.with_suffix(".lock")
        with lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                ledger_obj = _load_validated_ledger(account_ledger, guard_root=guard_root)
                cand = copy.deepcopy(ledger_obj)
                cand["cumulative_ceiling_usd"] = float(HARD_MAX_CUMULATIVE_BUDGET_USD)
                _validate_ledger_dict(cand, guard_root=guard_root, ledger_label=str(account_ledger))
                _atomic_write_json(account_ledger, cand)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        vol.commit()
        return {
            "op": "upgrade_ceiling",
            "authority_code_sha256": authority_sha,
            "ledger": _sanitize_durable_decimals_for_json(cand),
            "ledger_state_sha256": compute_ledger_state_sha256(cand),
        }

    if op == "reserve":
        eff_mins, eff_bud = validate_launch_limits(
            mode=mode,
            max_allocation_minutes=max_allocation_minutes,
            max_budget_usd=caller_budget_cap_usd,
            num_workers=num_workers,
            regime=regime,
            amendment_id=amendment_id,
        )
        if not ticket_token or len(ticket_token) < 16:
            raise ValueError("Authority reserve requires a cryptographic ticket_token (>= 16 chars).")
        timeout_s, eff_rate_dec, exact_quote_dec, ceil_quote_dec = compute_authoritative_exposure_exact(
            mode, observed_all_in_rate_usd_hr
        )
        projected_max_usd = float(ceil_quote_dec)
        reservation = reserve_path_d_spend_slot(
            ledger_path=account_ledger,
            attempt_id=attempt_id,
            guard_root=guard_root,
            mode=mode,
            projected_max_usd=ceil_quote_dec,
            remaining_free_credit_usd=remaining_free_credit_usd,
            caller_budget_cap_usd=eff_bud,
            cumulative_ceiling_usd=_max_budget_for_mode(mode),
            single_run_ceiling_usd=HARD_MAX_SINGLE_RUN_USD,
            platform_timeout_s=timeout_s,
            effective_rate_usd_hr=eff_rate_dec,
            ticket_token=ticket_token,
            authority_code_sha256=authority_sha,
            billing_pre_queried_utc=billing_pre_queried_utc,
            billing_pre_cycle_month=billing_pre_cycle_month,
            billing_pre_ledger_state_sha256=billing_pre_ledger_state_sha256,
            billing_pre_raw_summary=billing_pre_raw_summary,
            billing_pre_rates=billing_pre_rates,
            now_utc=now_utc,
            require_explicit_pre_snapshot=True,
        )
        auth_projected_max_usd = float(reservation["projected_max_usd"])
        ticket_now_dt = (
            now_utc
            if now_utc is not None
            else _parse_strict_iso_utc(reservation["reserved_utc"], "reservation.reserved_utc")
        )
        ticket_obj = build_volume_admission_ticket(
            attempt_id=attempt_id,
            mode=mode,
            max_allocation_minutes=eff_mins,
            platform_timeout_s=timeout_s,
            projected_max_usd=auth_projected_max_usd,
            ticket_token=ticket_token,
            authority_code_sha256=authority_sha,
            caller_budget_cap_usd=reservation["caller_budget_cap_usd_exact"],
            remaining_free_credit_usd=reservation["remaining_free_credit_usd_exact"],
            billing_pre_queried_utc=billing_pre_queried_utc,
            billing_pre_cycle_month=billing_pre_cycle_month,
            billing_pre_ledger_state_sha256=reservation["billing_pre_ledger_state_sha256"],
            billing_pre_raw_summary_sha256=reservation.get("billing_pre_raw_summary_sha256"),
            now_utc=ticket_now_dt,
            require_explicit_pre_snapshot=True,
        )
        tickets_dir = guard_root / "tickets"
        tickets_dir.mkdir(parents=True, exist_ok=True)
        ticket_path = tickets_dir / f"{attempt_id}.json"
        try:
            fd = os.open(str(ticket_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                raise RuntimeError(f"Duplicate admission ticket path refused: {ticket_path}") from exc
            raise
        try:
            os.write(fd, (json.dumps(ticket_obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        vol.commit()
        return {
            "op": "reserve",
            "authority_code_sha256": authority_sha,
            "reservation": reservation,
            "platform_timeout_s": timeout_s,
            "effective_rate_usd_hr": float(reservation["effective_rate_usd_hr"]),
            "effective_rate_usd_hr_exact": str(reservation["effective_rate_usd_hr_exact"]),
            "unrounded_quote_usd_exact": str(reservation["unrounded_quote_usd_exact"]),
            "projected_max_usd": auth_projected_max_usd,
            "cumulative_committed_before_usd": reservation.get("cumulative_committed_before_usd", "0"),
            "account_ledger_path": str(account_ledger),
        }

    if op == "check_claim_admissible":
        adm = verify_attempt_admissible_for_claim(
            guard_root=guard_root,
            ledger_path=account_ledger,
            attempt_id=attempt_id,
            expected_mode=mode,
            expected_max_allocation_minutes=max_allocation_minutes,
            expected_ticket_token=ticket_token,
            expected_authority_code_sha256=authority_sha,
            now_epoch=(now_utc.timestamp() if now_utc is not None else None),
        )
        return {"op": "check_claim_admissible", "authority_code_sha256": authority_sha, "admissibility": adm}

    if op == "claim":
        ticket = claim_volume_admission_ticket(
            guard_root=guard_root,
            attempt_id=attempt_id,
            expected_mode=mode,
            expected_max_allocation_minutes=max_allocation_minutes,
            expected_ticket_token=ticket_token,
            ledger_path=account_ledger,
            now_epoch=(now_utc.timestamp() if now_utc is not None else None),
            expected_authority_code_sha256=authority_sha,
            modal_app_id=modal_app_id,
        )
        vol.commit()
        return {
            "op": "claim",
            "authority_code_sha256": authority_sha,
            "ticket": {k: v for k, v in ticket.items() if k != "ticket_token"},
        }

    if op == "reconcile":
        if observed_cost_usd is None and billing_evidence is None:
            raise ValueError("Authority reconcile requires explicit non-None observed_cost_usd.")
        try:
            rec = reconcile_with_owner_terminal_evidence(
                guard_root=guard_root,
                ledger_path=account_ledger,
                attempt_id=attempt_id,
                requested_status=requested_status,
                observed_cost_usd=observed_cost_usd,  # type: ignore[arg-type]
                note=note,
                expected_authority_code_sha256=authority_sha,
                dispatch_confirmed_not_started=dispatch_confirmed_not_started,
                billing_status=billing_status,
                billing_evidence=billing_evidence,
                now_utc=now_utc,
            )
        except ReconcileRejectedAfterAdversePersistError:
            # CRITICAL (S2-R18 P0-2): Adverse cost/HOLD update was validated and atomically written
            # to the Volume mount before rejecting the request — MUST commit BEFORE re-raising so
            # the next `vol.reload()` observes the persisted HOLD/exposure!
            vol.commit()
            raise
        vol.commit()
        return {"op": "reconcile", "authority_code_sha256": authority_sha, "reconciliation": rec}

    if op == "status":
        ledger_obj = _load_validated_ledger(account_ledger, guard_root=guard_root)
        return {
            "op": "status",
            "authority_code_sha256": authority_sha,
            "ledger": _sanitize_durable_decimals_for_json(ledger_obj),
            "ledger_state_sha256": compute_ledger_state_sha256(ledger_obj),
        }

    raise ValueError(f"Unsupported spend authority op: {op!r}")
