#!/usr/bin/env python3
"""
GateAudit Deployed Account-Wide Single-Writer Spend Authority (`modal deploy scripts/spend_authority.py`).

Fixes S2-R5 & S2-R6 P0-1, P0-2, P0-3:
  - Deployed ONCE as persistent Modal App `gateaudit-spend-authority` with ONE single function
    `handle_spend_op` (`max_containers=1`, default concurrency=1), serializing EVERY `reserve`,
    `claim`, AND `reconcile` state transition globally across ALL checkouts, ALL machines, and
    ALL ephemeral `modal run` apps!
  - Mutually exclusive state machine (`reserved -> claimed -> finalized`, OR `reserved -> aborted_before_dispatch`
    with atomic ticket revocation/deletion so a cancelled ticket can NEVER be claimed later).
  - Derives `platform_timeout_s` and `projected_max_usd` authoritatively from `mode` and
    `max(AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR, observed_rate)`.
  - Enforces strict versioned owner terminal marker (`gateaudit_terminal_marker_v2` with ALL 16 mandatory
    keys including mandatory non-null calendar-valid `alloc_start_utc` and mandatory strict integer
    `pre_commit_container_ns`, strict types, mode binding, claim verification, timeout/summary
    disqualification), owner-duration minimum cost floor `(dur_exact_s / 3600) * eff_rate`,
    ledger-revision-bound pre-run billing snapshots, authority-verified attempt/cycle-bound post-run billing
    clearance, fail-closed ledger recovery, and idempotent monotonic non-reducible finalized settlement!
"""
from __future__ import annotations

import errno
import json
import os
import pathlib
import sys
import modal

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), "/workspace"):
    if _p not in sys.path and pathlib.Path(_p).exists():
        sys.path.insert(0, _p)

AUTHORITY_APP_NAME = "gateaudit-spend-authority"
AUTHORITY_FN_NAME = "handle_spend_op"
VOLUME_NAME = "gateaudit-cache"

app = modal.App(AUTHORITY_APP_NAME)
cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

authority_image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "gateaudit"), remote_path="/workspace/gateaudit")
)


@app.function(
    image=authority_image,
    cpu=0.5,
    memory=512,
    volumes={"/cache": cache_vol},
    max_containers=1,  # ONE container across the ENTIRE Modal account; default max_inputs=1 -> strict serializability!
    timeout=60,
)
def handle_spend_op(
    op: str,
    *,
    attempt_id: str = "",
    mode: str = "path_d_pilot",
    max_allocation_minutes: int = 114,
    num_workers: int = 8,
    regime: str = "A_same_oracle_deterministic",
    amendment_id: str = "S2-R1-PATH-D",
    observed_all_in_rate_usd_hr: str | float | None = None,
    remaining_free_credit_usd: str | float = 0.0,
    caller_budget_cap_usd: float = 11.50,
    ticket_token: str = "",
    requested_status: str = "",
    observed_cost_usd: str | float | None = None,
    note: str = "",
    expected_authority_code_sha256: str = "",
    dispatch_confirmed_not_started: bool = False,
    billing_status: str | None = None,
    billing_pre_queried_utc: str | None = None,
    billing_pre_cycle_month: str | None = None,
    billing_pre_ledger_state_sha256: str | None = None,
    billing_pre_raw_summary: dict | None = None,
    billing_pre_rates: dict | None = None,
    modal_app_id: str | None = None,
    billing_evidence: dict | None = None,
) -> dict:
    sys.path.insert(0, "/workspace")
    from gateaudit.spend_guard import (
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
    )

    guard_root = pathlib.Path("/cache/spend_guard")
    account_ledger = guard_root / "account_spend_ledger.json"
    authority_sha = compute_spend_guard_code_sha256(pathlib.Path(__file__))
    return execute_spend_authority_op(
        vol=cache_vol,
        guard_root=guard_root,
        account_ledger=account_ledger,
        authority_sha=authority_sha,
        op=op,
        attempt_id=attempt_id,
        mode=mode,
        max_allocation_minutes=max_allocation_minutes,
        remaining_free_credit_usd=remaining_free_credit_usd,
        caller_budget_cap_usd=caller_budget_cap_usd,
        observed_all_in_rate_usd_hr=observed_all_in_rate_usd_hr,
        num_workers=num_workers,
        regime=regime,
        amendment_id=amendment_id,
        ticket_token=ticket_token,
        requested_status=requested_status,
        observed_cost_usd=observed_cost_usd,
        note=note,
        expected_authority_code_sha256=expected_authority_code_sha256,
        dispatch_confirmed_not_started=dispatch_confirmed_not_started,
        billing_status=billing_status,
        billing_pre_queried_utc=billing_pre_queried_utc,
        billing_pre_cycle_month=billing_pre_cycle_month,
        billing_pre_ledger_state_sha256=billing_pre_ledger_state_sha256,
        billing_pre_raw_summary=billing_pre_raw_summary,
        billing_pre_rates=billing_pre_rates,
        modal_app_id=modal_app_id,
        billing_evidence=billing_evidence,
    )
